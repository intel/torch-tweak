# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# NOTE: This file has been modified by Intel Corporation.
"""Base class for tune strategy."""

import logging
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torch_tweak.torch.backend.backend import Backend, BackendUnavailableError, DummyBackend
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.recording_module import Sample
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.task.correctness import (
    CorrectnessMismatchError,
    CorrectnessValueError,
    check_output_correctness,
    check_output_tensor_shapes,
    check_outputs_match,
)
from torch_tweak.torch.utils.memory import release_device_memory
from torch_tweak.torch.utils.module import count_parameters
from torch_tweak.torch.utils.xpu import stop_on_device_failure
from torch_tweak.utils.logging import log
from torch_tweak.utils.permissions import secure_mkdir
from torch_tweak.utils.system_monitor import SystemMonitor
from torch_tweak.utils.timer import Timer

# (backend class name, reason) of every failed availability check this process has warned about.
_warned_checks: set[tuple[str, str]] = set()


class NoCorrectBackendError(RuntimeError):
    """None of the backends of a strategy builds, validates, and activates for the graph.

    `__cause__` is a `RuntimeError` with the type and message of the last backend failure.
    It has no traceback, so a caught error does not keep the device memory of a failed backend.
    A failed build writes its traceback to the build log of its backend.
    """


class TuneStrategy(ABC):
    """Base class for tune strategy."""

    def __init__(self, sink: Callable | None = None):
        """Initializes strategy.

        Args:
            sink: a function where to print status.
            enable_correctness_check: whether to check correctness of the backend.
        """
        self._sink = sink or self._logger.info
        self._enable_correctness_check = True
        self._system_monitor = SystemMonitor()

    def tune_dry_run(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        device: torch.device,
        cache_dir: Path,
    ):
        """Performs tune dry run."""
        self._describe(module, name, graph_spec, data, device, cache_dir, dry_run=True)

    def describe(self) -> str:
        """Describes what strategy is doing."""
        return "\n".join(self._describe_parts())

    def tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        device: torch.device,
        cache_dir: Path,
    ) -> Backend:
        """Tunes given torch module with provided graph_spec and data.

        Raises:
            DeviceFailedError: When the XPU runtime fails. The next work on the device can hang the process.
        """
        self._describe(module, name, graph_spec, data, device, cache_dir)
        with Timer(name=f"Tune `{self.__class__.__name__}`", sink=self._sink), stop_on_device_failure():
            # The exception of a failed earlier tune holds its memory until the caller has handled it.
            # `TunableModule.tune` deactivates the backends it already selected before calling `tune`.
            release_device_memory(device, self._sink)
            # Taken once, before a backend build moves the module off `device`.
            reference_outputs = (
                self._reference_outputs(module, name, data, device) if self._enable_correctness_check else None
            )
            self._pre_tune(module, name, graph_spec, data, device, cache_dir)
            backend = self._tune(module, name, graph_spec, data, device, cache_dir, reference_outputs)
            self._post_tune(backend, name, graph_spec, data)
            return backend

    def check_correctness(
        self,
        backend: Backend,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        reference_outputs: list[Any] | None,
    ):
        """Check outputs for NaN/inf, their shapes, and their values against the module outputs.

        Args:
            backend: The backend to check.
            name: The name of the module.
            graph_spec: The graph spec of the module.
            data: The samples given to `tune`.
            reference_outputs: The module outputs for each sample of `data`, in the same order, as `_tune` receives
                them. None skips the comparison with the module.

        Note:
            This method is should be called by the _tune method to check the correctness of the backend.

            You can disable correctness check by calling `enable_correctness_check(False)`.

        Raises:
            CorrectnessCheckError: if the backend fails any check.
        """
        if not self._enable_correctness_check:
            self._logger.debug(
                "Correctness check is disabled for %s and graph spec %s",
                backend.describe(),
                graph_spec,
            )
            return

        self._logger.debug("Checking correctness for %s and graph spec %s", backend.describe(), graph_spec)
        output_name = f"{name}.{graph_spec.name}.{backend.describe()}.output"
        with torch.no_grad():
            for index, (args, kwargs) in enumerate(data):
                outputs = backend.infer(*deepcopy(args), **deepcopy(kwargs))
                check_output_correctness(outputs, name=output_name)
                outputs_metadata = SampleMetadata.from_outputs(outputs)
                check_output_tensor_shapes(graph_spec.output_spec.tensor_specs, outputs_metadata.tensor_specs)
                if reference_outputs is not None:
                    check_outputs_match(
                        reference_outputs[index],
                        outputs,
                        tolerance_floor=backend.output_tolerance,
                        batch_size=graph_spec.input_spec.batch_axis_length(args, kwargs),
                        name=output_name,
                    )

    def _reference_outputs(
        self, module: nn.Module, name: str, data: list[Sample], device: torch.device
    ) -> list[Any] | None:
        """Returns the module outputs for `data`, or None when the module gives different outputs for one input."""
        module.to(device)
        with torch.no_grad():
            outputs = [module(*deepcopy(args), **deepcopy(kwargs)) for args, kwargs in data]
            if data:
                args, kwargs = data[0]
                try:
                    # A module that returns NaN is rejected later, by the check of each backend.
                    check_output_correctness(outputs[0], name=name)
                    check_outputs_match(outputs[0], module(*deepcopy(args), **deepcopy(kwargs)), allow_outliers=False)
                except CorrectnessValueError:
                    pass
                except CorrectnessMismatchError as error:
                    # `str(error)`, because a record whose args hold `error` keeps its frames alive.
                    self._logger.warning(
                        "Module %s gives different outputs for the same inputs, so backend outputs are not compared "
                        "with it. NaN, infinity, and shape checks still run. %s",
                        name,
                        str(error),
                    )
                    return None
        return outputs

    def enable_correctness_check(self, enable: bool = True) -> "TuneStrategy":
        """Enable/disable correctness checking."""
        self._enable_correctness_check = enable
        return self

    def clone(self) -> "TuneStrategy":
        """Clones the tune strategy."""
        return deepcopy(self)

    def _pre_tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        device: torch.device,
        cache_dir: Path,
    ):
        """Pre-tune hook. Override to add custom logic before tuning."""
        return

    def _post_tune(self, backend: Backend, name: str, graph_spec: GraphSpec, data: list[Sample]):
        """Post-tune hook. Override to add custom logic after tuning."""
        return

    @abstractmethod
    def _tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        device: torch.device,
        cache_dir: Path,
        reference_outputs: list[Any] | None,
    ) -> Backend:
        """Tunes given torch module with provided graph_spec and data.

        Note: each tuning operation should do a deep copy of a backend as tuning could be called multiple times for the
        same module i.e. if there are different graph specs

        Returns:
            The tuned and activated backend.

        Raises:
            NoCorrectBackendError: if none of the backends builds, validates, and activates.
        """
        ...

    @abstractmethod
    def _describe_parts(self) -> list[str]:
        """Returns the parts of the description."""
        ...

    def candidate_backends(self, device: torch.device) -> list[Backend]:
        """The unbuilt backends this strategy chooses from on `device`. Empty when they are unknown before tuning."""
        return []

    def available_backends(self, device: torch.device) -> list[Backend]:
        """The candidate backends whose `check_available` does not reject `device`."""
        return self._available(self.candidate_backends(device), device)[0]

    def _available(self, backends: list[Backend], device: torch.device) -> tuple[list[Backend], Exception | None]:
        """Drops the backends that cannot run on `device`, and returns the summarized error of the last one dropped.

        Any other error from the check keeps the backend, and a build of it reports that error.
        Each failed check is logged once per process for each backend class and message.
        """
        available: list[Backend] = []
        last_error: Exception | None = None
        for backend in backends:
            try:
                backend.check_available(device)
            except BackendUnavailableError as error:
                last_error = self._summarize_failure(error)
                self._warn_once("%s cannot run on %s and is skipped: %s", backend, device, str(error))
                continue
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
                self._warn_once(
                    "Checking whether %s can run on %s failed, it stays a candidate: %s", backend, device, reason
                )
            available.append(backend)
        return available, last_error

    def _warn_once(self, message: str, backend: Backend, device: torch.device, reason: str) -> None:
        """Logs `message` once per process for each backend class and `reason`.

        `reason` is a string, so a record kept by a handler does not keep the frames of the check alive.
        """
        warning = (backend.__class__.__name__, reason)
        if warning not in _warned_checks:
            _warned_checks.add(warning)
            self._logger.warning(message, backend.describe(), device, reason)

    @staticmethod
    def _count_layers(module: nn.Module) -> int:
        return len(list(module.named_children()))

    @staticmethod
    def _layers_precisions(module: nn.Module) -> set:
        """Get the layers precisions of the module and return a set of unique precisions.

        Returns:
            Set of unique precisions
        """
        layer_precisions = set()
        for _, m in module.named_modules():
            if list(m.parameters()):  # Only check modules with parameters
                # Get the dtype of the first parameter (they should all be the same)
                param_dtype = next(m.parameters()).dtype
                layer_precisions.add(param_dtype)

        return layer_precisions

    def _describe(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        device: torch.device,
        cache_dir: Path,
        dry_run: bool = False,
    ):
        """Describes the tune strategy."""
        precisions = ", ".join(str(p) for p in self._layers_precisions(module))
        log("------------------------------------------------------------", sink=self._sink)
        log(
            "🚀 Tuning graph `%s` for module `%s`" + (" (DRY RUN):" if dry_run else ":"),
            graph_spec.name,
            name,
            sink=self._sink,
        )
        log("number of parameters: %s", count_parameters(module), depth=1, sink=self._sink)
        log("number of layers: %s", self._count_layers(module), depth=1, sink=self._sink)
        log("precisions: %s", precisions, depth=1, sink=self._sink)
        log("graph_spec:", depth=1, sink=self._sink)
        log("input_spec:\n %s", graph_spec.input_spec.describe(), depth=2, sink=self._sink)
        log("output_spec:\n %s", graph_spec.output_spec.describe(), depth=2, sink=self._sink)
        log("num samples: %s", len(data), depth=1, sink=self._sink)
        log("device: %s", device, depth=1, sink=self._sink)
        log("cache_dir: %s", cache_dir, depth=1, sink=self._sink)
        log("strategy:", depth=1, sink=self._sink)
        for part in self._describe_parts():
            log(part, depth=2, sink=self._sink)

    def _log_file(self, cache_dir: Path, filename: str) -> Path:
        secure_mkdir(cache_dir)
        log_file = cache_dir / filename
        return log_file

    @staticmethod
    def _summarize_failure(exc: Exception) -> Exception:
        """Returns an error with the type and message of `exc`, without its traceback.

        The traceback of `exc` keeps the frames, and so the device memory, of a failed backend alive.
        The strategy keeps the summary until it has tried every backend.
        """
        return RuntimeError(f"{type(exc).__name__}: {exc}")

    def _log_failure(self, exc: Exception, log_file: Path) -> None:
        """Appends the traceback of `exc` to `log_file` and reports the first line of its message."""
        with open(log_file, "a") as file:
            file.write(traceback.format_exc())
        reason = (str(exc).splitlines() or [""])[0]
        log("❌ backend failed: %s: %s (log file: %s)", type(exc).__name__, reason, log_file, depth=2, sink=self._sink)

    @property
    def _logger(self) -> logging.Logger:
        """A logger specific to this backend implementation."""
        return logging.getLogger(f"{self.__class__.__module__}")


class DummyTuneStrategy(TuneStrategy):
    """Dummy tune strategy that does nothing."""

    def _describe_parts(self):
        """Describes what strategy is doing."""
        return ["Dummy strategy which does nothing."]

    def _tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        device: torch.device,
        cache_dir: Path,
        reference_outputs: list[Any] | None,
    ):
        """Tunes given torch module with provided graph_spec and data."""
        return DummyBackend()
