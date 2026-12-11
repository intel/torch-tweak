# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# NOTE: This file has been modified by Intel Corporation.
"""Highest throughput tune strategy.

1. Finds max batch size for Torch Eager as a baseline.
2. Runs all backends with given max batch size.
3. Finds the highest throughput for each backend.
4. Returns the backend with the highest throughput that activates again.
   A backend below `min_speedup` times the throughput of `TorchEagerBackend` comes after eager.
"""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torch_tweak.torch.backend import Backend, TorchEagerBackend
from torch_tweak.torch.config import (
    DEFAULT_STABILITY_PERCENTAGE,
    DEFAULT_THROUGHPUT_BACKOFF_LIMIT,
    DEFAULT_THROUGHPUT_CUTOFF_THRESHOLD,
    DEFAULT_WINDOW_SIZE,
)
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.recording_module import Sample
from torch_tweak.torch.task.find_max_batch_size import calculate_highest_throughput_for_backend
from torch_tweak.torch.task.profiling import (
    MeasuringStopStrategy,
    ModelExecutionTimeMeasuringStrategy,
    ProfilingConfig,
    ProfilingStopStrategy,
    StableWindowMeasuringStopStrategy,
    ThroughputSaturatedProfilingStopStrategy,
)
from torch_tweak.torch.tune_strategy.default_backends import default_backends
from torch_tweak.torch.tune_strategy.extension import TuneStrategyFindMaxBatchSizeExtension
from torch_tweak.torch.tune_strategy.tune_strategy import NoCorrectBackendError
from torch_tweak.torch.utils.memory import release_device_memory
from torch_tweak.torch.utils.xpu import raise_if_device_failed
from torch_tweak.utils.logging import control_output, log
from torch_tweak.utils.timer import Timer


@dataclass
class HighestThroughputResult:
    """Result of one backend in the highest throughput strategy."""

    max_batch_size: int
    throughput: float
    backend_details: str
    throughput_per_batch_size: dict[int, float]


@dataclass
class HighestThroughputStrategyResult:
    """Result of highest throughput strategy."""

    graph_spec_name: str
    highest_throughput_results: list[HighestThroughputResult] = field(default_factory=list)


@dataclass
class _ProfiledBackend:
    """A backend that passed profiling, with the batch size of its highest throughput."""

    backend: Backend
    throughput: float
    batch_size: int


DEFAULT_MIN_SPEEDUP = 1.01


class HighestThroughputStrategy(TuneStrategyFindMaxBatchSizeExtension):
    """Searches and selects the backend with the highest throughput.

    When `TorchEagerBackend` is among the profiled backends, another backend ranks above it only at `min_speedup` times
    the throughput of the fastest `TorchEagerBackend`.
    A slower backend is tried only when every `TorchEagerBackend` fails to activate.
    """

    def __init__(
        self,
        backends: Iterable[Backend] | None = None,
        measurement_stop_strategy: MeasuringStopStrategy | None = None,
        profiling_stop_strategy: ProfilingStopStrategy | None = None,
        min_speedup: float = DEFAULT_MIN_SPEEDUP,
        **kwargs: Any,
    ):
        """Initializes strategy.

        Args:
            backends: List of backends to tune. Without it, `default_backends(device)` for the tuning device.
            measurement_stop_strategy: Measurement stop strategy.
            profiling_stop_strategy: Profiling stop strategy.
            min_speedup: The throughput of another backend over that of `TorchEagerBackend` at which it wins.
                A backend that measures within noise of eager often costs memory, such as the pool of an XPU graph.
            kwargs: Additional arguments for the parent class
        """
        super().__init__(**kwargs)
        if not min_speedup >= 1:
            raise ValueError(f"min_speedup must be at least 1, got {min_speedup}")
        self._backends = backends
        self._min_speedup = float(min_speedup)
        self._measurement_stop_strategy = measurement_stop_strategy or StableWindowMeasuringStopStrategy(
            window_size=DEFAULT_WINDOW_SIZE,
            stability_percentage=DEFAULT_STABILITY_PERCENTAGE,
        )
        self._profiling_stop_strategy = profiling_stop_strategy or ThroughputSaturatedProfilingStopStrategy(
            throughput_cutoff_threshold=DEFAULT_THROUGHPUT_CUTOFF_THRESHOLD,
            throughput_backoff_limit=DEFAULT_THROUGHPUT_BACKOFF_LIMIT,
        )
        self.results: list[HighestThroughputStrategyResult] = []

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
        """Tunes given torch module with provided graph_spec and data."""
        log(
            "⏳ Executing strategy `%s` on module `%s` (graph: %s)",
            self.__class__.__name__,
            name,
            graph_spec.name,
            sink=self._sink,
        )
        highest_throughput_results = []

        # Verify if model has batching
        batching = graph_spec.input_spec.has_batch_axis() and graph_spec.get_max_batch_size() > 1

        # Note: As this strategy is extended with FindMaxBatchSizeTuneStrategyExtension,
        # we can assume that max batch size is included in the graph spec.
        max_batch_size = graph_spec.get_max_batch_size()

        profiled: list[_ProfiledBackend] = []
        backends, last_error = self._available(self.candidate_backends(device), device)

        # Run all backends with given max batch size.
        for backend in backends:
            backend_cache_dir = cache_dir / backend.key()
            log_file = self._log_file(backend_cache_dir, "build.log")

            with Timer(sink=self._sink, depth=2):
                try:
                    log("🤖 backend: %s", backend.describe(), sink=self._sink)
                    log("🔄 in progress...please wait", depth=2, sink=self._sink)
                    with control_output(log_file=log_file):
                        backend = deepcopy(backend)
                        backend.build(module, graph_spec, deepcopy(data), device, backend_cache_dir)
                    log("✅ backend built", depth=2, sink=self._sink)
                    self.check_correctness(backend, name, graph_spec, data, reference_outputs)
                    log("✅ backend validated", depth=2, sink=self._sink)
                    batch_size, throughput, throughput_per_batch_size = calculate_highest_throughput_for_backend(
                        backend, name, graph_spec, data, self._get_profiling_config(batching, max_batch_size)
                    )
                    highest_throughput_results.append(
                        HighestThroughputResult(
                            max_batch_size=batch_size,
                            throughput=throughput,
                            backend_details=backend.describe(),
                            throughput_per_batch_size=throughput_per_batch_size,
                        )
                    )
                    log(
                        "✅ backend profiled - throughput: %.2f samples/s, batch size: %s",
                        throughput,
                        batch_size,
                        depth=2,
                        sink=self._sink,
                    )

                    if not profiled or throughput > max(entry.throughput for entry in profiled):
                        log(
                            "🎯 new best throughput for %s is %.2f samples/s, batch size: %s",
                            backend.describe(),
                            throughput,
                            batch_size,
                            depth=2,
                            sink=self._sink,
                        )
                    profiled.append(_ProfiledBackend(backend, throughput, batch_size))
                    backend.deactivate()

                except Exception as exc:
                    self._log_failure(exc, log_file)
                    raise_if_device_failed(exc)
                    last_error = self._summarize_failure(exc)
                    if backend.is_active:
                        backend.deactivate()
                    module.to(device)  # move module back to device as failed backend could move it to cpu
            # `profiled` keeps each deactivated copy. A failed copy must be unreachable before the cache is emptied.
            del backend
            release_device_memory(device, self._sink)

        if not profiled:
            log(
                "ℹ️ No correct backend found. Backends considered: %s",
                ", ".join([backend.describe() for backend in backends]),
                sink=self._sink,
            )
            raise NoCorrectBackendError("No correct backend found") from last_error

        self.results.append(
            HighestThroughputStrategyResult(
                graph_spec_name=graph_spec.name,
                highest_throughput_results=highest_throughput_results,
            )
        )
        self._rank(profiled)
        best = self._activate_first(module, device, profiled)
        log("🎯 Strategy %s execution finished:", self.__class__.__name__, sink=self._sink)
        log(
            "✅ Selected %s for module %s and graph spec %s.",
            best.backend.describe(),
            name,
            graph_spec,
            sink=self._sink,
        )
        log("   Batch size: %s, throughput: %.2f samples/s", best.batch_size, best.throughput, sink=self._sink)

        return best.backend

    def _rank(self, profiled: list[_ProfiledBackend]) -> None:
        """Sorts `profiled` fastest first. Backends below `min_speedup` times the fastest eager go after every eager."""
        eager_throughput = max(
            (entry.throughput for entry in profiled if isinstance(entry.backend, TorchEagerBackend)), default=None
        )
        if eager_throughput is None:
            log("ℹ️ No TorchEagerBackend was profiled, min speedup not applied", sink=self._sink)
            profiled.sort(key=attrgetter("throughput"), reverse=True)
            return
        required = eager_throughput * self._min_speedup

        def preferred(entry: _ProfiledBackend) -> bool:
            return isinstance(entry.backend, TorchEagerBackend) or entry.throughput >= required

        for entry in profiled:
            if not preferred(entry):
                log(
                    "ℹ️ %s is %.4fx eager, below %.4fx",
                    entry.backend.describe(),
                    entry.throughput / eager_throughput,
                    self._min_speedup,
                    sink=self._sink,
                )
        profiled.sort(key=lambda entry: (preferred(entry), entry.throughput), reverse=True)

    def _activate_first(
        self, module: nn.Module, device: torch.device, profiled: list[_ProfiledBackend]
    ) -> _ProfiledBackend:
        """Returns the first entry of `profiled` whose backend activates. A rebuild can fail where the build passed."""
        error: Exception | None = None
        for candidate in profiled:
            # A later build or activation can move `module`.
            # `OpenVINOBackend` and `TorchAOBackend` offload it to CPU unless `offload_module=False`.
            # `activate` rebuilds `candidate.backend` on the weights `module` holds now.
            module.to(device)
            try:
                candidate.backend.activate()
            except Exception as exc:
                raise_if_device_failed(exc)
                error = self._summarize_failure(exc)
                log("❌ %s failed to activate: %s", candidate.backend.describe(), error, sink=self._sink)
            else:
                return candidate
        # The traceback of the raised error keeps this frame and the frame of `_tune`, which share `profiled`.
        profiled.clear()
        del candidate
        raise NoCorrectBackendError("No profiled backend could be activated") from error

    def _get_profiling_config(self, batching: bool, max_batch_size: int) -> ProfilingConfig:
        """Gets profiling configuration."""
        return ProfilingConfig(
            batching=batching,
            batch_sizes=[2**n for n in range(max_batch_size.bit_length())],
            measuring_strategy=ModelExecutionTimeMeasuringStrategy(),
            measurement_stop_strategy=self._measurement_stop_strategy,
            profiling_stop_strategy=self._profiling_stop_strategy,
        )

    def candidate_backends(self, device: torch.device) -> list[Backend]:
        """The backends this strategy measures on `device`."""
        return list(self._backends or default_backends(device))

    def _describe_parts(self) -> list[str]:
        """Returns the parts of the description."""
        backends = (
            [backend.describe() for backend in self._backends] if self._backends else ["default_backends(device)"]
        )
        return [
            "name: Highest Throughput Strategy",
            "description: evaluate all backends, return backend with highest throughput",
            f"min speedup over eager: {self._min_speedup}",
            "backends:",
            *[f"  {backend}" for backend in backends],
        ]
