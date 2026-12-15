# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# NOTE: This file has been modified by Intel Corporation.
"""First Wins tune strategy."""

from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torch_tweak.torch.backend.backend import Backend
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.recording_module import Sample
from torch_tweak.torch.tune_strategy.default_backends import default_backends
from torch_tweak.torch.tune_strategy.extension import TuneStrategyFindMaxBatchSizeExtension
from torch_tweak.torch.tune_strategy.tune_strategy import NoCorrectBackendError
from torch_tweak.torch.utils.memory import release_device_memory
from torch_tweak.torch.utils.xpu import raise_if_device_failed
from torch_tweak.utils.logging import control_output, log
from torch_tweak.utils.timer import Timer


class FirstWinsStrategy(TuneStrategyFindMaxBatchSizeExtension):
    """Runs backends in order and keeps the first one that builds and validates.

    Without `backends` it tries `default_backends(device)` for the tuning device.
    """

    def __init__(self, backends: Iterable[Backend] | None = None, **kwargs):
        """Initializes strategy."""
        super().__init__(**kwargs)
        self._backends = backends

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
        selected_backend = None
        backends, last_error = self._available(self.candidate_backends(device), device)
        log(
            "⏳ Executing strategy `%s` on module `%s` (graph: %s)",
            self.__class__.__name__,
            name,
            graph_spec.name,
            sink=self._sink,
        )

        # Run backend by backend until first working backend is found
        for backend in backends:
            backend_cache_dir = cache_dir / backend.key()
            log_file = self._log_file(backend_cache_dir, "build.log")

            with Timer(sink=self._sink, depth=2):
                try:
                    log("⚙️ backend:  %s", backend.describe(), sink=self._sink)
                    log("🔄 in progress...please wait", depth=2, sink=self._sink)
                    with control_output(log_file=log_file):
                        backend = deepcopy(backend)
                        backend = backend.build(module, graph_spec, deepcopy(data), device, backend_cache_dir)
                    log("✅ backend built", depth=2, sink=self._sink)
                    self.check_correctness(backend, name, graph_spec, data, reference_outputs)
                    log("✅ backend validated", depth=2, sink=self._sink)
                    selected_backend = backend
                    break
                except Exception as exc:
                    self._log_failure(exc, log_file)
                    raise_if_device_failed(exc)
                    last_error = self._summarize_failure(exc)
                    if backend.is_active:
                        backend.deactivate()
                    module.to(device)  # move module back to device as failed backend could move it to cpu
            # Reached only after a failure. `torch._dynamo.reset` drops the compiled graphs of `selected_backend`.
            del backend
            release_device_memory(device, self._sink)

        if selected_backend:
            log("🎯 Strategy %s execution finished:", self.__class__.__name__, sink=self._sink)
            log("✅ Selected backend: %s", selected_backend.describe(), sink=self._sink)
            return selected_backend

        raise NoCorrectBackendError(
            f"There is no valid backend for a module: {name}, graph_spec: {graph_spec}"
        ) from last_error

    def candidate_backends(self, device: torch.device) -> list[Backend]:
        """The backends this strategy tries on `device`, in order."""
        return list(self._backends or default_backends(device))

    def _describe_parts(self) -> list[str]:
        """Returns the parts of the description."""
        backends = (
            [backend.describe() for backend in self._backends] if self._backends else ["default_backends(device)"]
        )
        return [
            "name: First Wins Strategy",
            "description: evaluate backends in order, return first working backend",
            "backends:",
            *[f"  {backend}" for backend in backends],
        ]
