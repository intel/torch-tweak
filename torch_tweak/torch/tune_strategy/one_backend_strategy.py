# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Simple tune strategy."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torch_tweak.torch.backend.backend import Backend
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.recording_module import Sample
from torch_tweak.torch.tune_strategy.extension import TuneStrategyFindMaxBatchSizeExtension
from torch_tweak.torch.tune_strategy.tune_strategy import NoCorrectBackendError
from torch_tweak.torch.utils.xpu import raise_if_device_failed
from torch_tweak.utils.logging import control_output, log
from torch_tweak.utils.timer import Timer


class OneBackendStrategy(TuneStrategyFindMaxBatchSizeExtension):
    """Strategy which uses just one provided backend."""

    def __init__(self, backend: Backend, **kwargs):
        """Initializes strategy."""
        super().__init__(**kwargs)
        self._backend = backend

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

        backend_cache_dir = cache_dir / self._backend.key()
        log_file = self._log_file(backend_cache_dir, "build.log")

        backend = None
        with Timer(sink=self._sink, depth=2):
            try:
                log("🤖 backend: %s", self._backend.describe(), sink=self._sink)
                log("🔄 in progress...please wait", depth=2, sink=self._sink)
                with control_output(log_file=log_file):
                    backend = deepcopy(self._backend)
                    backend = backend.build(module, graph_spec, deepcopy(data), device, backend_cache_dir)
                log("✅ backend built", depth=2, sink=self._logger.info)
                self.check_correctness(backend, name, graph_spec, data, reference_outputs)
                log("✅ backend validated", depth=2, sink=self._logger.info)
                log("🎯 Strategy %s execution finished:", self.__class__.__name__, sink=self._sink)
                log("✅ Selected backend: %s", backend.describe(), sink=self._sink)
                return backend
            except Exception as exc:
                self._log_failure(exc, log_file)
                raise_if_device_failed(exc)
                cause = self._summarize_failure(exc)
                if backend is not None and backend.is_active:
                    backend.deactivate()
                module.to(device)  # move module back to device as failed backend could move it to cpu
        # The traceback of the raised error keeps this frame, so it must not reference the failed backend.
        del backend
        raise NoCorrectBackendError(f"Backend failed: {self._backend.describe()}") from cause

    def candidate_backends(self, device: torch.device) -> list[Backend]:
        """The one backend this strategy uses."""
        return [self._backend]

    def _describe_parts(self):
        """Describes the tuning."""
        return [
            "name: One Backend Strategy",
            "description: Use only one backend",
            f"backend: {self._backend.describe()}",
        ]
