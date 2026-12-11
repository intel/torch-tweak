# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Toy backends for unit tests."""

import copy
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from torch_tweak.torch.backend.backend import Backend, BackendUnavailableError


class SleepBackend(Backend):
    """Backend that simulate an inference using sleep()."""

    # Inference calls the original module, so its weights must stay in place.
    requires_original_module = True

    def __init__(self, sleep_time: float = 0.001):
        super().__init__()
        self.sleep_time = sleep_time

    def key(self) -> str:
        return f"{self.__class__.__name__}"

    def describe(self) -> str:
        return "SleepBackend - test only"

    def _build(self, module: Any, graph_spec: Any, data: list[Any], cache_dir: Path) -> Backend:
        self._activate()
        self._module = module
        return self

    def _activate(self):
        pass

    def _infer(self, *args, **kwargs):
        time.sleep(self.sleep_time)
        return self._module(*args, **kwargs)

    def _deactivate(self):
        pass

    def _deploy(self):
        pass

    @property
    def name(self) -> str:
        return f"{self.__class__.__name__} with sleep time {self.sleep_time}"

    def to_dict(self):
        return {"sleep_time": self.sleep_time}

    @classmethod
    def from_dict(cls, state_dict: dict):
        return cls(sleep_time=state_dict["sleep_time"])


class SnapshotBackend(SleepBackend):
    """Runs a copy of the module as it was when the backend was built.

    A backend that runs the live module reads the current weights, so only a snapshot shows that a stale
    selection was kept after the weights changed.
    """

    requires_original_module = False

    def _build(self, module: Any, graph_spec: Any, data: list[Any], cache_dir: Path) -> Backend:
        self._snapshot = copy.deepcopy(module)
        self._activate()
        return self

    def _infer(self, *args, **kwargs):
        return self._snapshot(*args, **kwargs)


class FastBackend(SleepBackend):
    """Calls the module without sleeping, so it is faster than `SleepBackend`."""

    def __init__(self):
        super().__init__(sleep_time=0.0)

    def key(self) -> str:
        return "FastBackend"

    def describe(self) -> str:
        return "FastBackend - test only"


class UnavailableBackend(FastBackend):
    """Has the key and description of `FastBackend`, and cannot run on any device in this process."""

    def check_available(self, device: torch.device) -> None:
        raise BackendUnavailableError("No Level Zero interop in this process")


class OffloadingBackend(SleepBackend):
    """Runs a copy of the module and moves the module to the meta device, as `TorchAOBackend` moves it to CPU."""

    def _build(self, module: Any, graph_spec: Any, data: list[Any], cache_dir: Path) -> Backend:
        self._orig_module = module
        self._module = copy.deepcopy(module)
        self._activate()
        return self

    def _activate(self):
        self._orig_module.to("meta")


class OffsetBackend(SleepBackend):
    """Fastest backend that adds `offset` to every output of the module."""

    def __init__(self, offset: float):
        super().__init__(sleep_time=0.0)
        self.offset = offset

    def _infer(self, *args, **kwargs):
        return self._module(*args, **kwargs) + self.offset


class OffsetOnLargeInputBackend(SleepBackend):
    """Fastest backend that adds 1.0 to the output of the module when the input has a value above 5."""

    def __init__(self):
        super().__init__(sleep_time=0.0)

    def _infer(self, x):
        return self._module(x) + (1.0 if x.max() > 5 else 0.0)


class BuildFailsBackend(SleepBackend):
    """Backend that fails on build with a given exception.

    Args:
        exception_class: The exception class to raise on build.
    """

    def __init__(self, exception_class: type[Exception]):
        super().__init__()
        self.exception_class = exception_class

    def _build(self, module: Any, graph_spec: Any, data: list[Any], cache_dir: Path) -> Backend:
        raise self.exception_class("Build failed")


LEVEL_ZERO_OUT_OF_DEVICE_MEMORY = "level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)"


class DeviceFailsBackend(SleepBackend):
    """Fails every inference with the error PyTorch raises when a Level Zero copy runs out of device memory."""

    def _infer(self, *args, **kwargs):
        raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


class AllocatingBackend(SleepBackend):
    """Allocates `nbytes` of device memory and keeps it while it is alive."""

    def __init__(self, nbytes: int):
        super().__init__()
        self.nbytes = nbytes

    def _build(self, module: Any, graph_spec: Any, data: list[Any], cache_dir: Path) -> Backend:
        self._scratch = torch.empty(self.nbytes, dtype=torch.uint8, device=self._device)
        return super()._build(module, graph_spec, data, cache_dir)


class AllocateThenFailBackend(AllocatingBackend):
    """Allocates `nbytes` of device memory and fails its build, like an XPU graph capture that the driver rejects."""

    def _build(self, module: Any, graph_spec: Any, data: list[Any], cache_dir: Path) -> Backend:
        super()._build(module, graph_spec, data, cache_dir)
        raise RuntimeError("Capture failed")


class MemoryProbeBackend(SleepBackend):
    """Passes the device memory reserved when it builds to `on_build`.

    `copy.deepcopy` keeps a bound `list.append` as the same object, so the copy a strategy builds appends to the
    caller's list.
    """

    def __init__(self, on_build: Callable[[int], None]):
        super().__init__()
        self.on_build = on_build

    def _build(self, module: Any, graph_spec: Any, data: list[Any], cache_dir: Path) -> Backend:
        self.on_build(torch.xpu.memory_reserved(self._device))
        return super()._build(module, graph_spec, data, cache_dir)
