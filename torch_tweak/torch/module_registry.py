# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Inplace model registry."""

import atexit
import gc
from collections import OrderedDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch_tweak.torch.module.tunable_module import TunableModule


class ModuleRegistry:
    """Registry for inplace modules."""

    def __init__(self) -> None:
        """Initialize ModuleRegistry."""
        self._registry: OrderedDict[str, TunableModule] = OrderedDict()

    def register(self, name: str, module: "TunableModule") -> None:
        """Register a module."""
        previous = self._registry.get(name)
        if previous is not None and previous is not module:
            previous.cleanup()
        self._registry[name] = module

    def unregister(self, name: str) -> None:
        """Unregister a module."""
        module = self._registry.pop(name, None)
        if module is not None:
            module.cleanup()

    def clear(self) -> None:
        """Removes already registered modules."""
        modules = self._registry
        self._registry = OrderedDict()
        try:
            for module in modules.values():
                module.cleanup()
        finally:
            gc.collect()

    @property
    def modules(self) -> dict[str, "TunableModule"]:
        """All registered modules."""
        return self._registry

    def get(self, name: str) -> "TunableModule":
        """Get a module."""
        if name not in self._registry:
            raise ValueError(f"TunableModule {name} not found in registry.")
        return self._registry[name]


MODULE_REGISTRY = ModuleRegistry()
atexit.register(MODULE_REGISTRY.clear)
