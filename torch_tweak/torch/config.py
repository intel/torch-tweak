# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# NOTE: This file has been modified by Intel Corporation.
"""Inplace configuration."""

import os
from pathlib import Path

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "torch_tweak"
PUBLISHED_CACHE_MAX_BYTES_VARIABLE = "TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES"
DEFAULT_PUBLISHED_CACHE_MAX_BYTES = 64 << 30
DEFAULT_MIN_NUM_SAMPLES = 100
DEFAULT_MAX_NUM_SAMPLES_STORED = 1  # you can set infinity if you want to store/use all samples

DEFAULT_PICKLE_PROTOCOL = 5

# Profiling configuration
DEFAULT_THROUGHPUT_CUTOFF_THRESHOLD = 0.05
DEFAULT_THROUGHPUT_BACKOFF_LIMIT = 2
DEFAULT_STABILITY_PERCENTAGE = 95
DEFAULT_WINDOW_SIZE = 10
DEFAULT_PROFILING_WARMUP_ITERATIONS = 5

AUTO_DEVICE = "auto"
DEFAULT_DEVICE = os.environ.get("TORCH_TWEAK_DEVICE", AUTO_DEVICE)
DEFAULT_DEVICE_AFTER_TUNING = "meta"

# Console output configuration
CONSOLE_OUTPUT_ENABLE = os.getenv("TORCH_TWEAK_CONSOLE_OUTPUT") in ("1", "true", "True", "yes", "Yes", "YES")
SYSTEM_MONITOR_ENABLE = os.getenv("TORCH_TWEAK_SYSTEM_MONITOR") in ("1", "true", "True", "yes", "Yes", "YES")


def torch_tweak_published_cache_max_bytes() -> int | None:
    """The bytes that the selections `OnlineTunedModule` publishes may take, None for no limit.

    Read from TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES, where 0 means no limit.

    Raises:
        ValueError: The variable is not a non-negative integer.
    """
    value = os.environ.get(PUBLISHED_CACHE_MAX_BYTES_VARIABLE)
    if value is None:
        return DEFAULT_PUBLISHED_CACHE_MAX_BYTES
    try:
        limit = int(value)
    except ValueError as error:
        raise ValueError(f"{PUBLISHED_CACHE_MAX_BYTES_VARIABLE} must be a number of bytes, not {value!r}") from error
    if limit < 0:
        raise ValueError(f"{PUBLISHED_CACHE_MAX_BYTES_VARIABLE} must not be negative, not {value!r}")
    return limit or None


def torch_tweak_cache_dir() -> Path:
    """Configure cache dir location based on environment variable.

    Returns:
        Cache dir from environment variable or DEFAULT_CACHE_DIR.
    """
    cache_dir = os.environ.get("TORCH_TWEAK_CACHE_DIR", DEFAULT_CACHE_DIR)
    return Path(cache_dir)


class TorchTweakConfig:
    """Torch Tweak configuration."""

    def __init__(self) -> None:
        """Initialize TorchTweakConfig."""
        self._cache_dir: Path = torch_tweak_cache_dir()
        self._min_num_samples: int = DEFAULT_MIN_NUM_SAMPLES
        self._max_num_samples_stored: int | float = DEFAULT_MAX_NUM_SAMPLES_STORED
        self._device_after_tuning: str = DEFAULT_DEVICE_AFTER_TUNING
        self.strict_mode: bool = True
        self.enable_hf_integrations: bool = True

    @property
    def min_num_samples(self) -> int:
        """The minimum number of samples to collect before optimizing."""
        return self._min_num_samples

    @min_num_samples.setter
    def min_num_samples(self, min_num_samples: int) -> None:
        """Set the minimum number of samples to collect before optimizing."""
        if min_num_samples < 1:
            raise ValueError(f"min_num_samples must be greater than 0, got {min_num_samples}")
        self._min_num_samples = min_num_samples

    @property
    def max_num_samples_stored(self) -> int | float:
        """The minimum number of samples to collect before optimizing."""
        return self._max_num_samples_stored

    @max_num_samples_stored.setter
    def max_num_samples_stored(self, max_num_samples_stored: int) -> None:
        """Set the minimum number of samples to collect before optimizing."""
        self._max_num_samples_stored = max_num_samples_stored

    @property
    def cache_dir(self) -> Path:
        """The cache directory."""
        return self._cache_dir

    @cache_dir.setter
    def cache_dir(self, cache_dir: str | Path) -> None:
        """Set the cache directory."""
        self._cache_dir = Path(cache_dir)

    @property
    def device_after_tuning(self) -> str:
        """The device to use after tuning."""
        return self._device_after_tuning

    @device_after_tuning.setter
    def device_after_tuning(self, device_after_tuning: str) -> None:
        """Set the device to use after tuning."""
        self._device_after_tuning = device_after_tuning


def get_bool_env_variable(env_variable: str, default: bool) -> bool:
    """Get a boolean environment variable."""
    value = os.environ.get(env_variable)
    if value is None:
        return default
    return value in ["1", "true", "True", "yes", "Yes", "YES"]


config = TorchTweakConfig()
