# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for SystemMonitor, including the XPU temperature and clock rate that it reads from Level Zero Sysman."""

import pytest
import torch

from tests.toy_backends import LEVEL_ZERO_OUT_OF_DEVICE_MEMORY
from tests.utilities.helpers import requires_xpu
from torch_tweak.torch.utils.xpu import DeviceFailedError
from torch_tweak.utils.system_monitor import SystemMonitor


@requires_xpu
def test_gpu_stats_report_temperature_and_clock_rate(mocker):
    mocker.patch.object(torch.xpu, "temperature", autospec=True, return_value=45.0)
    mocker.patch.object(torch.xpu, "clock_rate", autospec=True, return_value=2400.0)

    stats = SystemMonitor().get_gpu_stats(0)

    assert (stats.temperature_celsius, stats.clock_rate_mhz) == (45.0, 2400.0)


@requires_xpu
def test_gpu_stats_read_the_real_sysman_without_raising():
    stats = SystemMonitor().get_gpu_stats(0)

    assert isinstance(stats.temperature_celsius, (float, type(None)))
    assert isinstance(stats.clock_rate_mhz, (float, type(None)))


@requires_xpu
def test_logged_gpu_stats_mark_a_missing_temperature_unavailable(mocker):
    mocker.patch.object(
        torch.xpu, "temperature", autospec=True, side_effect=RuntimeError("No Level Zero Sysman GPU temperature")
    )
    mocker.patch.object(torch.xpu, "clock_rate", autospec=True, return_value=2400.0)
    messages = []

    SystemMonitor().log_gpu_stats(0, logger_func=messages.append)

    assert "  Temperature: unavailable, clock rate: 2400 MHz" in messages


class _Lines(list):
    """Keeps the format string of every line the monitor logs."""

    def __call__(self, message: str, *args) -> None:
        self.append(message)

    def headers(self) -> list[str]:
        return [line for line in self if line.startswith("=== System Resource Usage")]


def test_device_failure_skips_the_statistics_at_the_end():
    lines = _Lines()

    with (
        pytest.raises(RuntimeError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"),
        SystemMonitor().system_stats_context(logger_func=lines, log_label="Offloading"),
    ):
        raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)

    assert lines.headers() == ["=== System Resource Usage: Offloading - Start ==="]


def test_other_failure_logs_the_statistics_at_the_end():
    lines = _Lines()

    with (
        pytest.raises(RuntimeError, match="Offload failed"),
        SystemMonitor().system_stats_context(logger_func=lines, log_label="Offloading"),
    ):
        raise RuntimeError("Offload failed")

    assert lines.headers() == [
        "=== System Resource Usage: Offloading - Start ===",
        "=== System Resource Usage: Offloading - End ===",
    ]


def out_of_device_memory(*args, **kwargs):
    raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


@requires_xpu
def test_device_failure_while_reading_the_free_memory_reaches_the_caller(monkeypatch):
    monkeypatch.setattr(torch.xpu, "mem_get_info", out_of_device_memory)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        SystemMonitor().get_gpu_stats(0)
