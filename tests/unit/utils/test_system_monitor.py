# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for the XPU temperature and clock rate that SystemMonitor reads from Level Zero Sysman."""

import torch

from tests.utilities.helpers import requires_xpu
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
