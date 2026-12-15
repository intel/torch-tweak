# SPDX-FileCopyrightText: Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tests.toy_backends import LEVEL_ZERO_OUT_OF_DEVICE_MEMORY
from tests.utilities.helpers import requires_xpu
from torch_tweak.torch.utils.xpu import DeviceFailedError
from torch_tweak.utils.system_monitor import SystemMonitor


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
