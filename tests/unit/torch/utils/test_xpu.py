# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# NOTE: This file has been modified by Intel Corporation.
"""Test for XPU utilities."""

import re

import pytest
import torch

from torch_tweak.torch.utils import xpu
from torch_tweak.torch.utils.xpu import (
    DeviceFailedError,
    assert_is_available,
    auto_device,
    is_available,
    raise_if_device_failed,
    stop_on_device_failure,
    synchronize,
)

requires_xpu = pytest.mark.skipif(not is_available(), reason="XPU is not available")


def test_is_available():
    """Test the is_available function."""
    xpu = getattr(torch, "xpu", None)
    expected = bool(xpu is not None and xpu.is_available())
    assert is_available() == expected


def test_synchronize(mocker):
    """Test the synchronize function."""
    xpu_available = is_available()
    mocker.patch("torch.xpu.synchronize")
    mocker.patch("torch.xpu.is_available", return_value=xpu_available)

    synchronize()

    torch.xpu.is_available.assert_called_once()
    if xpu_available:
        torch.xpu.synchronize.assert_called_once()


@pytest.mark.parametrize(
    "message",
    [
        "has no XPU support",
        "pip install --force-reinstall --index-url https://download.pytorch.org/whl/xpu torch",
        'pass device="cpu"',
    ],
)
def test_torch_without_xpu_support_is_rejected(mocker, message):
    mocker.patch("torch.version.xpu", None)

    with pytest.raises(RuntimeError, match=re.escape(message)):
        assert_is_available()


@pytest.mark.parametrize("message", ["no Intel GPU is visible", "render group", 'pass device="cpu"'])
def test_xpu_build_without_a_visible_gpu_is_rejected(mocker, message):
    mocker.patch("torch.version.xpu", "20260101")
    mocker.patch("torch.xpu.is_available", return_value=False)

    with pytest.raises(RuntimeError, match=re.escape(message)):
        assert_is_available()


def render_node(drm_dir, name, vendor):
    (drm_dir / name / "device").mkdir(parents=True)
    (drm_dir / name / "device" / "vendor").write_text(f"{vendor}\n", encoding="utf-8")


def test_auto_device_is_xpu_when_xpu_is_available(mocker, tmp_path):
    mocker.patch("torch.version.xpu", "20260101")
    mocker.patch("torch.xpu.is_available", return_value=True)
    mocker.patch.object(xpu, "DRM_DIR", tmp_path)

    assert auto_device() == torch.device("xpu:0")


def test_auto_device_rejects_an_xpu_build_without_a_visible_gpu(mocker, tmp_path):
    mocker.patch("torch.version.xpu", "20260101")
    mocker.patch("torch.xpu.is_available", return_value=False)
    mocker.patch.object(xpu, "DRM_DIR", tmp_path)

    with pytest.raises(RuntimeError, match="no Intel GPU is visible"):
        auto_device()


def test_auto_device_rejects_an_intel_gpu_with_torch_without_xpu_support(mocker, tmp_path):
    mocker.patch("torch.version.xpu", None)
    render_node(tmp_path, "renderD128", "0x8086")
    mocker.patch.object(xpu, "DRM_DIR", tmp_path)

    with pytest.raises(RuntimeError, match="has no XPU support"):
        auto_device()


def test_auto_device_finds_an_intel_gpu_next_to_another_vendor(mocker, tmp_path):
    mocker.patch("torch.version.xpu", None)
    render_node(tmp_path, "renderD128", "0x10de")
    render_node(tmp_path, "renderD129", "0x8086")
    mocker.patch.object(xpu, "DRM_DIR", tmp_path)

    with pytest.raises(RuntimeError, match="has no XPU support"):
        auto_device()


def test_auto_device_is_cpu_without_an_intel_gpu_or_an_xpu_build(mocker, tmp_path):
    mocker.patch("torch.version.xpu", None)
    render_node(tmp_path, "renderD128", "0x10de")
    mocker.patch.object(xpu, "DRM_DIR", tmp_path)

    assert auto_device() == torch.device("cpu")


@pytest.mark.parametrize(
    "message",
    [
        "level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)",
        "level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)",
        "level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)",
    ],
)
def test_runtime_failure_is_a_device_failure(message):
    with pytest.raises(DeviceFailedError, match=re.escape(message)):
        raise_if_device_failed(RuntimeError(message))


def test_runtime_failure_that_caused_another_error_is_a_device_failure():
    wrapper = ValueError("Build failed")
    wrapper.__cause__ = RuntimeError("level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)")

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        raise_if_device_failed(wrapper)


def test_runtime_failure_handled_by_an_error_with_another_cause_is_a_device_failure():
    try:
        try:
            raise RuntimeError("level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)")
        except RuntimeError:
            raise ValueError("Build failed") from LookupError("No kernel")
    except ValueError as error:
        wrapper = error

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        raise_if_device_failed(wrapper)


def test_device_failure_that_caused_another_error_is_raised_with_its_message():
    wrapper = ValueError("Build failed")
    wrapper.__cause__ = DeviceFailedError("The XPU runtime failed")

    with pytest.raises(DeviceFailedError) as raised:
        raise_if_device_failed(wrapper)

    assert str(raised.value) == "The XPU runtime failed"
    assert raised.value.__cause__ is wrapper


def test_stop_on_device_failure_raises_a_device_failure():
    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_DEVICE_LOST"), stop_on_device_failure():
        raise RuntimeError("level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)")


def test_stop_on_device_failure_passes_other_errors_unchanged():
    error = RuntimeError("Infer failed")

    with pytest.raises(RuntimeError) as raised, stop_on_device_failure():
        raise error

    assert raised.value is error


class UnprintableError(Exception):
    def __str__(self):
        raise ValueError("Cannot print")


def test_stop_on_device_failure_passes_an_error_that_cannot_be_printed_unchanged():
    error = UnprintableError()

    with pytest.raises(UnprintableError) as raised, stop_on_device_failure():
        raise error

    assert raised.value is error


def test_device_failure_is_raised_again_as_it_is():
    error = DeviceFailedError("The XPU runtime failed")

    with pytest.raises(DeviceFailedError) as raised:
        raise_if_device_failed(error)

    assert raised.value is error


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Infer failed"),
        torch.OutOfMemoryError("XPU out of memory. Tried to allocate 512.00 MiB."),
    ],
)
def test_other_errors_are_not_device_failures(error):
    assert raise_if_device_failed(error) is None
