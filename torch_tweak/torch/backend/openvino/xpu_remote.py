# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""OpenVINO GPU inference that reads and writes PyTorch XPU memory in place.

OpenVINO reaches that memory through an OpenCL context on the Level Zero context of the XPU device.
This module builds that context with OpenCL and Level Zero through ``ctypes``.
"""

from __future__ import annotations

import ctypes
import functools
from collections.abc import Mapping

import openvino as ov
import torch

from torch_tweak.torch.backend.backend import BackendUnavailableError

LEVEL_ZERO_INTEROP_MISSING = (
    "OpenVINO on XPU needs the Intel GPU driver to run OpenCL on Level Zero (cl_intel_level_zero_interop). "
    "On Battlemage, start the process with EnableLEO=1. On newer GPUs, update the GPU driver."
)


class LevelZeroInteropError(BackendUnavailableError):
    """The Intel GPU driver cannot share PyTorch XPU memory with OpenVINO."""


_P = ctypes.c_void_p

_CL_SUCCESS = 0
_CL_DEVICE_TYPE_GPU = 1 << 2
_CL_CONTEXT_L0_HANDLE_INTEL = 0x42B0
_CL_DEVICE_L0_HANDLE_INTEL = 0x42B4

_ZE_RESULT_SUCCESS = 0
_ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES = 0x17
_ZE_MEMORY_TYPE_DEVICE = 2

_OV_ELEMENT_TYPES = {
    torch.bool: ov.Type.boolean,
    torch.bfloat16: ov.Type.bf16,
    torch.float16: ov.Type.f16,
    torch.float32: ov.Type.f32,
    torch.float64: ov.Type.f64,
    torch.int8: ov.Type.i8,
    torch.int16: ov.Type.i16,
    torch.int32: ov.Type.i32,
    torch.int64: ov.Type.i64,
    torch.uint8: ov.Type.u8,
}


class _ZeMemoryAllocationProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int),
        ("pNext", _P),
        ("type", ctypes.c_int),
        ("id", ctypes.c_uint64),
        ("pageSize", ctypes.c_uint64),
    ]


_OUT = ctypes.POINTER(_P)


@functools.cache
def _level_zero() -> ctypes.CDLL:
    try:
        lib = ctypes.CDLL("libze_loader.so.1")
    except OSError as error:
        raise LevelZeroInteropError(f"The Level Zero loader cannot be loaded: {error}") from error
    lib.zeDriverGet.argtypes = [ctypes.POINTER(ctypes.c_uint32), _OUT]
    lib.zeDriverGetDefaultContext.argtypes = [_P]
    lib.zeDriverGetDefaultContext.restype = _P
    lib.zeMemGetAllocProperties.argtypes = [_P, _P, ctypes.POINTER(_ZeMemoryAllocationProperties), _OUT]
    return lib


@functools.cache
def _opencl() -> ctypes.CDLL:
    try:
        lib = ctypes.CDLL("libOpenCL.so.1")
    except OSError as error:
        raise LevelZeroInteropError(f"The OpenCL loader cannot be loaded: {error}") from error
    lib.clGetPlatformIDs.argtypes = [ctypes.c_uint32, _OUT, ctypes.POINTER(ctypes.c_uint32)]
    lib.clGetDeviceIDs.argtypes = [_P, ctypes.c_uint64, ctypes.c_uint32, _OUT, ctypes.POINTER(ctypes.c_uint32)]
    lib.clGetDeviceInfo.argtypes = [_P, ctypes.c_uint32, ctypes.c_size_t, _P, ctypes.POINTER(ctypes.c_size_t)]
    lib.clCreateContext.argtypes = [
        ctypes.POINTER(ctypes.c_ssize_t),
        ctypes.c_uint32,
        _OUT,
        _P,
        _P,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.clCreateContext.restype = _P
    lib.clReleaseContext.argtypes = [_P]
    return lib


def ov_element_type(dtype: torch.dtype) -> ov.Type:
    """Returns the OpenVINO element type for a ``torch`` dtype."""
    try:
        return _OV_ELEMENT_TYPES[dtype]
    except KeyError:
        raise ValueError(f"OpenVINO on XPU does not support {dtype}") from None


def _level_zero_handles(device: torch.device) -> tuple[int, int]:
    """Returns a Level Zero context and the Level Zero device that hold the memory of ``device``."""
    ze = _level_zero()
    probe = torch.empty(1, device=device)
    count = ctypes.c_uint32()
    ze.zeDriverGet(ctypes.byref(count), None)
    drivers = (_P * count.value)()
    ze.zeDriverGet(ctypes.byref(count), drivers)
    for driver in drivers:
        # The driver keeps one USM table for all its contexts, so its default context resolves
        # the allocations PyTorch made in its own context.
        context = ze.zeDriverGetDefaultContext(driver)
        if context is None:
            continue
        properties = _ZeMemoryAllocationProperties(stype=_ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES)
        ze_device = _P()
        status = ze.zeMemGetAllocProperties(
            context, probe.data_ptr(), ctypes.byref(properties), ctypes.byref(ze_device)
        )
        if status == _ZE_RESULT_SUCCESS and properties.type == _ZE_MEMORY_TYPE_DEVICE:
            return context, ze_device.value
    raise LevelZeroInteropError(f"No Level Zero driver holds the memory of {device}")


def _opencl_gpus() -> list[int]:
    cl = _opencl()
    count = ctypes.c_uint32()
    if cl.clGetPlatformIDs(0, None, ctypes.byref(count)) != _CL_SUCCESS:
        return []
    platforms = (_P * count.value)()
    cl.clGetPlatformIDs(count, platforms, None)
    gpus: list[int] = []
    for platform in platforms:
        if cl.clGetDeviceIDs(platform, _CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(count)) != _CL_SUCCESS:
            continue
        devices = (_P * count.value)()
        cl.clGetDeviceIDs(platform, _CL_DEVICE_TYPE_GPU, count, devices, None)
        gpus.extend(devices)
    return gpus


def _opencl_context(device: torch.device) -> int:
    """Returns an OpenCL context on the Level Zero context that holds the memory of ``device``.

    The context shares USM with Level Zero, so OpenVINO reads and writes PyTorch XPU memory in place.
    """
    ze_context, ze_device = _level_zero_handles(device)
    cl = _opencl()
    for cl_device in _opencl_gpus():
        handle = _P()
        status = cl.clGetDeviceInfo(
            cl_device, _CL_DEVICE_L0_HANDLE_INTEL, ctypes.sizeof(handle), ctypes.byref(handle), None
        )
        if status == _CL_SUCCESS and handle.value == ze_device:
            break
    else:
        raise LevelZeroInteropError(LEVEL_ZERO_INTEROP_MISSING)
    properties = (ctypes.c_ssize_t * 3)(_CL_CONTEXT_L0_HANDLE_INTEL, ze_context, 0)
    error = ctypes.c_int32()
    context = cl.clCreateContext(properties, 1, (_P * 1)(cl_device), None, None, ctypes.byref(error))
    if error.value != _CL_SUCCESS:
        raise LevelZeroInteropError(f"clCreateContext on the Level Zero context failed with OpenCL error {error.value}")
    return context


def assert_level_zero_interop(device: torch.device) -> None:
    """Raises ``LevelZeroInteropError`` when OpenVINO cannot read and write the memory of the XPU ``device`` in place."""
    _opencl().clReleaseContext(_opencl_context(device))


def has_level_zero_interop(device: torch.device) -> bool:
    """Returns whether OpenVINO can read and write the memory of the XPU ``device`` in place."""
    try:
        assert_level_zero_interop(device)
    except LevelZeroInteropError:
        return False
    return True


def xpu_remote_context(core: ov.Core, device: torch.device, ov_device: str) -> ov.RemoteContext:
    """Returns an OpenVINO context on ``ov_device`` that shares the memory of the XPU ``device``.

    Args:
        core: OpenVINO core that creates the context.
        device: PyTorch XPU device whose memory the context reads and writes.
        ov_device: OpenVINO GPU name from ``openvino_device_for_xpu``.
    """
    cl_context = _opencl_context(device)
    try:
        return core.create_context(ov_device, {"CONTEXT_TYPE": "OCL", "OCL_CONTEXT": cl_context})
    finally:
        # The OpenVINO context retains the OpenCL context.
        _opencl().clReleaseContext(cl_context)


class XpuInferRequest:
    """An OpenVINO GPU infer request that binds PyTorch XPU tensors as remote tensors."""

    def __init__(self, compiled_model: ov.CompiledModel, context: ov.RemoteContext, device: torch.device):
        """Creates an infer request for ``compiled_model``.

        Args:
            compiled_model: Model compiled on ``context``.
            context: Context from ``xpu_remote_context`` for ``device``.
            device: PyTorch XPU device whose tensors the request reads and writes.
        """
        # Tensors on XPU always carry an index, and "xpu" without one is the current device.
        self._device = device if device.index is not None else torch.device(device.type, torch.xpu.current_device())
        self._context = context
        self._request = compiled_model.create_infer_request()
        self._outputs = compiled_model.outputs

    def _remote_tensor(self, tensor: torch.Tensor) -> ov.RemoteTensor:
        return self._context.create_tensor(
            ov_element_type(tensor.dtype),
            ov.Shape(tensor.shape),
            {"SHARED_MEM_TYPE": "USM_USER_BUFFER", "MEM_HANDLE": tensor.data_ptr()},
        )

    def infer(self, inputs: Mapping[str, torch.Tensor], outputs: Mapping[int, torch.Tensor]) -> None:
        """Runs the model on ``inputs`` and writes the results into ``outputs``.

        Every tensor is contiguous. ``inputs`` is keyed by OpenVINO tensor name. ``outputs`` is keyed by output port
        index of the compiled model. Compilation can give several output ports the same names, so outputs are bound
        by port. A port missing from ``outputs`` keeps plugin memory.

        Raises:
            ValueError: A tensor is not on the XPU device of this request.
        """
        for name, tensor in (*inputs.items(), *((f"output {index}", tensor) for index, tensor in outputs.items())):
            if tensor.device != self._device:
                raise ValueError(f"OpenVINO tensor {name} is on {tensor.device}, but the model runs on {self._device}")
        for name, tensor in inputs.items():
            self._request.set_tensor(name, self._remote_tensor(tensor))
        self._request.set_tensors({
            self._outputs[index]: self._remote_tensor(tensor) for index, tensor in outputs.items()
        })
        # OpenVINO runs on its own queue and does not wait for the PyTorch stream.
        torch.xpu.current_stream(self._device).synchronize()
        # InferRequest.infer returns the outputs as host arrays, which a remote tensor cannot provide.
        self._request.start_async()
        self._request.wait()
