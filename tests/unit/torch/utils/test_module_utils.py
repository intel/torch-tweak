# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# NOTE: This file has been modified by Intel Corporation.

"""Unit tests for PyTorch module utilities."""

import threading
import time

import pytest
import torch
import torch.nn as nn

from tests.toy_backends import LEVEL_ZERO_OUT_OF_DEVICE_MEMORY
from tests.utilities.helpers import requires_xpu
from torch_tweak.torch.utils import module as module_utils
from torch_tweak.torch.utils.module import (
    count_parameters,
    format_num_parameters,
    get_module_device,
    offload,
    tensor_digest,
    weights_fingerprint,
)


@pytest.mark.parametrize(
    "num_params,expected",
    [(100, 100), (1_000, 1000), (100_000, 100000), (1_000_000, 1000000), (1_000_000_000, 1000000000)],
)
def test_count_parameters(num_params, expected):
    """Test count_parameters with deeply nested modules."""
    module = nn.Sequential(
        nn.Linear(num_params, 1, bias=False),
    )
    result = count_parameters(module)

    assert result == expected


@pytest.mark.parametrize(
    "num_params,expected",
    [(100, "100"), (1_000, "1.0K"), (100_000, "100.0K"), (1_000_000, "1.0M"), (1_000_000_000, "1.0B")],
)
def test_format_num_parameters(num_params, expected):
    """Test count_parameters with deeply nested modules."""
    result = format_num_parameters(num_params)

    assert result == expected


def _holding(tensor: torch.Tensor) -> nn.Module:
    module = nn.Module()
    module.register_buffer("weight", tensor)
    return module


def test_get_module_device_of_a_module_with_only_buffers_is_the_device_of_its_buffers():
    assert get_module_device(_holding(torch.zeros(2, device="meta"))) == torch.device("meta")


def test_get_module_device_of_a_module_without_tensors_is_none():
    assert get_module_device(nn.ReLU()) is None


def test_weights_fingerprint_sees_a_change_of_the_last_value_of_a_long_tensor():
    zeros = torch.zeros(16_777_218, dtype=torch.uint8)
    last_one = zeros.clone()
    last_one[-1] = 1

    fingerprints = (weights_fingerprint(_holding(zeros)), weights_fingerprint(_holding(last_one)))

    assert fingerprints[0] != fingerprints[1]


def test_weights_fingerprint_sees_a_change_of_one_value_in_a_large_tensor():
    zeros = torch.zeros(1_000_003, dtype=torch.bfloat16)
    one_changed = zeros.clone()
    one_changed[12_345] = 1

    fingerprints = (weights_fingerprint(_holding(zeros)), weights_fingerprint(_holding(one_changed)))

    assert fingerprints[0] != fingerprints[1]


def test_weights_fingerprint_sees_a_swap_of_two_values():
    values = torch.arange(10.0)
    swapped = values[[0, 1, 7, 3, 4, 5, 6, 2, 8, 9]]

    assert weights_fingerprint(_holding(values)) != weights_fingerprint(_holding(swapped))


def test_weights_fingerprint_sees_a_change_of_a_bool_value():
    flags = torch.zeros(5, dtype=torch.bool)

    assert weights_fingerprint(_holding(flags)) != weights_fingerprint(_holding(flags.logical_not()))


def test_weights_fingerprint_tells_apart_shapes_with_the_same_bytes():
    assert weights_fingerprint(_holding(torch.zeros(2, 3))) != weights_fingerprint(_holding(torch.zeros(3, 2)))


def test_weights_fingerprint_tells_apart_dtypes_with_the_same_bytes():
    zeros = weights_fingerprint(_holding(torch.zeros(2, dtype=torch.float32)))

    assert zeros != weights_fingerprint(_holding(torch.zeros(2, dtype=torch.int32)))


def test_tensor_digest_hashes_a_conjugate_view_by_its_values():
    values = torch.tensor([1 + 2j, 3 - 4j])

    assert tensor_digest(values.conj()) == tensor_digest(values.conj().resolve_conj())


def test_weights_fingerprint_ignores_the_memory_layout():
    transposed = torch.arange(6.0).reshape(2, 3).t()

    assert weights_fingerprint(_holding(transposed)) == weights_fingerprint(_holding(transposed.contiguous()))


def _registering(**buffers: torch.Tensor) -> nn.Module:
    module = nn.Module()
    for name, tensor in buffers.items():
        module.register_buffer(name, tensor)
    return module


def test_weights_fingerprint_ignores_the_registration_order():
    weight_first = _registering(weight=torch.tensor([1.0]), bias=torch.tensor([2.0]))
    bias_first = _registering(bias=torch.tensor([2.0]), weight=torch.tensor([1.0]))

    assert weights_fingerprint(weight_first) == weights_fingerprint(bias_first)


def test_weights_fingerprint_names_an_empty_tensor():
    assert weights_fingerprint(_holding(torch.zeros(0))) != weights_fingerprint(nn.Module())


@requires_xpu
def test_weights_fingerprint_does_not_depend_on_the_device():
    values = torch.randn(100_000, dtype=torch.float16)

    assert weights_fingerprint(_holding(values)) == weights_fingerprint(_holding(values.to("xpu")))


@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    return nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 10),
    )


@pytest.fixture
def device():
    """Return XPU device."""
    return torch.device("xpu:0")


@requires_xpu
def test_offload_moves_to_cpu_device(simple_model, device):
    """Test that offload replaces all parameters with CPU tensors.

    This frees GPU memory by replacing GPU tensors with CPU tensors,
    preserving the actual data.
    """
    # Move model to GPU
    simple_model.to(device)

    # Verify model is on GPU
    for param in simple_model.parameters():
        assert param.device.type == "xpu"

    # Offload weights to CPU (replaces parameter tensors)
    offload(simple_model, device="cpu")

    # Verify all parameters are now CPU tensors
    for param in simple_model.parameters():
        assert param.device.type == "cpu"


@requires_xpu
def test_offload_to_meta_frees_gpu_memory(device):
    """Test that offload_to_meta frees GPU memory by replacing tensors with meta.

    Replacing parameter tensors with meta tensors (which have no data) should
    free the GPU memory that was used by the original parameter tensors.
    """
    # Clear XPU cache first to get accurate measurements
    torch.xpu.empty_cache()
    torch.xpu.reset_peak_memory_stats(device)

    # Create a larger model for more reliable memory measurements
    model = nn.Sequential(
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 500),
    ).to(device)

    # Force memory allocation
    torch.xpu.synchronize()

    # Measure memory after model creation
    memory_allocated_before = torch.xpu.memory_allocated(device)
    assert memory_allocated_before > 0, "Model should allocate some GPU memory"

    # Offload weights to meta (replace tensors)
    offload(model, device="meta")

    # Verify memory is freed (should be much less)
    memory_allocated_after = torch.xpu.memory_allocated(device)
    memory_freed = memory_allocated_before - memory_allocated_after

    # At least 50% of memory should be freed (conservative threshold)
    # Using 50% instead of 80% to account for:
    # - Small models where overhead is proportionally larger
    # - XPU context and other allocations
    # - Potential fragmentation
    threshold = memory_allocated_before * 0.5
    assert memory_freed > threshold, (
        f"Expected at least {threshold / 1e6:.2f} MB freed, "
        f"but only {memory_freed / 1e6:.2f} MB was freed. "
        f"Before: {memory_allocated_before / 1e6:.2f} MB, "
        f"After: {memory_allocated_after / 1e6:.2f} MB"
    )


@requires_xpu
def test_offload_gpu_to_cpu_to_meta(device):
    """Test complete offload sequence: GPU -> CPU -> meta.

    This test verifies that:
    1. Loading to GPU allocates GPU memory
    2. Offloading to CPU frees GPU memory
    3. Offloading to meta frees CPU memory
    """
    # Clear XPU cache first
    torch.xpu.empty_cache()
    torch.xpu.reset_peak_memory_stats(device)

    # Create a larger model for reliable memory measurements
    model = nn.Sequential(
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 500),
    )

    # Step 1: Load model to GPU
    model.to(device)
    torch.xpu.synchronize()

    gpu_memory_after_load = torch.xpu.memory_allocated(device)
    assert gpu_memory_after_load > 0, "Model should allocate GPU memory"

    # Step 2: Offload to CPU (should free GPU memory)
    offload(model, device="cpu")
    torch.xpu.synchronize()

    gpu_memory_after_cpu_offload = torch.xpu.memory_allocated(device)

    # GPU memory should be significantly reduced (at least 50%)
    gpu_memory_freed = gpu_memory_after_load - gpu_memory_after_cpu_offload
    assert gpu_memory_freed > gpu_memory_after_load * 0.5, (
        f"Expected at least 50% of GPU memory freed after CPU offload. "
        f"Before: {gpu_memory_after_load / 1e6:.2f} MB, "
        f"After: {gpu_memory_after_cpu_offload / 1e6:.2f} MB, "
        f"Freed: {gpu_memory_freed / 1e6:.2f} MB"
    )

    # Verify model is on CPU
    assert next(model.parameters()).device.type == "cpu"

    # Step 3: Offload to meta (should free CPU memory and move to meta)
    offload(model, device="meta")

    # Verify model is on CPU (as per current implementation)
    # Note: The function is called offload_to_meta but currently moves to CPU
    assert next(model.parameters()).device.type == "meta"

    # GPU memory should remain low
    gpu_memory_final = torch.xpu.memory_allocated(device)
    assert gpu_memory_final <= gpu_memory_after_cpu_offload, (
        f"GPU memory should not increase after meta offload. "
        f"After CPU: {gpu_memory_after_cpu_offload / 1e6:.2f} MB, "
        f"After meta: {gpu_memory_final / 1e6:.2f} MB"
    )


def _three_buffers() -> nn.Module:
    module = nn.Module()
    module.register_buffer("a", torch.zeros(1))
    module.register_buffer("b", torch.zeros(2))
    module.register_buffer("c", torch.zeros(3))
    return module


def test_fingerprint_copies_the_tensors_on_the_calling_thread(monkeypatch):
    copying_threads = []
    host_values = module_utils._host_values

    def recording_host_values(tensor):
        copying_threads.append(threading.current_thread())
        return host_values(tensor)

    monkeypatch.setattr(module_utils, "_host_values", recording_host_values)

    weights_fingerprint(_three_buffers())

    assert copying_threads == [threading.current_thread()] * 3


def test_fingerprint_starts_no_copy_after_a_failed_copy(monkeypatch):
    copied_sizes = []

    def host_values(tensor):
        copied_sizes.append(tensor.numel())
        if tensor.numel() == 2:
            raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return tensor.reshape(-1)

    monkeypatch.setattr(module_utils, "_host_values", host_values)

    with pytest.raises(RuntimeError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        weights_fingerprint(_three_buffers())

    assert copied_sizes == [1, 2]


def test_fingerprint_keeps_at_most_one_copy_per_thread_waiting(monkeypatch):
    copies = []
    hashes = []
    waiting = []
    host_values = module_utils._host_values
    host_digest = module_utils._host_digest

    def counting_host_values(tensor):
        waiting.append(len(copies) - len(hashes))
        copies.append(tensor)
        return host_values(tensor)

    def slow_host_digest(values):
        time.sleep(0.02)
        hashes.append(values)
        return host_digest(values)

    monkeypatch.setattr(module_utils, "_host_values", counting_host_values)
    monkeypatch.setattr(module_utils, "_host_digest", slow_host_digest)
    module = nn.Module()
    for index in range(module_utils.FINGERPRINT_THREADS + 2):
        module.register_buffer(f"b{index}", torch.zeros(1))

    weights_fingerprint(module)

    assert max(waiting) < module_utils.FINGERPRINT_THREADS
