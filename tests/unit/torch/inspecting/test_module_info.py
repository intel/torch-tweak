# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
import pytest
import torch
import torch.nn as nn

from torch_tweak.torch.inspecting.module_info import InspectedModulesInfo, ModuleInfo


@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    return nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))


@pytest.fixture
def module_info(simple_model):
    """Create a ModuleInfo instance for testing."""
    return ModuleInfo(
        name="test_module",
        module=simple_model,
        parent=None,
        forward_called=False,
        execution_count=0,
        total_execution_time=0.0,
        output_types=[],
    )


def test_module_type(module_info, simple_model):
    """Test module_type property."""
    assert module_info.module_type is type(simple_model)


def test_average_execution_time(module_info):
    """Test average_execution_time property."""
    # Test when execution_count is 0
    assert module_info.average_execution_time == pytest.approx(0.0)

    # Test with some execution time
    module_info.execution_count = 2
    module_info.total_execution_time = 4.0
    assert module_info.average_execution_time == pytest.approx(2.0)


def test_num_layers(module_info):
    """Test num_layers property."""
    # The simple model has 3 layers (Linear, ReLU, Linear)
    assert module_info.num_layers == 3


def test_num_parameters(module_info):
    """Test num_parameters property."""
    # Calculate expected parameters:
    # First Linear: 10 * 20 + 20 (bias) = 220
    # Second Linear: 20 * 5 + 5 (bias) = 105
    # Total: 325 parameters
    assert module_info.num_parameters == 325


def test_precisions(module_info):
    """Test precisions property."""
    # By default, the model should use float32
    precisions = module_info.precisions
    assert len(precisions) == 1
    assert torch.float32 in precisions


def test_execution_tracking(module_info):
    """Test execution tracking properties."""
    # Initial state
    assert not module_info.forward_called
    assert module_info.execution_count == 0
    assert module_info.total_execution_time == pytest.approx(0.0)

    # Update execution state
    module_info.forward_called = True
    module_info.execution_count = 1
    module_info.total_execution_time = 1.5

    assert module_info.forward_called
    assert module_info.execution_count == 1
    assert module_info.total_execution_time == pytest.approx(1.5)
    assert module_info.average_execution_time == pytest.approx(1.5)


def test_output_types(module_info):
    """Test output_types property."""
    # Initial state
    assert len(module_info.output_types) == 0

    # Add output type information
    output_info = {"type": "Tensor", "shape": [1, 5]}
    module_info.output_types.append(output_info)

    assert len(module_info.output_types) == 1
    assert module_info.output_types[0] == output_info


def inspected_modules(total_execution_time, execution_times):
    modules_info = InspectedModulesInfo(total_execution_time, number_of_batches=1)
    for name, execution_time in execution_times.items():
        modules_info.add_module(
            ModuleInfo(module=nn.Identity(), name=name, total_execution_time=execution_time, object_path=f".{name}")
        )
    return modules_info


def test_get_modules_lists_the_slowest_first():
    modules_info = inspected_modules(10.0, {"linear1": 1.0, "linear2": 2.0, "relu": 4.0})

    assert [module.name for module in modules_info.get_modules()] == ["relu", "linear2", "linear1"]


def test_get_modules_drops_modules_below_the_min_execution_percentage():
    modules_info = inspected_modules(10.0, {"linear1": 1.0, "linear2": 2.0, "relu": 4.0})

    executed_modules = modules_info.get_modules(min_execution_percentage=0.25)

    assert [module.name for module in executed_modules] == ["relu"]


def test_get_modules_keeps_the_slowest_up_to_the_limit():
    modules_info = inspected_modules(10.0, {"linear1": 1.0, "linear2": 2.0, "relu": 4.0})

    assert [module.name for module in modules_info.get_modules(limit=2)] == ["relu", "linear2"]
