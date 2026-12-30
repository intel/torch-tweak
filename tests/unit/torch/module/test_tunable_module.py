# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Tests for the tunable module."""

import inspect
import logging
import subprocess  # nosec B404
import sys
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, call

import pytest
import torch

from tests.toy_backends import LEVEL_ZERO_OUT_OF_DEVICE_MEMORY, SleepBackend
from torch_tweak.torch.backend.torch_eager import TorchEagerBackend
from torch_tweak.torch.backend.torch_inductor_backend import TorchInductorBackend
from torch_tweak.torch.config import config as global_config
from torch_tweak.torch.config import torch_tweak_cache_dir
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.module.tunable_module import ModuleState, TunableModule
from torch_tweak.torch.module.tuned_module import TunedModule
from torch_tweak.torch.module_registry import MODULE_REGISTRY
from torch_tweak.torch.tune_strategy import (
    OneBackendStrategy,
)
from torch_tweak.torch.tune_strategy.tune_strategy import DummyTuneStrategy
from torch_tweak.torch.utils.xpu import DeviceFailedError


class Identity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(5, 5)  # add fake layer so that model has some parameters

    def forward(self, x, **kwargs):
        return x

    def simulate_redirection(self, x):
        return self.forward(x)

    def simulate_prefill_decode(self, x):
        return self.forward(x, prefill=True) + self.forward(x, prefill=False)


TEST_MODULE_NAME = "demo-identity"


@pytest.fixture
def module():
    model = Identity()

    return TunableModule(model, TEST_MODULE_NAME, strategy=DummyTuneStrategy())


def test_init():
    model = Identity()
    module = TunableModule(model, TEST_MODULE_NAME)
    assert module._self_name == TEST_MODULE_NAME
    assert module.state == ModuleState.INIT
    assert module.device == torch.device("cpu")
    assert module._self_wrapper is None
    assert module._self_prev_recording is None
    assert module._self_orig_forward is not None
    assert module._self_proxy_forward is not None


def test_module_registration():
    assert MODULE_REGISTRY.modules == {}

    module = TunableModule(Identity(), TEST_MODULE_NAME)
    assert MODULE_REGISTRY.modules == {TEST_MODULE_NAME: module}


def test_cleanup_removes_the_recorded_samples(module):
    module(1)
    samples_dir = module.module._samples_dir

    module.cleanup()

    assert not samples_dir.exists()
    assert module.state == ModuleState.PASSTHROUGH


def test_cleanup_allows_recording_again(module):
    module(1)
    previous_samples_dir = module.module._samples_dir

    module.cleanup()
    module.enable_recording()
    module(2)

    assert module.state == ModuleState.RECORDING
    assert module.module._samples_dir != previous_samples_dir
    assert module.module._samples_dir.exists()
    assert len(module.graph_specs) == 1


def test_cleanup_keeps_the_graph_specs_of_a_tuned_module(torch_device):
    module = TunableModule(Identity(), TEST_MODULE_NAME, strategy=Mock())
    module(1)
    module.tune(device=torch_device)

    module.cleanup()

    assert module.state == ModuleState.TUNED
    assert len(module.graph_specs) == 1


def test_cleanup_discards_a_paused_recording(module):
    module(1)
    paused = module.module
    module.enable_passthrough()

    module.cleanup()
    module.enable_recording()
    module(2)

    assert not paused._samples_dir.exists()
    assert module.module is not paused
    assert len(module.graph_specs) == 1


def test_registry_clear_keeps_the_recording_of_a_module_in_use(module):
    module(1)

    MODULE_REGISTRY.clear()

    assert module.state == ModuleState.RECORDING
    assert module.module._samples_dir.exists()
    module.cleanup()


_EXIT_WHILE_RECORDING_SCRIPT = """
import torch
from torch_tweak.torch.module.tunable_module import TunableModule
module = TunableModule(torch.nn.Identity(), "recording-at-exit")
module(torch.tensor(1))
print(module.module._samples_dir)
"""


def test_process_exit_cleans_up_an_active_recording():
    result = subprocess.run(  # nosec B603
        [sys.executable, "-W", "error::ResourceWarning", "-c", _EXIT_WHILE_RECORDING_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "ResourceWarning" not in result.stderr
    assert not Path(result.stdout.splitlines()[-1]).exists()


def test_recording(module):
    global_config.strict_mode = True
    module(1)
    assert len(module.graph_specs) == 1
    module(2)
    assert len(module.graph_specs) == 2
    assert module.state == ModuleState.RECORDING


def test_passthrough(module):
    global_config.strict_mode = True
    module(1)
    module.enable_passthrough()
    module(2)
    assert len(module.graph_specs) == 1
    assert module.state == ModuleState.PASSTHROUGH
    module.enable_recording()
    module(3)
    assert len(module.graph_specs) == 2
    assert module.state == ModuleState.RECORDING


def test_forward_hooks(module):
    hooks_history = []

    def pre_hook(module, input):  # noqa: A002
        hooks_history.append("pre_hook")
        return input

    def hook(module, input, output):  # noqa: A002
        hooks_history.append("forward_hook")
        return output

    module.register_forward_hook(hook)
    module.register_forward_pre_hook(pre_hook)

    module(1)
    assert hooks_history == ["pre_hook", "forward_hook"]
    hooks_history.clear()
    module(2)
    assert hooks_history == ["pre_hook", "forward_hook"]
    hooks_history.clear()
    assert module.state == ModuleState.RECORDING
    module.enable_passthrough()
    module(3)
    assert hooks_history == ["pre_hook", "forward_hook"]
    assert module.state == ModuleState.PASSTHROUGH


def test_tune_dry_run(module, torch_device):
    strategy = Mock()
    global_config.strict_mode = True

    with pytest.raises(
        ValueError, match="TunableModule: 'demo-identity' has not recorded any samples. Cannot tune it."
    ):
        module.tune(strategy=strategy, dry_run=True, device=torch_device)

    # record a sample
    module(1, a=1)
    module(2, b=2)
    module.tune(strategy=strategy, dry_run=True, device=torch_device)

    strategy.tune_dry_run.assert_has_calls([
        call(
            module,
            TEST_MODULE_NAME,
            GraphSpec(
                name="0",
                input_spec=SampleMetadata.from_inputs(args=(1,), kwargs={"a": 1}, strict=True),
                output_spec=SampleMetadata.from_outputs(1, strict=True),
            ),
            [
                ((1,), {"a": 1}),
            ],
            torch_device,
            torch_tweak_cache_dir() / module._self_name / module.graph_specs[0].name,
        ),
        call(
            module,
            TEST_MODULE_NAME,
            GraphSpec(
                name="1",
                input_spec=SampleMetadata.from_inputs(args=(2,), kwargs={"b": 2}, strict=True),
                output_spec=SampleMetadata.from_outputs(2, strict=True),
            ),
            [((2,), {"b": 2})],
            torch_device,
            torch_tweak_cache_dir() / module._self_name / module.graph_specs[1].name,
        ),
    ])

    assert module.state == ModuleState.RECORDING


def test_tune(module, torch_device):
    strategy = Mock()
    global_config.strict_mode = True

    with pytest.raises(
        ValueError, match="TunableModule: 'demo-identity' has not recorded any samples. Cannot tune it."
    ):
        module.tune(strategy=strategy, dry_run=True, device=torch_device)

    # record a sample
    module(1, a=1)
    module(2, b=2)
    module.tune(strategy=strategy, dry_run=False, device=torch_device)

    assert strategy.tune.call_args_list == [
        call(
            module,
            TEST_MODULE_NAME,
            GraphSpec(
                name="0",
                input_spec=SampleMetadata.from_inputs(args=(1,), kwargs={"a": 1}, strict=True),
                output_spec=SampleMetadata.from_outputs(1, strict=True),
            ),
            [((1,), {"a": 1})],
            torch_device,
            torch_tweak_cache_dir() / module._self_name / module.graph_specs[0].name,
        ),
        call(
            module,
            TEST_MODULE_NAME,
            GraphSpec(
                name="1",
                input_spec=SampleMetadata.from_inputs(args=(2,), kwargs={"b": 2}, strict=True),
                output_spec=SampleMetadata.from_outputs(2, strict=True),
            ),
            [((2,), {"b": 2})],
            torch_device,
            torch_tweak_cache_dir() / module._self_name / module.graph_specs[1].name,
        ),
    ]

    assert module.state == ModuleState.TUNED


def test_tune_with_provided_strategy(torch_device):
    model = Identity()
    strategy = Mock()
    module = TunableModule(model, TEST_MODULE_NAME, strategy=strategy)

    module(1, a=1)
    module(2, b=2)
    module.tune(dry_run=False, device=torch_device)

    strategy.tune.call_count = 2
    assert module.state == ModuleState.TUNED


def test_tune_without_strategy_builds_a_default_strategy_per_graph_for_the_device(torch_device, monkeypatch):
    requested_devices = []

    def default_strategy_stub(device):
        requested_devices.append(device)
        return Mock()

    monkeypatch.setattr("torch_tweak.torch.module.tunable_module.default_strategy", default_strategy_stub)
    module = TunableModule(Identity(), TEST_MODULE_NAME)
    module(1, a=1)
    module(2, b=2)

    module.tune(device=torch_device)

    assert requested_devices == [torch_device, torch_device]


def test_tune_with_list_of_strategies(torch_device):
    model = Identity()
    strategy1 = Mock()
    strategy2 = Mock()
    module = TunableModule(model, TEST_MODULE_NAME, strategies=[strategy1, strategy2])

    module(1, a=1)
    module(2, b=2)
    module.tune(dry_run=False, device=torch_device)

    module._self_strategy_list[0].tune.assert_called_once()
    module._self_strategy_list[1].tune.assert_called_once()
    assert module.state == ModuleState.TUNED

    with pytest.raises(RuntimeError, match="TunableModule is already tuned. Use force=True to reset tuned module."):
        module.enable_recording()

    module.enable_recording(force=True)
    module(1)
    module(2)
    module(3)

    with pytest.raises(RuntimeError, match="Not enough strategies for multi-graph. Expected at least 3, got 2."):
        module.tune(dry_run=False, device=torch_device)


def test_tune_with_dict_of_strategies(torch_device):
    model = Identity()
    global_config.strict_mode = True
    strategy1 = Mock()
    strategy2 = Mock()
    graph1 = SampleMetadata.from_inputs(args=(1,), kwargs={}, strict=True)
    graph2 = SampleMetadata.from_inputs(args=(2,), kwargs={}, strict=True)
    module = TunableModule(model, TEST_MODULE_NAME, strategies={graph1: strategy1, graph2: strategy2})

    module(1)
    module(2)
    module.tune(dry_run=False, device=torch_device)

    module._self_strategy_map[graph1].tune.assert_called_once()
    module._self_strategy_map[graph2].tune.assert_called_once()
    assert module.state == ModuleState.TUNED

    with pytest.raises(RuntimeError, match="TunableModule is already tuned. Use force=True to reset tuned module."):
        module.enable_recording()

    module.enable_recording(force=True)
    module(1)
    module(2)
    module(3)

    with pytest.raises(RuntimeError, match=r"The are following errors:\nmissing strategy for graph"):
        module.tune(dry_run=False, device=torch_device)


def test_tune_with_torch_compile_backend_direct_call(module, torch_device):
    module(torch.tensor(1))
    assert len(module.graph_specs) == 1

    strategy = OneBackendStrategy(backend=TorchInductorBackend())
    module.tune(strategy=strategy, dry_run=False, device=torch_device)
    assert module.state == ModuleState.TUNED

    module(torch.tensor(1))

    # check that optimized module detects missing backend for a new graph
    with pytest.raises(RuntimeError, match="No backend found for a graph"):
        module(1111)


def test_tune_with_torch_compile_backend_simulate_redirection(module, torch_device):
    module.simulate_redirection(torch.tensor(1))
    assert len(module.graph_specs) == 1

    strategy = OneBackendStrategy(backend=TorchInductorBackend())
    module.tune(strategy=strategy, dry_run=False, device=torch_device)
    assert module.state == ModuleState.TUNED

    module.simulate_redirection(torch.tensor(1))

    # check that optimized module detects missing backend for a new graph
    with pytest.raises(RuntimeError, match="No backend found for a graph"):
        module.simulate_redirection(111)


def test_tune_with_torch_compile_backend_simulate_prefill_decode(module, torch_device):
    module.simulate_prefill_decode(torch.tensor(1))
    assert len(module.graph_specs) == 2

    strategy = OneBackendStrategy(backend=TorchInductorBackend()).enable_find_max_batch_size(False)
    module.tune(strategy=strategy, dry_run=False, device=torch_device)
    assert module.state == ModuleState.TUNED

    module.simulate_prefill_decode(torch.tensor(1))

    # check that optimized module detects missing backend for a new graph
    with pytest.raises(RuntimeError, match="No backend found for a graph"):
        module.simulate_prefill_decode(111)


def test_serialization(torch_device):
    """Test converting module to dictionary."""
    model = Identity()
    module = TunableModule(model, TEST_MODULE_NAME)

    # Record samples and tune the module
    module(torch.tensor(1))
    strategy = OneBackendStrategy(backend=TorchInductorBackend())
    module.tune(strategy=strategy, dry_run=False, device=torch_device)
    assert module.state == ModuleState.TUNED

    # Test to_dict
    state_dict = module.to_dict(prefix="test")
    assert isinstance(state_dict, OrderedDict)
    module_data = state_dict["test"]
    assert module_data[TunableModule.TYPE_KEY] == TunableModule.__name__
    assert module_data[TunableModule.NAME_KEY] == TEST_MODULE_NAME
    assert TunableModule.TUNED_MODULE_KEY in module_data

    # Test from_dict
    model = Identity()
    module = TunableModule.from_dict(model, state_dict["test"], device=torch_device)
    assert module.state == ModuleState.TUNED
    assert module._self_name == TEST_MODULE_NAME
    assert isinstance(module._self_wrapper, TunedModule)


def test_to_dict_raises_error_when_not_tuned():
    """Test that to_dict raises error when module is not tuned."""
    module = TunableModule(Identity(), TEST_MODULE_NAME)
    with pytest.raises(RuntimeError, match="TunableModule is not tuned. Cannot save state_dict."):
        module.to_dict()


def test_from_dict_raises_error_for_invalid_state_dict(torch_device):
    """Test that from_dict raises error for invalid state dict."""
    with pytest.raises(ValueError, match=f"Invalid dictionary format for {TunableModule.__class__.__name__}"):
        TunableModule.from_dict(Identity(), {"type": "invalid"}, device=torch_device)


def test_deepcopy():
    """Test that deepcopy of a wrapped module does not raise an error.

    Wrapper should not add any attributes to the original wrapped model which prevent doing a deepcopy.
    The only exception is overridden forward method - but this gets restored before handing original module to
    a backend.
    """
    model = Identity()
    module = TunableModule(model, TEST_MODULE_NAME)

    module._restore_original_forward()
    deepcopy(model)  # this must not fail


def test_forward_method_should_have_same_signature():
    class TestNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10, 10)

        def forward(self, x, y, z, pos=4):
            """Test forward method."""
            return x, y, z, pos

    original_model = TestNet()
    expected_keys = {"x", "y", "z", "pos"}

    model = TunableModule(original_model, TEST_MODULE_NAME)
    assert model.state == ModuleState.INIT
    assert set(inspect.signature(original_model.forward).parameters.keys()) == expected_keys
    model(1, 2, 3)
    assert model.state == ModuleState.RECORDING
    assert set(inspect.signature(original_model.forward).parameters.keys()) == expected_keys

    strategy = OneBackendStrategy(TorchEagerBackend()).enable_find_max_batch_size(False)
    model.tune(device=torch.device("cpu"), strategy=strategy)
    assert model.state == ModuleState.TUNED
    assert set(inspect.signature(original_model.forward).parameters.keys()) == expected_keys


def test_sleep_backend_keeps_original_module_after_tune():
    """Backends that run the original module must not have it offloaded to meta."""
    model = Identity()
    module = TunableModule(model, TEST_MODULE_NAME)
    sample = torch.randn(2, 5)
    module(sample)

    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)
    module.tune(device=torch.device("cpu"), strategy=strategy)

    assert module.state == ModuleState.TUNED
    assert next(model.parameters()).device.type != "meta"
    assert torch.equal(module(sample), sample)


class _ModuleWithOwnMethods(torch.nn.Linear):
    def offload(self):
        return "own offload"

    def attach(self):
        return "own attach"

    def detach(self):
        return "own detach"


@pytest.mark.parametrize(
    ("method", "expected"),
    [("offload", "own offload"), ("attach", "own attach"), ("detach", "own detach")],
)
def test_wrapper_calls_the_method_of_the_wrapped_module(method, expected):
    module = TunableModule(_ModuleWithOwnMethods(2, 2), "own")

    assert getattr(module, method)() == expected


class _UpcastsTheChildForTheCall(torch.nn.Module):
    """Runs `child` in float32 and keeps it in bfloat16 otherwise, as diffusers does with the VAE of SDXL."""

    def __init__(self):
        super().__init__()
        self.child = torch.nn.Linear(2, 2).to(torch.bfloat16)

    def forward(self, x):
        self.child.to(torch.float32)
        y = self.child(x.float())
        self.child.to(torch.bfloat16)
        return y


def test_module_whose_dtype_changed_since_the_recorded_calls_is_not_tuned():
    model = _UpcastsTheChildForTheCall()
    model.child = TunableModule(model.child, TEST_MODULE_NAME)
    model(torch.ones(1, 2, dtype=torch.bfloat16))
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)

    with pytest.raises(ValueError, match=r"weight: torch.float32 -> torch.bfloat16"):
        model.child.tune(device=torch.device("cpu"), strategy=strategy)


def test_module_called_with_two_dtypes_is_not_tuned():
    model = torch.nn.Linear(2, 2).to(torch.bfloat16)
    module = TunableModule(model, TEST_MODULE_NAME)
    module(torch.ones(1, 2, dtype=torch.bfloat16))
    model.float()
    module(torch.ones(1, 2))
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)

    with pytest.raises(ValueError, match=r"weight: torch.bfloat16, torch.float32 -> torch.float32"):
        module.tune(device=torch.device("cpu"), strategy=strategy)


class _Scales(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(2))

    def forward(self, x):
        return x * self.scale


def test_module_whose_buffer_changed_dtype_since_the_recorded_calls_is_not_tuned():
    model = _Scales()
    module = TunableModule(model, TEST_MODULE_NAME)
    module(torch.ones(1, 2))
    model.to(torch.float64)
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)

    with pytest.raises(ValueError, match=r"scale: torch.float32 -> torch.float64"):
        module.tune(device=torch.device("cpu"), strategy=strategy)


class _CreatesItsBufferInTheCall(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", None)

    def forward(self, x):
        self.scale = torch.ones(2)
        return x * self.scale


def test_module_whose_buffer_from_the_call_changed_dtype_is_not_tuned():
    model = _CreatesItsBufferInTheCall()
    module = TunableModule(model, TEST_MODULE_NAME)
    module(torch.ones(1, 2))
    model.to(torch.float64)
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)

    with pytest.raises(ValueError, match=r"scale: torch.float32 -> torch.float64"):
        module.tune(device=torch.device("cpu"), strategy=strategy)


class _CastsItsOwnWeight(torch.nn.Module):
    """Casts its weight to float32 in every call, as the router of SwitchTransformers does."""

    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(2, 2).to(torch.bfloat16)

    def forward(self, x):
        self.classifier = self.classifier.to(torch.float32)
        return self.classifier(x.float())


def test_module_that_casts_its_own_weights_in_its_forward_is_tuned():
    module = TunableModule(_CastsItsOwnWeight(), TEST_MODULE_NAME)
    module(torch.ones(1, 2, dtype=torch.bfloat16))
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)

    module.tune(device=torch.device("cpu"), strategy=strategy)

    assert module.state == ModuleState.TUNED


def test_module_whose_caller_casts_back_the_weights_its_forward_cast_is_tuned():
    model = _CastsItsOwnWeight()
    module = TunableModule(model, TEST_MODULE_NAME)
    module(torch.ones(1, 2, dtype=torch.bfloat16))
    model.to(torch.bfloat16)
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)

    module.tune(device=torch.device("cpu"), strategy=strategy)

    assert module.state == ModuleState.TUNED


def test_dry_run_warns_about_a_dtype_changed_since_the_recorded_calls(caplog):
    model = torch.nn.Linear(2, 2)
    module = TunableModule(model, TEST_MODULE_NAME)
    module(torch.ones(1, 2))
    model.to(torch.float64)
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)

    with caplog.at_level(logging.WARNING):
        module.tune(device=torch.device("cpu"), strategy=strategy, dry_run=True)

    assert "weight: torch.float32 -> torch.float64" in caplog.text


class _FailsOnTheDevice(torch.nn.Module):
    def forward(self, x):
        raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


def test_device_failure_in_a_call_reaches_the_caller():
    module = TunableModule(_FailsOnTheDevice(), "fails-on-the-device")

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        module(torch.tensor([[1.0, 2.0]]))
