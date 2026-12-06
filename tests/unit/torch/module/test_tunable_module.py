# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Tests for the tunable module."""

import inspect
import os
import shutil
import subprocess  # nosec B404
import sys
from collections import OrderedDict
from copy import deepcopy
from unittest.mock import ANY, Mock, call

import pytest
import torch

from tests.toy_backends import SleepBackend
from tests.utilities.helpers import LEO_MISSING, has_leo
from torch_tweak.torch.backend.openvino import OpenVINOBackend
from torch_tweak.torch.backend.torch_eager import TorchEagerBackend
from torch_tweak.torch.backend.torch_inductor_backend import TorchInductorBackend
from torch_tweak.torch.checkpoint.local_torch_storage import LocalTorchStorage
from torch_tweak.torch.config import config as global_config
from torch_tweak.torch.config import torch_tweak_cache_dir
from torch_tweak.torch.module import tunable_module
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.private_dir import PRIVATE_DIR_LOCK
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.module.tunable_module import ModuleState, TunableModule
from torch_tweak.torch.module.tuned_module import TunedModule
from torch_tweak.torch.module_registry import MODULE_REGISTRY
from torch_tweak.torch.tune_strategy import (
    OneBackendStrategy,
)
from torch_tweak.torch.tune_strategy.tune_strategy import DummyTuneStrategy
from torch_tweak.torch.tuning import load, save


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
            ANY,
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
            ANY,
        ),
    ])

    assert module.state == ModuleState.RECORDING
    _assert_one_cache_dir_per_graph(strategy.tune_dry_run.call_args_list)


def _assert_one_cache_dir_per_graph(calls):
    cache_dirs = [c.args[-1] for c in calls]
    assert [d.name for d in cache_dirs] == ["0", "1"]
    assert cache_dirs[0].parent == cache_dirs[1].parent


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
            ANY,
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
            ANY,
        ),
    ]

    assert module.state == ModuleState.TUNED
    _assert_one_cache_dir_per_graph(strategy.tune.call_args_list)


def test_graphs_of_a_module_share_its_cache_directory_when_the_cache_path_is_relative(
    module, torch_device, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TORCH_TWEAK_CACHE_DIR", "cache")
    strategy = Mock()
    module(1, a=1)
    module(2, b=2)

    module.tune(strategy=strategy, dry_run=False, device=torch_device)

    _assert_one_cache_dir_per_graph(strategy.tune.call_args_list)


def test_a_module_tuned_again_in_a_forked_child_gets_its_own_cache_directory(module, torch_device, monkeypatch):
    strategy = Mock()
    module(1, a=1)
    module.tune(strategy=strategy, dry_run=False, device=torch_device)
    parent_dir = strategy.tune.call_args.args[-1]
    child_pid = os.getpid() + 1
    monkeypatch.setattr(tunable_module.os, "getpid", lambda: child_pid)
    module.enable_recording(force=True)
    module(1, a=1)

    module.tune(strategy=strategy, dry_run=False, device=torch_device)

    assert strategy.tune.call_args.args[-1].parent != parent_dir.parent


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


@pytest.fixture
def openvino_device(torch_device):
    if torch_device.type == "xpu" and not has_leo:
        pytest.skip(LEO_MISSING)
    return torch_device


def _linear(weight: float) -> torch.nn.Linear:
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.fill_(weight)
    return layer


def test_a_module_keeps_its_outputs_after_another_module_with_its_name_tunes(openvino_device):
    x = torch.tensor([[1.0, 2.0]], device=openvino_device)
    first = TunableModule(_linear(1.0).to(openvino_device), "linear", strategy=OneBackendStrategy(OpenVINOBackend()))
    first(x)
    first.tune(device=openvino_device)
    second = TunableModule(_linear(2.0).to(openvino_device), "linear", strategy=OneBackendStrategy(OpenVINOBackend()))
    second(x)
    second.tune(device=openvino_device)

    first.deactivate()
    first.activate()

    torch.testing.assert_close(first(x), torch.tensor([[3.0, 3.0]], device=openvino_device))


def test_the_checkpoint_of_a_module_keeps_its_outputs_after_another_module_with_its_name_tunes(
    openvino_device, tmp_path
):
    x = torch.tensor([[1.0, 2.0]], device=openvino_device)
    first = TunableModule(_linear(1.0).to(openvino_device), "linear", strategy=OneBackendStrategy(OpenVINOBackend()))
    first(x)
    first.tune(device=openvino_device)
    second = TunableModule(_linear(2.0).to(openvino_device), "linear", strategy=OneBackendStrategy(OpenVINOBackend()))
    second(x)
    second.tune(device=openvino_device)
    storage = LocalTorchStorage(base_folder=tmp_path)

    save(first, "first.tt", storage=storage)
    loaded = load(_linear(0.0).to(openvino_device), "first.tt", storage=storage)

    torch.testing.assert_close(loaded(x), torch.tensor([[3.0, 3.0]], device=openvino_device))


def test_the_cache_directory_of_a_module_is_removed_when_the_module_is_collected():
    module = TunableModule(_linear(1.0), "linear", strategy=OneBackendStrategy(TorchEagerBackend()))
    module(torch.tensor([[1.0, 2.0]]))
    module.tune(device=torch.device("cpu"))
    module_dir = module._self_module_dir

    del module
    MODULE_REGISTRY.clear()

    assert module_dir.parent.is_dir()
    assert not module_dir.exists()


def test_a_module_tuned_after_its_cache_directory_was_cleared_gets_a_new_one():
    module = TunableModule(_linear(1.0), "linear", strategy=OneBackendStrategy(TorchEagerBackend()))
    module(torch.tensor([[1.0, 2.0]]))
    module.tune(device=torch.device("cpu"))
    shutil.rmtree(torch_tweak_cache_dir())
    module.enable_recording(force=True)
    module(torch.tensor([[1.0, 2.0]]))

    module.tune(device=torch.device("cpu"))

    assert (module._self_module_dir.parent / PRIVATE_DIR_LOCK).is_file()


TUNE_AND_EXIT = """
import torch
from torch_tweak.torch.backend.torch_eager import TorchEagerBackend
from torch_tweak.torch.module.tunable_module import TunableModule
from torch_tweak.torch.tune_strategy import OneBackendStrategy

module = TunableModule(torch.nn.Linear(2, 2), "linear", strategy=OneBackendStrategy(TorchEagerBackend()))
module(torch.tensor([[1.0, 2.0]]))
module.tune(device=torch.device("cpu"))
"""


def test_the_cache_directory_of_a_module_stays_after_its_process_ends(tmp_path):
    env = {**os.environ, "TORCH_TWEAK_CACHE_DIR": str(tmp_path), "OPENVINO_TELEMETRY_OPTOUT": "1"}

    subprocess.run([sys.executable, "-c", TUNE_AND_EXIT], env=env, check=True)  # nosec B603

    assert len(list(tmp_path.glob("tunable-modules/private-*/linear-*/0"))) == 1
