# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for OnlineTunedModule."""

import errno
import gc
import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch._dynamo.testing

from tests.toy_backends import (
    BuildFailsBackend,
    FastBackend,
    OffloadingBackend,
    OffsetBackend,
    SleepBackend,
    UnavailableBackend,
)
from tests.utilities.helpers import requires_leo, requires_xpu
from torch_tweak.global_context import BATCH_SIZE_KEY, global_context
from torch_tweak.torch import FirstWinsStrategy, HighestThroughputStrategy, OneBackendStrategy, OnlineTunedModule
from torch_tweak.torch.backend import BackendUnavailableError, TorchInductorBackend, XPUGraphBackend
from torch_tweak.torch.backend import backend as backend_module
from torch_tweak.torch.backend.openvino import (
    OpenVINOBackend,
    OpenVINOBackendConfig,
    ov_model_converter,
    register_decomposition,
)
from torch_tweak.torch.backend.openvino import decompositions as decompositions_module
from torch_tweak.torch.backend.torch_inductor_backend import TorchInductorBackendConfig
from torch_tweak.torch.backend.torchao_backend import TorchAOBackend, TorchAOBackendConfig
from torch_tweak.torch.module import online_tuned_module
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.module.tensor_spec import TensorSpec
from torch_tweak.torch.utils.compile import RecompileLimitError


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_CACHE_DIR", str(tmp_path))


class CountingStrategy(HighestThroughputStrategy):
    """Counts how many times it tunes."""

    def __init__(self, backends):
        super().__init__(backends=backends)
        self.tune_calls = 0

    def tune(self, *args, **kwargs):
        self.tune_calls += 1
        return super().tune(*args, **kwargs)


def sleep_strategy(backends=None) -> CountingStrategy:
    strategy = CountingStrategy(backends=backends or [SleepBackend()])
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    return strategy


def doubling() -> torch.nn.Linear:
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    return layer


def tripling() -> torch.nn.Linear:
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[3.0, 0.0], [0.0, 3.0]]))
    return layer


def test_first_call_returns_the_module_output():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_first_call_tunes_its_shapes():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    online(torch.tensor([[1.0, 3.0]]))

    assert [type(backend) for backend in online.backends.values()] == [SleepBackend]


def test_shapes_of_the_same_rank_are_tuned_apart():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    assert len(online.backends) == 2


def test_tuned_backend_returns_the_module_output():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


def test_tuning_new_shapes_deactivates_the_backend_of_the_last_call():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    assert [backend.is_active for backend in online.backends.values()] == [False, True]


def test_backends_of_alternating_shapes_stay_active():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    online(torch.tensor([[4.0, 5.0]]))

    assert [backend.is_active for backend in online.backends.values()] == [True, True]


class CountingBackend(SleepBackend):
    """Counts the activations after its build."""

    def __init__(self):
        super().__init__()
        self.activations = 0

    def _build(self, module, graph_spec, data, cache_dir):
        self._module = module
        return self

    def _activate(self):
        self.activations += 1


def rows(count: int) -> torch.Tensor:
    return torch.ones(count, 2)


def test_alternating_two_shapes_reactivates_the_first_backend_once():
    online = OnlineTunedModule(doubling(), "doubling", strategy=unchecked_strategy(CountingBackend()))

    online(rows(1))
    online(rows(2))
    online(rows(1))
    online(rows(2))
    online(rows(1))
    online(rows(2))

    assert [backend.activations for backend in online.backends.values()] == [1, 0]


def test_one_active_shape_activates_on_every_switch():
    online = OnlineTunedModule(
        doubling(), "doubling", strategy=unchecked_strategy(CountingBackend()), max_active_shapes=1
    )

    online(rows(1))
    online(rows(2))
    online(rows(1))
    online(rows(2))

    assert [backend.activations for backend in online.backends.values()] == [1, 1]


def test_the_least_recently_used_shape_is_deactivated_first():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(), max_active_shapes=2)
    online(rows(1))
    online(rows(2))
    online(rows(3))
    online(rows(1))
    online(rows(3))

    online(rows(2))

    assert [backend.is_active for backend in online.backends.values()] == [False, True, True]


class SmallInputBackend(SleepBackend):
    """Builds only for inputs of up to two rows."""

    def _build(self, module, graph_spec, data, cache_dir):
        (args, _), *_ = data
        if args[0].shape[0] > 2:
            raise ValueError("too many rows")
        return super()._build(module, graph_spec, data, cache_dir)


class WeightCopyBackend(SmallInputBackend):
    holds_weight_copy = True


def weight_copies_up_to_two_rows(**limits) -> OnlineTunedModule:
    """Selects a weight-copy backend for up to two rows and a plain one for more rows."""
    strategy = FirstWinsStrategy(backends=[WeightCopyBackend(), SleepBackend()])
    strategy.enable_find_max_batch_size(False)
    return OnlineTunedModule(doubling(), "doubling", strategy=strategy, **limits)


def test_weight_copy_limit_deactivates_the_copy_and_keeps_an_older_plain_backend():
    online = weight_copies_up_to_two_rows(max_active_shapes=2)
    online(rows(1))
    online(rows(2))
    online(rows(3))
    online(rows(1))

    online(rows(2))

    assert [backend.is_active for backend in online.backends.values()] == [False, True, True]


def test_shape_limit_deactivates_a_plain_backend_while_weight_copies_have_room():
    online = weight_copies_up_to_two_rows(max_active_shapes=2, max_active_weight_copies=2)
    online(rows(3))
    online(rows(1))
    online(rows(4))
    online(rows(3))
    online(rows(1))

    online(rows(4))

    assert [backend.is_active for backend in online.backends.values()] == [False, True, True]


def test_shape_limit_deactivates_a_plain_backend_for_a_second_weight_copy():
    online = weight_copies_up_to_two_rows(max_active_shapes=2, max_active_weight_copies=2)
    online(rows(3))
    online(rows(1))
    online(rows(2))
    online(rows(3))
    online(rows(1))

    online(rows(2))

    assert [backend.is_active for backend in online.backends.values()] == [False, True, True]


def test_plain_backend_activates_next_to_a_weight_copy_at_its_limit():
    online = weight_copies_up_to_two_rows()
    online(rows(3))
    online(rows(1))

    online(rows(3))

    assert [backend.is_active for backend in online.backends.values()] == [True, True]


class AlwaysWeightCopyBackend(SleepBackend):
    holds_weight_copy = True


def test_weight_copy_limit_deactivates_the_least_recently_used_copy():
    online = OnlineTunedModule(
        doubling(), "doubling", strategy=sleep_strategy([AlwaysWeightCopyBackend()]), max_active_weight_copies=2
    )
    online(rows(1))
    online(rows(2))
    online(rows(3))
    online(rows(1))

    online(rows(2))

    assert [backend.is_active for backend in online.backends.values()] == [True, True, False]


class FastWeightCopyBackend(FastBackend):
    holds_weight_copy = True

    def key(self) -> str:
        return "FastWeightCopyBackend"


def test_default_strategy_selects_a_weight_copy_for_one_shape(monkeypatch):
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling")

    online(rows(1))
    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def test_default_strategy_selects_weight_copies_up_to_their_limit(monkeypatch):
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling", max_active_weight_copies=2)

    online(rows(1))
    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "FastWeightCopyBackend"]


def test_switching_weight_copies_of_a_passed_strategy_is_logged_once(caplog):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy([AlwaysWeightCopyBackend()]))
    online(rows(1))
    online(rows(2))

    online(rows(1))
    online(rows(2))

    assert caplog.text.count("compiles again on each switch") == 1


def test_switching_weight_copies_is_logged_again_after_reset(caplog):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy([AlwaysWeightCopyBackend()]))
    online(rows(1))
    online(rows(2))
    online(rows(1))
    online.reset()
    online(rows(1))
    online(rows(2))

    online(rows(1))

    assert caplog.text.count("compiles again on each switch") == 2


def test_published_weight_copy_is_not_restored_past_the_limit(monkeypatch):
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    OnlineTunedModule(doubling(), "doubling")(rows(2))
    online = OnlineTunedModule(doubling(), "doubling")
    online(rows(1))

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


class RecordsActiveBackends(torch.nn.Module):
    """Doubles its input and records which backends of `online` are active during each call."""

    def __init__(self):
        super().__init__()
        self.layer = doubling()
        self.online = None
        self.records = []

    def record(self):
        if self.online is not None:
            self.records.append(tuple(backend.is_active for backend in self.online.backends.values()))

    def forward(self, x):
        self.record()
        return self.layer(x)


class RecordsOnBuildBackend(SleepBackend):
    def _build(self, module, graph_spec, data, cache_dir):
        module.record()
        return super()._build(module, graph_spec, data, cache_dir)


def recording_strategy() -> CountingStrategy:
    return sleep_strategy([RecordsOnBuildBackend()])


def test_new_shape_is_run_and_tuned_with_every_backend_inactive():
    module = RecordsActiveBackends()
    online = OnlineTunedModule(module, "records", strategy=recording_strategy())
    module.online = online
    online(rows(1))
    online(rows(2))
    online(rows(1))
    module.records.clear()

    online(rows(3))

    assert set(module.records) == {(False, False)}


def test_new_shape_is_run_and_restored_with_every_backend_inactive():
    OnlineTunedModule(RecordsActiveBackends(), "records", strategy=recording_strategy())(rows(1))
    OnlineTunedModule(RecordsActiveBackends(), "records", strategy=recording_strategy())(rows(2))
    module = RecordsActiveBackends()
    online = OnlineTunedModule(module, "records", strategy=recording_strategy())
    module.online = online
    online(rows(1))
    module.records.clear()

    online(rows(2))

    # One record from the module call and one from the restoring build. Tuning would add the profiling calls.
    assert module.records == [(False,), (False,)]


class FailsOnThreeRows(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = doubling()

    def forward(self, x):
        if x.shape[0] == 3:
            raise ValueError("three rows")
        return self.layer(x)


def test_earlier_shape_runs_after_a_new_shape_whose_module_call_raised():
    online = OnlineTunedModule(FailsOnThreeRows(), "fails", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    with pytest.raises(ValueError, match="three rows"):
        online(rows(3))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


def test_call_with_an_uncopyable_input_keeps_the_active_backend():
    online = OnlineTunedModule(WithOption(), "option", strategy=sleep_strategy(), device=torch.device("cpu"))
    online(torch.tensor([1.0, 3.0]))

    online(torch.tensor([1.0, 3.0]), option=threading.Lock())

    assert [backend.is_active for backend in online.backends.values()] == [True]


def test_call_with_a_failed_shape_keeps_the_active_backend():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy([SmallInputBackend()]))
    online(rows(1))
    online(rows(3))
    online(rows(1))

    online(rows(3))

    assert [backend.is_active for backend in online.backends.values()] == [True]


def out_of_memory():
    raise torch.OutOfMemoryError("out of memory")


def test_copy_that_runs_out_of_memory_is_retried_and_tuned(mocker):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(rows(1))
    mocker.patch.object(
        online_tuned_module, "deepcopy", side_effect=[torch.OutOfMemoryError("out of memory"), ((rows(2),), {})]
    )

    online(rows(2))

    assert len(online.backends) == 2


def test_copy_that_runs_out_of_memory_is_retried_with_the_backends_inactive(monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(rows(1))
    copies = iter([out_of_memory, lambda: ((rows(2),), {})])
    seen = []

    def copy_after_recording(value):
        seen.append([backend.is_active for backend in online.backends.values()])
        return next(copies)()

    monkeypatch.setattr(online_tuned_module, "deepcopy", copy_after_recording)

    online(rows(2))

    assert seen == [[True], [False]]


def test_copy_that_runs_out_of_memory_twice_returns_the_module_output(mocker):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    mocker.patch.object(
        online_tuned_module, "deepcopy", side_effect=[torch.OutOfMemoryError("first"), torch.OutOfMemoryError("again")]
    )

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_shape_whose_copy_runs_out_of_memory_twice_is_not_tuned_again(mocker):
    strategy = sleep_strategy()
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    mocker.patch.object(
        online_tuned_module,
        "deepcopy",
        side_effect=[torch.OutOfMemoryError("first"), torch.OutOfMemoryError("again"), ((rows(1),), {})],
    )
    online(rows(1))

    online(rows(1))

    assert (strategy.tune_calls, online.backends) == (0, {})


def test_earlier_shape_runs_after_a_tuning_error_reached_the_caller(monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left on device"):
        patch.setattr(online_tuned_module, "secure_mkdir", full_disk)
        online(rows(2))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


class WritesIntoBuffer(torch.nn.Module):
    """Returns a view of a buffer it writes the doubled input into."""

    def __init__(self):
        super().__init__()
        self.register_buffer("out", torch.zeros(4, 2))

    def forward(self, x):
        self.out[: x.shape[0]] = 2 * x
        return self.out[: x.shape[0]]


class RunsTheModuleOnActivationBackend(SleepBackend):
    """Runs the module on its build sample when it activates, as an XPU graph does when it records."""

    def _build(self, module, graph_spec, data, cache_dir):
        self._module = module
        self._data = data
        return self

    def _activate(self):
        (args, kwargs), *_ = self._data
        self._module(*args, **kwargs)


def test_output_of_a_new_shape_is_not_overwritten_by_another_backend():
    online = OnlineTunedModule(
        WritesIntoBuffer(), "writes", strategy=unchecked_strategy(RunsTheModuleOnActivationBackend())
    )
    online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[5.0, 7.0], [9.0, 11.0]]))

    torch.testing.assert_close(actual, torch.tensor([[10.0, 14.0], [18.0, 22.0]]))


@requires_xpu
def test_alternating_xpu_graph_shapes_return_the_module_output():
    online = OnlineTunedModule(doubling().to("xpu"), "doubling", strategy=unchecked_strategy(XPUGraphBackend()))
    online(torch.tensor([[1.0, 3.0]], device="xpu"))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]], device="xpu"))
    online(torch.tensor([[4.0, 5.0]], device="xpu"))

    actual = online(torch.tensor([[2.0, 4.0], [6.0, 8.0]], device="xpu"))

    torch.testing.assert_close(actual, torch.tensor([[4.0, 8.0], [12.0, 16.0]], device="xpu"))


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_active_shapes": 0}, "got 0 and 1"),
        ({"max_active_weight_copies": 0}, "got 4 and 0"),
    ],
)
def test_limits_below_one_are_rejected(limits, message):
    with pytest.raises(ValueError, match=message):
        OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(), **limits)


def test_reactivated_backend_returns_the_module_output():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


def test_a_later_module_with_the_same_weights_restores_the_selection_without_tuning():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()
    later = OnlineTunedModule(doubling(), "doubling", strategy=strategy)

    later(torch.tensor([[1.0, 3.0]]))

    assert (strategy.results, [type(backend) for backend in later.backends.values()]) == ([], [SleepBackend])


def test_restored_backend_returns_the_module_output():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    later = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    later(torch.tensor([[1.0, 3.0]]))

    actual = later(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


def test_every_shape_of_a_later_module_is_restored():
    first = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    first(torch.tensor([[1.0, 3.0]]))
    first(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    strategy = sleep_strategy()
    later = OnlineTunedModule(doubling(), "doubling", strategy=strategy)

    later(torch.tensor([[1.0, 3.0]]))
    later(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    assert (strategy.tune_calls, len(later.backends)) == (0, 2)


def first_wins_strategy(backends=None) -> FirstWinsStrategy:
    strategy = FirstWinsStrategy(backends=backends or [SleepBackend()])
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    return strategy


def test_a_later_module_restores_the_selection_of_first_wins_strategy(caplog):
    OnlineTunedModule(doubling(), "doubling", strategy=first_wins_strategy())(torch.tensor([[1.0, 3.0]]))
    caplog.clear()

    OnlineTunedModule(doubling(), "doubling", strategy=first_wins_strategy())(torch.tensor([[1.0, 3.0]]))

    assert "Executing strategy" not in caplog.text


def test_a_later_module_with_other_weights_tunes_again():
    OnlineTunedModule(doubling(), "linear", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()

    OnlineTunedModule(tripling(), "linear", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert len(strategy.results) == 1


def test_a_later_module_with_another_architecture_tunes_again():
    first = torch.nn.Sequential(doubling(), torch.nn.ReLU())
    second = torch.nn.Sequential(doubling(), torch.nn.Tanh())
    OnlineTunedModule(first, "net", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()

    OnlineTunedModule(second, "net", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_a_later_module_in_another_environment_tunes_again(monkeypatch):
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    monkeypatch.setattr(online_tuned_module, "tuning_environment", lambda: {"torch": "another version"})
    strategy = sleep_strategy()

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_reset_drops_the_tuned_shapes():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    online.reset()

    assert online.backends == {}


def test_reset_keeps_the_compiled_code_of_the_process():
    counter = torch._dynamo.testing.CompileCounter()
    compiled = torch.compile(lambda x: x + 1, backend=counter)
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    compiled(torch.ones(2))

    online.reset()
    compiled(torch.ones(2))

    assert counter.frame_count == 1


def test_reset_does_not_collect_garbage():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    collected = []
    gc.disable()
    try:
        garbage = threading.Event()
        garbage.cycle = garbage
        weakref.finalize(garbage, collected.append, "garbage")
        del garbage

        online.reset()

        assert collected == []
    finally:
        gc.enable()


def test_switching_shapes_keeps_the_compiled_code_of_the_process():
    counter = torch._dynamo.testing.CompileCounter()
    compiled = torch.compile(lambda x: x + 1, backend=counter)
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    compiled(torch.ones(2))

    online(torch.tensor([[4.0, 5.0]]))
    compiled(torch.ones(2))

    assert counter.frame_count == 1


def test_tuning_a_new_shape_keeps_the_compiled_code_of_the_process():
    counter = torch._dynamo.testing.CompileCounter()
    compiled = torch.compile(lambda x: x + 1, backend=counter)
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    compiled(torch.ones(2))

    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    compiled(torch.ones(2))

    assert counter.frame_count == 1


def test_tuning_a_new_shape_does_not_collect_garbage():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    collected = []
    gc.disable()
    try:
        garbage = threading.Event()
        garbage.cycle = garbage
        weakref.finalize(garbage, collected.append, "garbage")
        del garbage

        online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

        assert collected == []
    finally:
        gc.enable()


class ReportsCompiling(torch.nn.Module):
    """Returns ones under torch.compile and zeros in eager."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(16, 16)

    def forward(self, x):
        compiling = torch.ones(()) if torch.compiler.is_compiling() else torch.zeros(())
        return self.linear(x).sum() * 0 + compiling


def unchecked_strategy(backend) -> OneBackendStrategy:
    strategy = OneBackendStrategy(backend)
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    return strategy


@pytest.fixture
def fresh_dynamo():
    """Starts and ends the test without compiled code, since `OnlineTunedModule` keeps it."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def test_compiling_a_new_shape_does_not_collect_garbage(fresh_dynamo):
    backend = TorchInductorBackend(TorchInductorBackendConfig(dynamic=False))
    online = OnlineTunedModule(doubling(), "doubling", strategy=unchecked_strategy(backend))
    online(torch.tensor([[1.0, 3.0]]))
    collected = []
    gc.disable()
    try:
        garbage = threading.Event()
        garbage.cycle = garbage
        weakref.finalize(garbage, collected.append, "garbage")
        del garbage

        online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

        assert collected == []
    finally:
        gc.enable()


@pytest.mark.parametrize(
    "backend",
    [
        TorchInductorBackend(TorchInductorBackendConfig(dynamic=False)),
        TorchAOBackend(TorchAOBackendConfig(quantization="int8wo", offload_module=False)),
    ],
    ids=["inductor", "torchao"],
)
def test_shapes_past_the_recompile_limit_run_compiled(backend, fresh_dynamo):
    online = OnlineTunedModule(ReportsCompiling(), "reports_compiling", strategy=unchecked_strategy(backend))
    shapes = [(1, 16), (2, 16), (3, 16)]
    with torch._dynamo.config.patch(recompile_limit=1, automatic_dynamic_shapes=False):
        for shape in shapes:
            online(torch.zeros(shape))

        compiled = [online(torch.zeros(shape)).item() for shape in shapes]

    assert compiled == [1.0, 1.0, 1.0]


def test_a_shape_past_the_accumulated_recompile_limit_runs_without_a_backend(fresh_dynamo):
    backend = TorchInductorBackend(TorchInductorBackendConfig(dynamic=False))
    online = OnlineTunedModule(ReportsCompiling(), "reports_compiling", strategy=unchecked_strategy(backend))
    with torch._dynamo.config.patch(accumulated_recompile_limit=2, automatic_dynamic_shapes=False):
        online(torch.zeros(1, 16))
        online(torch.zeros(2, 16))
        online(torch.zeros(3, 16))

    assert len(online.backends) == 2


@requires_xpu
def test_switching_shapes_frees_the_torchao_weights_without_a_collection(fresh_dynamo):
    backend = TorchAOBackend(TorchAOBackendConfig(quantization="int8wo", offload_module=False))
    online = OnlineTunedModule(
        torch.nn.Linear(1024, 1024, device="xpu"), "linear", strategy=unchecked_strategy(backend)
    )
    online(torch.zeros(1, 1024, device="xpu"))
    online(torch.zeros(2, 1024, device="xpu"))
    allocated = torch.xpu.memory_allocated()
    gc.disable()
    try:
        online(torch.zeros(1, 1024, device="xpu"))
        online(torch.zeros(2, 1024, device="xpu"))

        assert torch.xpu.memory_allocated() == allocated
    finally:
        gc.enable()


@requires_xpu
def test_failed_torchao_builds_free_their_weights_without_a_collection(fresh_dynamo):
    backend = TorchAOBackend(TorchAOBackendConfig(quantization="int8wo", offload_module=False))
    online = OnlineTunedModule(
        torch.nn.Linear(1024, 1024, device="xpu"), "linear", strategy=unchecked_strategy(backend)
    )
    with torch._dynamo.config.patch(accumulated_recompile_limit=1, automatic_dynamic_shapes=False):
        online(torch.zeros(1, 1024, device="xpu"))
        online(torch.zeros(2, 1024, device="xpu"))
        allocated = torch.xpu.memory_allocated()
        gc.disable()
        try:
            online(torch.zeros(3, 1024, device="xpu"))
            online(torch.zeros(4, 1024, device="xpu"))

            # The frames of a failed compilation keep copies of its inputs until a collection, 84 KiB here.
            # Each quantized copy of the weights takes 1 MiB.
            assert torch.xpu.memory_allocated() - allocated < 2**20
        finally:
            gc.enable()


def test_torchao_backend_switches_shapes_with_dynamo_disabled(monkeypatch):
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    backend = TorchAOBackend(TorchAOBackendConfig(quantization="int8wo", offload_module=False))
    online = OnlineTunedModule(ReportsCompiling(), "reports_compiling", strategy=unchecked_strategy(backend))
    online(torch.zeros(1, 16))
    online(torch.zeros(2, 16))

    actual = online(torch.zeros(1, 16))

    assert actual.item() == 0.0
    assert len(online.backends) == 2


def test_tuned_shapes_are_not_tuned_again():
    strategy = sleep_strategy()
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)

    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[4.0, 5.0]]))
    online(torch.tensor([[6.0, 7.0]]))

    assert strategy.tune_calls == 1


def test_call_after_reset_with_the_same_weights_restores_without_tuning():
    strategy = sleep_strategy()
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online.reset()

    online(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_call_after_reset_with_patched_weights_tunes_again():
    module = doubling()
    strategy = sleep_strategy()
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    with torch.no_grad():
        module.weight.mul_(3.0)
    online.reset()

    online(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 2


def test_same_shape_with_another_dtype_is_tuned_apart():
    online = OnlineTunedModule(torch.nn.ReLU(), "relu", strategy=sleep_strategy(), device=torch.device("cpu"))

    online(torch.tensor([[1.0, -3.0]]))
    online(torch.tensor([[1.0, -3.0]], dtype=torch.bfloat16))

    assert len(online.backends) == 2


def test_same_shape_in_a_keyword_is_tuned_apart_from_a_positional_one():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    online(torch.tensor([[1.0, 3.0]]))
    online(input=torch.tensor([[1.0, 3.0]]))

    assert len(online.backends) == 2


class Decoder(torch.nn.Module):
    """Takes `cache_position`, which makes `SampleMetadata` compare only the LLM phase."""

    def forward(self, x, cache_position, flag=False):
        return x


def test_llm_prefill_and_decode_of_one_shape_are_tuned_apart():
    online = OnlineTunedModule(Decoder(), "decoder", strategy=sleep_strategy(), device=torch.device("cpu"))

    online(torch.ones(1, 2), cache_position=torch.tensor([0]))
    online(torch.ones(1, 2), cache_position=torch.tensor([3]))

    assert len(online.backends) == 2


def test_llm_calls_with_another_non_tensor_value_are_tuned_apart():
    online = OnlineTunedModule(Decoder(), "decoder", strategy=sleep_strategy(), device=torch.device("cpu"))

    online(torch.ones(1, 2), cache_position=torch.tensor([0]), flag=False)
    online(torch.ones(1, 2), cache_position=torch.tensor([0]), flag=True)

    assert len(online.backends) == 2


def test_llm_calls_with_a_tensor_in_another_argument_are_tuned_apart():
    online = OnlineTunedModule(Decoder(), "decoder", strategy=sleep_strategy(), device=torch.device("cpu"))

    online(torch.ones(1, 2), cache_position=torch.tensor([0]))
    online(x=torch.ones(1, 2), cache_position=torch.tensor([0]))

    assert len(online.backends) == 2


class WithOption(torch.nn.Module):
    def forward(self, x, option=None):
        return 2 * x


def test_call_with_an_unhashable_input_returns_the_module_output():
    online = OnlineTunedModule(WithOption(), "option", strategy=sleep_strategy(), device=torch.device("cpu"))

    actual = online(torch.tensor([1.0, 3.0]), option=np.zeros(1))

    torch.testing.assert_close(actual, torch.tensor([2.0, 6.0]))


def test_unkeyable_calls_warn_once_per_kind_of_error(caplog):
    online = OnlineTunedModule(WithOption(), "option", strategy=sleep_strategy(), device=torch.device("cpu"))
    x = torch.tensor([1.0, 3.0])

    online(x, option=np.zeros(1))
    online(x, option=np.zeros(2))
    online(x, option={1})

    assert caplog.text.count("Cannot key a call") == 2


def test_call_with_an_uncopyable_input_returns_the_module_output():
    online = OnlineTunedModule(WithOption(), "option", strategy=sleep_strategy(), device=torch.device("cpu"))

    actual = online(torch.tensor([1.0, 3.0]), option=threading.Lock())

    torch.testing.assert_close(actual, torch.tensor([2.0, 6.0]))


def test_failed_tuning_still_returns_the_module_output():
    strategy = sleep_strategy(backends=[BuildFailsBackend(RuntimeError)])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_shape_that_failed_tuning_is_not_tuned_again():
    strategy = sleep_strategy(backends=[BuildFailsBackend(RuntimeError)])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))
    assert (strategy.tune_calls, online.backends) == (1, {})


def test_failed_export_of_a_one_backend_strategy_still_returns_the_module_output():
    strategy = OneBackendStrategy(BuildFailsBackend(ValueError))
    strategy.enable_find_max_batch_size(False)
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def full_disk(path):
    raise OSError("No space left on device")


def test_tuning_error_outside_the_backends_reaches_the_caller(monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    monkeypatch.setattr(online_tuned_module, "secure_mkdir", full_disk)

    with pytest.raises(OSError, match="No space left on device"):
        online(torch.tensor([[1.0, 3.0]]))


class ActivationFailsBackend(SleepBackend):
    """Fails to activate once `fails` is set, as a recompile can when the device runs out of memory."""

    fails = False

    def _activate(self):
        if self.fails:
            raise RuntimeError("activation failed")


def test_failed_activation_returns_the_module_output():
    strategy = sleep_strategy(backends=[ActivationFailsBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    first, _ = online.backends.values()
    first.fails = True

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


def test_backend_that_fails_to_activate_is_dropped():
    strategy = sleep_strategy(backends=[ActivationFailsBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    first, second = online.backends.values()
    first.fails = True

    online(torch.tensor([[4.0, 5.0]]))

    assert list(online.backends.values()) == [second]


def test_new_shape_inside_untuned_returns_the_module_output():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    with online.untuned():
        actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_new_shape_inside_untuned_is_not_tuned():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    with online.untuned():
        online(torch.tensor([[1.0, 3.0]]))

    assert online.backends == {}


def test_new_shape_inside_untuned_writes_nothing_to_the_cache(tmp_path):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    with online.untuned():
        online(torch.tensor([[1.0, 3.0]]))

    assert [path.name for path in (tmp_path / "doubling").glob("*/*")] == [".lock"]


def test_shape_called_inside_untuned_is_tuned_on_its_next_call():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    with online.untuned():
        online(torch.tensor([[1.0, 3.0]]))

    online(torch.tensor([[1.0, 3.0]]))

    assert [type(backend) for backend in online.backends.values()] == [SleepBackend]


def test_tuned_shape_inside_untuned_runs_its_backend():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy([OffsetBackend(1.0)]))
    online(torch.tensor([[1.0, 3.0]]))

    with online.untuned():
        actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[9.0, 11.0]]))


def test_tuned_shape_inside_untuned_activates_its_backend():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(), max_active_shapes=1)
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    with online.untuned():
        online(torch.tensor([[4.0, 5.0]]))

    assert [backend.is_active for backend in online.backends.values()] == [True, False]


def test_new_shape_inside_untuned_keeps_the_active_backend():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    with online.untuned():
        online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    assert [backend.is_active for backend in online.backends.values()] == [True]


def test_published_selection_is_not_restored_inside_untuned():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    later = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    with later.untuned():
        later(torch.tensor([[1.0, 3.0]]))

    assert later.backends == {}


def test_published_shape_skipped_inside_untuned_is_restored_on_its_next_call():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()
    later = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    with later.untuned():
        later(torch.tensor([[1.0, 3.0]]))

    later(torch.tensor([[1.0, 3.0]]))

    assert (strategy.tune_calls, [type(backend) for backend in later.backends.values()]) == (0, [SleepBackend])


def test_uncopyable_input_inside_untuned_is_not_copied(caplog):
    online = OnlineTunedModule(WithOption(), "option", strategy=sleep_strategy(), device=torch.device("cpu"))

    with online.untuned():
        online(torch.tensor([1.0, 3.0]), option=threading.Lock())

    assert "Copying the inputs failed" not in caplog.text


def test_shape_that_failed_tuning_is_not_tuned_again_after_untuned():
    strategy = sleep_strategy(backends=[BuildFailsBackend(RuntimeError)])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    with online.untuned():
        online(torch.tensor([[1.0, 3.0]]))

    online(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_leaving_a_nested_untuned_block_keeps_the_outer_one():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    with online.untuned():
        with online.untuned():
            pass
        online(torch.tensor([[1.0, 3.0]]))

    assert online.backends == {}


def test_untuned_ends_when_its_block_raises():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    with pytest.raises(RuntimeError, match="warm-up failed"), online.untuned():
        raise RuntimeError("warm-up failed")

    online(torch.tensor([[1.0, 3.0]]))

    assert [type(backend) for backend in online.backends.values()] == [SleepBackend]


def test_untuned_covers_only_its_instance():
    first = OnlineTunedModule(doubling(), "first", strategy=sleep_strategy())
    second = OnlineTunedModule(doubling(), "second", strategy=sleep_strategy())

    with first.untuned():
        second(torch.tensor([[1.0, 3.0]]))

    assert [type(backend) for backend in second.backends.values()] == [SleepBackend]


def test_untuned_covers_a_call_from_another_thread():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    with online.untuned(), ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(online, torch.tensor([[1.0, 3.0]])).result()

    assert online.backends == {}


def test_call_after_reset_inside_untuned_is_not_tuned():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    with online.untuned():
        online.reset()
        online(torch.tensor([[1.0, 3.0]]))

    assert online.backends == {}


def test_call_after_reset_inside_untuned_creates_no_private_directory(tmp_path):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    with online.untuned():
        online.reset()
        online(torch.tensor([[1.0, 3.0]]))

    assert list((tmp_path / "doubling").glob("private-*")) == []


@requires_leo
def test_default_strategy_leaves_the_weights_where_they_are(fresh_dynamo):
    module = doubling().to("xpu")
    weight = module.weight.data_ptr()
    online = OnlineTunedModule(module, "doubling")

    online(torch.tensor([[1.0, 3.0]], device="xpu"))

    assert (module.weight.device.type, module.weight.data_ptr()) == ("xpu", weight)


@requires_xpu
def test_new_shape_after_torchao_without_offload_returns_the_module_output(fresh_dynamo):
    config = TorchAOBackendConfig(quantization="int8wo", offload_module=False)
    online = OnlineTunedModule(doubling().to("xpu"), "doubling", strategy=OneBackendStrategy(TorchAOBackend(config)))
    online(torch.tensor([[1.0, 3.0]], device="xpu"))

    actual = online(torch.tensor([[1.0, 3.0], [2.0, 4.0]], device="xpu"))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0], [4.0, 8.0]], device="xpu"))


def test_module_with_a_weight_on_another_device_is_rejected():
    module = torch.nn.Linear(2, 2, device="meta")

    with pytest.raises(ValueError, match="weight"):
        OnlineTunedModule(module, "linear", strategy=sleep_strategy(), device=torch.device("cpu"))


def test_tuning_that_moves_the_weights_is_rejected():
    online = OnlineTunedModule(doubling(), "doubling", strategy=OneBackendStrategy(OffloadingBackend()))

    with pytest.raises(ValueError, match=r"Tuning moved parameters or buffers off cpu: \['weight'\]"):
        online(torch.tensor([[1.0, 3.0]]))


def test_module_with_a_buffer_on_another_device_is_rejected():
    module = doubling()
    module.register_buffer("scale", torch.ones(2, device="meta"))

    with pytest.raises(ValueError, match="scale"):
        OnlineTunedModule(module, "doubling", strategy=sleep_strategy())


def test_module_without_parameters_needs_a_device():
    with pytest.raises(ValueError, match="device"):
        OnlineTunedModule(torch.nn.ReLU(), "relu", strategy=sleep_strategy())


def test_instances_with_one_name_tune_in_separate_private_directories(tmp_path):
    first = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    second = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    first(torch.tensor([[1.0, 3.0]]))
    second(torch.tensor([[1.0, 3.0]]))

    assert len(list((tmp_path / "doubling").glob("private-*/0"))) == 2


def test_reset_removes_the_private_directory(tmp_path):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    online.reset()

    assert list((tmp_path / "doubling").glob("private-*")) == []


def test_call_after_reset_tunes_in_a_new_private_directory(tmp_path):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    online.reset()

    online(torch.tensor([[1.0, 3.0]]))

    assert sorted(path.name for path in (tmp_path / "doubling").glob("private-*/*")) == [".lock", "1"]


def test_call_after_reset_with_a_full_disk_raises(monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    online.reset()
    monkeypatch.setattr(online_tuned_module, "secure_mkdir", full_disk)

    with pytest.raises(OSError, match="No space left on device"):
        online(torch.tensor([[1.0, 3.0]]))


def test_call_after_a_full_disk_restores_once_the_disk_has_space(monkeypatch):
    strategy = sleep_strategy()
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online.reset()
    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left on device"):
        patch.setattr(online_tuned_module, "secure_mkdir", full_disk)
        online(torch.tensor([[1.0, 3.0]]))

    online(torch.tensor([[1.0, 3.0]]))

    assert (strategy.tune_calls, [type(backend) for backend in online.backends.values()]) == (1, [SleepBackend])


def refusing_rmtree(path, ignore_errors=False):
    """Removes nothing, as `rmtree(ignore_errors=True)` does when the file system refuses. Root ignores `chmod`."""


def test_reset_logs_a_private_directory_it_cannot_remove(tmp_path, caplog, monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    (private,) = (tmp_path / "doubling").glob("private-*")
    monkeypatch.setattr(online_tuned_module.shutil, "rmtree", refusing_rmtree)

    online.reset()

    assert f"Cannot remove the private directory {private}" in caplog.messages


def closing_with_an_io_error(descriptor):
    """Closes `descriptor` and reports EIO, as `close` on a network file system can."""
    os.close(descriptor)
    raise OSError(errno.EIO, "Input/output error")


def test_reset_removes_the_private_directory_when_closing_the_lock_fails(tmp_path, monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    monkeypatch.setattr(online_tuned_module, "os", SimpleNamespace(close=closing_with_an_io_error, path=os.path))

    online.reset()

    assert list((tmp_path / "doubling").glob("private-*")) == []


class DeactivationFailsBackend(SleepBackend):
    """Fails to deactivate once `fails` is set. The strategy deactivates it once while it tunes."""

    fails = False

    def _deactivate(self):
        if self.fails:
            raise RuntimeError("deactivation failed")


def tuned_with_failing_deactivation() -> OnlineTunedModule:
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy([DeactivationFailsBackend()]))
    online(torch.tensor([[1.0, 3.0]]))
    (backend,) = online.backends.values()
    backend.fails = True
    return online


def test_reset_drops_the_tuned_shapes_when_deactivation_fails():
    online = tuned_with_failing_deactivation()

    online.reset()

    assert online.backends == {}


def test_call_after_reset_with_a_failed_deactivation_restores_the_selection():
    online = tuned_with_failing_deactivation()
    online.reset()

    online(torch.tensor([[1.0, 3.0]]))

    assert [type(backend) for backend in online.backends.values()] == [DeactivationFailsBackend]


class FlakyBackend(SleepBackend):
    """Fails to activate or to deactivate once the matching flag is set. Fails to infer after a deactivation."""

    activation_fails = False
    deactivation_fails = False
    released = False

    def _activate(self):
        if self.activation_fails:
            raise RuntimeError("activation failed")
        self.released = False

    def _deactivate(self):
        if self.deactivation_fails:
            raise RuntimeError("deactivation failed")
        self.released = True

    def _infer(self, *args, **kwargs):
        if self.released:
            raise RuntimeError("released")
        return super()._infer(*args, **kwargs)


def three_tuned_shapes(**limits) -> OnlineTunedModule:
    """Tunes one, two and three rows. Only the backend of three rows stays active."""
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy([FlakyBackend()]), **limits)
    online(rows(1))
    online(rows(2))
    online(rows(3))
    return online


def test_failed_activation_deactivates_the_other_backends():
    online = three_tuned_shapes()
    online(rows(1))
    one, two, three = online.backends.values()
    two.activation_fails = True

    online(rows(2))

    assert [one.is_active, three.is_active] == [False, False]


def test_failed_activation_returns_the_module_output_when_another_backend_fails_to_deactivate():
    online = three_tuned_shapes()
    online(rows(1))
    _, two, three = online.backends.values()
    two.activation_fails = True
    three.deactivation_fails = True

    actual = online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0], [10.0, 14.0]]))


def test_failed_activation_deactivates_the_backends_after_one_that_fails_to_deactivate():
    online = three_tuned_shapes()
    online(rows(1))
    one, two, three = online.backends.values()
    two.activation_fails = True
    three.deactivation_fails = True

    online(rows(2))

    assert [one.is_active, three.is_active] == [False, True]


def test_failed_eviction_reaches_the_caller():
    online = three_tuned_shapes(max_active_shapes=1)
    _, _, three = online.backends.values()
    three.deactivation_fails = True

    with pytest.raises(RuntimeError, match="deactivation failed"):
        online(rows(1))


def test_failed_deactivation_before_a_new_shape_reaches_the_caller():
    online = three_tuned_shapes()
    _, _, three = online.backends.values()
    three.deactivation_fails = True

    with pytest.raises(RuntimeError, match="deactivation failed"):
        online(rows(4))


def failing_memory_release(device):
    raise RuntimeError("device error")


def test_backend_whose_memory_release_failed_serves_its_shape_again(monkeypatch):
    online = three_tuned_shapes()
    online(rows(1))
    _, two, _ = online.backends.values()
    two.activation_fails = True
    with monkeypatch.context() as patch:
        patch.setattr(backend_module, "free_device_memory", failing_memory_release)
        online(rows(2))

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_backend_that_failed_to_be_evicted_is_evicted_by_the_next_call():
    online = three_tuned_shapes(max_active_shapes=1)
    _, _, three = online.backends.values()
    three.deactivation_fails = True
    with pytest.raises(RuntimeError, match="deactivation failed"):
        online(rows(1))
    three.deactivation_fails = False

    online(rows(1))

    assert three.is_active is False


def test_reset_deactivates_every_active_backend():
    online = three_tuned_shapes()
    online(rows(1))
    backends = list(online.backends.values())

    online.reset()

    assert [backend.is_active for backend in backends] == [False, False, False]


def test_reset_deactivates_the_other_backends_when_one_fails_to_deactivate():
    online = three_tuned_shapes()
    online(rows(1))
    one, _, three = online.backends.values()
    three.deactivation_fails = True

    online.reset()

    assert one.is_active is False


def test_reset_in_an_exception_handler_keeps_the_handled_exception():
    online = tuned_with_failing_deactivation()

    with pytest.raises(KeyboardInterrupt, match="canceled"):
        try:
            raise KeyboardInterrupt("canceled")
        except BaseException:
            online.reset()
            raise


def failing_rename(source, target):
    raise OSError(errno.EIO, "Input/output error")


def test_instance_that_cannot_name_its_lock_file_removes_its_private_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(online_tuned_module.os, "rename", failing_rename)

    with pytest.raises(OSError, match="Input/output error"):
        OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    assert list((tmp_path / "doubling").glob("private-*")) == []


def test_collected_instance_removes_its_private_directory(tmp_path):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    del online
    gc.collect()

    assert list((tmp_path / "doubling").glob("private-*")) == []


def test_new_instance_removes_an_unlocked_private_directory(tmp_path):
    abandoned = tmp_path / "doubling" / "private-abandoned"
    abandoned.mkdir(parents=True)
    (abandoned / ".lock").touch()

    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    assert not abandoned.exists()


def test_new_instance_keeps_the_private_directory_of_a_live_instance(tmp_path):
    _first = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    _second = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    assert len(list((tmp_path / "doubling").glob("private-*"))) == 2


def test_new_instance_keeps_a_private_directory_without_a_lock_file(tmp_path):
    unlocked = tmp_path / "doubling" / "private-unlocked"
    unlocked.mkdir(parents=True)

    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    assert unlocked.exists()


def test_new_instance_without_fcntl_keeps_an_unlocked_private_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(online_tuned_module, "fcntl", None)
    abandoned = tmp_path / "doubling" / "private-abandoned"
    abandoned.mkdir(parents=True)
    (abandoned / ".lock").touch()

    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    assert abandoned.exists()


def unsupported_flock(descriptor, operation):
    raise OSError(errno.ENOSYS, "Function not implemented")


def test_instance_runs_on_a_file_system_without_flock(monkeypatch):
    monkeypatch.setattr(online_tuned_module.fcntl, "flock", unsupported_flock)
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_published_selection_outlives_the_instance(tmp_path):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    del online
    gc.collect()

    assert [path.read_text() for path in (tmp_path / "doubling").glob("*/*/selected_backend.txt")] == ["SleepBackend"]


def test_tuning_leaves_an_existing_published_directory_unchanged(tmp_path):
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    [selected] = (tmp_path / "doubling").glob("*/*/selected_backend.txt")
    selected.unlink()
    published = sorted(path.relative_to(tmp_path) for path in selected.parent.rglob("*"))
    strategy = sleep_strategy()

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    actual = sorted(path.relative_to(tmp_path) for path in selected.parent.rglob("*"))
    assert (strategy.tune_calls, actual) == (1, published)


@pytest.fixture
def writable_after_test(tmp_path):
    yield
    (tmp_path / "doubling").chmod(0o700)


def test_module_that_cannot_publish_keeps_the_tuned_backend(writable_after_test, tmp_path):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    (tmp_path / "doubling").chmod(0o500)

    online(torch.tensor([[1.0, 3.0]]))

    assert [type(backend) for backend in online.backends.values()] == [SleepBackend]


class OtherSleepBackend(SleepBackend):
    pass


def test_a_later_module_with_another_strategy_tunes_again():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy([SleepBackend(), OtherSleepBackend()])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


@requires_xpu
def test_a_later_module_on_another_device_type_tunes_again():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()

    OnlineTunedModule(doubling().to("xpu"), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]], device="xpu"))

    assert strategy.tune_calls == 1


def test_a_later_module_with_one_backend_strategy_restores_the_selection(caplog):
    strategy = OneBackendStrategy(SleepBackend())
    strategy.enable_find_max_batch_size(False)
    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))
    caplog.clear()

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert "Executing strategy" not in caplog.text


def test_call_with_a_non_primitive_value_is_not_published(tmp_path):
    online = OnlineTunedModule(WithOption(), "option", strategy=sleep_strategy(), device=torch.device("cpu"))

    online(torch.tensor([1.0, 3.0]), option=object())

    assert list((tmp_path / "option").glob("*/*/selected_backend.txt")) == []


def test_module_with_a_sparse_buffer_is_tuned_and_not_published(tmp_path):
    module = doubling()
    module.register_buffer("mask", torch.eye(2).to_sparse())
    online = OnlineTunedModule(module, "sparse", strategy=sleep_strategy())

    online(torch.tensor([[1.0, 3.0]]))

    published = list(tmp_path.glob("sparse/*/*/selected_backend.txt"))
    assert ([type(backend) for backend in online.backends.values()], published) == ([SleepBackend], [])


class UndescribedBackendsStrategy(CountingStrategy):
    """Describes itself without its backends, as a strategy with the default backends does."""

    def _describe_parts(self) -> list[str]:
        return ["default_backends(device)"]


class RenamedSleepBackend(SleepBackend):
    def describe(self) -> str:
        return "RenamedSleepBackend"


def undescribed_strategy(backends) -> UndescribedBackendsStrategy:
    strategy = UndescribedBackendsStrategy(backends=backends)
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    return strategy


def test_strategy_that_does_not_describe_its_backends_tunes_again_when_they_change():
    OnlineTunedModule(doubling(), "doubling", strategy=undescribed_strategy([SleepBackend()]))(
        torch.tensor([[1.0, 3.0]])
    )
    strategy = undescribed_strategy([SleepBackend(), RenamedSleepBackend()])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


@pytest.fixture
def decompositions(monkeypatch) -> dict:
    registered: dict = {}
    monkeypatch.setattr(decompositions_module, "_decompositions", registered)
    return registered


@torch.library.custom_op("torch_tweak_test::online_double", mutates_args=())
def online_double(x: torch.Tensor) -> torch.Tensor:
    return x * 2


@online_double.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


class DoublingThenOpaqueDouble(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = doubling()

    def forward(self, x):
        return online_double(self.linear(x))


def openvino_strategy() -> UndescribedBackendsStrategy:
    return undescribed_strategy([OpenVINOBackend(OpenVINOBackendConfig(offload_module=False, reuse_ir=True))])


def test_a_later_module_with_a_changed_decomposition_tunes_again(decompositions, tmp_path):
    register_decomposition(torch.ops.torch_tweak_test.online_double.default, lambda x: x + x)
    OnlineTunedModule(DoublingThenOpaqueDouble(), "doubling", strategy=openvino_strategy())(torch.tensor([[1.0, 3.0]]))
    register_decomposition(torch.ops.torch_tweak_test.online_double.default, lambda x: x * 2)
    strategy = openvino_strategy()

    OnlineTunedModule(DoublingThenOpaqueDouble(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    published = list((tmp_path / "doubling").glob(f"*/*/{online_tuned_module.SELECTED_BACKEND_FILE}"))
    assert (strategy.tune_calls, len(published)) == (1, 2)


def _conversion_fails(*args, **kwargs):
    raise RuntimeError("conversion")


def test_a_later_module_restores_an_ir_that_a_decomposition_changed_without_converting(decompositions, monkeypatch):
    register_decomposition(torch.ops.torch_tweak_test.online_double.default, lambda x: x + x)
    OnlineTunedModule(DoublingThenOpaqueDouble(), "doubling", strategy=openvino_strategy())(torch.tensor([[1.0, 3.0]]))
    monkeypatch.setattr(ov_model_converter, "convert_model", _conversion_fails)
    strategy = openvino_strategy()

    OnlineTunedModule(DoublingThenOpaqueDouble(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 0


class RestoreFailsBackend(BuildFailsBackend):
    """Has the key and description of `SleepBackend`, so it restores what a `SleepBackend` published, and fails to build."""

    def key(self) -> str:
        return "SleepBackend"


def test_published_selection_that_fails_to_restore_is_removed(tmp_path):
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy(backends=[RestoreFailsBackend(RuntimeError)])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert list((tmp_path / "doubling").glob("*/*/selected_backend.txt")) == []


def test_published_selection_past_the_recompile_limit_of_this_process_is_kept(tmp_path):
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy(backends=[RestoreFailsBackend(RecompileLimitError)])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert [path.read_text() for path in (tmp_path / "doubling").glob("*/*/selected_backend.txt")] == ["SleepBackend"]


def test_published_selection_that_this_process_cannot_run_is_kept(tmp_path):
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy(backends=[RestoreFailsBackend(BackendUnavailableError)])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert [path.read_text() for path in (tmp_path / "doubling").glob("*/*/selected_backend.txt")] == ["SleepBackend"]


def test_a_later_module_restores_a_backend_after_a_module_that_cannot_run_it(caplog):
    x = torch.tensor([[1.0, 3.0]])
    OnlineTunedModule(doubling(), "doubling", strategy=first_wins_strategy([FastBackend(), SleepBackend()]))(x)
    OnlineTunedModule(doubling(), "doubling", strategy=first_wins_strategy([UnavailableBackend(), SleepBackend()]))(x)
    caplog.clear()

    OnlineTunedModule(doubling(), "doubling", strategy=first_wins_strategy([FastBackend(), SleepBackend()]))(x)

    assert "Restored FastBackend - test only" in caplog.text


def test_a_module_that_can_run_a_backend_does_not_restore_the_selection_of_one_that_cannot():
    x = torch.tensor([[1.0, 3.0]])
    OnlineTunedModule(doubling(), "doubling", strategy=first_wins_strategy([UnavailableBackend(), SleepBackend()]))(x)
    online = OnlineTunedModule(doubling(), "doubling", strategy=first_wins_strategy([FastBackend(), SleepBackend()]))

    online(x)

    assert [type(backend) for backend in online.backends.values()] == [FastBackend]


class RejectsOnceBackend(FastBackend):
    """Rejects the device on its first check only, as a check that fails once."""

    def __init__(self):
        super().__init__()
        self.checks = 0

    def check_available(self, device):
        self.checks += 1
        if self.checks == 1:
            raise BackendUnavailableError("Failed once")


def test_backend_rejected_for_the_published_directory_is_not_published_in_it(tmp_path):
    strategy = first_wins_strategy([RejectsOnceBackend(), SleepBackend()])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert list((tmp_path / "doubling").glob("*/*/selected_backend.txt")) == []


class RestoreOffloadsBackend(OffloadingBackend):
    """Has the key and description of `SleepBackend`, so it restores what a `SleepBackend` published, and moves the module."""

    def key(self) -> str:
        return "SleepBackend"


def test_restore_that_moves_the_weights_is_rejected():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(backends=[RestoreOffloadsBackend()]))

    with pytest.raises(ValueError, match=r"Tuning moved parameters or buffers off cpu: \['weight'\]"):
        online(torch.tensor([[1.0, 3.0]]))


def converting_strategy() -> HighestThroughputStrategy:
    backend = OpenVINOBackend(OpenVINOBackendConfig(offload_module=False, reuse_ir=False))
    strategy = HighestThroughputStrategy(backends=[backend])
    strategy.enable_find_max_batch_size(False)
    return strategy


def test_restore_that_converts_again_leaves_the_published_ir_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(online_tuned_module, "LINKED_FILE_MIN_BYTES", 0)
    OnlineTunedModule(doubling(), "doubling", strategy=converting_strategy())(torch.tensor([[1.0, 3.0]]))
    (published_ir,) = (tmp_path / "doubling").glob("*/*/*/openvino/model.bin")
    published_ir.write_bytes(b"published")

    OnlineTunedModule(doubling(), "doubling", strategy=converting_strategy())(torch.tensor([[1.0, 3.0]]))

    assert published_ir.read_bytes() == b"published"


def deferred(strategy=None, module=None, **options) -> OnlineTunedModule:
    return OnlineTunedModule(
        module or doubling(), "doubling", strategy=strategy or sleep_strategy(), tune_on_call=False, **options
    )


def test_deferred_first_call_returns_the_module_output():
    online = deferred()

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_deferred_first_call_leaves_backends_empty():
    online = deferred()

    online(torch.tensor([[1.0, 3.0]]))

    assert online.backends == {}


def test_deferred_calls_with_one_shape_keep_it_once():
    online = deferred()

    online(rows(1))
    online(rows(1))

    assert online.pending_shapes == 1


def test_tune_pending_returns_the_number_of_tuned_shapes():
    online = deferred()
    online(rows(1))
    online(rows(2))

    assert online.tune_pending() == 2


def test_shape_tuned_by_tune_pending_runs_its_backend():
    online = deferred(sleep_strategy([OffsetBackend(1.0)]))
    online(torch.tensor([[1.0, 3.0]]))
    online.tune_pending()

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[3.0, 7.0]]))


def test_tune_pending_empties_the_queue():
    online = deferred()
    online(rows(1))

    online.tune_pending()

    assert online.pending_shapes == 0


def test_shapes_past_max_pending_shapes_are_not_kept():
    online = deferred(max_pending_shapes=1)

    online(rows(1))
    online(rows(2))

    assert online.pending_shapes == 1


def test_full_queue_is_logged_once(caplog):
    online = deferred(max_pending_shapes=1)

    online(rows(1))
    online(rows(2))
    online(rows(3))

    assert caplog.text.count("are not kept") == 1


def test_full_queue_is_logged_again_after_reset(caplog):
    online = deferred(max_pending_shapes=1)
    online(rows(1))
    online(rows(2))
    online.reset()

    online(rows(1))
    online(rows(2))

    assert caplog.text.count("are not kept") == 2


def test_shape_past_max_pending_shapes_is_kept_once_there_is_room():
    online = deferred(max_pending_shapes=1)
    online(rows(1))
    online(rows(2))
    online.tune_pending()

    online(rows(2))

    assert online.pending_shapes == 1


def test_zero_max_pending_shapes_is_rejected():
    with pytest.raises(ValueError, match="max_pending_shapes must be at least 1, got 0"):
        deferred(max_pending_shapes=0)


def test_deferred_call_of_a_pending_shape_does_not_copy_its_inputs(mocker):
    online = deferred()
    online(rows(1))
    copy = mocker.patch.object(online_tuned_module, "deepcopy", wraps=online_tuned_module.deepcopy)

    online(rows(1))

    assert copy.call_count == 0


def test_deferred_call_with_a_full_queue_does_not_copy_its_inputs(mocker):
    online = deferred(max_pending_shapes=1)
    online(rows(1))
    copy = mocker.patch.object(online_tuned_module, "deepcopy", wraps=online_tuned_module.deepcopy)

    online(rows(2))

    assert copy.call_count == 0


def test_deferred_call_that_runs_out_of_memory_copying_returns_the_module_output(mocker):
    online = deferred()
    mocker.patch.object(online_tuned_module, "deepcopy", side_effect=torch.OutOfMemoryError("out of memory"))

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_shape_whose_copy_ran_out_of_memory_is_not_copied_again(mocker):
    online = deferred()
    copy = mocker.patch.object(online_tuned_module, "deepcopy", side_effect=torch.OutOfMemoryError("out of memory"))
    online(rows(1))

    online(rows(1))

    assert copy.call_count == 1


class AddsOneInPlace(torch.nn.Module):
    def forward(self, x):
        return x.add_(1.0)


def test_tune_pending_tunes_on_the_inputs_before_the_first_call_changed_them():
    online = deferred(sleep_strategy([RecordsItsInputBackend()]), module=AddsOneInPlace(), device=torch.device("cpu"))
    online(torch.tensor([[1.0, 3.0]]))

    online.tune_pending()

    (backend,) = online.backends.values()
    torch.testing.assert_close(backend.built_on, torch.tensor([[1.0, 3.0]]))


class ReturnsAMappingProxy(torch.nn.Module):
    def forward(self, x):
        return x * 2, MappingProxyType({"kind": "scores"})


class RecordsTheBatchAxesStrategy(CountingStrategy):
    """Records the axes `graph_spec` finds after it also sees a 4x4 input at batch size 4."""

    def tune(self, module, name, graph_spec, data, device, cache_dir):
        (tensor_spec,) = deepcopy(graph_spec.input_spec.tensor_specs)
        tensor_spec.update_shapes_seen(TensorSpec.from_tensor("args_0", torch.ones(4, 4), batch_size=4))
        self.axes = tensor_spec.shape
        return super().tune(module, name, graph_spec, data, device, cache_dir)


def test_tune_pending_keeps_the_batch_size_of_the_first_call():
    strategy = RecordsTheBatchAxesStrategy(backends=[SleepBackend()])
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    online = deferred(strategy)
    with global_context:
        global_context.set(BATCH_SIZE_KEY, 2)
        online(rows(2))

    online.tune_pending()

    assert strategy.axes == ["batch0", "batch1"]


class State:
    pass


class AttachesAMappingProxyToItsState(torch.nn.Module):
    def forward(self, x, state):
        state.view = MappingProxyType({"kind": "scores"})
        return x * 2


def test_tune_pending_tunes_a_module_that_attaches_a_value_deepcopy_rejects_to_its_input():
    online = deferred(module=AttachesAMappingProxyToItsState(), device=torch.device("cpu"))
    online(rows(1), State())

    actual = online.tune_pending()

    assert actual == 1


def test_tune_pending_tunes_a_module_whose_output_holds_a_value_deepcopy_rejects():
    online = deferred(module=ReturnsAMappingProxy(), device=torch.device("cpu"))
    online(rows(1))

    assert online.tune_pending() == 1


def test_tune_pending_with_zero_seconds_tunes_nothing():
    online = deferred()
    online(rows(1))

    actual = online.tune_pending(max_seconds=0)

    assert (actual, online.pending_shapes) == (0, 1)


def test_tune_pending_with_zero_shapes_tunes_nothing():
    online = deferred()
    online(rows(1))

    actual = online.tune_pending(max_shapes=0)

    assert (actual, online.pending_shapes) == (0, 1)


def test_tune_pending_starts_at_most_max_shapes():
    online = deferred()
    online(rows(1))
    online(rows(2))

    actual = online.tune_pending(max_shapes=1)

    assert (actual, online.pending_shapes) == (1, 1)


def test_tune_pending_starts_no_shape_after_max_seconds(monkeypatch):
    online = deferred()
    online(rows(1))
    online(rows(2))
    monkeypatch.setattr(online_tuned_module, "monotonic", iter([0.0, 0.0, 5.0]).__next__)

    actual = online.tune_pending(max_seconds=1)

    assert (actual, online.pending_shapes) == (1, 1)


def test_tune_pending_tunes_the_earliest_shape_first():
    online = deferred(sleep_strategy([OffsetBackend(1.0)]))
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    online.tune_pending(max_shapes=1)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[3.0, 7.0]]))


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_seconds": -1.0}, "max_seconds must be finite and at least 0, got -1.0"),
        ({"max_seconds": float("inf")}, "max_seconds must be finite and at least 0, got inf"),
        ({"max_seconds": float("nan")}, "max_seconds must be finite and at least 0, got nan"),
        ({"max_shapes": -1}, "max_shapes must be at least 0, got -1"),
    ],
)
def test_invalid_tune_pending_limits_are_rejected(limits, message):
    with pytest.raises(ValueError, match=message):
        deferred().tune_pending(**limits)


def test_tune_pending_with_tune_on_call_tunes_nothing():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    assert online.tune_pending() == 0


def test_deferred_call_keeps_a_published_shape_for_tune_pending():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    online = deferred()

    online(torch.tensor([[1.0, 3.0]]))

    assert (online.pending_shapes, online.backends) == (1, {})


def test_tune_pending_restores_a_published_shape_without_tuning_it():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()
    online = deferred(strategy)
    online(torch.tensor([[1.0, 3.0]]))

    online.tune_pending()

    assert (strategy.tune_calls, [type(backend) for backend in online.backends.values()]) == (0, [SleepBackend])


def test_tune_pending_restores_a_selection_published_after_the_call():
    strategy = sleep_strategy()
    online = deferred(strategy)
    online(torch.tensor([[1.0, 3.0]]))
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))

    actual = online.tune_pending()

    assert (actual, strategy.tune_calls) == (1, 0)


def test_tune_pending_after_reset_restores_a_published_shape():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()
    online = deferred(strategy)
    online.reset()
    online(torch.tensor([[1.0, 3.0]]))

    online.tune_pending()

    assert (strategy.tune_calls, [type(backend) for backend in online.backends.values()]) == (0, [SleepBackend])


def test_deferred_call_does_not_fingerprint_the_weights(mocker):
    fingerprint = mocker.patch.object(online_tuned_module, "weights_fingerprint", return_value="weights")
    online = deferred()

    online(rows(1))

    assert fingerprint.call_count == 0


def test_tune_pending_with_tune_on_call_does_not_fingerprint_the_weights(mocker):
    fingerprint = mocker.patch.object(online_tuned_module, "weights_fingerprint", return_value="weights")
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    online.tune_pending()

    assert fingerprint.call_count == 0


def test_failed_restore_in_tune_pending_tunes_the_shape(caplog):
    publisher = sleep_strategy([SleepBackend(), SleepBackend()])
    OnlineTunedModule(doubling(), "doubling", strategy=publisher)(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy([RestoreFailsBackend(RuntimeError), SleepBackend()])
    online = deferred(strategy)
    online(torch.tensor([[1.0, 3.0]]))

    online.tune_pending()

    assert ("Restoring SleepBackend" in caplog.text, strategy.tune_calls) == (True, 1)


def test_tune_pending_drops_a_shape_without_a_correct_backend():
    online = deferred(sleep_strategy([BuildFailsBackend(RuntimeError)]))
    online(rows(1))

    actual = online.tune_pending()

    assert (actual, online.pending_shapes, online.backends) == (0, 0, {})


def test_shape_without_a_correct_backend_is_not_kept_again():
    online = deferred(sleep_strategy([BuildFailsBackend(RuntimeError)]))
    online(rows(1))
    online.tune_pending()

    online(rows(1))

    assert online.pending_shapes == 0


def test_tuning_error_in_tune_pending_reaches_the_caller(monkeypatch):
    online = deferred()
    online(rows(1))
    monkeypatch.setattr(online_tuned_module, "secure_mkdir", full_disk)

    with pytest.raises(OSError, match="No space left on device"):
        online.tune_pending()


def test_shape_whose_tuning_raised_stays_pending(monkeypatch):
    online = deferred()
    online(rows(1))
    monkeypatch.setattr(online_tuned_module, "secure_mkdir", full_disk)

    with pytest.raises(OSError, match="No space left on device"):
        online.tune_pending()

    assert online.pending_shapes == 1


def test_shape_whose_tuning_raised_goes_behind_the_other_shapes(monkeypatch):
    online = deferred(sleep_strategy([OffsetBackend(1.0)]))
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left on device"):
        patch.setattr(online_tuned_module, "secure_mkdir", full_disk)
        online.tune_pending()
    online.tune_pending(max_shapes=1)

    actual = online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    torch.testing.assert_close(actual, torch.tensor([[3.0, 7.0], [11.0, 15.0]]))


def test_deactivation_error_in_tune_pending_keeps_the_shape():
    online = deferred(sleep_strategy([DeactivationFailsBackend()]))
    online(torch.tensor([[1.0, 3.0]]))
    online.tune_pending()
    (backend,) = online.backends.values()
    backend.fails = True
    online(rows(2))

    with pytest.raises(RuntimeError, match="deactivation failed"):
        online.tune_pending()

    assert online.pending_shapes == 1


class AddsToItsInputOnce(CountingStrategy):
    """Adds 100 to the first input in place, then fails with a full disk, on its first tune only."""

    def tune(self, module, name, graph_spec, data, device, cache_dir):
        if self.tune_calls == 0:
            self.tune_calls += 1
            data[0][0][0].add_(100.0)
            raise OSError("No space left on device")
        return super().tune(module, name, graph_spec, data, device, cache_dir)


class RecordsItsInputBackend(SleepBackend):
    """Records the first input it is built on."""

    def _build(self, module, graph_spec, data, cache_dir):
        self.built_on = data[0][0][0].clone()
        return super()._build(module, graph_spec, data, cache_dir)


def test_retry_after_an_error_tunes_on_the_inputs_of_the_first_call():
    strategy = AddsToItsInputOnce(backends=[RecordsItsInputBackend()])
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    online = deferred(strategy)
    online(torch.tensor([[1.0, 3.0]]))
    with pytest.raises(OSError, match="No space left on device"):
        online.tune_pending()

    online.tune_pending()

    (backend,) = online.backends.values()
    torch.testing.assert_close(backend.built_on, torch.tensor([[1.0, 3.0]]))


class WidensTheInputSpecOnce(CountingStrategy):
    """Widens the input spec to four rows, then fails with a full disk, on its first tune only."""

    def tune(self, module, name, graph_spec, data, device, cache_dir):
        if self.tune_calls == 0:
            self.tune_calls += 1
            wider = SampleMetadata.from_inputs((rows(4),), {}, strict=True)
            graph_spec.input_spec.tensor_specs[0].update_shapes_seen(wider.tensor_specs[0])
            raise OSError("No space left on device")
        self.max_shape = graph_spec.input_spec.tensor_specs[0].max_shape
        return super().tune(module, name, graph_spec, data, device, cache_dir)


def test_retry_after_an_error_tunes_on_the_input_spec_of_the_first_call():
    strategy = WidensTheInputSpecOnce(backends=[SleepBackend()])
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    online = deferred(strategy)
    online(rows(1))
    with pytest.raises(OSError, match="No space left on device"):
        online.tune_pending()

    online.tune_pending()

    assert strategy.max_shape == [1, 2]


def test_reset_drops_the_pending_shapes():
    online = deferred()
    online(rows(1))

    online.reset()

    assert online.pending_shapes == 0


def test_keeping_a_shape_keeps_the_active_backend_active():
    online = deferred()
    online(rows(1))
    online.tune_pending()

    online(rows(2))

    assert [backend.is_active for backend in online.backends.values()] == [True]


def test_tune_pending_leaves_every_tuned_shape_active():
    online = deferred()
    online(rows(1))
    online(rows(2))

    online.tune_pending()

    assert [backend.is_active for backend in online.backends.values()] == [True, True]


def test_tune_pending_activates_again_the_backend_that_served_before_it():
    online = deferred()
    online(rows(1))
    online.tune_pending()
    online(rows(2))

    online.tune_pending()

    assert [backend.is_active for backend in online.backends.values()] == [True, True]


def test_tune_pending_leaves_active_only_the_most_recent_shapes_of_max_active_shapes():
    online = deferred(max_active_shapes=2)
    online(rows(1))
    online(rows(2))
    online(rows(3))

    online.tune_pending()

    assert [backend.is_active for backend in online.backends.values()] == [False, True, True]


def test_tune_pending_leaves_the_shape_it_tuned_last_most_recently_used():
    online = deferred(max_active_shapes=2)
    online(rows(1))
    online(rows(2))
    online(rows(3))
    online.tune_pending()

    online(rows(1))

    assert [backend.is_active for backend in online.backends.values()] == [True, False, True]


def test_tune_pending_prefers_the_shapes_it_tuned_over_the_shapes_that_served():
    online = deferred(max_active_shapes=1)
    online(rows(1))
    online.tune_pending()
    online(rows(2))

    online.tune_pending()

    assert [backend.is_active for backend in online.backends.values()] == [False, True]


def test_tune_pending_activates_an_older_plain_backend_behind_a_skipped_weight_copy():
    online = weight_copies_up_to_two_rows(tune_on_call=False)
    online(rows(3))
    online(rows(1))
    online(rows(2))

    online.tune_pending()

    assert [backend.is_active for backend in online.backends.values()] == [True, False, True]


def test_tune_pending_that_raised_activates_again_the_backend_that_served_before_it(monkeypatch):
    online = deferred()
    online(rows(1))
    online.tune_pending()
    online(rows(2))
    monkeypatch.setattr(online_tuned_module, "secure_mkdir", full_disk)

    with pytest.raises(OSError, match="No space left on device"):
        online.tune_pending()

    assert [backend.is_active for backend in online.backends.values()] == [True]


def interrupted(path):
    raise KeyboardInterrupt


def test_interrupted_tune_pending_requeues_its_shape_and_activates_nothing_again(monkeypatch):
    online = deferred()
    online(rows(1))
    online.tune_pending()
    online(rows(2))
    monkeypatch.setattr(online_tuned_module, "secure_mkdir", interrupted)

    with pytest.raises(KeyboardInterrupt):
        online.tune_pending()

    assert ([backend.is_active for backend in online.backends.values()], online.pending_shapes) == ([False], 1)


class FailsToActivateAgainBackend(CountingBackend):
    def _activate(self):
        raise RuntimeError("activation failed")


def test_shape_that_fails_to_activate_again_keeps_its_backend():
    online = deferred(unchecked_strategy(FailsToActivateAgainBackend()))
    online(rows(1))
    online(rows(2))

    actual = online.tune_pending()

    assert (actual, len(online.backends)) == (2, 2)


def test_failed_activation_ends_the_activations_of_tune_pending(caplog):
    online = deferred(unchecked_strategy(FailsToActivateAgainBackend()))
    online(rows(1))
    online(rows(2))
    online(rows(3))

    online.tune_pending()

    assert caplog.text.count("Activating the backend again failed") == 1


class FailsToActivateThreeRowsAgainOnceBackend(SleepBackend):
    """Fails the first activation of `tune_pending` after the two of its tuning, for three rows only."""

    def _build(self, module, graph_spec, data, cache_dir):
        self.rows = graph_spec.input_spec.tensor_specs[0].shape[0]
        self.activations = 0
        return super()._build(module, graph_spec, data, cache_dir)

    def _activate(self):
        self.activations += 1
        if self.rows == 3 and self.activations == 3:
            raise RuntimeError("activation failed")


def test_failed_activation_leaves_the_shape_tune_pending_tuned_last_most_recently_used():
    online = deferred(sleep_strategy([FailsToActivateThreeRowsAgainOnceBackend()]), max_active_shapes=3)
    for count in (1, 2, 3, 4):
        online(rows(count))
    online.tune_pending()
    online(rows(3))

    online(rows(1))

    assert [backend.is_active for backend in online.backends.values()] == [True, False, True, True]


class CountingWeightCopyBackend(CountingBackend):
    holds_weight_copy = True


def test_tune_pending_does_not_activate_a_weight_copy_past_its_limit():
    online = deferred(unchecked_strategy(CountingWeightCopyBackend()))
    online(rows(1))
    online(rows(2))

    online.tune_pending()

    assert [backend.activations for backend in online.backends.values()] == [0, 0]


class RecordsTheModeOfItsActivationBackend(CountingBackend):
    def _activate(self):
        super()._activate()
        self.activated_in_inference_mode = torch.is_inference_mode_enabled()


def test_tune_pending_activates_a_backend_again_under_the_inference_mode_of_its_first_call():
    online = deferred(unchecked_strategy(RecordsTheModeOfItsActivationBackend()))
    with torch.inference_mode():
        online(rows(1))
        online(rows(2))

    online.tune_pending()

    first, _ = online.backends.values()
    assert first.activated_in_inference_mode is True


def test_tune_pending_keeps_the_compiled_code_of_the_process():
    counter = torch._dynamo.testing.CompileCounter()
    compiled = torch.compile(lambda x: x + 1, backend=counter)
    online = deferred()
    online(rows(1))
    compiled(torch.ones(2))

    online.tune_pending()
    compiled(torch.ones(2))

    assert counter.frame_count == 1


class RecordsModesBackend(SleepBackend):
    """Records the inference, grad, autocast, and autocast cache modes of its build."""

    def _build(self, module, graph_spec, data, cache_dir):
        self.modes = (
            torch.is_inference_mode_enabled(),
            torch.is_grad_enabled(),
            torch.is_autocast_enabled("cpu"),
            torch.get_autocast_dtype("cpu"),
            torch.is_autocast_cache_enabled(),
        )
        return super()._build(module, graph_spec, data, cache_dir)


def modes_of_the_build(online: OnlineTunedModule) -> tuple:
    (backend,) = online.backends.values()
    return backend.modes


def test_tune_pending_builds_under_the_inference_mode_of_the_first_call():
    online = deferred(sleep_strategy([RecordsModesBackend()]))
    with torch.inference_mode():
        online(rows(1))

    online.tune_pending()

    assert modes_of_the_build(online)[0] is True


def test_tune_pending_builds_under_the_grad_mode_of_the_first_call():
    online = deferred(sleep_strategy([RecordsModesBackend()]))
    online(rows(1))

    with torch.no_grad():
        online.tune_pending()

    assert modes_of_the_build(online)[1] is True


def test_tune_pending_keeps_grad_off_for_a_first_call_under_no_grad():
    online = deferred(sleep_strategy([RecordsModesBackend()]))
    with torch.no_grad():
        online(rows(1))

    online.tune_pending()

    assert modes_of_the_build(online)[:2] == (False, False)


def test_tune_pending_builds_under_the_autocast_of_the_first_call():
    online = deferred(sleep_strategy([RecordsModesBackend()]))
    with torch.autocast("cpu", dtype=torch.float16):
        online(rows(1))

    online.tune_pending()

    assert modes_of_the_build(online)[2:4] == (True, torch.float16)


def test_tune_pending_builds_under_the_autocast_cache_mode_of_the_first_call():
    online = deferred(sleep_strategy([RecordsModesBackend()]))
    with torch.autocast("cpu", dtype=torch.float16, cache_enabled=False):
        online(rows(1))

    online.tune_pending()

    assert modes_of_the_build(online)[4] is False


def test_tune_pending_inside_another_autocast_leaves_the_module_callable_in_it():
    module = torch.nn.Linear(2, 2)
    online = deferred(module=module, device=torch.device("cpu"))
    with torch.autocast("cpu", dtype=torch.float16):
        online(rows(1))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        online.tune_pending()
        actual = module(rows(1)).dtype

    assert actual == torch.bfloat16


def test_tune_pending_inside_another_autocast_tunes_after_the_module_ran_in_it():
    module = torch.nn.Linear(2, 2)
    online = deferred(module=module, device=torch.device("cpu"))
    with torch.autocast("cpu", dtype=torch.float16):
        online(rows(1))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        module(rows(1))
        actual = online.tune_pending()

    assert actual == 1


class RunsTheModuleThenFailsBackend(SleepBackend):
    def _build(self, module, graph_spec, data, cache_dir):
        ((args, kwargs),) = data
        module(*args, **kwargs)
        raise RuntimeError("build failed")


def test_shape_that_no_backend_runs_inside_another_autocast_leaves_the_module_callable_in_it():
    module = torch.nn.Linear(2, 2)
    online = deferred(sleep_strategy([RunsTheModuleThenFailsBackend()]), module=module, device=torch.device("cpu"))
    with torch.autocast("cpu", dtype=torch.float16):
        online(rows(1))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        online.tune_pending()
        actual = module(rows(1)).dtype

    assert actual == torch.bfloat16


def test_deferred_module_with_a_sparse_buffer_is_tuned_and_not_published(tmp_path):
    module = doubling()
    module.register_buffer("mask", torch.eye(2).to_sparse())
    online = OnlineTunedModule(module, "sparse", strategy=sleep_strategy(), tune_on_call=False)
    online(torch.tensor([[1.0, 3.0]]))

    online.tune_pending()

    published = list(tmp_path.glob("sparse/*/*/selected_backend.txt"))
    assert ([type(backend) for backend in online.backends.values()], published) == ([SleepBackend], [])


def test_deferred_call_inside_untuned_is_not_kept():
    online = deferred()

    with online.untuned():
        online(rows(1))

    assert online.pending_shapes == 0


class RecordsItsStreamBackend(SleepBackend):
    def _build(self, module, graph_spec, data, cache_dir):
        self.stream = torch.accelerator.current_stream(torch.device("xpu"))
        return super()._build(module, graph_spec, data, cache_dir)


@requires_xpu
def test_tune_pending_builds_on_the_stream_of_the_first_call():
    online = deferred(sleep_strategy([RecordsItsStreamBackend()]), module=doubling().to("xpu"))
    side = torch.Stream(device=torch.device("xpu"))
    with side:
        online(torch.ones(1, 2, device="xpu"))

    online.tune_pending()

    (backend,) = online.backends.values()
    assert backend.stream == side
