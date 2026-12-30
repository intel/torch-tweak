# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for OnlineTunedModule."""

import copy
import enum
import errno
import functools
import gc
import logging
import os
import shutil
import sys
import threading
import time
import weakref
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch._dynamo.testing

from tests.toy_backends import (
    LEVEL_ZERO_OUT_OF_DEVICE_MEMORY,
    BuildFailsBackend,
    DeviceFailsBackend,
    FastBackend,
    OffloadingBackend,
    OffsetBackend,
    SleepBackend,
    SnapshotBackend,
    UnavailableBackend,
)
from tests.utilities.helpers import requires_leo, requires_xpu
from torch_tweak.global_context import BATCH_SIZE_KEY, global_context
from torch_tweak.torch import (
    DeviceFailedError,
    FirstWinsStrategy,
    HighestThroughputStrategy,
    NoCorrectBackendError,
    OneBackendStrategy,
    OnlineTunedModule,
)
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
from torch_tweak.torch.config import torch_tweak_published_cache_max_bytes
from torch_tweak.torch.module import online_tuned_module
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.module.tensor_spec import TensorSpec
from torch_tweak.torch.utils.compile import RecompileLimitError


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_CACHE_DIR", str(tmp_path))


class CountingStrategy(HighestThroughputStrategy):
    """Counts how many times it tunes."""

    def __init__(self, backends, **kwargs):
        super().__init__(backends=backends, **kwargs)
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


def test_borrowed_module_strategy_uses_min_speedup():
    strategy = online_tuned_module.borrowed_module_strategy(torch.device("cpu"), min_speedup=1.04)

    assert "min speedup over eager: 1.04" in strategy.describe().splitlines()


def test_modules_with_different_min_speedup_tune_separately(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(online_tuned_module, "default_backends", lambda device: [SleepBackend(sleep_time=0.0)])
    monkeypatch.setattr(
        "torch_tweak.torch.tune_strategy.highest_throughput_strategy.calculate_highest_throughput_for_backend",
        lambda backend, *args: (1, 100.0, {1: 100.0}),
    )
    sample = torch.tensor([[1.0, 3.0]])

    OnlineTunedModule(doubling(), "doubling", min_speedup=1.01)(sample)
    OnlineTunedModule(doubling(), "doubling", min_speedup=1.04)(sample)

    assert caplog.text.count("Executing strategy") == 2
    assert len(list((tmp_path / "doubling").glob("*/*/selected_backend.txt"))) == 2


@pytest.mark.parametrize("min_speedup", [0.5, float("nan")])
def test_min_speedup_below_one_is_rejected(min_speedup):
    with pytest.raises(ValueError, match="min_speedup must be at least 1"):
        OnlineTunedModule(doubling(), "doubling", min_speedup=min_speedup)


@pytest.mark.parametrize("min_speedup", [1.01, 1.04])
def test_min_speedup_with_a_strategy_is_rejected(min_speedup):
    with pytest.raises(ValueError, match="not both"):
        OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(), min_speedup=min_speedup)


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


class FailsToDeactivateWeightCopyBackend(FastWeightCopyBackend):
    """Fails to deactivate after `deactivation_fails` is set, leaving its resources active."""

    deactivation_fails = False

    def _deactivate(self):
        if self.deactivation_fails:
            raise RuntimeError("deactivation failed")


class FailsToActivateTwiceWeightCopyBackend(FastWeightCopyBackend):
    """Fails its next two activations, as a backend that no longer fits next to another one."""

    fails = 0

    def _activate(self):
        if self.fails:
            self.fails -= 1
            raise RuntimeError("activation failed")


class StaysActiveWeightCopyBackend(FastWeightCopyBackend):
    """Stays active on its first deactivation, and raises on any later one."""

    deactivation_tried = False

    def deactivate(self):
        if self.deactivation_tried:
            raise RuntimeError("deactivation failed")
        self.deactivation_tried = True


class FailsToBuildLater:
    """Fails to build once `fails` is set."""

    fails = False

    def _build(self, module, graph_spec, data, cache_dir):
        if self.fails:
            raise RuntimeError("build failed")
        return super()._build(module, graph_spec, data, cache_dir)


class BuildFailsLaterBackend(FailsToBuildLater, SleepBackend):
    pass


class WeightCopyBuildFailsLaterBackend(FailsToBuildLater, FastWeightCopyBackend):
    def key(self) -> str:
        return "WeightCopyBuildFailsLaterBackend"


def stub_weight_copy_wins(monkeypatch):
    """Makes weight-copy backends measure faster than plain backends, without timing them."""
    throughputs = {
        FastWeightCopyBackend: 100.0,
        FailsToDeactivateWeightCopyBackend: 100.0,
        FailsToActivateTwiceWeightCopyBackend: 100.0,
        StaysActiveWeightCopyBackend: 100.0,
        WeightCopyBuildFailsLaterBackend: 100.0,
    }

    def calculate(backend, *args):
        throughput = throughputs.get(type(backend), 1.0)
        return 1, throughput, {1: throughput}

    monkeypatch.setattr(
        "torch_tweak.torch.tune_strategy.highest_throughput_strategy.calculate_highest_throughput_for_backend",
        calculate,
    )


def test_default_strategy_selects_a_weight_copy_for_one_shape(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling")

    online(rows(1))
    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def test_default_strategy_selects_weight_copies_up_to_their_limit(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling", max_active_weight_copies=2)

    online(rows(1))
    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "FastWeightCopyBackend"]


def test_default_strategy_selects_a_plain_backend_for_a_pending_shape_past_the_limit(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling", tune_on_call=False)

    online(rows(1))
    online(rows(2))
    online.tune_pending()

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def test_switching_shapes_keeps_the_weight_copy_of_the_default_strategy_active(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling")
    online(rows(1))
    online(rows(2))
    online(rows(1))

    online(rows(2))

    assert [backend.is_active for backend in online.backends.values()] == [True, True]


def test_default_strategy_selects_a_weight_copy_again_after_reset(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling")
    online(rows(1))
    online.reset()

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend"]


def test_dropped_weight_copy_frees_its_place_in_the_limit(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module,
        "default_backends",
        lambda device: [FailsToActivateTwiceWeightCopyBackend(), SleepBackend()],
    )
    online = OnlineTunedModule(doubling(), "doubling")
    online(rows(1))
    online(rows(2))
    first, _ = online.backends.values()
    first.fails = 2

    online(rows(1))
    online(rows(3))

    assert [backend.holds_weight_copy for backend in online.backends.values()] == [False, True]


def test_shape_past_the_weight_copy_limit_is_logged_without_the_copy_backends(monkeypatch, caplog):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(doubling(), "doubling")
    caplog.set_level(logging.INFO)

    online(rows(1))
    online(rows(2))

    assert "meets a new shape without the backends that hold a weight copy" in caplog.text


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
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    OnlineTunedModule(doubling(), "doubling")(rows(2))
    online = OnlineTunedModule(doubling(), "doubling")
    online(rows(1))

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def weight_copy_online(monkeypatch, **limits) -> OnlineTunedModule:
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    return OnlineTunedModule(doubling(), "doubling", **limits)


def moving_clock(monkeypatch) -> SimpleNamespace:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(online_tuned_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


def appends_to_collected_outputs(outputs):
    class AppendsToCollectedOutputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = doubling()

        def forward(self, x):
            outputs["hidden_states"].append(x)
            return self.linear(x)

    return AppendsToCollectedOutputs()


def test_new_shape_reclaims_the_weight_copy_of_a_shape_outside_both_windows(monkeypatch):
    clock = moving_clock(monkeypatch)
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=100.0)
    online(rows(1))
    online(rows(2))
    clock.now = 100.0

    online(rows(3))

    assert [backend.key() for backend in online.backends.values()] == ["SleepBackend", "FastWeightCopyBackend"]


def test_weight_copy_holder_stays_within_its_time_window(monkeypatch):
    clock = moving_clock(monkeypatch)
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=1, weight_copy_idle_seconds=100.0)
    online(rows(1))
    online(rows(2))
    clock.now = 99.0

    online(rows(3))

    assert [backend.holds_weight_copy for backend in online.backends.values()] == [True, False, False]


def test_weight_copy_holder_stays_within_its_recent_call_window(monkeypatch):
    clock = moving_clock(monkeypatch)
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=10, weight_copy_idle_seconds=0.0)
    online(rows(1))
    clock.now = 1000.0
    online(rows(2))
    online(rows(3))

    assert [backend.holds_weight_copy for backend in online.backends.values()] == [True, False, False]


def test_an_idle_weight_copy_holder_called_again_keeps_its_place(monkeypatch):
    clock = moving_clock(monkeypatch)
    online = weight_copy_online(
        monkeypatch,
        max_active_weight_copies=2,
        weight_copy_idle_calls=1,
        weight_copy_idle_seconds=100.0,
    )
    online(rows(1))
    clock.now = 100.0
    online(rows(2))
    online(rows(1))

    online(rows(3))

    assert [backend.holds_weight_copy for backend in online.backends.values()] == [True, True, False]


def test_shape_that_missed_the_weight_copy_keeps_its_backend_when_deactivation_fails(monkeypatch):
    clock = moving_clock(monkeypatch)
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module,
        "default_backends",
        lambda device: [FailsToDeactivateWeightCopyBackend(), SleepBackend()],
    )
    online = OnlineTunedModule(doubling(), "doubling", weight_copy_idle_calls=1, weight_copy_idle_seconds=100.0)
    online(rows(1))
    online(rows(2))
    clock.now = 100.0
    online(rows(1))
    next(iter(online.backends.values())).deactivation_fails = True
    clock.now = 200.0

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def test_shape_that_missed_the_weight_copy_tunes_again_when_a_place_frees(monkeypatch):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend"]


def test_shape_that_missed_the_weight_copy_does_not_tune_again_inside_untuned(monkeypatch):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))

    with online.untuned():
        online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def test_pending_shape_reclaims_the_weight_copy_of_a_shape_outside_both_windows(monkeypatch):
    online = weight_copy_online(
        monkeypatch,
        tune_on_call=False,
        weight_copy_idle_calls=2,
        weight_copy_idle_seconds=0.0,
    )
    online(rows(1))
    online.tune_pending()
    online(rows(2))
    online(rows(3))

    online.tune_pending()

    assert [backend.holds_weight_copy for backend in online.backends.values()] == [True, False]


def test_tune_pending_does_not_reclaim_a_shape_it_tuned_in_the_same_run(monkeypatch):
    online = weight_copy_online(
        monkeypatch,
        tune_on_call=False,
        weight_copy_idle_calls=1,
        weight_copy_idle_seconds=0.0,
    )
    online(rows(1))
    online(rows(2))
    online(rows(3))

    tuned = online.tune_pending()

    assert (tuned, [backend.key() for backend in online.backends.values()]) == (
        3,
        ["FastWeightCopyBackend", "SleepBackend", "SleepBackend"],
    )


def test_reclaims_remove_the_graph_directories_of_dropped_shapes(monkeypatch, tmp_path):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=1, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    online(rows(3))

    assert sorted(path.name for path in (tmp_path / "doubling").glob("private-*/*") if path.name != ".lock") == ["2"]


def test_retune_removes_the_graph_directory_of_the_replaced_backend(monkeypatch, tmp_path):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))

    online(rows(2))

    assert sorted(path.name for path in (tmp_path / "doubling").glob("private-*/*") if path.name != ".lock") == ["2"]


def test_shape_that_missed_the_weight_copy_keeps_its_backend_when_the_input_copy_runs_out_of_memory(
    monkeypatch, mocker
):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    mocker.patch.object(
        online_tuned_module,
        "deepcopy",
        side_effect=[torch.OutOfMemoryError("first"), torch.OutOfMemoryError("again")],
    )

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def test_shape_that_missed_the_weight_copy_keeps_its_backend_when_retuning_finds_no_backend(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module,
        "default_backends",
        lambda device: [WeightCopyBuildFailsLaterBackend(), BuildFailsLaterBackend()],
    )
    online = OnlineTunedModule(doubling(), "doubling", weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    monkeypatch.setattr(WeightCopyBuildFailsLaterBackend, "fails", True)
    monkeypatch.setattr(BuildFailsLaterBackend, "fails", True)

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == [
        "WeightCopyBuildFailsLaterBackend",
        "BuildFailsLaterBackend",
    ]


def test_shape_that_missed_the_weight_copy_keeps_its_backend_when_collected_outputs_reject_the_retune(monkeypatch):
    outputs = {"hidden_states": []}
    module = appends_to_collected_outputs(outputs)
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module, "default_backends", lambda device: [FastWeightCopyBackend(), SleepBackend()]
    )
    online = OnlineTunedModule(module, "doubling", weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    monkeypatch.delitem(sys.modules, "transformers.utils.output_capturing", raising=False)
    online(rows(1))
    online(rows(2))
    monkeypatch.setitem(
        sys.modules,
        "transformers.utils.output_capturing",
        SimpleNamespace(_active_collector=SimpleNamespace(get=lambda: outputs)),
    )

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


def test_new_shape_that_adds_to_collected_outputs_runs_without_a_backend(monkeypatch):
    outputs = {"hidden_states": []}
    monkeypatch.setitem(
        sys.modules,
        "transformers.utils.output_capturing",
        SimpleNamespace(_active_collector=SimpleNamespace(get=lambda: outputs)),
    )
    online = OnlineTunedModule(
        appends_to_collected_outputs(outputs), "doubling", strategy=sleep_strategy(), weight_copy_idle_calls=2
    )

    online(rows(1))

    assert online.backends == {}


def test_shape_that_missed_the_weight_copy_does_not_retry_after_a_failed_retune(monkeypatch, caplog):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module,
        "default_backends",
        lambda device: [WeightCopyBuildFailsLaterBackend(), BuildFailsLaterBackend()],
    )
    online = OnlineTunedModule(doubling(), "doubling", weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    monkeypatch.setattr(WeightCopyBuildFailsLaterBackend, "fails", True)
    monkeypatch.setattr(BuildFailsLaterBackend, "fails", True)
    caplog.set_level(logging.WARNING)

    online(rows(2))
    online(rows(2))

    assert caplog.text.count("Every backend failed for doubling. This shape keeps its previous backend.") == 1


def test_shape_that_missed_the_weight_copy_does_not_retry_after_the_input_copy_fails(monkeypatch, mocker):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    copy = mocker.patch.object(online_tuned_module, "deepcopy", side_effect=torch.OutOfMemoryError("out of memory"))

    online(rows(2))
    online(rows(2))

    assert copy.call_count == 2


def test_shape_that_missed_the_weight_copy_keeps_its_backend_when_retuning_raises(monkeypatch, caplog):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    caplog.set_level(logging.WARNING)

    with monkeypatch.context() as patch:
        patch.setattr(online_tuned_module, "secure_mkdir", full_disk)
        online(rows(2))
        actual = online(rows(2))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 2.0], [2.0, 2.0]]))
    assert caplog.text.count("Tuning another backend failed for doubling. This shape keeps its previous backend.") == 1


def test_retune_keeps_the_published_record_of_the_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(online_tuned_module, "PUBLISHED_MARKER_TOUCH_INTERVAL_SECONDS", 0)
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    before = set((tmp_path / "doubling").glob("*/*/selected_backend.txt"))

    online(rows(2))
    (selected,) = set((tmp_path / "doubling").glob("*/*/selected_backend.txt")) - before
    os.utime(selected, ns=(1_000_000_000, 1_000_000_000))

    online(rows(2))

    assert selected.stat().st_mtime_ns != 1_000_000_000


def test_new_shape_reclaims_the_least_recently_called_idle_weight_copy(monkeypatch):
    clock = moving_clock(monkeypatch)
    online = weight_copy_online(
        monkeypatch,
        max_active_weight_copies=2,
        weight_copy_idle_calls=1,
        weight_copy_idle_seconds=100.0,
    )
    online(rows(1))
    clock.now = 100.0
    online(rows(2))
    _, second = online.backends.values()
    clock.now = 200.0

    online(rows(3))

    assert list(online.backends.values())[0] is second


def test_reclaim_logs_a_graph_directory_it_cannot_remove(monkeypatch, tmp_path, caplog):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=2, weight_copy_idle_seconds=0.0)
    online(rows(1))
    online(rows(2))
    (private,) = (tmp_path / "doubling").glob("private-*")
    graph_dir = private / "0"
    monkeypatch.setattr(online_tuned_module.shutil, "rmtree", refusing_rmtree)
    caplog.set_level(logging.WARNING)

    online(rows(3))

    assert f"Cannot remove the graph directory {graph_dir}" in caplog.messages


def test_new_shape_does_not_reclaim_an_idle_weight_copy_that_stays_active(monkeypatch):
    stub_weight_copy_wins(monkeypatch)
    monkeypatch.setattr(
        online_tuned_module,
        "default_backends",
        lambda device: [StaysActiveWeightCopyBackend(), SleepBackend()],
    )
    online = OnlineTunedModule(doubling(), "doubling", weight_copy_idle_calls=1, weight_copy_idle_seconds=0.0)
    online(rows(1))
    next(iter(online.backends.values())).deactivation_tried = False

    online(rows(2))

    assert [(backend.key(), backend.is_active) for backend in online.backends.values()] == [
        ("FastWeightCopyBackend", True),
        ("SleepBackend", True),
    ]


def test_idle_weight_copy_holder_stays_when_the_new_shape_selects_a_plain_backend(monkeypatch):
    online = weight_copy_online(monkeypatch, weight_copy_idle_calls=1, weight_copy_idle_seconds=0.0)

    def calculate(backend, name, graph_spec, data, profiling_config):
        rows_count = graph_spec.input_spec.tensor_specs[0].shape[0]
        throughputs = {
            (True, 1): 100.0,
            (True, 2): 1.0,
            (False, 1): 10.0,
            (False, 2): 10.0,
        }
        throughput = throughputs[backend.holds_weight_copy, rows_count]
        return 1, throughput, {1: throughput}

    monkeypatch.setattr(
        "torch_tweak.torch.tune_strategy.highest_throughput_strategy.calculate_highest_throughput_for_backend",
        calculate,
    )
    online(rows(1))

    online(rows(2))

    assert [backend.key() for backend in online.backends.values()] == ["FastWeightCopyBackend", "SleepBackend"]


class RecordsActiveBackends(torch.nn.Module):
    """Doubles its input and records which backends of `online` are active during each call.

    `records` is a deque, since the key of a published selection covers the items of a list attribute.
    """

    def __init__(self):
        super().__init__()
        self.layer = doubling()
        self.online = None
        self.records = deque()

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


def recording_online() -> tuple[RecordsActiveBackends, OnlineTunedModule]:
    module = RecordsActiveBackends()
    online = OnlineTunedModule(module, "records", strategy=recording_strategy())
    module.online = online
    return module, online


def test_new_shape_is_run_and_tuned_with_every_backend_inactive():
    module, online = recording_online()
    online(rows(1))
    online(rows(2))
    online(rows(1))
    module.records.clear()

    online(rows(3))

    assert set(module.records) == {(False, False)}


def test_new_shape_is_run_and_restored_with_every_backend_inactive():
    recording_online()[1](rows(1))
    recording_online()[1](rows(2))
    module, online = recording_online()
    online(rows(1))
    module.records.clear()

    online(rows(2))

    # One record from the module call and one from the restoring build. Tuning would add the profiling calls.
    assert list(module.records) == [(False,), (False,)]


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


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"weight_copy_idle_calls": -1}, "weight_copy_idle_calls must be at least 0, got -1"),
        (
            {"weight_copy_idle_seconds": -1.0},
            "weight_copy_idle_seconds must be finite and at least 0, got -1.0",
        ),
        (
            {"weight_copy_idle_seconds": float("inf")},
            "weight_copy_idle_seconds must be finite and at least 0, got inf",
        ),
        (
            {"weight_copy_idle_seconds": float("nan")},
            "weight_copy_idle_seconds must be finite and at least 0, got nan",
        ),
    ],
)
def test_invalid_weight_copy_idle_windows_are_rejected(limits, message):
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


class Scaled(torch.nn.Module):
    """Reads settings that `state_dict()` and `repr()` leave out."""

    def __init__(self, scale=2.0, offset=0.0, shift=0.0, powers=(1,), training=False):
        super().__init__()
        self.linear = doubling()
        self.scale = scale
        self.powers = powers
        self.shift = torch.tensor(shift)
        self.register_buffer("offset", torch.tensor(offset), persistent=False)
        self.train(training)

    def forward(self, x):
        y = self.linear(x) * self.scale + self.offset + self.shift
        return sum(y**power for power in self.powers)


@pytest.mark.parametrize(
    "other",
    [
        {"scale": 3.0},
        {"offset": 1.0},
        {"shift": 1.0},
        {"powers": (1, 2)},
        {"training": True},
    ],
    ids=["plain-attribute", "non-persistent-buffer", "tensor-attribute", "tuple-attribute", "training-mode"],
)
def test_a_later_module_with_another_setting_tunes_again(other):
    OnlineTunedModule(Scaled(), "scaled", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()

    OnlineTunedModule(Scaled(**other), "scaled", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_a_later_module_with_a_none_buffer_tunes_apart_from_one_without_it():
    OnlineTunedModule(Scaled(), "scaled", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    later = Scaled()
    later.register_buffer("optional", None)
    strategy = sleep_strategy()

    OnlineTunedModule(later, "scaled", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_a_later_module_with_a_numpy_scalar_instead_of_a_float_tunes_again_under_legacy_printing():
    first, later = Scaled(), Scaled()
    first.scale, later.scale = 0.5, np.float32(0.5)
    strategy = sleep_strategy()

    with np.printoptions(legacy="1.25"):
        OnlineTunedModule(first, "scaled", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
        OnlineTunedModule(later, "scaled", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_a_later_module_that_shares_its_blocks_in_another_order_tunes_again():
    first, second = Scaled(scale=2.0), Scaled(scale=3.0)
    OnlineTunedModule(torch.nn.Sequential(first, second, first, second), "blocks", strategy=sleep_strategy())(
        torch.tensor([[1.0, 3.0]])
    )
    first, second = Scaled(scale=2.0), Scaled(scale=3.0)
    strategy = sleep_strategy()

    OnlineTunedModule(torch.nn.Sequential(first, second, second, first), "blocks", strategy=strategy)(
        torch.tensor([[1.0, 3.0]])
    )

    assert strategy.tune_calls == 1


class Counting(Scaled):
    """Counts its calls in `forward`."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return super().forward(x)


def test_a_later_module_that_counts_its_calls_restores_the_selection():
    OnlineTunedModule(Counting(), "counting", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()
    later = OnlineTunedModule(Counting(), "counting", strategy=strategy)

    later(torch.tensor([[5.0, 7.0]]))

    assert strategy.tune_calls == 0


class Windowed(torch.nn.Module):
    """Converts its window to the dtype of the input on the first call."""

    def __init__(self, value):
        super().__init__()
        self.window = torch.full((2,), value, dtype=torch.float64)

    def forward(self, x):
        self.window = self.window.to(x.dtype)
        return x * self.window


class Calibrating(torch.nn.Module):
    """Sets its scale from the first input."""

    def __init__(self):
        super().__init__()
        self.scale = None

    def forward(self, x):
        if self.scale is None:
            self.scale = x.abs().max().item()
        return x / self.scale


def test_a_later_module_that_calibrates_on_another_first_input_tunes_again():
    OnlineTunedModule(Calibrating(), "calibrating", strategy=sleep_strategy(), device=torch.device("cpu"))(
        torch.tensor([[1.0, 1.0]])
    )
    strategy = sleep_strategy()

    OnlineTunedModule(Calibrating(), "calibrating", strategy=strategy, device=torch.device("cpu"))(
        torch.tensor([[2.0, 2.0]])
    )

    assert strategy.tune_calls == 1


class CalibratingEachShape(torch.nn.Module):
    """Sets a scale for each shape from the first input of that shape."""

    def __init__(self):
        super().__init__()
        self.scales = {}

    def forward(self, x):
        scale = self.scales.setdefault(str(tuple(x.shape)), x.abs().max().item())
        return x / scale


def test_a_later_module_that_calibrates_a_later_shape_on_another_input_tunes_that_shape_again():
    first = OnlineTunedModule(
        CalibratingEachShape(), "calibrating", strategy=sleep_strategy(), device=torch.device("cpu")
    )
    first(torch.ones(1, 2))
    first(torch.full((2, 2), 2.0))
    strategy = sleep_strategy()
    later = OnlineTunedModule(CalibratingEachShape(), "calibrating", strategy=strategy, device=torch.device("cpu"))
    later(torch.ones(1, 2))

    later(torch.full((2, 2), 8.0))

    assert strategy.tune_calls == 1


def test_a_later_module_with_another_value_of_a_setting_that_forward_converts_tunes_again():
    OnlineTunedModule(Windowed(1.0), "windowed", strategy=sleep_strategy(), device=torch.device("cpu"))(
        torch.tensor([[1.0, 3.0]])
    )
    strategy = sleep_strategy()

    OnlineTunedModule(Windowed(2.0), "windowed", strategy=strategy, device=torch.device("cpu"))(
        torch.tensor([[1.0, 3.0]])
    )

    assert strategy.tune_calls == 1


def test_a_later_module_compiled_with_torch_compile_restores_the_selection():
    OnlineTunedModule(torch.compile(Scaled()), "compiled", strategy=sleep_strategy(), device=torch.device("cpu"))(
        torch.tensor([[1.0, 3.0]])
    )
    strategy = sleep_strategy()

    OnlineTunedModule(torch.compile(Scaled()), "compiled", strategy=strategy, device=torch.device("cpu"))(
        torch.tensor([[1.0, 3.0]])
    )

    assert strategy.tune_calls == 0


def test_call_after_reset_restores_the_selection_of_torch_inductor():
    strategy = sleep_strategy(backends=[TorchInductorBackend()])
    online = OnlineTunedModule(Scaled(), "scaled", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    online.reset()
    online(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_a_later_module_that_assigns_its_settings_in_another_order_restores_the_selection():
    first = Scaled()
    first.a, first.b = 1, 2
    OnlineTunedModule(first, "scaled", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    later = Scaled()
    later.b, later.a = 2, 1
    strategy = sleep_strategy()

    OnlineTunedModule(later, "scaled", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 0


class _Mode(enum.Enum):
    SUM = "sum"
    MEAN = "mean"


class _FrozenDict(OrderedDict):
    """Stands for the diffusers `FrozenDict` that holds the config of a model."""


class _Config:
    """Keeps its entries in `vars()`, as a transformers config does."""

    def __init__(self, **entries):
        self.__dict__.update(entries)


class PreTrainedConfig(_Config):
    """Stands for the base class of the transformers configs."""


class _TransformersConfig(PreTrainedConfig):
    pass


class GenerationConfig(_Config):
    """Stands for the generation config of transformers."""


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"items": [1]}, {"items": [2]}),
        ({"gain": 1 + 1j}, {"gain": 1 - 1j}),
        ({"precision": torch.float16}, {"precision": torch.bfloat16}),
        ({"calibration": np.float32(1)}, {"calibration": np.float32(2)}),
        ({"table": np.arange(3)}, {"table": np.arange(1, 4)}),
        ({"config": {"scale": 1.0}}, {"config": {"scale": 2.0}}),
        ({"scales": OrderedDict(default=1.0)}, {"scales": OrderedDict(default=2.0)}),
        ({"scales": {"default": torch.tensor(1.0)}}, {"scales": {"default": torch.tensor(2.0)}}),
        ({"mode": _Mode.SUM}, {"mode": _Mode.MEAN}),
        (
            {"_internal_dict": _FrozenDict(center_input_sample=False, table=np.arange(3))},
            {"_internal_dict": _FrozenDict(center_input_sample=True, table=np.arange(3))},
        ),
        (
            {"config": _TransformersConfig(output_attentions=False)},
            {"config": _TransformersConfig(output_attentions=True)},
        ),
        (
            {"config": _TransformersConfig(activation=torch.relu, hidden_size=8)},
            {"config": _TransformersConfig(activation=torch.relu, hidden_size=16)},
        ),
        ({"generation_config": GenerationConfig(max_length=8)}, {"generation_config": GenerationConfig(max_length=16)}),
    ],
    ids=[
        "list",
        "complex",
        "dtype",
        "numpy-scalar",
        "numpy-array",
        "dict",
        "dict-subclass",
        "dict-of-a-tensor",
        "enum",
        "diffusers-config",
        "transformers-config",
        "transformers-config-with-a-callable",
        "generation-config",
    ],
)
def test_a_later_module_with_other_attribute_values_tunes_again(first, second):
    def scaled(attributes):
        module = Scaled()
        for name, value in attributes.items():
            setattr(module, name, value)
        return module

    OnlineTunedModule(scaled(first), "scaled", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()

    OnlineTunedModule(scaled(second), "scaled", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


class _ListWithAddress(list):
    __repr__ = object.__repr__


def _list_that_contains_itself():
    cycle = [1.0]
    cycle.append(cycle)
    return cycle


@pytest.mark.parametrize(
    "helper",
    [
        object,
        lambda: torch.relu,
        lambda: functools.partial(torch.mul, 2),
        lambda: {"a", "b"},
        lambda: logging.getLogger("tests.scaled"),
        lambda: Path("models/unet"),
        lambda: _ListWithAddress([1.0]),
        lambda: {"helper": object()},
        _list_that_contains_itself,
        lambda: torch.eye(2).to_sparse(),
        lambda: np.ones(2, dtype=np.longdouble),
    ],
    ids=[
        "object",
        "callable",
        "partial",
        "set",
        "logger",
        "path",
        "list-subclass-with-an-address",
        "dict-of-an-object",
        "list-that-contains-itself",
        "sparse-tensor",
        "longdouble-array",
    ],
)
def test_a_later_module_with_the_same_settings_and_another_object_attribute_restores_the_selection(helper):
    first, later = Scaled(), Scaled()
    first.helper, later.helper = helper(), helper()
    OnlineTunedModule(first, "scaled", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy()

    OnlineTunedModule(later, "scaled", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 0


def test_a_later_module_with_a_config_from_another_directory_restores_the_selection():
    first = Scaled()
    first.name_or_path = "hub/unet"
    first._internal_dict = _FrozenDict(
        _name_or_path="hub/unet", _use_default_values=["a", "b"], block_out_channels=(320, 640)
    )
    first.config = _TransformersConfig(_name_or_path="hub/unet", hidden_size=8)
    first.generation_config = GenerationConfig(_original_object_hash=1, max_length=8)
    OnlineTunedModule(first, "scaled", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    later = Scaled()
    later.name_or_path = "/models/unet"
    later._internal_dict = _FrozenDict(
        _name_or_path="/models/unet", _use_default_values=["b", "a"], block_out_channels=[320, 640]
    )
    later.config = _TransformersConfig(_name_or_path="/models/unet", hidden_size=8)
    later.generation_config = GenerationConfig(_original_object_hash=2, max_length=8)
    strategy = sleep_strategy()

    OnlineTunedModule(later, "scaled", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 0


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


def test_device_failure_in_tuning_reaches_the_caller():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(backends=[DeviceFailsBackend()]))

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0]]))


def test_shape_whose_tuning_failed_on_the_device_runs_the_module():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(backends=[DeviceFailsBackend()]))
    with pytest.raises(DeviceFailedError):
        online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


class HashFailsOnTheDevice:
    def __hash__(self):
        raise TypeError("Cannot hash") from RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


def test_device_failure_while_keying_the_inputs_reaches_the_caller():
    online = OnlineTunedModule(WithOption(), "option", strategy=sleep_strategy(), device=torch.device("cpu"))

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([1.0, 3.0]), option=HashFailsOnTheDevice())


def out_of_device_memory(*args, **kwargs):
    raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


@pytest.mark.parametrize("fingerprint", ["_weights_key", "_settings"])
def test_device_failure_while_fingerprinting_reaches_the_caller(monkeypatch, fingerprint):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    monkeypatch.setattr(online_tuned_module, fingerprint, out_of_device_memory)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0]]))

    assert online.backends == {}


class FailsOnTheDeviceFromTheSecondCall(torch.nn.Linear):
    calls = 0

    def forward(self, x):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return super().forward(x)


def test_device_failure_in_the_reference_outputs_reaches_the_caller():
    strategy = sleep_strategy()
    strategy.enable_correctness_check(True)
    online = OnlineTunedModule(FailsOnTheDeviceFromTheSecondCall(2, 2, bias=False), "fails", strategy=strategy)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0]]))


class FailsOnTheDeviceOnceSet(torch.nn.Linear):
    fails = False

    def forward(self, x):
        if self.fails:
            raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return super().forward(x)


def test_device_failure_in_the_module_reaches_the_caller():
    module = FailsOnTheDeviceOnceSet(2, 2, bias=False)
    online = OnlineTunedModule(module, "fails", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    module.fails = True

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))


def test_device_failure_in_a_tuned_backend_reaches_the_caller():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    (backend,) = online.backends.values()
    backend.infer = out_of_device_memory

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[4.0, 5.0]]))


class TuneRaisesNoCorrectBackendStrategy(HighestThroughputStrategy):
    def tune(self, module, name, graph_spec, data, device, cache_dir):
        raise NoCorrectBackendError("No backend") from RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


def test_device_failure_behind_no_correct_backend_reaches_the_caller():
    online = OnlineTunedModule(doubling(), "doubling", strategy=TuneRaisesNoCorrectBackendStrategy())

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0]]))


def test_device_failure_while_copying_the_inputs_reaches_the_caller(monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    monkeypatch.setattr(online_tuned_module, "deepcopy", out_of_device_memory)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0]]))


def test_shape_whose_inputs_failed_to_copy_on_the_device_runs_the_module(monkeypatch):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    monkeypatch.setattr(online_tuned_module, "deepcopy", out_of_device_memory)
    with pytest.raises(DeviceFailedError):
        online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


class ActivationFailsOnTheDeviceBackend(ActivationFailsBackend):
    def _activate(self):
        if self.fails:
            raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


def test_device_failure_in_the_activation_reaches_the_caller():
    strategy = sleep_strategy(backends=[ActivationFailsOnTheDeviceBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    first, _ = online.backends.values()
    first.fails = True

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[4.0, 5.0]]))


def test_shape_whose_activation_failed_on_the_device_runs_the_module(monkeypatch):
    strategy = sleep_strategy(backends=[ActivationFailsOnTheDeviceBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    monkeypatch.setattr(ActivationFailsOnTheDeviceBackend, "fails", True)
    with pytest.raises(DeviceFailedError):
        online(torch.tensor([[4.0, 5.0]]))

    actual = online(torch.tensor([[2.0, 1.0]]))

    torch.testing.assert_close(actual, torch.tensor([[4.0, 2.0]]))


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

    assert [path.name for path in (tmp_path / "doubling").glob("*/*") if path.name != ".lock"] == []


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
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    with online.untuned():
        online(torch.tensor([[4.0, 5.0]]))

    first, _ = online.backends.values()
    assert first.is_active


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

    assert sorted(path.name for path in (tmp_path / "doubling").glob("private-*/*") if path.name != ".lock") == ["1"]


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


@pytest.mark.skipif(online_tuned_module.fcntl is None, reason="fcntl locks are unavailable")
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


class FitsOnlyAloneBackend(SleepBackend):
    """Fails to activate while any of `neighbors` is active, as a backend that fits the device memory alone."""

    neighbors = ()
    activations = 0
    deactivation_fails = False

    def _activate(self):
        self.activations += 1
        if any(neighbor.is_active for neighbor in self.neighbors):
            raise RuntimeError("[GPU] out of GPU resources")

    def _deactivate(self):
        if self.deactivation_fails:
            raise RuntimeError("deactivation failed")


class WeightCopyFitsOnlyAloneBackend(FitsOnlyAloneBackend):
    holds_weight_copy = True


def crowded_second_shape(backend=None, **limits) -> OnlineTunedModule:
    """Tunes one, two and three rows, then calls one row. The backend of two rows fits only alone."""
    strategy = sleep_strategy([backend or FitsOnlyAloneBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy, **limits)
    online(rows(1))
    online(rows(2))
    online(rows(3))
    online(rows(1))
    one, two, three = online.backends.values()
    two.neighbors = [one, three]
    return online


def test_backend_that_fits_only_alone_activates_after_the_others_are_deactivated():
    online = crowded_second_shape()

    online(rows(2))

    assert [backend.is_active for backend in online.backends.values()] == [False, True, False]


def test_backend_next_to_one_that_fails_to_deactivate_is_not_activated_again():
    online = crowded_second_shape()
    _, two, three = online.backends.values()
    three.deactivation_fails = True
    two.activations = 0

    online(rows(2))

    assert two.activations == 1


def test_activation_that_passes_alone_names_the_limit_to_lower(caplog):
    online = crowded_second_shape()

    online(rows(2))

    assert "Lower max_active_shapes, now 4, when" in caplog.text


def unwritable_log(*args, **kwargs):
    raise OSError("No space left on device")


def test_failed_recovery_warning_keeps_the_active_shapes_limit(monkeypatch):
    online = crowded_second_shape(max_active_shapes=2)
    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left on device"):
        patch.setattr(online_tuned_module.logger, "warning", unwritable_log)
        online(rows(2))

    online(rows(1))
    online(rows(3))

    assert sum(backend.is_active for backend in online.backends.values()) == 2


def test_weight_copy_that_passes_alone_names_the_weight_copy_limit_to_lower(caplog):
    online = crowded_second_shape(WeightCopyFitsOnlyAloneBackend(), max_active_weight_copies=3)

    online(rows(2))

    assert "Lower max_active_shapes, now 4, or max_active_weight_copies, now 3," in caplog.text


def test_weight_copy_recovery_warns_after_a_recovery_without_copies(caplog):
    online = crowded_second_shape(max_active_weight_copies=3)
    online(rows(2))
    one, two, _ = online.backends.values()
    one.holds_weight_copy = two.holds_weight_copy = True
    one.neighbors = [two]

    online(rows(1))

    assert "or max_active_weight_copies, now 3," in caplog.text


def test_activation_that_passes_alone_warns_once(caplog):
    online = crowded_second_shape()
    online(rows(2))
    online(rows(4))
    online(rows(1))
    online(rows(3))

    online(rows(2))

    assert caplog.text.count("passed after they were deactivated") == 1


class HoldsMemoryWhileFailingBackend(SleepBackend):
    """Fails its first activation once `fails` is set, while a local of the failing frame is alive."""

    fails = False
    memory = None

    def _activate(self):
        if self.fails:
            self.fails = False
            memory = torch.ones(1)
            self.memory = weakref.ref(memory)
            raise RuntimeError("out of memory")
        if self.memory is not None:
            self.memory_alive_on_retry = self.memory() is not None


def test_second_activation_runs_after_the_failed_one_released_its_frames():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy([HoldsMemoryWhileFailingBackend()]))
    online(rows(1))
    online(rows(2))
    one, _ = online.backends.values()
    one.fails = True

    online(rows(1))

    assert one.memory_alive_on_retry is False


def test_backend_that_fails_alone_is_not_activated_again():
    strategy = sleep_strategy([HoldsMemoryWhileFailingBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy, max_active_shapes=1)
    online(rows(1))
    online(rows(2))
    one, two = online.backends.values()
    one.fails = True

    online(rows(1))

    assert list(online.backends.values()) == [two]


class InfersOnlyAloneBackend(SleepBackend):
    """Fails to infer while any of `neighbors` is active, while a tensor of the failing frame is alive."""

    neighbors = ()
    error = torch.OutOfMemoryError
    inferences = 0
    memory = None
    deactivation_fails = False

    def _deactivate(self):
        if self.deactivation_fails:
            raise RuntimeError("deactivation failed")

    def _infer(self, *args, **kwargs):
        self.inferences += 1
        if any(neighbor.is_active for neighbor in self.neighbors):
            memory = torch.ones(1)
            self.memory = weakref.ref(memory)
            raise self.error("XPU out of memory")
        if self.memory is not None:
            self.memory_alive_on_retry = self.memory() is not None
        return super()._infer(*args, **kwargs)


def crowded_inference(**limits) -> OnlineTunedModule:
    """Tunes one and two rows. The inference of one row fits only without the backend of two rows."""
    strategy = sleep_strategy([InfersOnlyAloneBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy, **limits)
    online(rows(1))
    online(rows(2))
    one, two = online.backends.values()
    one.neighbors = [two]
    return online


def test_inference_that_fits_only_alone_returns_its_output():
    online = crowded_inference()

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_inference_that_passes_alone_names_the_limit_to_lower(caplog):
    online = crowded_inference()

    online(rows(1))

    assert "Inference failed next to 1 active backends" in caplog.text
    assert "Lower max_active_shapes, now 4, when" in caplog.text


def test_second_inference_runs_after_the_failed_one_released_its_tensors():
    online = crowded_inference()
    one, _ = online.backends.values()

    online(rows(1))

    assert one.memory_alive_on_retry is False


def test_inference_out_of_memory_alone_reaches_the_caller():
    online = crowded_inference(max_active_shapes=1)
    one, _ = online.backends.values()
    one.neighbors = [one]
    one.inferences = 0

    with pytest.raises(torch.OutOfMemoryError, match="XPU out of memory"):
        online(rows(1))

    assert one.inferences == 1


class InfersOnTheDeviceNextToOtherShapesBackend(InfersOnlyAloneBackend):
    def _infer(self, *args, **kwargs):
        if any(neighbor.is_active for neighbor in self.neighbors):
            self.inferences += 1
            raise torch.OutOfMemoryError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return super()._infer(*args, **kwargs)


def test_device_failure_in_an_inference_out_of_memory_reaches_the_caller():
    strategy = sleep_strategy([InfersOnTheDeviceNextToOtherShapesBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(rows(1))
    online(rows(2))
    one, two = online.backends.values()
    one.neighbors = [two]
    one.inferences = 0

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(rows(1))

    assert one.inferences == 1
    assert two.is_active is True


class FailsOnTheDeviceNextToOtherShapesAddsOneOnBuildOfThreeRowsBackend(InfersOnTheDeviceNextToOtherShapesBackend):
    """Adds one to its module's only weight when it builds three rows."""

    def _build(self, module, graph_spec, data, cache_dir):
        (args, _) = data[0]
        if args[0].shape[0] == 3:
            with torch.no_grad():
                module.weight.add_(1.0)
        return super()._build(module, graph_spec, data, cache_dir)


def test_shape_that_keeps_its_backend_after_a_device_failure_tunes_again_once_the_backend_is_dropped():
    strategy = sleep_strategy([FailsOnTheDeviceNextToOtherShapesAddsOneOnBuildOfThreeRowsBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(rows(1))
    online(rows(2))
    one, two = online.backends.values()
    one.neighbors = [two]
    with pytest.raises(DeviceFailedError):
        online(rows(1))
    one.neighbors = ()
    online(rows(3))

    online(rows(1))

    assert len(online.backends) == 2


def test_inference_next_to_one_that_fails_to_deactivate_is_not_run_again():
    online = crowded_inference()
    one, two = online.backends.values()
    two.deactivation_fails = True
    one.inferences = 0

    with pytest.raises(torch.OutOfMemoryError, match="XPU out of memory.*another backend stays active"):
        online(rows(1))

    assert one.inferences == 1


class AlwaysOOMBackend(SleepBackend):
    """Raises `torch.OutOfMemoryError` from every inference, and counts them."""

    error = torch.OutOfMemoryError
    inferences = 0

    def _infer(self, *args, **kwargs):
        self.inferences += 1
        raise self.error("XPU out of memory")


def test_inference_that_fails_twice_is_retried_once_and_the_shape_is_not_failed():
    online = OnlineTunedModule(doubling(), "doubling", strategy=unchecked_strategy(AlwaysOOMBackend()))
    online(rows(1))
    online(rows(2))
    one: AlwaysOOMBackend
    two: AlwaysOOMBackend
    one, two = online.backends.values()

    with pytest.raises(torch.OutOfMemoryError, match="XPU out of memory"):
        online(rows(1))

    assert two.is_active is False
    assert list(online.backends.values()) == [one, two]
    # One retry only, and the shape keeps its backend: the OOM is not swallowed into a `_failed` marker.
    assert one.inferences == 2


class FitsNextToOneBackendModule(torch.nn.Module):
    """Doubles its input. Runs out of memory while more than one of `backends` is active."""

    def __init__(self):
        super().__init__()
        self.linear = doubling()
        self.backends = ()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        if sum(backend.is_active for backend in self.backends) > 1:
            raise torch.OutOfMemoryError("XPU out of memory")
        return self.linear(x)


def crowded_shape_without_a_backend() -> tuple[FitsNextToOneBackendModule, OnlineTunedModule]:
    """Three rows have no backend. The module call works with one active backend, but runs out of memory with two."""
    module = FitsNextToOneBackendModule()
    online = OnlineTunedModule(module, "doubling", strategy=sleep_strategy([SmallInputBackend()]))
    online(rows(3))
    online(rows(1))
    online(rows(2))
    online(rows(1))
    module.backends = list(online.backends.values())
    return module, online


def test_shape_without_a_backend_that_fits_next_to_one_backend_returns_the_module_output():
    module, online = crowded_shape_without_a_backend()
    calls_before = module.calls

    actual = online(torch.tensor([[1.0, 3.0], [1.0, 3.0], [1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0], [2.0, 6.0], [2.0, 6.0]]))
    # The first run ran out of memory next to two active backends; the second computed the output.
    assert module.calls - calls_before == 2


def test_module_call_that_passes_alone_names_the_limit_to_lower(caplog):
    _, online = crowded_shape_without_a_backend()

    online(rows(3))

    assert "Running the module failed next to 2 active backends" in caplog.text


class FailsOnTheDeviceWhenCrowdedModule(FitsNextToOneBackendModule):
    def forward(self, x):
        self.calls += 1
        if sum(backend.is_active for backend in self.backends) > 1:
            raise torch.OutOfMemoryError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return self.linear(x)


def test_device_failure_in_a_module_out_of_memory_reaches_the_caller():
    module = FailsOnTheDeviceWhenCrowdedModule()
    online = OnlineTunedModule(module, "doubling", strategy=sleep_strategy([SmallInputBackend()]))
    online(rows(3))
    online(rows(1))
    online(rows(2))
    online(rows(1))
    module.backends = list(online.backends.values())
    calls_before = module.calls

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(rows(3))

    assert module.calls - calls_before == 1
    assert all(backend.is_active for backend in module.backends)


class OptionFitsOnlyAloneModule(torch.nn.Module):
    """Doubles its input. With an option, runs out of memory while any of `backends` is active."""

    def __init__(self):
        super().__init__()
        self.linear = doubling()
        self.backends = ()

    def forward(self, x, option=None):
        if option is not None and any(backend.is_active for backend in self.backends):
            raise torch.OutOfMemoryError("XPU out of memory")
        return self.linear(x)


@pytest.mark.parametrize("option", [np.zeros(1), threading.Lock()], ids=["unhashable", "uncopyable"])
def test_call_without_a_backend_for_its_option_that_fits_only_alone_returns_the_module_output(option):
    module = OptionFitsOnlyAloneModule()
    online = OnlineTunedModule(module, "doubling", strategy=sleep_strategy())
    online(rows(1))
    module.backends = list(online.backends.values())

    actual = online(torch.tensor([[1.0, 3.0]]), option=option)

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_new_shape_inside_untuned_that_runs_out_of_memory_keeps_the_active_backend():
    module = OptionFitsOnlyAloneModule()
    online = OnlineTunedModule(module, "doubling", strategy=sleep_strategy())
    online(rows(1))
    module.backends = list(online.backends.values())

    with online.untuned(), pytest.raises(torch.OutOfMemoryError):
        online(rows(2), option=0)

    assert [backend.is_active for backend in online.backends.values()] == [True]


def test_inference_error_other_than_out_of_memory_reaches_the_caller():
    online = crowded_inference()
    one, _ = online.backends.values()
    one.error = RuntimeError

    with pytest.raises(RuntimeError, match="XPU out of memory"):
        online(rows(1))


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


def test_device_failure_while_resetting_reaches_the_caller():
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    (backend,) = online.backends.values()
    backend.deactivate = out_of_device_memory

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online.reset()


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


@pytest.mark.skipif(online_tuned_module.fcntl is None, reason="fcntl locks are unavailable")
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


@pytest.mark.skipif(online_tuned_module.fcntl is None, reason="fcntl locks are unavailable")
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


@pytest.mark.skipif(online_tuned_module.fcntl is None, reason="fcntl locks are unavailable")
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


@pytest.mark.skipif(os.name == "nt", reason="Windows does not support POSIX directory permissions")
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


def test_a_later_module_with_another_min_speedup_tunes_again():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = CountingStrategy(backends=[SleepBackend()], min_speedup=1.05)
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)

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


def test_inference_without_a_published_selection_runs_the_backend():
    module = doubling()
    module.register_buffer("mask", torch.eye(2).to_sparse())
    online = OnlineTunedModule(module, "sparse", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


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


class RestoreFailsOnTheDeviceBackend(SleepBackend):
    """Restores what a `SleepBackend` published and fails its build on the device."""

    def key(self) -> str:
        return "SleepBackend"

    def _build(self, module, graph_spec, data, cache_dir):
        raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


def test_device_failure_in_a_restore_reaches_the_caller():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy(backends=[RestoreFailsOnTheDeviceBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0]]))


def test_device_failure_in_a_restore_keeps_the_published_selection(tmp_path):
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = sleep_strategy(backends=[RestoreFailsOnTheDeviceBackend()])
    with pytest.raises(DeviceFailedError):
        OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    published = list((tmp_path / "doubling").glob("*/*/selected_backend.txt"))

    assert len(published) == 1


class RestoredInferFailsOnTheDeviceBackend(DeviceFailsBackend):
    """Restores what a `SleepBackend` published and fails every inference on the device."""

    def key(self) -> str:
        return "SleepBackend"


def test_device_failure_in_the_check_of_a_restore_reaches_the_caller():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = CountingStrategy(backends=[RestoredInferFailsOnTheDeviceBackend()])
    strategy.enable_find_max_batch_size(False)
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online(torch.tensor([[1.0, 3.0]]))


def test_device_failure_in_the_check_of_a_restore_does_not_tune():
    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = CountingStrategy(backends=[RestoredInferFailsOnTheDeviceBackend()])
    strategy.enable_find_max_batch_size(False)
    with pytest.raises(DeviceFailedError):
        OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 0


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


class Scaling(torch.nn.Module):
    """Doubles, then multiplies by `factor` through `scale`, a callable that the model key leaves out."""

    def __init__(self, factor):
        super().__init__()
        self.linear = doubling()
        self.scale = lambda y: y * factor

    def forward(self, x):
        return self.scale(self.linear(x))


def ir_reusing_strategy() -> CountingStrategy:
    strategy = CountingStrategy(backends=[OpenVINOBackend(OpenVINOBackendConfig(offload_module=False, reuse_ir=True))])
    strategy.enable_find_max_batch_size(False)
    return strategy


def test_restored_ir_of_another_forward_is_not_served():
    OnlineTunedModule(Scaling(1.0), "scaling", strategy=ir_reusing_strategy())(torch.tensor([[1.0, 3.0]]))
    later = OnlineTunedModule(Scaling(3.0), "scaling", strategy=ir_reusing_strategy())
    later(torch.tensor([[1.0, 3.0]]))

    actual = later(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[24.0, 30.0]]))


class Clipping(torch.nn.Module):
    """Doubles, then clips at `clip`."""

    def __init__(self, clip):
        super().__init__()
        self.linear = doubling()
        self.clip = clip

    def forward(self, x):
        return self.linear(x).clamp(max=self.clip)


def test_a_later_module_with_a_clip_that_the_first_input_does_not_reach_serves_its_own_clip():
    OnlineTunedModule(Clipping(10.0), "clipping", strategy=ir_reusing_strategy())(torch.tensor([[0.1, 0.2]]))
    later = OnlineTunedModule(Clipping(1.0), "clipping", strategy=ir_reusing_strategy())
    later(torch.tensor([[0.1, 0.2]]))

    actual = later(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[1.0, 1.0]]))


def test_published_ir_of_another_forward_is_replaced():
    OnlineTunedModule(Scaling(1.0), "scaling", strategy=ir_reusing_strategy())(torch.tensor([[1.0, 3.0]]))
    OnlineTunedModule(Scaling(3.0), "scaling", strategy=ir_reusing_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = ir_reusing_strategy()
    later = OnlineTunedModule(Scaling(3.0), "scaling", strategy=strategy)
    later(torch.tensor([[1.0, 3.0]]))

    actual = later(torch.tensor([[4.0, 5.0]]))

    assert (strategy.tune_calls, actual.tolist()) == (0, [[24.0, 30.0]])


def test_modules_whose_forward_differs_only_in_a_callable_share_one_published_selection(tmp_path):
    OnlineTunedModule(Scaling(1.0), "scaling", strategy=ir_reusing_strategy())(torch.tensor([[1.0, 3.0]]))

    OnlineTunedModule(Scaling(3.0), "scaling", strategy=ir_reusing_strategy())(torch.tensor([[1.0, 3.0]]))

    assert len(list((tmp_path / "scaling").glob("*/*/selected_backend.txt"))) == 1


class Noisy(torch.nn.Module):
    """Doubles and adds noise, so two calls with the same input give other outputs."""

    def __init__(self):
        super().__init__()
        self.linear = doubling()

    def forward(self, x):
        return self.linear(x) + torch.rand_like(x)


def checking_strategy(backends=None) -> CountingStrategy:
    strategy = CountingStrategy(backends=backends or [SleepBackend()])
    strategy.enable_find_max_batch_size(False)
    return strategy


def test_a_later_module_with_random_outputs_restores_the_selection():
    OnlineTunedModule(Noisy(), "noisy", strategy=checking_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = checking_strategy()

    OnlineTunedModule(Noisy(), "noisy", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 0


class MovingOutlier(torch.nn.Module):
    """Doubles and adds 1e-3 to the element at the index of the call."""

    def __init__(self):
        super().__init__()
        self.linear = doubling()
        self.calls = 0

    def forward(self, x):
        y = self.linear(x)
        y.view(-1)[self.calls] += 1e-3
        self.calls += 1
        return y


def test_a_later_module_with_outliers_between_calls_keeps_the_restored_selection():
    sample = torch.ones(65_536, 2)
    OnlineTunedModule(MovingOutlier(), "outlier", strategy=checking_strategy([OffsetBackend(1.0)]))(sample)
    strategy = checking_strategy([OffsetBackend(1.0)])

    OnlineTunedModule(MovingOutlier(), "outlier", strategy=strategy)(sample)

    assert strategy.tune_calls == 0


class RestoreInfersPastTheRecompileLimitBackend(SleepBackend):
    """Has the key of `SleepBackend`, so it restores what a `SleepBackend` published, and fails every call."""

    def key(self) -> str:
        return "SleepBackend"

    def _infer(self, *args, **kwargs):
        raise RecompileLimitError("Recompile limit reached")


def test_published_selection_whose_check_passes_the_recompile_limit_of_this_process_is_kept(tmp_path):
    OnlineTunedModule(doubling(), "doubling", strategy=checking_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = checking_strategy(backends=[RestoreInfersPastTheRecompileLimitBackend()])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert [path.read_text() for path in (tmp_path / "doubling").glob("*/*/selected_backend.txt")] == ["SleepBackend"]


def test_call_after_reset_does_not_serve_the_ir_of_the_old_forward():
    module = Scaling(1.0)
    online = OnlineTunedModule(module, "scaling", strategy=ir_reusing_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    module.scale = lambda y: y * 3.0

    online.reset()
    online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(online(torch.tensor([[4.0, 5.0]])), torch.tensor([[24.0, 30.0]]))


def test_every_restored_shape_is_compared_with_the_module():
    first = OnlineTunedModule(Scaling(1.0), "scaling", strategy=ir_reusing_strategy())
    first(torch.tensor([[1.0, 3.0]]))
    first(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
    strategy = ir_reusing_strategy()
    later = OnlineTunedModule(Scaling(3.0), "scaling", strategy=strategy)

    later(torch.tensor([[1.0, 3.0]]))
    later(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    assert strategy.tune_calls == 2


def publish(name: str) -> None:
    """Publishes one `SleepBackend` selection of 12 bytes, the text of its marker, under `<cache>/<name>`."""
    OnlineTunedModule(doubling(), name, strategy=sleep_strategy())(torch.tensor([[1.0, 3.0]]))


def set_used_at(cache: Path, name: str, nanoseconds: int) -> None:
    [selected] = cache.glob(f"{name}/*/*/selected_backend.txt")
    os.utime(selected, ns=(nanoseconds, nanoseconds))


def published_names(cache: Path) -> list[str]:
    return sorted(selected.parts[-4] for selected in cache.glob("*/*/*/selected_backend.txt"))


def test_publishing_over_the_limit_removes_the_selection_used_longest_ago(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "20")
    publish("old")
    set_used_at(tmp_path, "old", 1_000_000_000)

    publish("new")

    assert published_names(tmp_path) == ["new"]


def test_publishing_under_the_limit_keeps_every_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "24")
    publish("old")
    set_used_at(tmp_path, "old", 1_000_000_000)

    publish("new")

    assert published_names(tmp_path) == ["new", "old"]


def test_eviction_keeps_a_selection_that_a_running_process_links(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "100")
    held = tmp_path / "held" / "0000000000000001" / "0000000000000002"
    held.mkdir(parents=True)
    (held / "selected_backend.txt").write_text("SleepBackend")
    (held / "model.bin").write_bytes(b"x" * 1000)
    os.link(held / "model.bin", tmp_path / "held-model.bin")
    set_used_at(tmp_path, "held", 1_000_000_000)
    unheld = tmp_path / "unheld" / "0000000000000003" / "0000000000000004"
    unheld.mkdir(parents=True)
    (unheld / "selected_backend.txt").write_text("SleepBackend")
    (unheld / "model.bin").write_bytes(b"y" * 20)
    set_used_at(tmp_path, "unheld", 2_000_000_000)

    publish("new")

    assert published_names(tmp_path) == ["held", "new"]
    assert "take 1012 bytes on disk, over the limit of 100 bytes" in caplog.text


def test_restoring_a_selection_keeps_it_over_one_published_later(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "30")
    publish("restored")
    publish("unused")
    set_used_at(tmp_path, "restored", 1_000_000_000)
    set_used_at(tmp_path, "unused", 2_000_000_000)
    publish("restored")

    publish("new")

    assert published_names(tmp_path) == ["new", "restored"]


def test_selection_over_the_limit_by_itself_stays_published(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")

    publish("doubling")

    assert published_names(tmp_path) == ["doubling"]


def test_selections_left_over_the_limit_are_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")

    publish("doubling")

    assert f"The published selections under {tmp_path} take 12 bytes on disk, over the limit of 1 bytes" in caplog.text


def test_selection_used_after_the_new_one_stays_published(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "20")
    publish("concurrent")
    set_used_at(tmp_path, "concurrent", 4_000_000_000_000_000_000)

    publish("new")

    assert published_names(tmp_path) == ["concurrent", "new"]


def test_eviction_does_not_trust_the_local_clock(tmp_path, monkeypatch):
    publish("kept")
    now = time.time_ns()
    set_used_at(tmp_path, "kept", now + 60_000_000_000)
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")
    clock = SimpleNamespace(time_ns=lambda: now + 120_000_000_000, monotonic=time.monotonic)
    monkeypatch.setattr(online_tuned_module, "time", clock)

    publish("new")

    assert published_names(tmp_path) == ["kept", "new"]


def test_selection_removed_by_another_process_counts_as_freed(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "30")
    publish("a")
    set_used_at(tmp_path, "a", 1_000_000_000)
    publish("b")
    set_used_at(tmp_path, "b", 2_000_000_000)
    listed = online_tuned_module._published_entries

    def list_then_remove_a(cache_dir):
        """Lists the selections, then removes `a` as another process evicting at the same time would."""
        entries = listed(cache_dir)
        if len(entries) == 3:
            shutil.rmtree(tmp_path / "a")
        return entries

    monkeypatch.setattr(online_tuned_module, "_published_entries", list_then_remove_a)

    publish("c")

    assert published_names(tmp_path) == ["b", "c"]


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks requires Windows privileges")
def test_eviction_skips_a_selection_whose_marker_cannot_be_read(tmp_path, monkeypatch):
    publish("old")
    set_used_at(tmp_path, "old", 1_000_000_000)
    broken = tmp_path / "broken" / "0000000000000001" / "0000000000000002"
    broken.mkdir(parents=True)
    (broken / "selected_backend.txt").symlink_to(broken / "missing")
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "12")

    publish("new")

    assert not list((tmp_path / "old").glob("*/*/selected_backend.txt"))
    assert list((tmp_path / "new").glob("*/*/selected_backend.txt"))
    assert (broken / "selected_backend.txt").is_symlink()


def test_eviction_keeps_a_selection_it_cannot_rename(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")
    publish("kept")
    set_used_at(tmp_path, "kept", 1_000_000_000)
    online = OnlineTunedModule(doubling(), "new", strategy=sleep_strategy())
    [private] = (tmp_path / "new").glob("private-*")
    for name in ("discarded-0", "discarded-1"):
        (private / name).mkdir()
        (private / name / "blocker").write_text("blocker")

    online(torch.tensor([[1.0, 3.0]]))

    assert published_names(tmp_path) == ["kept", "new"]
    assert "Cannot remove the published selection" in caplog.text


def test_zero_limit_keeps_every_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "0")
    publish("old")
    set_used_at(tmp_path, "old", 1_000_000_000)

    publish("new")

    assert published_names(tmp_path) == ["new", "old"]


def test_published_cache_limit_defaults_to_64_gib(monkeypatch):
    monkeypatch.delenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", raising=False)

    assert torch_tweak_published_cache_max_bytes() == 68_719_476_736


@pytest.mark.parametrize(
    ("value", "message"),
    [("64G", "must be a number of bytes, not '64G'"), ("-1", "must not be negative, not '-1'")],
)
def test_invalid_published_cache_limit_is_rejected(monkeypatch, value, message):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", value)

    with pytest.raises(ValueError, match=f"TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES {message}"):
        OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())


def test_publishing_over_the_limit_keeps_the_private_directory_of_a_live_instance(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")
    live = OnlineTunedModule(doubling(), "live", strategy=sleep_strategy())

    publish("doubling")

    assert len(list((tmp_path / "live").glob("private-*"))) == 1
    del live


def test_publishing_over_the_limit_keeps_the_files_of_a_tunable_module(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")
    tuned = tmp_path / "tuned" / "0" / "SleepBackend"
    tuned.mkdir(parents=True)
    (tuned / "model.bin").write_bytes(b"weights")

    publish("doubling")

    assert (tuned / "model.bin").read_bytes() == b"weights"


class RecordingStrategy(CountingStrategy):
    """Records the names of the published selections when it starts to tune."""

    def __init__(self, backends, cache: Path):
        super().__init__(backends=backends)
        self.cache = cache
        self.published_when_tuning: list[str] | None = None
        self.enable_find_max_batch_size(False)
        self.enable_correctness_check(False)

    def tune(self, *args, **kwargs):
        self.published_when_tuning = published_names(self.cache)
        return super().tune(*args, **kwargs)


def test_tuning_over_the_limit_removes_old_selections_first(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")
    publish("old")
    set_used_at(tmp_path, "old", 1_000_000_000)
    strategy = RecordingStrategy([SleepBackend()], tmp_path)

    OnlineTunedModule(doubling(), "new", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.published_when_tuning == []


def test_published_selection_with_an_unreadable_marker_is_tuned_again(tmp_path):
    publish("doubling")
    [selected] = tmp_path.glob("doubling/*/*/selected_backend.txt")
    selected.unlink()
    selected.mkdir()
    strategy = sleep_strategy()

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    assert strategy.tune_calls == 1


def test_publishing_into_a_directory_without_a_marker_does_not_warn(tmp_path, caplog):
    publish("doubling")
    [selected] = tmp_path.glob("doubling/*/*/selected_backend.txt")
    selected.unlink()
    caplog.clear()

    publish("doubling")

    assert "Removing old published selections failed" not in caplog.text


@pytest.mark.skipif(online_tuned_module.fcntl is None, reason="fcntl locks are unavailable")
def test_publishing_removes_the_private_directory_of_an_ended_process_under_another_name(tmp_path):
    abandoned = tmp_path / "other" / "private-abandoned"
    abandoned.mkdir(parents=True)
    (abandoned / ".lock").touch()

    publish("doubling")

    assert abandoned.exists() is False


def test_publishing_over_the_limit_keeps_a_selection_another_process_is_staging(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")
    staged = tmp_path / "other" / "private-live" / "tmpstaging" / "selected_backend.txt"
    staged.parent.mkdir(parents=True)
    staged.write_text("SleepBackend")
    os.utime(staged, ns=(1_000_000_000, 1_000_000_000))

    publish("doubling")

    assert staged.read_text() == "SleepBackend"


def test_publishing_stages_the_selection_in_the_private_directory(tmp_path, monkeypatch):
    staged = []

    def recording_secure_file(path):
        staged.append(len(list((tmp_path / "doubling").glob("private-*/*/selected_backend.txt"))))

    monkeypatch.setattr(online_tuned_module, "secure_file", recording_secure_file)

    publish("doubling")

    assert staged == [1]


def test_backend_whose_selection_was_removed_returns_the_module_output_again(tmp_path, monkeypatch):
    OnlineTunedModule(doubling(), "doubling", strategy=openvino_strategy())(torch.tensor([[1.0, 3.0]]))
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "1")
    online = OnlineTunedModule(doubling(), "doubling", strategy=openvino_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    set_used_at(tmp_path, "doubling", 1_000_000_000)
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


def test_failed_restore_does_not_mark_the_selection_used(tmp_path):
    publish("doubling")
    set_used_at(tmp_path, "doubling", 1_000_000_000)
    strategy = sleep_strategy(backends=[RestoreFailsBackend(RecompileLimitError)])

    OnlineTunedModule(doubling(), "doubling", strategy=strategy)(torch.tensor([[1.0, 3.0]]))

    [selected] = tmp_path.glob("doubling/*/*/selected_backend.txt")
    assert selected.stat().st_mtime_ns == 1_000_000_000


@pytest.mark.parametrize(
    ("interval", "expected"),
    [(0, ["new", "used"]), (10**9, ["new", "other"])],
)
def test_inference_refreshes_the_published_selection_at_most_once_per_interval(
    tmp_path, monkeypatch, interval, expected
):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "24")
    monkeypatch.setattr(online_tuned_module, "PUBLISHED_MARKER_TOUCH_INTERVAL_SECONDS", interval)
    publish("used")
    publish("other")
    set_used_at(tmp_path, "used", 1_000_000_000)
    set_used_at(tmp_path, "other", 2_000_000_000)
    online = OnlineTunedModule(doubling(), "used", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    set_used_at(tmp_path, "used", 1_000_000_000)

    online(torch.tensor([[4.0, 5.0]]))
    publish("new")

    assert published_names(tmp_path) == expected


def test_inference_after_its_selection_was_removed_keeps_the_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(online_tuned_module, "PUBLISHED_MARKER_TOUCH_INTERVAL_SECONDS", 0)
    publish("doubling")
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))
    [selected] = tmp_path.glob("doubling/*/*/selected_backend.txt")
    selected.unlink()

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))


def test_inference_keeps_running_when_it_cannot_refresh_the_selection(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(online_tuned_module, "PUBLISHED_MARKER_TOUCH_INTERVAL_SECONDS", 0)
    publish("doubling")
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())
    online(torch.tensor([[1.0, 3.0]]))

    def fail_utime(*args, **kwargs):
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(online_tuned_module.os, "utime", fail_utime)
    caplog.set_level(logging.DEBUG)

    actual = online(torch.tensor([[4.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[8.0, 10.0]]))
    assert "Refreshing the published selection" in caplog.text


def test_eviction_failure_does_not_fail_tuning(monkeypatch, caplog):
    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy())

    def fail_removal(_parent):
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(online_tuned_module, "_remove_abandoned_private_dirs", fail_removal)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert "Removing old published selections failed" in caplog.text


def test_republished_selection_is_measured_again(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES", "24")
    publish("old")
    [selected] = tmp_path.glob("old/*/*/selected_backend.txt")
    replacement = selected.with_name("replacement")
    replacement.write_text("SleepBackend")
    (selected.parent / "extra.bin").write_bytes(b"x" * 100)
    selected.unlink()
    replacement.rename(selected)
    set_used_at(tmp_path, "old", 1_000_000_000)

    publish("new")

    assert published_names(tmp_path) == ["new"]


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


def test_deferred_call_that_runs_out_of_memory_retries_next_to_the_active_backends():
    module = FitsNextToOneBackendModule()
    online = deferred(sleep_strategy([SmallInputBackend()]), module=module)
    online(rows(1))
    online(rows(2))
    online.tune_pending()
    module.backends = list(online.backends.values())
    calls_before = module.calls

    actual = online(rows(3))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]]))
    # The first run ran out of memory next to two active backends; the second computed the output.
    assert (module.calls - calls_before, online.pending_shapes) == (2, 1)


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

    # The first call ran with batch size 2 from `global_context`, so both axes keep their multiplier of 1 and stay
    # batch axes when the strategy later sees a 4x4 input at batch size 4.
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


def test_tune_pending_with_max_shapes_counts_only_the_shapes_that_run_a_backend():
    online = deferred(sleep_strategy([SmallInputBackend()]))
    online(rows(3))
    online(rows(1))

    actual = online.tune_pending(max_shapes=2)

    assert (actual, online.pending_shapes) == (1, 0)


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


def test_tune_pending_tunes_again_a_restored_backend_that_returns_another_output():
    OnlineTunedModule(Scaling(1.0), "scaling", strategy=ir_reusing_strategy())(torch.tensor([[1.0, 3.0]]))
    strategy = ir_reusing_strategy()
    online = OnlineTunedModule(Scaling(3.0), "scaling", strategy=strategy, tune_on_call=False)
    online(torch.tensor([[1.0, 3.0]]))

    actual = online.tune_pending()

    assert (actual, strategy.tune_calls) == (1, 1)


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


def test_device_failure_in_tune_pending_reaches_the_caller_and_runs_the_module():
    online = deferred(sleep_strategy([DeviceFailsBackend()]))
    online(rows(1))

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online.tune_pending()

    assert online.pending_shapes == 0
    actual = online(rows(1))
    torch.testing.assert_close(actual, torch.tensor([[2.0, 2.0]]))


class DeviceFailsAfterTheFirstTuneBackend(DeviceFailsBackend):
    """Counts activations after its build and fails on the device once `fails` is set."""

    fails = False

    def __init__(self):
        super().__init__()
        self.activations = 0

    def _build(self, module, graph_spec, data, cache_dir):
        self._module = module
        return self

    def _activate(self):
        self.activations += 1

    def _infer(self, *args, **kwargs):
        if self.fails:
            return super()._infer(*args, **kwargs)
        return self._module(*args, **kwargs)


def test_device_failure_in_tune_pending_activates_no_backend_again(monkeypatch):
    online = deferred(sleep_strategy([DeviceFailsAfterTheFirstTuneBackend()]))
    online(rows(1))
    online.tune_pending()
    (backend,) = online.backends.values()
    online(rows(2))
    monkeypatch.setattr(DeviceFailsAfterTheFirstTuneBackend, "fails", True)
    activations_before = backend.activations

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        online.tune_pending()

    assert backend.activations == activations_before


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


def test_in_place_weight_change_is_detected_and_snapshots_the_new_weights():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    with torch.no_grad():
        module.weight.add_(1.0)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


def test_in_place_change_to_a_later_parameter_is_detected():
    module = torch.nn.Linear(2, 2)
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        module.bias.copy_(torch.tensor([0.0, 0.0]))
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "linear", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    with torch.no_grad():
        module.bias.add_(1.0)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[3.0, 7.0]]))
    assert strategy.tune_calls == 2


def test_steady_state_tunes_once():
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    first_key, first_backend = next(iter(online.backends.items()))

    online(torch.tensor([[1.0, 3.0]]))
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert (strategy.tune_calls, online.backends) == (1, {first_key: first_backend})


def test_data_write_is_not_detected():
    module = doubling()
    online = OnlineTunedModule(module, "doubling", strategy=sleep_strategy([SnapshotBackend()]))
    online(torch.tensor([[1.0, 3.0]]))

    with torch.no_grad():
        module.weight.data.add_(1.0)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))


def test_mark_dirty_after_a_data_write_tunes_again():
    module = doubling()
    online = OnlineTunedModule(module, "doubling", strategy=sleep_strategy([SnapshotBackend()]))
    online(torch.tensor([[1.0, 3.0]]))
    with torch.no_grad():
        module.weight.data.add_(1.0)

    online.mark_dirty("data write")

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))


def test_reassigned_data_is_detected():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    module.weight.data = torch.tensor([[3.0, 1.0], [1.0, 3.0]])

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


def test_replaced_parameter_is_detected_when_the_old_one_is_freed():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    module.weight = torch.nn.Parameter(torch.tensor([[3.0, 1.0], [1.0, 3.0]]))

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


def test_a_replacement_that_keeps_the_old_parameter_alive_is_not_detected():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    kept_alive = module.weight

    module.weight = torch.nn.Parameter(torch.tensor([[3.0, 1.0], [1.0, 3.0]]))
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert kept_alive is not module.weight
    assert strategy.tune_calls == 1


def test_mark_dirty_after_a_replacement_that_keeps_the_old_parameter_alive():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    kept_alive = module.weight

    module.weight = torch.nn.Parameter(torch.tensor([[3.0, 1.0], [1.0, 3.0]]))

    online.mark_dirty("replaced")
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert kept_alive is not module.weight
    assert strategy.tune_calls == 2


def test_reset_after_a_replacement_tracks_the_new_parameter():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    kept_alive = module.weight
    module.weight = torch.nn.Parameter(torch.tensor([[3.0, 1.0], [1.0, 3.0]]))

    online.reset()
    online(torch.tensor([[1.0, 3.0]]))
    with torch.no_grad():
        module.weight.add_(1.0)
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[10.0, 14.0]]))
    assert kept_alive is not module.weight
    assert strategy.tune_calls == 3


class DoublingWithCallsBuffer(torch.nn.Module):
    """Doubles a row and counts its calls in a buffer."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x):
        self.calls += 1
        return x @ self.weight


def test_buffer_changed_by_forward_is_not_tracked():
    strategy = sleep_strategy()
    online = OnlineTunedModule(DoublingWithCallsBuffer(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert strategy.tune_calls == 1


class AddsOneOnBuildBackend(SleepBackend):
    """Adds one to its module's only parameter when it builds."""

    def _build(self, module, graph_spec, data, cache_dir):
        with torch.no_grad():
            module.weight.add_(1.0)
        return super()._build(module, graph_spec, data, cache_dir)


def test_a_build_that_changes_a_weight_tunes_once():
    strategy = sleep_strategy([AddsOneOnBuildBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    actual = online(torch.tensor([[1.0, 3.0]]))
    later = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    torch.testing.assert_close(later, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 1


class SnapshotsAgainOnActivationBackend(SleepBackend):
    """Adds one to the live weight when it activates again after the activation of its tuning."""

    requires_original_module = False

    def __init__(self):
        super().__init__()
        self._snapshot = None
        self._activations = 0

    def _build(self, module, graph_spec, data, cache_dir):
        self._module = module
        self._snapshot = copy.deepcopy(module)
        return self

    def _activate(self):
        self._activations += 1
        if self._activations == 2:
            with torch.no_grad():
                self._module.weight.add_(1.0)
        self._snapshot = copy.deepcopy(self._module)

    def _infer(self, *args, **kwargs):
        return self._snapshot(*args, **kwargs)


def test_activating_a_backend_that_changes_a_weight_drops_the_other_shapes():
    strategy = sleep_strategy([SnapshotsAgainOnActivationBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    actual = online(torch.tensor([[1.0, 3.0]]))
    later = online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    torch.testing.assert_close(later, torch.tensor([[6.0, 10.0], [22.0, 26.0]]))
    assert strategy.tune_calls == 2


def test_tune_pending_a_build_that_changes_a_weight_tunes_once():
    strategy = sleep_strategy([AddsOneOnBuildBackend()])
    online = deferred(strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    assert online.tune_pending() == 1

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert online.pending_shapes == 0
    assert online.tune_pending() == 0
    assert strategy.tune_calls == 1


def test_tune_pending_a_weight_change_on_activation_keeps_only_that_shape():
    strategy = sleep_strategy([SnapshotsAgainOnActivationBackend()])
    online = deferred(strategy=strategy)
    online(rows(1))
    online.tune_pending()
    online(rows(2))

    assert online.tune_pending() == 0

    actual = online(rows(1))

    torch.testing.assert_close(actual, torch.tensor([[4.0, 4.0]]))
    assert online.pending_shapes == 0
    assert len(online.backends) == 1
    assert online.tune_pending() == 0
    assert strategy.tune_calls == 2


class ScalarMultiplier(torch.nn.Module):
    """Multiplies any input by a scalar parameter."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, x):
        return x * self.weight


class AddsOneOnBuildButNotForLengthThreeBackend(SleepBackend):
    """Adds one to its module's only weight when it builds, but cannot build an input of length three."""

    def _build(self, module, graph_spec, data, cache_dir):
        (args, _) = data[0]
        if args[0].shape[1] == 3:
            raise RuntimeError("Cannot build length three")
        with torch.no_grad():
            module.weight.add_(1.0)
        return super()._build(module, graph_spec, data, cache_dir)


def test_a_backend_weight_change_leaves_a_failed_shape_failed():
    strategy = sleep_strategy([AddsOneOnBuildButNotForLengthThreeBackend()])
    online = OnlineTunedModule(ScalarMultiplier(), "scalar", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    online(torch.tensor([[1.0, 3.0, 5.0]]))
    online(torch.tensor([[1.0, 3.0, 5.0, 7.0]]))

    actual = online(torch.tensor([[1.0, 3.0, 5.0]]))

    torch.testing.assert_close(actual, torch.tensor([[4.0, 12.0, 20.0]]))
    assert strategy.tune_calls == 3


def test_untuned_new_shape_leaves_a_stale_selection_active():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    with torch.no_grad():
        module.weight.add_(1.0)

    with online.untuned():
        online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))
        (only_backend,) = online.backends.values()
        active = only_backend.is_active

    assert (strategy.tune_calls, active) == (1, True)


def test_untuned_tuned_shape_after_a_change_drops_the_shapes_without_tuning():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))
    with torch.no_grad():
        module.weight.add_(1.0)

    with online.untuned():
        actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert (strategy.tune_calls, online.backends) == (1, {})


def test_a_tuned_call_after_a_change_made_in_untuned_tunes_again():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    with online.untuned():
        with torch.no_grad():
            module.weight.add_(1.0)
        online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


def test_track_weights_false_keeps_the_stale_selection():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy, track_weights=False)
    online(torch.tensor([[1.0, 3.0]]))

    with torch.no_grad():
        module.weight.add_(1.0)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert strategy.tune_calls == 1


def test_inference_tensor_parameters_do_not_raise():
    with torch.inference_mode():
        module = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            module.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    strategy = sleep_strategy()
    online = OnlineTunedModule(module, "doubling", strategy=strategy)

    online(torch.tensor([[1.0, 3.0]]))
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert strategy.tune_calls == 1


def test_a_later_module_with_the_changed_weights_restores_the_selection():
    module = doubling()
    first = OnlineTunedModule(module, "doubling", strategy=sleep_strategy())
    first(torch.tensor([[1.0, 3.0]]))
    with torch.no_grad():
        module.weight.add_(1.0)
    first(torch.tensor([[1.0, 3.0]]))
    changed = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        changed.weight.copy_(torch.tensor([[3.0, 1.0], [1.0, 3.0]]))
    strategy = sleep_strategy()

    later = OnlineTunedModule(changed, "doubling", strategy=strategy)
    actual = later(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 0


class HoldsSparseParameter(torch.nn.Module):
    """Has a parameter without an address, which only the weak reference can watch."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        self.sparse = torch.nn.Parameter(
            torch.sparse_coo_tensor([[0], [0]], [1.0], (2, 2), check_invariants=False),
            requires_grad=False,
        )

    def forward(self, x):
        return x @ self.weight


def test_a_parameter_without_an_address_does_not_crash():
    strategy = sleep_strategy()
    online = OnlineTunedModule(HoldsSparseParameter(), "sparse", strategy=strategy)

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert strategy.tune_calls == 1


def test_mark_dirty_after_an_inference_tensor_write_tunes_again():
    with torch.inference_mode():
        module = torch.nn.Linear(2, 2, bias=False)
        module.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    with torch.inference_mode():
        module.weight.add_(1.0)
    stale = online(torch.tensor([[1.0, 3.0]]))
    online.mark_dirty("inference write")
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(stale, torch.tensor([[2.0, 6.0]]))
    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


def test_mark_dirty_after_tracking_is_off_tunes_again():
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy, track_weights=False)
    online(torch.tensor([[1.0, 3.0]]))

    with torch.no_grad():
        module.weight.add_(1.0)
    online.mark_dirty("after tracking off")
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


class ExtraTerm(torch.nn.Module):
    """Adds a parameter that is registered after the first tune."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
        self.extra = None

    def forward(self, x):
        y = x @ self.weight
        return y if self.extra is None else y + self.extra


def test_reset_after_an_added_parameter_tracks_the_new_parameter():
    module = ExtraTerm()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "extra", strategy=strategy)
    online(torch.tensor([[1.0, 3.0]]))

    module.extra = torch.nn.Parameter(torch.tensor(1.0))
    online.reset()
    after_reset = online(torch.tensor([[1.0, 3.0]]))
    with torch.no_grad():
        module.extra.add_(1.0)
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(after_reset, torch.tensor([[3.0, 7.0]]))
    torch.testing.assert_close(actual, torch.tensor([[4.0, 8.0]]))
    assert strategy.tune_calls == 3


def test_revision_change_drops_the_tuned_shapes():
    state = SimpleNamespace(revision=0)
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(module, "doubling", strategy=strategy, revision=lambda: state.revision)
    online(torch.tensor([[1.0, 3.0]]))

    module.weight.data.add_(1.0)
    state.revision += 2
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


def test_revision_change_drops_the_tuned_shapes_when_track_weights_is_false():
    state = SimpleNamespace(revision=0)
    module = doubling()
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(
        module,
        "doubling",
        strategy=strategy,
        track_weights=False,
        revision=lambda: state.revision,
    )
    online(torch.tensor([[1.0, 3.0]]))

    module.weight.data.add_(1.0)
    state.revision += 1
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert strategy.tune_calls == 2


def test_an_unchanged_revision_keeps_the_tuned_shapes():
    state = SimpleNamespace(revision=7)
    strategy = sleep_strategy([SnapshotBackend()])
    online = OnlineTunedModule(doubling(), "doubling", strategy=strategy, revision=lambda: state.revision)
    online(torch.tensor([[1.0, 3.0]]))

    online(torch.tensor([[1.0, 3.0]]))
    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert strategy.tune_calls == 1


def test_revision_is_not_read_at_construction():
    calls = []

    def revision():
        calls.append(None)
        return 0

    OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(), revision=revision)

    assert calls == []


def test_reset_reads_the_revision():
    calls = []

    def revision():
        calls.append(None)
        return 0

    online = OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(), revision=revision)
    online.reset()

    assert calls == [None]


def test_revision_must_be_callable():
    with pytest.raises(TypeError, match="revision"):
        OnlineTunedModule(doubling(), "doubling", strategy=sleep_strategy(), revision=1)


class BumpsRevisionOnBuildBackend(SleepBackend):
    """Runs the shared bump before every build."""

    def __init__(self, bump):
        super().__init__()
        self._bump = bump

    def _build(self, module, graph_spec, data, cache_dir):
        self._bump()
        return super()._build(module, graph_spec, data, cache_dir)


def test_a_revision_change_during_a_retune_leaves_no_backend():
    revision = [0]
    bumps = iter([0, 1])

    def bump_revision():
        revision[0] += next(bumps)

    strategy = sleep_strategy([BumpsRevisionOnBuildBackend(bump_revision)])
    module = doubling()
    # A sparse buffer makes the weights unfingerprintable, so the second call tunes instead of restoring.
    module.register_buffer("mask", torch.eye(2).to_sparse())
    online = OnlineTunedModule(module, "revision", strategy=strategy, revision=lambda: revision[0])
    online(torch.tensor([[1.0, 3.0]]))
    revision[0] += 1

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[2.0, 6.0]]))
    assert (strategy.tune_calls, online.backends) == (2, {})


def test_a_revision_change_during_tune_pending_leaves_no_backend():
    revision = [0]
    bumps = iter([1])

    def bump_revision():
        revision[0] += next(bumps)

    strategy = sleep_strategy([BumpsRevisionOnBuildBackend(bump_revision)])
    online = deferred(strategy=strategy, revision=lambda: revision[0])
    online(rows(1))

    assert online.tune_pending() == 0
    assert (strategy.tune_calls, online.backends, online.pending_shapes) == (1, {}, 0)


class BumpsRevisionOnActivationBackend(SnapshotBackend):
    """Runs the shared bump when it activates again."""

    def __init__(self, bump):
        super().__init__()
        self._bump = bump

    def _build(self, module, graph_spec, data, cache_dir):
        self._snapshot = copy.deepcopy(module)
        return self

    def _activate(self):
        self._bump()


def test_a_revision_change_during_an_activation_runs_the_module():
    revision = [0]
    bumps = iter([0, 0, 1])

    def bump_revision():
        revision[0] += next(bumps)

    strategy = sleep_strategy([BumpsRevisionOnActivationBackend(bump_revision)])
    module = doubling()
    online = OnlineTunedModule(
        module,
        "revision",
        strategy=strategy,
        max_active_shapes=1,
        revision=lambda: revision[0],
    )
    online(torch.tensor([[1.0, 3.0]]))
    module.weight.data.add_(1.0)
    online(torch.tensor([[1.0, 3.0], [5.0, 7.0]]))

    actual = online(torch.tensor([[1.0, 3.0]]))

    torch.testing.assert_close(actual, torch.tensor([[6.0, 10.0]]))
    assert (strategy.tune_calls, online.backends) == (2, {})
