# SPDX-FileCopyrightText: Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""How strategies that choose among several backends treat `Backend.check_available`."""

import logging

import pytest
import torch

from tests.toy_backends import SleepBackend, UnavailableBackend
from tests.utilities.helpers import tune_identity
from torch_tweak.torch.tune_strategy import FirstWinsStrategy, HighestThroughputStrategy, tune_strategy
from torch_tweak.torch.tune_strategy.tune_strategy import NoCorrectBackendError

STRATEGIES = [
    pytest.param(lambda backends: FirstWinsStrategy(backends=backends), id="first_wins"),
    pytest.param(lambda backends: HighestThroughputStrategy(backends=backends), id="highest_throughput"),
]


@pytest.fixture(autouse=True)
def no_warnings_yet(monkeypatch):
    monkeypatch.setattr(tune_strategy, "_warned_checks", set())


class _CheckFailsBackend(SleepBackend):
    def check_available(self, device):
        raise RuntimeError("Probe failed")


@pytest.mark.parametrize("make_strategy", STRATEGIES)
def test_unavailable_backend_is_skipped(make_strategy, torch_device, tmp_path):
    strategy = make_strategy([UnavailableBackend(), SleepBackend(sleep_time=1e-2)])

    selected = tune_identity(strategy, torch_device, tmp_path, torch.tensor([[1.0, 3.0]], device=torch_device))

    assert selected.name == "SleepBackend with sleep time 0.01"


@pytest.mark.parametrize("make_strategy", STRATEGIES)
def test_unavailable_backend_is_warned_once_per_process(make_strategy, torch_device, tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    sample = torch.tensor([[1.0, 3.0]], device=torch_device)
    tune_identity(make_strategy([UnavailableBackend(), SleepBackend()]), torch_device, tmp_path / "1", sample)

    tune_identity(make_strategy([UnavailableBackend(), SleepBackend()]), torch_device, tmp_path / "2", sample)

    assert caplog.text.count("No Level Zero interop in this process") == 1


@pytest.mark.parametrize("make_strategy", STRATEGIES)
def test_backend_whose_check_fails_otherwise_is_built_and_reports_the_error(make_strategy, torch_device, tmp_path):
    strategy = make_strategy([_CheckFailsBackend()])

    with pytest.raises(NoCorrectBackendError) as raised:
        tune_identity(strategy, torch_device, tmp_path, torch.tensor([[1.0, 3.0]], device=torch_device))

    assert str(raised.value.__cause__) == "RuntimeError: Probe failed"


@pytest.mark.parametrize("make_strategy", STRATEGIES)
def test_check_that_fails_otherwise_is_warned_once_per_process(make_strategy, torch_device, tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    sample = torch.tensor([[1.0, 3.0]], device=torch_device)
    tune_identity(make_strategy([_CheckFailsBackend(), SleepBackend()]), torch_device, tmp_path / "1", sample)

    tune_identity(make_strategy([_CheckFailsBackend(), SleepBackend()]), torch_device, tmp_path / "2", sample)

    assert caplog.text.count("it stays a candidate: RuntimeError: Probe failed") == 1


@pytest.mark.parametrize("make_strategy", STRATEGIES)
def test_check_warnings_hold_no_exception(make_strategy, torch_device, tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    strategy = make_strategy([UnavailableBackend(), _CheckFailsBackend(), SleepBackend()])

    tune_identity(strategy, torch_device, tmp_path, torch.tensor([[1.0, 3.0]], device=torch_device))

    assert [arg for record in caplog.records for arg in record.args if isinstance(arg, BaseException)] == []
