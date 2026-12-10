# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the warning about errors that fail every build of a backend in the process."""

import logging

import pytest
import torch
from torch._inductor.exc import TritonMissing

from tests.toy_backends import BuildFailsBackend
from tests.utilities.helpers import tune_identity
from torch_tweak.torch.backend.openvino.xpu_remote import LevelZeroInteropError
from torch_tweak.torch.tune_strategy.one_backend_strategy import OneBackendStrategy
from torch_tweak.torch.tune_strategy.tune_strategy import NoCorrectBackendError

LOGGER = "torch_tweak.torch.tune_strategy.one_backend_strategy"


def test_missing_level_zero_interop_warns_once_per_strategy(caplog, tmp_path):
    strategy = OneBackendStrategy(BuildFailsBackend(LevelZeroInteropError))
    caplog.set_level(logging.WARNING, logger=LOGGER)

    with pytest.raises(NoCorrectBackendError):
        tune_identity(strategy, torch.device("cpu"), tmp_path / "a", torch.tensor([1.0]))
    with pytest.raises(NoCorrectBackendError):
        tune_identity(strategy, torch.device("cpu"), tmp_path / "b", torch.tensor([1.0, 2.0]))

    warning = "The OpenVINO backend cannot run on XPU in this process. LevelZeroInteropError: Build failed"
    assert caplog.record_tuples.count((LOGGER, logging.WARNING, warning)) == 1


def build_error_caused_by_missing_interop(message):
    error = RuntimeError(message)
    error.__cause__ = LevelZeroInteropError("No Level Zero driver")
    return error


def test_missing_level_zero_interop_behind_another_error_warns(caplog, tmp_path):
    strategy = OneBackendStrategy(BuildFailsBackend(build_error_caused_by_missing_interop))
    caplog.set_level(logging.WARNING, logger=LOGGER)

    with pytest.raises(NoCorrectBackendError):
        tune_identity(strategy, torch.device("cpu"), tmp_path, torch.tensor([1.0]))

    warning = "The OpenVINO backend cannot run on XPU in this process. LevelZeroInteropError: No Level Zero driver"
    assert (LOGGER, logging.WARNING, warning) in caplog.record_tuples


def build_error_raised_while_handling_missing_triton(message):
    error = RuntimeError(message)
    error.__context__ = TritonMissing(None)
    return error


def test_missing_triton_in_the_context_of_another_error_warns(caplog, tmp_path):
    strategy = OneBackendStrategy(BuildFailsBackend(build_error_raised_while_handling_missing_triton))
    caplog.set_level(logging.WARNING, logger=LOGGER)

    with pytest.raises(NoCorrectBackendError):
        tune_identity(strategy, torch.device("cpu"), tmp_path, torch.tensor([1.0]))

    warning = (
        "The Torch Inductor backend cannot compile in this process. Install `triton-xpu`. "
        "If a `triton` package is installed too, uninstall both and install `triton-xpu` again. "
        f"TritonMissing: {str(TritonMissing(None)).splitlines()[0]}"
    )
    assert (LOGGER, logging.WARNING, warning) in caplog.record_tuples


def build_error_raised_from_none_while_handling_missing_triton(message):
    error = RuntimeError(message)
    error.__context__ = TritonMissing(None)
    error.__suppress_context__ = True
    return error


def test_missing_triton_in_a_suppressed_context_does_not_warn(caplog, tmp_path):
    strategy = OneBackendStrategy(BuildFailsBackend(build_error_raised_from_none_while_handling_missing_triton))
    caplog.set_level(logging.WARNING, logger=LOGGER)

    with pytest.raises(NoCorrectBackendError):
        tune_identity(strategy, torch.device("cpu"), tmp_path, torch.tensor([1.0]))

    assert [r for r in caplog.record_tuples if r[0] == LOGGER and r[1] == logging.WARNING] == []


def test_clone_of_a_strategy_that_warned_warns_again(caplog, tmp_path):
    strategy = OneBackendStrategy(BuildFailsBackend(LevelZeroInteropError))
    with pytest.raises(NoCorrectBackendError):
        tune_identity(strategy, torch.device("cpu"), tmp_path / "a", torch.tensor([1.0]))
    clone = strategy.clone()
    caplog.clear()

    with pytest.raises(NoCorrectBackendError):
        tune_identity(clone, torch.device("cpu"), tmp_path / "b", torch.tensor([1.0]))

    warning = "The OpenVINO backend cannot run on XPU in this process. LevelZeroInteropError: Build failed"
    assert caplog.record_tuples.count((LOGGER, logging.WARNING, warning)) == 1


def test_ordinary_build_failure_does_not_warn(caplog, tmp_path):
    strategy = OneBackendStrategy(BuildFailsBackend(RuntimeError))
    caplog.set_level(logging.WARNING, logger=LOGGER)

    with pytest.raises(NoCorrectBackendError):
        tune_identity(strategy, torch.device("cpu"), tmp_path, torch.tensor([1.0]))

    assert LOGGER not in {name for name, _, _ in caplog.record_tuples}
