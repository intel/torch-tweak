# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for keep_process_state."""

import gc
import threading
import weakref

import pytest
import torch

from tests.utilities.helpers import requires_xpu
from torch_tweak.torch.utils.memory import cleanup_memory, free_device_memory, keep_process_state


@pytest.fixture
def collected():
    """Names the garbage cycle that a collection found, with the automatic collection off."""
    names = []
    gc.disable()
    garbage = threading.Event()
    garbage.cycle = garbage
    weakref.finalize(garbage, names.append, "garbage")
    del garbage
    yield names
    gc.enable()
    gc.collect()


def test_free_device_memory_does_not_collect_garbage_inside_keep_process_state(collected):
    with keep_process_state():
        free_device_memory(torch.device("cpu"))

    assert collected == []


def test_cleanup_memory_does_not_collect_garbage_inside_keep_process_state(collected):
    with keep_process_state():
        cleanup_memory()

    assert collected == []


def test_cleanup_memory_collects_garbage_outside_keep_process_state(collected):
    cleanup_memory()

    assert collected == ["garbage"]


@requires_xpu
def test_free_device_memory_empties_the_xpu_cache_inside_keep_process_state():
    block = torch.zeros(64 * 2**20, dtype=torch.uint8, device="xpu")
    del block
    reserved = torch.xpu.memory_reserved()

    with keep_process_state():
        free_device_memory(torch.device("xpu"))

    assert reserved - torch.xpu.memory_reserved() >= 64 * 2**20
