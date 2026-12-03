# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for shared_process_compile."""

import pytest
import torch

from torch_tweak.torch.utils.compile import RecompileLimitError, shared_process_compile
from torch_tweak.torch.utils.memory import keep_process_state


@pytest.fixture
def reports_compiling():
    """Returns ones under torch.compile and zeros in eager, and starts and ends without compiled code."""
    torch._dynamo.reset()

    def forward(x):
        compiling = torch.ones(()) if torch.compiler.is_compiling() else torch.zeros(())
        return x.sum() * 0 + compiling

    yield torch.compile(forward, backend="eager")
    torch._dynamo.reset()


def test_a_shape_past_the_recompile_limit_runs_in_eager_outside_keep_process_state(reports_compiling):
    with torch._dynamo.config.patch(recompile_limit=1, automatic_dynamic_shapes=False), shared_process_compile():
        reports_compiling(torch.zeros(1))

        actual = reports_compiling(torch.zeros(2))

    assert actual.item() == 0.0


def test_a_shape_past_the_recompile_limit_compiles_inside_keep_process_state(reports_compiling):
    with (
        torch._dynamo.config.patch(recompile_limit=1, automatic_dynamic_shapes=False),
        keep_process_state(),
        shared_process_compile(),
    ):
        reports_compiling(torch.zeros(1))

        actual = reports_compiling(torch.zeros(2))

    assert actual.item() == 1.0


def test_a_shape_past_the_accumulated_recompile_limit_raises_inside_keep_process_state(reports_compiling):
    with (
        torch._dynamo.config.patch(accumulated_recompile_limit=1, automatic_dynamic_shapes=False),
        keep_process_state(),
    ):
        with shared_process_compile():
            reports_compiling(torch.zeros(1))

        with pytest.raises(RecompileLimitError, match="accumulated_recompile_limit"), shared_process_compile():
            reports_compiling(torch.zeros(2))
