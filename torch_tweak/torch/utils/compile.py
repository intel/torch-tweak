# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""torch.compile utilities."""

import sys
from contextlib import AbstractContextManager

import torch


def lifted_recompile_limit() -> AbstractContextManager:
    """Lifts the recompile limit of each frame. `accumulated_recompile_limit` still caps the entries of one code object.

    `OnlineTunedModule` keeps the dynamo cache between activations, and every shape compiles into the same `forward`.
    The first activation of a shape adds an entry, and later activations of that shape reuse it.
    A new shape past `recompile_limit` would run in eager.
    """
    return torch._dynamo.config.patch(recompile_limit=sys.maxsize)
