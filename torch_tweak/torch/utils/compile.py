# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""torch.compile utilities."""

import sys
from contextlib import AbstractContextManager

import torch


def lifted_recompile_limit() -> AbstractContextManager:
    """Lifts the recompile limit of each frame, and raises once `accumulated_recompile_limit` is reached.

    `OnlineTunedModule` keeps the dynamo cache between activations, and every shape compiles into the same `forward`.
    A new shape past `recompile_limit` would run in eager.
    A frame past `accumulated_recompile_limit` would also run in eager, so the build fails instead.
    """
    return torch._dynamo.config.patch(recompile_limit=sys.maxsize, fail_on_recompile_limit_hit=True)
