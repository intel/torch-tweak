# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""torch.compile utilities."""

import sys
from contextlib import AbstractContextManager

import torch


def shared_process_compile() -> AbstractContextManager:
    """Compiles without the eager fallbacks and the garbage collections that a shared process does not expect.

    `OnlineTunedModule` keeps the dynamo cache between activations, and every shape compiles into the same `forward`.
    It lifts `recompile_limit`, past which a new shape would run in eager.
    A frame past `accumulated_recompile_limit` would also run in eager, so the build fails instead.
    It skips the collection that dynamo runs after each compilation, which can run finalizers of the host.
    """
    return torch._dynamo.config.patch(
        recompile_limit=sys.maxsize, fail_on_recompile_limit_hit=True, run_gc_after_compile=False
    )
