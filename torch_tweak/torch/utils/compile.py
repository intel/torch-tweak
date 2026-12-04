# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""torch.compile utilities."""

import sys
from collections.abc import Generator
from contextlib import contextmanager

import torch

from torch_tweak.torch.utils.memory import is_keeping_process_state


class RecompileLimitError(RuntimeError):
    """A compilation passed `torch._dynamo.config.accumulated_recompile_limit` inside `shared_process_compile`."""


@contextmanager
def shared_process_compile() -> Generator[None]:
    """Compiles without the eager fallbacks and the garbage collections that a shared process does not expect.

    Inside `keep_process_state` the dynamo cache stays between builds, and every shape compiles into the same
    `forward`. There it lifts `recompile_limit`, past which a new shape would run in eager.
    A frame past `accumulated_recompile_limit` would also run in eager, so the build raises `RecompileLimitError`.
    It skips the collection that dynamo runs after each compilation, which can run finalizers of the host.
    Outside `keep_process_state` it changes nothing.
    """
    if not is_keeping_process_state():
        yield
        return
    # Importing `torch._dynamo` takes 0.4 s, which importing this module does not pay.
    from torch._dynamo.exc import FailOnRecompileLimitHit

    try:
        with torch._dynamo.config.patch(
            recompile_limit=sys.maxsize, fail_on_recompile_limit_hit=True, run_gc_after_compile=False
        ):
            yield
    except FailOnRecompileLimitHit as error:
        raise RecompileLimitError(
            "The compilation passed torch._dynamo.config.accumulated_recompile_limit"
            f" ({torch._dynamo.config.accumulated_recompile_limit})"
        ) from error
