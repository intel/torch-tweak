# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Calls that add to the outputs transformers collects for its caller."""

import sys
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def _collected_lengths() -> dict[str, int] | None:
    """The length of every list in the active collector of transformers, or None when no collector is active.

    transformers collects `output_hidden_states` and `output_attentions` with forward hooks on submodules. The hooks
    add to a collector that the outer model sets for the time of its call.
    """
    capturing = sys.modules.get("transformers.utils.output_capturing")
    active_collector = getattr(capturing, "_active_collector", None)
    collector = active_collector.get() if active_collector is not None else None
    if not isinstance(collector, dict):
        return None
    return {key: len(value) for key, value in collector.items() if isinstance(value, list)}


def call_and_check_collected_outputs(call: Callable[[], T]) -> tuple[T, bool]:
    """Runs `call` and tells whether it added to the outputs transformers collects for the caller.

    A backend runs no hooks, so a module whose call adds to them returns less to the caller once it is tuned.
    """
    before = _collected_lengths()
    result = call()
    return result, before is not None and _collected_lengths() != before
