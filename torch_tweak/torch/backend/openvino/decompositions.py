# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Decompositions of operators that OVC cannot convert."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import CodeType
from typing import Any

import torch
from torch._ops import OpOverload, OpOverloadPacket

from torch_tweak.utils.hashing import hash_string

_decompositions: dict[OpOverload, Callable[..., Any]] = {}


def register_decomposition(op: OpOverload, decomposition: Callable[..., Any]) -> None:
    """Replaces ``op`` with ``decomposition`` in the ``torch.export`` program that OVC converts.

    OVC has no conversion rule for a custom operator.
    ``decomposition`` returns the result of ``op`` through operators that OVC converts.
    It receives the keyword-only arguments of ``op`` by name and the others positionally, in the order of the schema
    of ``op``.
    A keyword-only argument whose value equals its default is left out.
    So is a positional argument whose value equals its default, when the same holds for every positional argument
    after it.
    It repeats the signature of ``op``, names and defaults included.
    The registration applies to each ``OpenVINOBackend`` with ``use_dynamo=True`` created after it.
    A strategy or an ``OnlineTunedModule`` created earlier holds backends without it.
    The conversion without ``torch.export`` (``use_dynamo=False``) keeps ``op``.

    Raises:
        TypeError: ``op`` is not an overload, such as ``torch.ops.mylib.op`` instead of ``torch.ops.mylib.op.default``.
    """
    if not isinstance(op, OpOverload):
        if isinstance(op, OpOverloadPacket):
            overloads = " or ".join(f"torch.ops.{op}.{name}" for name in op.overloads())
        else:
            overloads = "torch.ops.<namespace>.<name>.default"
        raise TypeError(f"register_decomposition needs an overload such as {overloads}, not {op!r}")
    _decompositions[op] = decomposition


def registered_decompositions() -> dict[OpOverload, Callable[..., Any]]:
    """Returns a copy of the registered decompositions."""
    return dict(_decompositions)


def fingerprint(decomposition: Callable[..., Any]) -> str:
    """Hashes the instructions, names, constants and defaults of ``decomposition``.

    A changed function then names a different backend, and a published selection measured with the old one is
    not restored.
    The hash leaves out the file and the line of the function, so an unchanged function keeps its hash.
    It does not cover the values that ``decomposition`` captures, the globals it reads, or the functions it calls.
    A default or constant other than None, a number, a string, bytes, a slice, a ``torch.dtype``, or a tuple or set
    of them hashes its type.
    A callable without ``__code__``, such as ``functools.partial``, hashes its type.
    """
    code = getattr(decomposition, "__code__", None)
    if code is None:
        return hash_string(repr(type(decomposition)))[:8]
    kwdefaults = sorted((decomposition.__kwdefaults__ or {}).items())
    described = repr([_described(code), _described(decomposition.__defaults__), _described(tuple(kwdefaults))])
    return hash_string(described)[:8]


def _described(value: Any) -> Any:
    """Describes ``value`` the same way in every process: without addresses and with sets in sorted order."""
    if isinstance(value, CodeType):
        counts = (value.co_argcount, value.co_posonlyargcount, value.co_kwonlyargcount, value.co_flags)
        names = (value.co_names, value.co_varnames, value.co_freevars, value.co_cellvars)
        return [value.co_code.hex(), names, counts, _described(value.co_consts)]
    if isinstance(value, tuple):
        return [_described(item) for item in value]
    if isinstance(value, slice):
        return ["slice", _described((value.start, value.stop, value.step))]
    if isinstance(value, (set, frozenset)):
        return [type(value).__name__, *sorted(repr(_described(item)) for item in value)]
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes, torch.dtype)):
        return repr(value)
    return type(value).__qualname__


def decompose_ops(
    exported: torch.export.ExportedProgram, decompositions: Mapping[OpOverload, Callable[..., Any]]
) -> torch.export.ExportedProgram:
    """Returns ``exported`` with ``decompositions`` applied, or ``exported`` itself when it calls none of their ops."""
    called = {
        node.target
        for module in exported.graph_module.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
    }
    # run_decompositions traces the whole program again.
    if called.isdisjoint(decompositions):
        return exported
    # A decomposition may call another operator of decompositions.
    return exported.run_decompositions(dict(decompositions))
