# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Decompositions of operators that OVC cannot convert."""

from __future__ import annotations

import re
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import CodeType
from typing import Any

import torch
from torch._ops import OpOverload, OpOverloadPacket

from torch_tweak.utils.hashing import hash_string


@dataclass(frozen=True)
class Decomposition:
    """A function that replaces an operator, and the version that names its result.

    ``version`` is the version passed to ``register_decomposition`` followed by the ``fingerprint`` of ``function``.
    """

    function: Callable[..., Any]
    version: str


_decompositions: dict[OpOverload, Decomposition] = {}


def register_decomposition(
    op: OpOverload, decomposition: Callable[..., Any], *, version: str = "initialversion"
) -> None:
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

    ``version`` and the ``fingerprint`` of ``decomposition`` name its result.
    They are part of the description of the backend, so a selection published with another version or another
    fingerprint is not restored.
    ``OpenVINOBackend`` with ``reuse_ir`` compiles an IR that decompositions of the same operators, versions, and
    fingerprints changed, in any process, instead of converting the module again.
    The fingerprint of a Python function changes with its code, and with the constants and defaults of the types
    that ``fingerprint`` lists.
    Change ``version`` when the result changes for another reason: a value ``decomposition`` captures, a global it
    reads, a function it calls, or a default of another type.
    A callable that is not a Python function, such as a builtin, a ``functools.partial``, or an object with
    ``__call__``, has the fingerprint of its type, so any change to it needs a new ``version``.
    Otherwise a later process compiles the IR converted with the old result.
    A backend created earlier keeps the old version, and it publishes what it converts under that version.
    So change what ``decomposition`` reads before creating the backends that use it.
    Change ``version`` together with the code too, so the description of the backend says which version it runs.
    ``version`` holds letters, digits, ``.``, ``_``, ``+``, and ``-``.

    Raises:
        TypeError: ``op`` is not an overload, such as ``torch.ops.mylib.op`` instead of ``torch.ops.mylib.op.default``.
        ValueError: ``version`` is not a string, is empty, or holds another character.
    """
    if not isinstance(op, OpOverload):
        if isinstance(op, OpOverloadPacket):
            overloads = " or ".join(f"torch.ops.{op}.{name}" for name in op.overloads())
        else:
            overloads = "torch.ops.<namespace>.<name>.default"
        raise TypeError(f"register_decomposition needs an overload such as {overloads}, not {op!r}")
    # The backend key joins the names with "," and the IR marker with newlines.
    if not isinstance(version, str) or not re.fullmatch(r"[\w.+-]+", version):
        raise ValueError(f"version holds letters, digits, '.', '_', '+', and '-', not {version!r}")
    _decompositions[op] = Decomposition(decomposition, f"{version}-{fingerprint(decomposition)}")


def registered_decompositions() -> dict[OpOverload, Decomposition]:
    """Returns a copy of the registered decompositions."""
    return dict(_decompositions)


def described_decompositions(decompositions: Mapping[OpOverload, Decomposition]) -> list[str]:
    """Names each of ``decompositions`` by its operator and version, in sorted order, the same in every process."""
    return sorted(f"{op}@{decomposition.version}" for op, decomposition in decompositions.items())


def fingerprint(decomposition: Callable[..., Any]) -> str:
    """Hashes the instructions, names, constants and defaults of ``decomposition``.

    The hash leaves out the file and the line of the function, so an unchanged function keeps its hash.
    It does not cover the values that ``decomposition`` captures, the globals it reads, or the functions it calls.
    A default or constant other than None, a number, a string, bytes, a slice, a ``torch.dtype``, a ``torch.device``,
    a ``torch.layout``, a ``torch.memory_format``, or a tuple, list, set, or dict of them hashes its type.
    A callable without ``__code__``, such as ``functools.partial``, hashes its type.
    A function wrapped by ``functools.wraps`` hashes the wrapper.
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
        return [value.co_code.hex(), value.co_exceptiontable.hex(), names, counts, _described(value.co_consts)]
    if isinstance(value, tuple):
        return [_described(item) for item in value]
    # An operator schema default of type int[] or float[] is a list.
    if isinstance(value, list):
        return ["list", *(_described(item) for item in value)]
    if isinstance(value, dict):
        return ["dict", *([_described(key), _described(item)] for key, item in value.items())]
    if isinstance(value, slice):
        return ["slice", _described((value.start, value.stop, value.step))]
    if isinstance(value, (set, frozenset)):
        return [type(value).__name__, *sorted(repr(_described(item)) for item in value)]
    # repr gives "nan" for NaNs of either sign.
    if isinstance(value, float):
        return [type(value).__qualname__, struct.pack("<d", value).hex()]
    if isinstance(value, complex):
        return [type(value).__qualname__, struct.pack("<dd", value.real, value.imag).hex()]
    if value is None or isinstance(
        value, (bool, int, str, bytes, torch.dtype, torch.device, torch.layout, torch.memory_format)
    ):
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
