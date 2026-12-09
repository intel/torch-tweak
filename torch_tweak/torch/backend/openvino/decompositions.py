# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Decompositions of operators that OVC cannot convert."""

from __future__ import annotations

import dis
import inspect
import struct
from collections.abc import Callable, Mapping
from types import CodeType, FunctionType
from typing import Any

import torch
from torch._ops import OpOverload, OpOverloadPacket

from torch_tweak.utils.hashing import hash_string

_decompositions: dict[OpOverload, Callable[..., Any]] = {}
_pure_decompositions: dict[OpOverload, Callable[..., Any]] = {}
# bool is its own type here. It is a subclass of int, and its repr is not the number.
_EXACT_VALUE_TYPES = (
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    torch.dtype,
    torch.device,
    torch.layout,
    torch.memory_format,
)


def register_decomposition(op: OpOverload, decomposition: Callable[..., Any], *, pure: bool = False) -> None:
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

    Pass ``pure=True`` when the result of ``decomposition`` depends only on its arguments and on what ``fingerprint``
    hashes: it captures no value, and the globals it reads and the functions it calls do not change.
    ``decomposition`` is a function.
    An object that only claims to be one is rejected.
    A bound method, a classmethod, ``functools.partial``, and a function that captures a value are rejected, because
    the hash misses the bound value.
    A default or constant that ``fingerprint`` hashes only as its type, such as a list or a tensor, is rejected too.
    So is a subclass of a hashed type, such as ``enum.IntEnum`` or a ``NamedTuple``, because the hash does not
    identify the subclass.
    A ``set`` or ``frozenset`` is rejected, because its iteration order is not in the hash.
    A set literal of constants in the function body compiles to a ``frozenset``, so it is rejected the same way.
    A set built at runtime, such as ``{2, 3}`` or ``{*items, *more}``, is rejected too.
    ``torch.device``, ``torch.layout``, and ``torch.memory_format`` are hashed by value, as ``torch.dtype`` is.
    ``OpenVINOBackend`` with ``reuse_ir`` then compiles an IR that ``decomposition`` changed, in any process, instead
    of converting the module again.
    This holds only when every decomposition registered when the backend is created is pure.
    One that is not makes the backend convert every module that a decomposition changes.

    Raises:
        TypeError: ``op`` is not an overload, such as ``torch.ops.mylib.op`` instead of ``torch.ops.mylib.op.default``,
            or ``pure`` is True and ``decomposition`` is not a function, captures a value, is wrapped by
            ``functools.wraps``, or contains a value that ``fingerprint`` does not identify.
    """
    if not isinstance(op, OpOverload):
        if isinstance(op, OpOverloadPacket):
            overloads = " or ".join(f"torch.ops.{op}.{name}" for name in op.overloads())
        else:
            overloads = "torch.ops.<namespace>.<name>.default"
        raise TypeError(f"register_decomposition needs an overload such as {overloads}, not {op!r}")
    # isinstance trusts __class__. An instance can claim to be a function.
    if pure and type(decomposition) is not FunctionType:
        raise TypeError(f"A pure decomposition needs a function, not {type(decomposition).__name__}")
    if pure and (wrapped := inspect.unwrap(decomposition)) is not decomposition:
        name = getattr(wrapped, "__qualname__", type(wrapped).__qualname__)
        raise TypeError(
            f"A pure decomposition cannot be a wrapper: fingerprint hashes the wrapper, not {name}. "
            "Register the function without its decorator."
        )
    if pure and decomposition.__closure__:
        names = ", ".join(decomposition.__code__.co_freevars)
        raise TypeError(f"A pure decomposition cannot capture {names}: fingerprint misses the captured value.")
    if pure and (kind := _unidentified(decomposition)) is not None:
        raise TypeError(f"A pure decomposition cannot use a {kind}: fingerprint does not identify it.")
    _decompositions[op] = decomposition
    if pure:
        _pure_decompositions[op] = decomposition
    else:
        _pure_decompositions.pop(op, None)


def registered_decompositions() -> dict[OpOverload, Callable[..., Any]]:
    """Returns a copy of the registered decompositions."""
    return dict(_decompositions)


def fingerprint(decomposition: Callable[..., Any]) -> str:
    """Hashes the instructions, names, constants and defaults of ``decomposition``.

    A changed function then names a different backend, and a published selection measured with the old one is
    not restored.
    The hash leaves out the file and the line of the function, so an unchanged function keeps its hash.
    It does not cover the values that ``decomposition`` captures, the globals it reads, or the functions it calls.
    A default or constant other than None, a number, a string, bytes, a slice, a ``torch.dtype``, a ``torch.device``,
    a ``torch.layout``, a ``torch.memory_format``, or a tuple or set of them hashes its type.
    A callable without ``__code__``, such as ``functools.partial``, hashes its type.
    A function wrapped by ``functools.wraps`` hashes the wrapper.
    """
    return _digest(decomposition)[:8]


def reusable_ir_marker(decompositions: Mapping[OpOverload, Callable[..., Any]], *, registry: bool = True) -> str | None:
    """Names an IR that ``decompositions`` changed, the same way in every process.

    None when ``decompositions`` is empty, a pure decomposition contains a value that ``fingerprint`` does not
    identify, or, when ``registry`` is true, one of them is not registered with ``pure=True``.
    ``registry`` is false for a backend that already recorded that its decompositions were pure.
    A registration made after that backend was created does not change its name.
    """
    if not decompositions or (
        registry and any(_pure_decompositions.get(op) is not fn for op, fn in decompositions.items())
    ):
        return None
    if any(_unidentified(fn) is not None for fn in decompositions.values()):
        return None
    # The full digest, because the 32 bits of fingerprint collide for functions that differ in one constant.
    return "\n".join(sorted(f"{op}@{_digest(fn)}" for op, fn in decompositions.items()))


def _digest(decomposition: Callable[..., Any]) -> str:
    code = getattr(decomposition, "__code__", None)
    if code is None:
        return hash_string(repr(type(decomposition)))
    kwdefaults = sorted((decomposition.__kwdefaults__ or {}).items())
    return hash_string(repr([_described(code), _described(decomposition.__defaults__), _described(tuple(kwdefaults))]))


def _described(value: Any) -> Any:
    """Describes ``value`` the same way in every process: without addresses and with sets in sorted order."""
    if isinstance(value, CodeType):
        counts = (value.co_argcount, value.co_posonlyargcount, value.co_kwonlyargcount, value.co_flags)
        names = (value.co_names, value.co_varnames, value.co_freevars, value.co_cellvars)
        return [value.co_code.hex(), value.co_exceptiontable.hex(), names, counts, _described(value.co_consts)]
    if isinstance(value, tuple):
        return [_described(item) for item in value]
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


def _unidentified(decomposition: Callable[..., Any]) -> str | None:
    """Returns the type name of a value in ``decomposition`` that ``fingerprint`` does not identify."""
    kwdefaults = decomposition.__kwdefaults__
    # The interpreter reads the stored items. A dict subclass can override the methods _digest calls.
    if kwdefaults is not None and type(kwdefaults) is not dict:
        return type(kwdefaults).__qualname__
    return _unhashed_type((decomposition.__defaults__, tuple((kwdefaults or {}).items()), decomposition.__code__))


def _unidentified_code(code: CodeType) -> str | None:
    """Returns the type name of a value in ``code`` that ``fingerprint`` does not identify."""
    # _described hashes repr(co_names) and co_exceptiontable.hex(). A subclass can override both.
    if type(code.co_names) is not tuple:
        return type(code.co_names).__qualname__
    if type(code.co_exceptiontable) is not bytes:
        return type(code.co_exceptiontable).__qualname__
    # A set built here is not a constant. Its iteration order depends on PYTHONHASHSEED.
    if any(instruction.opname in {"BUILD_SET", "SET_ADD", "SET_UPDATE"} for instruction in dis.get_instructions(code)):
        return "set"
    return _unhashed_type(code.co_consts)


def _unhashed_type(value: Any) -> str | None:
    """Returns the type name of a value ``fingerprint`` does not identify."""
    if value is None or value is Ellipsis or value is NotImplemented:
        return None
    if type(value) is CodeType:
        return _unidentified_code(value)
    if type(value) is slice:
        return _unhashed_type((value.start, value.stop, value.step))
    # A NamedTuple is a tuple, and iteration drops its field names.
    # A set is not walked: its iteration order depends on PYTHONHASHSEED.
    if type(value) is tuple:
        for item in value:
            if (found := _unhashed_type(item)) is not None:
                return found
        return None
    # `in` uses ==. A metaclass can make its type compare equal to every allowed type.
    if any(type(value) is kind for kind in _EXACT_VALUE_TYPES):
        return None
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
