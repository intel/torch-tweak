# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tunes every new input shape on its first call, inside the process that serves it."""

import contextlib
import enum
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import tempfile
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import torch
import torch.nn as nn

try:
    import fcntl
except ImportError:
    fcntl = None

from torch_tweak.torch.backend.backend import Backend, BackendUnavailableError
from torch_tweak.torch.backend.openvino import OpenVINOBackend, OpenVINOBackendConfig
from torch_tweak.torch.checkpoint.checkpoint_header import tuning_environment
from torch_tweak.torch.config import (
    PUBLISHED_CACHE_MAX_BYTES_VARIABLE,
    torch_tweak_cache_dir,
    torch_tweak_published_cache_max_bytes,
)
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.output_capturing import call_and_check_collected_outputs
from torch_tweak.torch.module.sample_metadata import CHECKPOINTABLE_VALUE_TYPES, SampleMetadata
from torch_tweak.torch.module.tunable_module import sanitize_model_name
from torch_tweak.torch.task.correctness import CorrectnessMismatchError, check_outputs_match
from torch_tweak.torch.tune_strategy import HighestThroughputStrategy, NoCorrectBackendError
from torch_tweak.torch.tune_strategy.default_backends import default_backends
from torch_tweak.torch.tune_strategy.highest_throughput_strategy import DEFAULT_MIN_SPEEDUP
from torch_tweak.torch.tune_strategy.tune_strategy import TuneStrategy
from torch_tweak.torch.utils.compile import RecompileLimitError
from torch_tweak.torch.utils.memory import keep_process_state
from torch_tweak.torch.utils.module import get_module_device, tensor_digest, weights_fingerprint
from torch_tweak.torch.utils.xpu import is_device_failure, raise_if_device_failed, stop_on_device_failure
from torch_tweak.utils.permissions import secure_file, secure_mkdir

logger = getLogger(__name__)

SELECTED_BACKEND_FILE = "selected_backend.txt"
PRIVATE_DIR_PREFIX = "private-"
PRIVATE_DIR_LOCK = ".lock"
LINKED_FILE_MIN_BYTES = 1 << 20
# An inference refreshes the mtime of its published selection at most this often, since a write on every call
# would slow the hot path.
PUBLISHED_MARKER_TOUCH_INTERVAL_SECONDS = 60
# The model key and the digest of `_published_dir` name the two levels of a published selection this way.
PUBLISHED_NAME = re.compile(r"[0-9a-f]{16}")


def borrowed_module_strategy(
    device: torch.device,
    *,
    weight_copies: bool = True,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
) -> HighestThroughputStrategy:
    """Measures every default backend for `device` and keeps the fastest, without moving the module.

    OpenVINO keeps the module on its device after conversion, so the backends tuned for other shapes keep
    pointing at the weights.
    It also reuses the IR that an earlier process converted for the same weights and shapes.
    `weight_copies=False` leaves out the backends that hold their own copy of the weights, such as OpenVINO.
    """
    backends = [
        OpenVINOBackend(OpenVINOBackendConfig(offload_module=False, reuse_ir=True))
        if isinstance(backend, OpenVINOBackend)
        else backend
        for backend in default_backends(device)
        if weight_copies or not backend.holds_weight_copy
    ]
    strategy = HighestThroughputStrategy(backends=backends, min_speedup=min_speedup)
    strategy.enable_find_max_batch_size(False)
    return strategy


def _is_on(tensor: torch.Tensor, device: torch.device) -> bool:
    return tensor.device.type == device.type and device.index in (None, tensor.device.index)


def _misplaced(module: nn.Module, device: torch.device) -> list[str]:
    tensors = itertools.chain(module.named_parameters(), module.named_buffers())
    return [name for name, tensor in tensors if not _is_on(tensor, device)]


def _lock_private_dir(path: Path) -> int | None:
    """Locks `path` until the process closes the returned descriptor or ends in any way, SIGKILL included.

    The lock file gets its final name only after it is locked, so no other process sees it unlocked.
    None when the file system cannot lock it. `path` then has no lock file, and no other process removes it.
    """
    if fcntl is None:
        return None
    pending = path / f"{PRIVATE_DIR_LOCK}-pending"
    descriptor = os.open(pending, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        logger.warning("Cannot lock %s. A process killed before removing it leaves it behind.", path, exc_info=True)
        return None
    try:
        os.rename(pending, path / PRIVATE_DIR_LOCK)
    except OSError:
        os.close(descriptor)
        raise
    return descriptor


def _remove_private_dir(path: Path, lock: int | None) -> None:
    # An NFS client keeps an unlinked file that is still open as `.nfs*`, so `rmtree` would leave `path`.
    try:
        if lock is not None:
            os.close(lock)
    finally:
        shutil.rmtree(path, ignore_errors=True)
    if os.path.exists(path):
        logger.warning("Cannot remove the private directory %s", path)


def _remove_abandoned_private_dirs(parent: Path) -> None:
    """Removes the private directories of processes that ended without removing them, for example on SIGTERM.

    A directory without a lock file is kept: its owner may not have locked it yet.
    """
    if fcntl is None:
        return
    for path in parent.glob(f"{PRIVATE_DIR_PREFIX}*"):
        try:
            descriptor = os.open(path / PRIVATE_DIR_LOCK, os.O_RDWR)
        except OSError:
            continue
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(descriptor)
            continue
        logger.info("Removing the private directory of an ended process: %s", path)
        _remove_private_dir(path, descriptor)


_PUBLISHED_SIZES: dict[Path, tuple[int, int]] = {}


def _published_entries(cache_dir: Path) -> list[tuple[int, int, Path]]:
    """The mtime and inode of the marker, and the path of every published selection under `cache_dir`, oldest first."""
    entries = []
    for selected in cache_dir.glob(f"*/*/*/{SELECTED_BACKEND_FILE}"):
        published = selected.parent
        if not (PUBLISHED_NAME.fullmatch(published.name) and PUBLISHED_NAME.fullmatch(published.parent.name)):
            continue
        try:
            marker = selected.stat()
        except OSError:
            continue
        entries.append((marker.st_mtime_ns, marker.st_ino, published))
    return sorted(entries, key=lambda entry: (entry[0], entry[2]))


def _file_stats(path: Path) -> Generator[os.stat_result]:
    """The `lstat` of every file under `path`, skipping one that vanished or cannot be read."""
    for root, _, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                yield os.lstat(os.path.join(root, name))


def _tree_bytes(path: Path) -> int:
    """The bytes of the files under `path`."""
    return sum(info.st_size for info in _file_stats(path))


def _has_shared_file(path: Path) -> bool:
    """Whether a file under `path` has another link, so removing `path` would not free that file."""
    return any(info.st_nlink > 1 for info in _file_stats(path))


def _unshared_bytes(path: Path) -> int:
    """The bytes of the files under `path` that removing `path` frees."""
    return sum(info.st_size for info in _file_stats(path) if info.st_nlink == 1)


def _published_size(published: Path, marker_inode: int) -> int:
    """The bytes under `published`, measured once per process for each selection.

    A restore changes only the mtime of the marker, and a selection published again replaces it, so the inode
    of the marker identifies the files that were measured.
    """
    measured = _PUBLISHED_SIZES.get(published)
    if measured is not None and measured[0] == marker_inode:
        return measured[1]
    size = _tree_bytes(published)
    _PUBLISHED_SIZES[published] = (marker_inode, size)
    return size


def _shapes_key(metadata: SampleMetadata) -> Hashable:
    """Names the place, shape, and dtype of every tensor, and every non-tensor value.

    `SampleMetadata` equality compares only tensor ranks, and only the LLM phase when `cache_position`
    is passed by name, so the key does not rely on it.
    """
    tensors = tuple((locator, spec.name, tuple(spec.shape), spec.dtype) for locator, spec in metadata.tensor_data)
    return metadata.llm_phase, tensors, metadata.other_data


def _copy_tensor_specs(metadata: SampleMetadata) -> SampleMetadata:
    """Copies `metadata` but shares its non-tensor values, which `forward` may have changed after `_defer` copied them.

    A strategy that finds the max batch size widens the tensor specs in place.
    """
    return deepcopy(metadata, {id(value): value for _, _, value in metadata.other_data})


@dataclass(frozen=True)
class _CallContext:
    """The thread-local modes and the stream of a call.

    A backend built under other modes can compile again or return another dtype.
    The copy of the inputs is written on the stream of the call, so it is read on that stream.
    """

    inference: bool
    grad: bool
    autocast: bool
    autocast_dtype: torch.dtype
    autocast_cache: bool
    device_type: str
    stream: torch.Stream | None

    @classmethod
    def current(cls, device: torch.device) -> "_CallContext":
        return cls(
            inference=torch.is_inference_mode_enabled(),
            grad=torch.is_grad_enabled(),
            autocast=torch.is_autocast_enabled(device.type),
            autocast_dtype=torch.get_autocast_dtype(device.type),
            autocast_cache=torch.is_autocast_cache_enabled(),
            device_type=device.type,
            stream=None if device.type == "cpu" else torch.accelerator.current_stream(device),
        )

    @contextmanager
    def applied(self) -> Generator[None]:
        # Autocast keeps the cast weights until the outermost autocast exits, whatever the dtype of the inner one.
        torch.clear_autocast_cache()
        try:
            # `inference_mode(False)` enables grad, so grad is set inside it.
            with (
                torch.inference_mode(self.inference),
                torch.set_grad_enabled(self.grad),
                torch.autocast(
                    self.device_type,
                    dtype=self.autocast_dtype,
                    enabled=self.autocast,
                    cache_enabled=self.autocast_cache,
                ),
                nullcontext() if self.stream is None else self.stream,
            ):
                yield
        finally:
            torch.clear_autocast_cache()


@dataclass
class _PendingShape:
    """The first call of a shape that waits for `OnlineTunedModule.tune_pending`."""

    sample: tuple[tuple, dict]
    input_spec: SampleMetadata
    output_spec: SampleMetadata
    context: _CallContext


class OnlineTunedModule:
    """Calls `module` through the backend tuned for the exact shapes of each call.

    The first call with new shapes runs `module`, then tunes those shapes with `strategy`.
    Later calls with the same shapes run the selected backend.
    The backends of at most `max_active_shapes` shapes stay active, the least recently used is deactivated first.
    Of the backends that hold their own copy of the weights, such as OpenVINO, at most `max_active_weight_copies`
    stay active.
    With the default strategy, a new shape chooses among the other backends once `max_active_weight_copies` shapes
    have selected such a backend, so that limit never deactivates one weight copy to activate another.
    A shape holds its place in that limit while recent calls use it; calls inside `untuned` count too. A new shape
    reclaims the place of a shape that no call used for `weight_copy_idle_calls` calls and `weight_copy_idle_seconds`
    seconds, and drops its backend only when the new shape selects a weight-copy backend. With `tune_on_call`, so
    does a shape that selected a backend without a weight copy while the limit was reached, when its place frees and
    a call meets it again; that call tunes the shape before it returns. When that tune fails, the shape keeps its
    backend and does not tune again until `reset`. A call with the reclaimable shape before its place is reclaimed
    keeps its place.
    A new shape deactivates every backend before it tunes or restores, so the memory of other shapes does not
    decide which backend wins, and an XPU graph never replays weights that a candidate moved and moved back.
    Returning to a deactivated shape activates its backend again, which can record or compile it again.
    Activation and out-of-memory retries are described in the tuning guide (`docs/guides/tuning.md`).
    A `forward` that changes the module state or its inputs repeats the changes made before the error.
    Tuning, switching shapes, and `reset` leave the torch.compile state and the garbage collector of the process
    alone, since the process owns other compiled code and may be inside a loop that a collection disturbs.
    A shape whose backend would pass `torch._dynamo.config.accumulated_recompile_limit` compilations of one
    `forward` fails to tune and runs `module`.
    A `forward` that dynamo stopped compiling stays in eager for every shape, and so do the backends that compile it.
    Dynamo stops after the process compiled it past `recompile_limit` outside Torch Tweak, or after a shape that it
    could not trace.
    Each new non-tensor value tunes apart, so pass a value that changes on every call as a tensor.
    The backends run under `torch.no_grad`, so only the first call with new shapes records autograd history.

    Inside `with untuned():`, calls do not tune their shapes. See `untuned`.

    With `tune_on_call=False`, the first call with new shapes runs `module`, keeps a copy of its inputs, and returns.
    Such a call does not tune or restore a published selection and does not fingerprint the weights for publishing.
    It still runs the weight check; a changed weight or revision drops every tuned and pending shape.
    Otherwise it does not deactivate a backend, except for the out-of-memory retry of the module call.
    `tune_pending` restores or tunes the kept shapes later, when the caller has no request to serve.
    It does so under the inference, grad, and autocast modes and on the stream of the first call of each shape.

    Each instance tunes in a private directory under `<cache>/<name>`, since a backend reads its files again
    when it activates. `reset` removes that directory, and so does the end of the instance or of the process.
    The selected backend and its files are then published to `<cache>/<name>/<model>/<shapes>`.
    `<model>` covers the weights, the settings, `repr(module)` and `tuning_environment()`.
    The settings are the buffers that `state_dict()` leaves out, the training mode, the
    attributes that hold a number, a string, an enum, a dtype, a tensor, a NumPy array, or a list, tuple, or dict of
    those, and the configs of diffusers and transformers, as they are after the first call with those shapes.
    Any other value, such as a callable, counts as one placeholder.
    `<shapes>` also covers the device type, the strategy and the descriptions of the candidate backends this process
    can run, so a process that cannot run a candidate, such as OpenVINO on an XPU without Level Zero interop,
    publishes and restores apart.
    With the default strategy, the candidates of a shape also depend on the weight copies the earlier shapes
    selected, so a process that meets the shapes in another order tunes them again.
    A later process with the same model builds the published backend for those shapes and skips tuning.
    When that backend does not match the module output of the first call, as the correctness check of `strategy`
    decides, the process removes the published directory and tunes the shapes again.
    A module that gives another output for the same input is not compared, as in `TuneStrategy.tune`.
    Before it tunes and after it publishes, an instance removes the selections under `<cache>` restored,
    inferred, or published longest ago until they fit `TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES`, 64 GiB
    unless set. 0 sets no limit. A successful restore and an inference refresh that order, the inference at
    most once a minute. It keeps the selection it published and newer ones, even over the limit, and then
    warns. A process keeps running a backend whose selection another process removed.
    A removal frees only the bytes that no running process links, since a published file of 1 MiB or more is
    a hard link to the private file of the process that published or restored it. So a selection that a
    running process still links stays published, and becomes removable after those processes end or reset.
    A new instance also removes the private directories of processes that ended without removing them.
    It tells them apart with `flock`, so processes on different hosts share the cache only on a file system
    whose `flock` locks across hosts.

    The module stays where it is and keeps its `forward`. Its owner can keep calling and patching it.
    By default every call compares the address and the autograd version counter of every parameter of the last
    build, and drops every tuned shape when one differs; `mark_dirty` and `revision` cover the changes this does
    not see. A backend serves the weights it was built on: a change the owner makes drops every shape, while a
    change a backend makes while building or activating keeps that shape and drops every other tuned shape, since
    only that backend built on the new values. `forward` must not replace a parameter or buffer, since an active
    XPU graph of another shape keeps reading the replaced one.
    Every parameter and buffer of `module` must already be on `device`, since the backends build on that device and
    leave the module there.

    When no backend of `strategy` runs a shape, or its backend fails to activate again, the call still returns
    the module output. The error is logged, and later calls with that shape run `module` without a backend until
    `reset` or `mark_dirty`.
    So do calls whose inputs cannot be copied, and calls with a non-tensor input that cannot be hashed.
    So do calls with a shape whose first call added to the `hidden_states` or `attentions` that transformers collects.
    Any other error from tuning reaches the caller, and the next call with that shape tunes again.
    A failure of the XPU runtime reaches the caller as `DeviceFailedError` instead of running `module`,
    since the next work on the device can hang the process. When copying the inputs, tuning, or activating fails that
    way, later calls with that shape run `module` without a backend.

    Not thread safe: call it from one thread at a time.
    """

    def __init__(
        self,
        module: nn.Module,
        name: str,
        strategy: TuneStrategy | None = None,
        device: torch.device | None = None,
        *,
        min_speedup: float | None = None,
        max_active_shapes: int = 4,
        max_active_weight_copies: int = 1,
        weight_copy_idle_calls: int = 10,
        weight_copy_idle_seconds: float = 300.0,
        tune_on_call: bool = True,
        max_pending_shapes: int = 16,
        track_weights: bool = True,
        revision: Callable[[], int] | None = None,
    ):
        """Initializes module.

        Args:
            module: Module with all its parameters and buffers on `device`.
            name: Names the cache directory of the private and the published graphs.
            strategy: Tunes each new shape. Defaults to `borrowed_module_strategy(device, min_speedup)`.
                Its backends must leave `module` and its weights on `device`, at the same addresses, since an
                active XPU graph of another shape keeps reading them.
                `OpenVINOBackendConfig(offload_module=False)` and `TorchAOBackendConfig(offload_module=False)`
                do that.
                A call that tunes and finds a parameter or buffer moved off `device` raises `ValueError`.
            device: Device to tune and run on. Defaults to the device of the module parameters, or of its
                buffers when it has no parameters.
            min_speedup: The throughput of another backend over that of `TorchEagerBackend` at which it wins
                with the default strategy. `None` uses `DEFAULT_MIN_SPEEDUP`, 1.01. Pass either `min_speedup`
                or `strategy`, not both.
            max_active_shapes: Shapes whose backends stay active at once. Each active XPU graph keeps its own
                memory pool. Lower it when the owner of the module runs out of device memory, or when
                "Lower max_active_shapes" is logged.
            max_active_weight_copies: Active backends that hold their own copy of the weights, such as OpenVINO.
                With the default strategy, it is also the most shapes that hold such a backend at once.
                With another strategy, a shape past it deactivates the copy of another shape to activate its own,
                which compiles it again.
                Raise it when the device has room for more copies. Lower it when
                "or max_active_weight_copies" is logged.
            weight_copy_idle_calls: Calls after the last call with a shape that uses a weight-copy backend before a
                new shape can reclaim its place. Reclaiming also needs `weight_copy_idle_seconds` to pass.
                0 reclaims once the time window passes. Defaults to 10.
            weight_copy_idle_seconds: Seconds after the last call with a shape that uses a weight-copy backend before
                a new shape can reclaim its place. Reclaiming also needs `weight_copy_idle_calls` calls to pass.
                0 reclaims once the call window passes. Defaults to 5 minutes.
            tune_on_call: True restores or tunes a new shape inside the call that meets it.
                False runs `module` for a new shape, keeps one copy of its inputs, and returns.
                `tune_pending` restores or tunes that shape later, and until then its calls run `module`.
            max_pending_shapes: The most shapes that wait for `tune_pending`. Each keeps one copy of its inputs
                on their device. Further new shapes run `module` and are not kept, which is logged once.
            track_weights: Compares the address and version counter of every parameter on each call, and drops
                every tuned shape after one changes. Defaults to True. False turns off the per-parameter check;
                the backends keep serving the weights they were built on, so call `mark_dirty` when a change must
                reach them. A module that changes its parameters on every call, such as test-time adaptation, can
                turn it off. A `revision` callable is still read.
            revision: Zero-argument callable returning an integer counter that the caller owns. A different value
                drops every tuned shape, like `mark_dirty`. Use it when the code that changes the weights, buffers,
                attributes, or `forward` cannot import this class: that code only bumps the counter. Checked on
                calls that could use or tune a backend, and read even when `track_weights` is False. Keep it cheap,
                thread-safe, and non-raising, and bump it after the change is complete. The first value is read on
                the first checked call; `reset` reads it again.

        Raises:
            TypeError: `revision` is not callable.
            ValueError: `min_speedup` and `strategy` are both passed, or `min_speedup` is below 1 or NaN,
                `max_active_shapes`, `max_active_weight_copies`, or `max_pending_shapes` is below 1, or
                `TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES` is not a non-negative integer.
        """
        if revision is not None and not callable(revision):
            raise TypeError(f"revision must be a callable returning an int, got {type(revision).__name__}")
        if strategy is not None and min_speedup is not None:
            raise ValueError("Pass either min_speedup or strategy, not both")
        if max_active_shapes < 1 or max_active_weight_copies < 1:
            raise ValueError(
                "max_active_shapes and max_active_weight_copies must be at least 1,"
                f" got {max_active_shapes} and {max_active_weight_copies}"
            )
        if max_pending_shapes < 1:
            raise ValueError(f"max_pending_shapes must be at least 1, got {max_pending_shapes}")
        if weight_copy_idle_calls < 0:
            raise ValueError(f"weight_copy_idle_calls must be at least 0, got {weight_copy_idle_calls}")
        if not (math.isfinite(weight_copy_idle_seconds) and weight_copy_idle_seconds >= 0):
            raise ValueError(f"weight_copy_idle_seconds must be finite and at least 0, got {weight_copy_idle_seconds}")
        self._max_active_shapes = max_active_shapes
        self._max_active_weight_copies = max_active_weight_copies
        self._weight_copy_idle_calls = weight_copy_idle_calls
        self._weight_copy_idle_seconds = weight_copy_idle_seconds
        self._tune_on_call = tune_on_call
        self._max_pending_shapes = max_pending_shapes
        self._module = module
        self._name = sanitize_model_name(name)
        self._device = device or get_module_device(module)
        if self._device is None:
            raise ValueError("Pass `device` for a module without parameters and buffers.")
        misplaced = _misplaced(module, self._device)
        if misplaced:
            raise ValueError(
                f"Every parameter and buffer must be on {self._device} before tuning. Not on it: {misplaced[:3]}"
            )
        strategy_min_speedup = DEFAULT_MIN_SPEEDUP if min_speedup is None else min_speedup
        self._strategy = strategy or borrowed_module_strategy(self._device, min_speedup=strategy_min_speedup)
        self._strategy_without_copies = (
            None
            if strategy
            else borrowed_module_strategy(self._device, weight_copies=False, min_speedup=strategy_min_speedup)
        )
        self._backends: dict[Hashable, Backend] = {}
        # Least recently used first. A key is present only while its backend is active.
        self._active: OrderedDict[Hashable, Backend] = OrderedDict()
        self._failed: set[Hashable] = set()
        self._track_weights = track_weights
        self._revision = revision
        self._last_revision: int | None = None
        # Weak references, so a replaced parameter is not kept alive, and a freed one is detected.
        self._weight_refs: list[weakref.ref[nn.Parameter]] | None = None
        self._weight_baseline: tuple[tuple[int, int], ...] | None = None
        self._warned_unkeyed: set[tuple[type, str]] = set()
        self._warned_crowded: set[str] = set()
        self._weights_key: str | None = None
        self._graph_names = itertools.count()
        self._graph_dirs: dict[Hashable, Path] = {}
        self._untuned_depth = 0
        self._discarded_names = itertools.count()
        self._published_dirs: dict[Hashable, Path] = {}
        self._published_touched: dict[Hashable, float] = {}
        self._published_max_bytes = torch_tweak_published_cache_max_bytes()
        self._warned_over_limit = False
        # Arrival order. A key is in at most one of `_backends`, `_failed`, and `_pending`.
        self._pending: dict[Hashable, _PendingShape] = {}
        # The context of the first call of each shape `tune_pending` tuned, under which its backend activates again.
        self._contexts: dict[Hashable, _CallContext] = {}
        self._warned_full = False
        self._warned_weight_copy_switch = False
        self._call_count = 0
        # Only the weight-copy holders of the default strategy.
        self._last_calls: dict[Hashable, tuple[int, float]] = {}
        self._missed_weight_copies: set[Hashable] = set()
        self._create_private_dir()

    @property
    def backends(self) -> dict[Hashable, Backend]:
        """The selected backend of every tuned shape."""
        return self._backends

    @property
    def pending_shapes(self) -> int:
        """The number of shapes that wait for `tune_pending`."""
        return len(self._pending)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Runs the backend tuned for these shapes.

        New shapes run `module`. Outside `untuned`, they are then tuned, or kept for `tune_pending`
        with `tune_on_call=False`.
        """
        with keep_process_state():
            # A `try` instead of `stop_on_device_failure`, which costs a generator on every call.
            try:
                return self._call(args, kwargs)
            except Exception as error:
                raise_if_device_failed(error)
                raise

    def tune_pending(self, max_seconds: float | None = None, max_shapes: int | None = None) -> int:
        """Restores or tunes the shapes kept by calls with `tune_on_call=False`, on the calling thread, in arrival order.

        One shape takes as long as a first call with `tune_on_call=True`, and nothing interrupts it, so call this
        when no request is waiting. It must not run while another thread calls this instance.
        Each shape deactivates every backend first, as a new shape does with `tune_on_call=True`.
        A backend that changes the weights while it tunes or activates keeps that shape and drops the other tuned
        shapes, as it does on a call.
        At the end, also after an error, the backends that were active before and those it tuned activate again
        as far as `max_active_shapes` and `max_active_weight_copies` allow. The limits keep the shapes it tuned
        before those that were active, and the most recent first within each group.
        Each activates under the context of its first call, so any context the caller sets around this call
        must suit every shape of this instance.
        An activation that fails is logged and ends the activations. Each remaining shape activates on its next call.
        A shape that no backend runs is logged, leaves the queue, and runs `module` from then on.
        Any other error reaches the caller, and its shape goes to the back of the queue.
        An interrupt such as `KeyboardInterrupt` also requeues its shape but skips the activations at the end.

        Args:
            max_seconds: No shape starts once this many seconds have passed. A started shape finishes,
                and the activations at the end still run.
            max_shapes: No shape starts once this many have started, whatever their outcome.

        Returns:
            The number of shapes that now run a backend. 0 when `tune_on_call` is True, and when a limit is 0.

        Raises:
            ValueError: When `max_seconds` is negative or not finite, or `max_shapes` is negative.
            DeviceFailedError: When the XPU runtime fails while tuning a shape or activating its backend. The
                failed shape runs `module` from then on, and the caller has to start a new process.
        """
        if max_seconds is not None and not (math.isfinite(max_seconds) and max_seconds >= 0):
            raise ValueError(f"max_seconds must be finite and at least 0, got {max_seconds}")
        if max_shapes is not None and max_shapes < 0:
            raise ValueError(f"max_shapes must be at least 0, got {max_shapes}")
        if self._tune_on_call or max_seconds == 0 or max_shapes == 0:
            return 0
        deadline = None if max_seconds is None else monotonic() + max_seconds
        served = list(self._active)
        tuned = []
        with keep_process_state(), stop_on_device_failure():
            try:
                for started, key in enumerate(list(self._pending)):
                    if started == max_shapes or (deadline is not None and monotonic() >= deadline):
                        break
                    shape = self._pending.pop(key)
                    try:
                        backend, graph_dir = self._tune_pending_shape(key, shape)
                    except NoCorrectBackendError as error:
                        self._raise_if_device_failed(key, error)
                        self._mark_failed(key, "Every backend")
                        continue
                    except BaseException as error:
                        self._raise_if_device_failed(key, error)
                        self._pending[key] = shape
                        raise
                    self._graph_dirs[key] = graph_dir
                    self._active[key] = self._backends[key] = backend
                    self._contexts[key] = shape.context
                    self._remember_weight_copy_holder(key, backend)
                    tuned.append(key)
                    if not self._adopt_backend_weight_changes(key):
                        return 0
            except Exception as error:
                raise_if_device_failed(error)
                self._activate_most_recent(served + tuned)
                raise
            self._activate_most_recent(served + tuned)
        return sum(key in self._backends for key in tuned)

    @contextmanager
    def untuned(self) -> Generator[None]:
        """Runs the calls inside the block without tuning their shapes, such as a warm-up on dummy inputs.

        A call with shapes that have no selected backend runs `module` and nothing else.
        It does not copy the inputs, tune, restore a published selection, deactivate the active backends,
        or mark the shapes failed. Its `torch.OutOfMemoryError` reaches the caller without a second run.
        A new shape stays new: its first call after the block tunes it or restores its published selection,
        or with `tune_on_call=False` keeps it for `tune_pending`.
        A call with shapes that have a selected backend checks the weights and the revision as outside the block.
        On a change it drops every shape and runs `module` without tuning; otherwise it runs that backend.
        Blocks nest. A block covers every call to this instance until it ends, from any thread.
        """
        self._untuned_depth += 1
        try:
            yield
        finally:
            self._untuned_depth -= 1

    def mark_dirty(self, reason: str) -> None:
        """Drops every tuned and pending shape after a weight change that the automatic check cannot see.

        Call it after a write through `.data`, a write to an inference tensor inside `inference_mode`, a parameter
        that was added, a change to a buffer that is part of the weights, a change to an attribute that `forward`
        reads, or a patched `forward`. The next call tunes or restores a selection again, or with
        `tune_on_call=False` keeps the shape for `tune_pending`. When the code that makes the change cannot reach
        this instance, pass `revision` to the constructor instead.
        """
        logger.info("The weights of %s changed (%s). Tuning again on the next call.", self._name, reason)
        self._invalidate_weights()

    def reset(self) -> None:
        """Drops every tuned shape and every pending shape, and removes the private graph directory.

        The next call outside `untuned` restores a published selection for the current weights and settings or tunes
        again, or with `tune_on_call=False` keeps the shape for `tune_pending`.
        The next call that tunes or restores a shape creates a new private directory.
        When `revision` is given, this reads it and records the current value. A raise from `revision` reaches the
        caller: it must not raise, as the constructor says.
        An error from deactivating an active backend or from removing the directory is logged and not raised,
        so a caller can reset while it handles another exception. The tuned shapes are dropped either way.
        A failure of the XPU runtime while deactivating raises `DeviceFailedError`, and the directory is left to the
        finalizer. After any `DeviceFailedError`, the next work on the device can hang, including this reset.
        Start a new process instead.
        """
        try:
            with keep_process_state():
                self._deactivate_all_logging_errors()
        finally:
            self._active.clear()
            self._backends.clear()
            self._graph_dirs.clear()
            self._failed.clear()
            self._published_dirs.clear()
            self._published_touched.clear()
            self._weights_key = None
            self._pending.clear()
            self._contexts.clear()
            self._warned_full = False
            self._warned_weight_copy_switch = False
            self._call_count = 0
            self._last_calls.clear()
            self._missed_weight_copies.clear()
        self._private_dir = None
        try:
            self._remove_private_dir()
        except OSError:
            logger.warning("Removing the private directory failed for %s", self._name, exc_info=True)
        # A reset can follow a replaced parameter. The next check follows the parameters the module holds then.
        self._weight_refs = None
        self._weight_baseline = None
        if self._revision is not None:
            # Read now, so a change after this reset is new even if the next call tunes first.
            self._last_revision = self._revision()

    def _weight_signature(self) -> tuple[tuple[int, int], ...] | None:
        """The address and version counter of every tracked parameter, in `parameters()` order.

        An empty tuple means a tracked parameter was replaced and freed, which differs from any baseline.
        """
        refs = self._weight_refs
        if refs is None:
            return None
        signature = []
        for ref in refs:
            parameter = ref()
            if parameter is None:
                return ()
            try:
                address = parameter.data_ptr()
            except RuntimeError:
                # A sparse or nested parameter has no address. The weak reference still finds a replacement.
                address = id(parameter)
            try:
                version = parameter._version
            except RuntimeError:
                # An inference tensor has no version counter, and cannot be written in place outside inference mode.
                version = -1
            signature.append((address, version))
        return tuple(signature)

    def _refresh_weights(self) -> None:
        if not self._track_weights:
            self._weight_refs = None
            self._weight_baseline = None
            return
        self._weight_refs = [weakref.ref(parameter) for parameter in self._module.parameters()]
        self._weight_baseline = self._weight_signature()

    def _revision_changed(self) -> bool:
        """Whether the caller's revision counter differs from the last value read."""
        if self._revision is None:
            return False
        current = self._revision()
        if self._last_revision is None:
            self._last_revision = current
            return False
        if current == self._last_revision:
            return False
        self._last_revision = current
        return True

    def _weights_match_baseline(self) -> bool:
        """Whether every tracked parameter still has the address and version counter of the baseline."""
        refs = self._weight_refs
        baseline = self._weight_baseline
        if refs is None:
            return baseline is None
        if baseline is None or len(refs) != len(baseline):
            return False
        for index in range(len(refs)):
            parameter = refs[index]()
            if parameter is None:
                return False
            try:
                address = parameter.data_ptr()
            except RuntimeError:
                # A sparse or nested parameter has no address. The weak reference still finds a replacement.
                address = id(parameter)
            try:
                version = parameter._version
            except RuntimeError:
                # An inference tensor has no version counter, and cannot be written in place outside inference mode.
                version = -1
            expected_address, expected_version = baseline[index]
            if address != expected_address or version != expected_version:
                return False
        return True

    def _weights_changed(self) -> bool:
        if self._revision_changed():
            return True
        if not self._track_weights:
            return False
        if self._weight_refs is None:
            self._refresh_weights()
            return False
        return not self._weights_match_baseline()

    def _invalidate_weights(self) -> None:
        self.reset()
        self._refresh_weights()

    def _adopt_backend_weight_changes(self, keep: Hashable, weights_changed: bool | None = None) -> bool:
        """Keeps the backend of `keep` after a build or an activation changed the weights.

        Another shape may have prepacked or moved them, or `forward` may have changed them while a backend built
        on a sample. Every other shape was built on the old values. A backend that changes the weights while
        activating must read the changed values. In that case a shape that already failed stays failed until
        `reset`, and `_weights_key` and the private directory stay: they describe the weights the owner supplied,
        and the files of `keep`. A change in the caller's revision counter instead calls `reset`, which retries
        the failed shapes, removes the private directory, and drops every shape, including `keep`, since the
        caller's state changed. False then means the revision change dropped `keep`, so the caller must not run it.
        `weights_changed` is a check the caller already made, so the parameters are not checked twice.
        """
        if self._revision_changed():
            self._invalidate_weights()
            return False
        if weights_changed is None:
            weights_changed = self._track_weights and not self._weights_match_baseline()
        if not weights_changed:
            return True
        self._deactivate_all_logging_errors(keep=keep)
        for key in [key for key in self._backends if key != keep]:
            self._drop_backend(key)
        self._refresh_weights()
        return True

    def _warn_unkeyed(self, error: TypeError) -> None:
        error_kind = (type(error), str(error))
        if error_kind in self._warned_unkeyed:
            return
        logger.warning(
            "Cannot key a call to %s by its inputs. Such calls run the module without a backend.",
            self._name,
            exc_info=True,
        )
        self._warned_unkeyed.add(error_kind)

    def _raise_if_hash_failed_on_device(self, key: Hashable | None) -> None:
        """Raises a device failure behind a hash error, since a failed `dict` lookup replaces it without its cause."""
        try:
            hash(key)
        except Exception as error:
            raise_if_device_failed(error)

    def _call(self, args: tuple, kwargs: dict) -> Any:
        key: Hashable | None = None
        try:
            inputs = SampleMetadata.from_inputs(args, kwargs, strict=True)
            key = _shapes_key(inputs)
            backend = self._backends.get(key)
        except TypeError as error:
            self._raise_if_hash_failed_on_device(key)
            raise_if_device_failed(error)
            self._warn_unkeyed(error)
            if not self._untuned_depth and self._weights_changed():
                self._invalidate_weights()
            return self._run_module(args, kwargs)
        # `untuned` promises no side effect for a shape without a backend. A shape with one runs it as outside.
        if not self._untuned_depth or key in self._backends:
            if self._weights_changed():
                self._invalidate_weights()
                backend = self._backends.get(key)
        self._record_call(key, backend)
        if backend is not None:
            if (
                key in self._missed_weight_copies
                and self._tune_on_call
                and not self._untuned_depth
                and self._prepare_missed_retune(key)
            ):
                return self._tune_new_shape(key, inputs, args, kwargs)
            return self._infer(key, backend, args, kwargs)
        if self._untuned_depth:
            return self._module(*args, **kwargs)
        if key in self._failed or key in self._pending:
            return self._run_module(args, kwargs)
        return self._tune_new_shape(key, inputs, args, kwargs)

    def _tune_new_shape(self, key: Hashable, inputs: SampleMetadata, args: tuple, kwargs: dict) -> Any:
        """Restores or tunes a shape that has no backend, or keeps it for `tune_pending` with `tune_on_call=False`."""
        if not self._tune_on_call:
            return self._defer(key, inputs, args, kwargs)
        previous = self._backends.get(key)
        sample = self._copy_inputs_and_deactivate_all(key, args, kwargs, keep_backend=previous is not None)
        if sample is None:
            return self._run_module(args, kwargs)
        try:
            output, adds_to_collected_outputs = call_and_check_collected_outputs(lambda: self._run_module(args, kwargs))
            if adds_to_collected_outputs:
                return self._reject_collected_outputs(key, output, keep_backend=previous is not None)
            graph_spec = GraphSpec(
                name=str(next(self._graph_names)),
                input_spec=inputs,
                output_spec=SampleMetadata.from_outputs(output, strict=True),
            )
            if previous is None:
                self._tune_first_shape(key, graph_spec, sample, output)
            else:
                self._retune_shape(key, graph_spec, sample, output)
            return output
        finally:
            # The module call and the build may already have changed the weights, and the other shapes are stale.
            self._adopt_backend_weight_changes(key)

    def _tune_first_shape(self, key: Hashable, graph_spec: GraphSpec, sample: tuple[tuple, dict], output: Any) -> None:
        try:
            backend, graph_dir = self._restore_or_tune(key, graph_spec, sample, output)
        except Exception as error:
            self._raise_if_device_failed(key, error)
            if not isinstance(error, NoCorrectBackendError):
                raise
            self._mark_failed(key, "Every backend")
            return
        self._commit_backend(key, backend, graph_dir)

    def _retune_shape(self, key: Hashable, graph_spec: GraphSpec, sample: tuple[tuple, dict], output: Any) -> None:
        previous_published = (
            (self._published_dirs[key], self._published_touched.get(key, 0.0)) if key in self._published_dirs else None
        )
        self._published_dirs.pop(key, None)
        self._published_touched.pop(key, None)
        replaced = False
        try:
            backend, graph_dir = self._restore_or_tune(key, graph_spec, sample, output)
        except Exception as error:
            self._drop_and_raise_if_device_failed(key, error)
            step = "Every backend" if isinstance(error, NoCorrectBackendError) else "Tuning another backend"
            self._retune_failed(key, step)
        else:
            replaced = True
            self._drop_previous_backend(key)
            self._commit_backend(key, backend, graph_dir)
        finally:
            if not replaced and previous_published is not None:
                self._published_dirs[key], self._published_touched[key] = previous_published

    def _commit_backend(self, key: Hashable, backend: Backend, graph_dir: Path) -> None:
        self._graph_dirs[key] = graph_dir
        self._active[key] = self._backends[key] = backend
        self._remember_weight_copy_holder(key, backend)

    def _retune_failed(self, key: Hashable, step: str) -> None:
        self._missed_weight_copies.discard(key)
        logger.warning("%s failed for %s. This shape keeps its previous backend.", step, self._name, exc_info=True)

    def _defer(self, key: Hashable, inputs: SampleMetadata, args: tuple, kwargs: dict) -> Any:
        """Runs `module` for a new shape and keeps a copy of its inputs for `tune_pending`."""
        if len(self._pending) >= self._max_pending_shapes:
            self._warn_full()
            return self._run_module(args, kwargs)
        context = _CallContext.current(self._device)
        try:
            sample = deepcopy((args, kwargs))
        except Exception as error:
            self._raise_if_device_failed(key, error)
            self._mark_failed(key, "Copying the inputs")
            return self._run_module(args, kwargs)
        output, adds_to_collected_outputs = call_and_check_collected_outputs(lambda: self._run_module(args, kwargs))
        if adds_to_collected_outputs:
            return self._reject_collected_outputs(key, output)
        self._pending[key] = _PendingShape(sample, inputs, SampleMetadata.from_outputs(output, strict=True), context)
        return output

    def _reject_collected_outputs(self, key: Hashable, output: Any, *, keep_backend: bool = False) -> Any:
        """Marks a shape whose first call added to the outputs transformers collects, and returns `output`."""
        ending = (
            "This shape keeps its previous backend."
            if keep_backend
            else "This shape runs the module without a backend."
        )
        logger.warning(
            "%s adds to the `hidden_states` or `attentions` that transformers collects for the caller, and a "
            "backend does not run the hooks that do it. %s",
            self._name,
            ending,
        )
        if not keep_backend:
            self._failed.add(key)
        self._missed_weight_copies.discard(key)
        return output

    def _tune_pending_shape(self, key: Hashable, shape: _PendingShape) -> tuple[Backend, Path]:
        """Restores or tunes `shape` on a copy, so a failed attempt leaves `shape` as its first call kept it."""
        with shape.context.applied():
            self._deactivate_all()
            sample = deepcopy(shape.sample)
            # A pending shape keeps no output, so the module gives again the output that a restored backend must
            # match.
            output = self._run_module_on_a_copy(sample)
            graph_spec = GraphSpec(
                str(next(self._graph_names)), _copy_tensor_specs(shape.input_spec), shape.output_spec
            )
            return self._restore_or_tune(key, graph_spec, sample, output)

    def _activate_most_recent(self, keys: list[Hashable]) -> None:
        """Activates the backends of the last `keys` that fit the active limits, the oldest of them first."""
        kept: list[Hashable] = []
        weight_copies = 0
        for key in reversed(keys):
            if len(kept) == self._max_active_shapes:
                break
            backend = self._backends.get(key)
            if backend is None or backend.holds_weight_copy and weight_copies == self._max_active_weight_copies:
                continue
            weight_copies += backend.holds_weight_copy
            kept.append(key)
        for key in reversed(kept):
            if key in self._active:
                continue
            if not self._activate_again(key):
                break
        for key in reversed(kept):
            if key in self._active:
                self._active.move_to_end(key)

    def _activate_again(self, key: Hashable) -> bool:
        """Activates one backend again. False when the remaining backends must stay inactive."""
        try:
            with self._contexts[key].applied():
                self._backends[key].activate()
        except Exception as error:
            raise_if_device_failed(error)
            logger.warning("Activating the backend again failed for %s", self._name, exc_info=True)
            return False
        self._active[key] = self._backends[key]
        self._mark_published_used(key)
        weights_changed = self._track_weights and not self._weights_match_baseline()
        if not self._adopt_backend_weight_changes(key, weights_changed):
            return False
        # The backends that did not activate yet were built on the weights this activation changed.
        return not weights_changed

    def _deactivate_all(self) -> None:
        for active_key in list(self._active):
            self._deactivate(active_key)

    def _warn_weight_copy_switch(self) -> None:
        if not self._warned_weight_copy_switch:
            self._warned_weight_copy_switch = True
            logger.warning(
                "%s deactivates the weight copy of one shape to activate another, and compiles again on each switch."
                " Raise max_active_weight_copies, or pass a strategy without such backends.",
                self._name,
            )

    def _warn_full(self) -> None:
        if not self._warned_full:
            self._warned_full = True
            logger.warning(
                "%s keeps %d pending shapes, its max_pending_shapes. New shapes run the module and are not kept.",
                self._name,
                len(self._pending),
            )

    def _infer(self, key: Hashable, backend: Backend, args: tuple, kwargs: dict) -> Any:
        if key in self._active:
            self._active.move_to_end(key)
        elif not self._activate(key, backend):
            return self._run_module(args, kwargs)
        else:
            # Recording or compiling may run the module, and its forward may change the weights.
            if not self._adopt_backend_weight_changes(key):
                return self._run_module(args, kwargs)
        self._mark_published_used(key)
        return self._run_alone_on_oom("Inference", key, backend, backend.infer, args, kwargs)

    def _run_module(self, args: tuple, kwargs: dict) -> Any:
        return self._run_alone_on_oom("Running the module", None, None, self._module, args, kwargs)

    def _run_module_on_a_copy(self, sample: tuple[tuple, dict]) -> Any:
        """Runs `module` on a copy of `sample` without grad, so the copy is released when the call returns."""
        args, kwargs = deepcopy(sample)
        with torch.no_grad():
            return self._module(*args, **kwargs)

    def _run_alone_on_oom(
        self, step: str, key: Hashable | None, backend: Backend | None, run: Callable, args: tuple, kwargs: dict
    ) -> Any:
        """Runs `run`, and once more after an out-of-memory error when other shapes had active backends.

        The second run follows the deactivation of the backends of shapes other than `key`, unless one stays active.
        """
        try:
            return run(*args, **kwargs)
        except torch.OutOfMemoryError as error:
            self._raise_if_device_failed(key, error)
            others = [other for active, other in self._active.items() if active != key]
            if not others:
                raise
            first_error = repr(error)
        # Retried outside `except`: the handled exception holds the tensors of the failed call.
        self._deactivate_all_logging_errors(keep=key)
        if any(active != key for active in self._active):
            raise torch.OutOfMemoryError(f"{first_error}, and another backend stays active")
        output = run(*args, **kwargs)
        self._warn_crowded(step, others, backend, first_error)
        return output

    def _copy_inputs_and_deactivate_all(
        self, key: Hashable, args: tuple, kwargs: dict, *, keep_backend: bool = False
    ) -> tuple[tuple, dict] | None:
        """Copies the inputs of a new shape, then deactivates every backend. None when the copy fails.

        A failed copy leaves the backends active, unless it ran out of memory: that copy is retried once
        the backends have released their memory.
        """
        try:
            sample = deepcopy((args, kwargs))
        except torch.OutOfMemoryError as error:
            self._raise_if_device_failed(key, error)
            sample = None
        except Exception as error:
            self._raise_if_device_failed(key, error)
            self._input_copy_failed(key, keep_backend=keep_backend)
            return None
        self._deactivate_all()
        if sample is not None:
            return sample
        try:
            return deepcopy((args, kwargs))
        except Exception as error:
            self._raise_if_device_failed(key, error)
            self._input_copy_failed(key, keep_backend=keep_backend)
            return None

    def _input_copy_failed(self, key: Hashable, *, keep_backend: bool) -> None:
        if keep_backend:
            self._missed_weight_copies.discard(key)
            logger.warning(
                "Copying the inputs failed for %s. This shape keeps its previous backend.", self._name, exc_info=True
            )
        else:
            self._mark_failed(key, "Copying the inputs")

    def _activate(self, key: Hashable, backend: Backend) -> bool:
        """Activates the backend of `key` after evicting the least recently used ones. False when it fails.

        A backend that fails next to other active backends is activated once more after they are deactivated,
        unless one of them stays active.
        """
        if backend.holds_weight_copy:
            while sum(active.holds_weight_copy for active in self._active.values()) >= self._max_active_weight_copies:
                self._warn_weight_copy_switch()
                self._deactivate(next(k for k, active in self._active.items() if active.holds_weight_copy))
        while len(self._active) >= self._max_active_shapes:
            self._deactivate(next(iter(self._active)))
        others = list(self._active.values())
        try:
            backend.activate()
        except Exception as error:
            self._drop_and_raise_if_device_failed(key, error)
            if not others:
                self._drop_failed(key)
                return False
            first_error = repr(error)
        else:
            self._active[key] = backend
            return True
        # Retried outside `except`: the handled exception holds the frames of the failed activation and their
        # device memory.
        self._deactivate_all_logging_errors()
        try:
            if self._active:
                raise RuntimeError(f"{first_error}, and another backend stays active")
            backend.activate()
        except Exception as error:
            self._drop_and_raise_if_device_failed(key, error)
            self._drop_failed(key)
            return False
        self._active[key] = backend
        self._warn_crowded("Activating the backend", others, backend, first_error)
        return True

    def _warn_crowded(self, step: str, others: list[Backend], backend: Backend | None, first_error: str) -> None:
        limits = f"max_active_shapes, now {self._max_active_shapes}"
        if backend is not None and backend.holds_weight_copy and any(other.holds_weight_copy for other in others):
            limits += f", or max_active_weight_copies, now {self._max_active_weight_copies}"
        if limits in self._warned_crowded:
            return
        logger.warning(
            "%s failed next to %d active backends for %s and passed after they were deactivated: %s."
            " Lower %s, when the backends do not fit the device together.",
            step,
            len(others),
            self._name,
            first_error,
            limits,
        )
        self._warned_crowded.add(limits)

    def _drop_failed(self, key: Hashable) -> None:
        self._drop_backend(key)
        self._mark_failed(key, "Activating the backend")

    def _deactivate(self, key: Hashable) -> None:
        """Deactivates the backend of `key`. A backend still active after an error stays, and the next eviction retries."""
        backend = self._active[key]
        try:
            backend.deactivate()
        finally:
            if not backend.is_active:
                del self._active[key]

    def _deactivate_all_logging_errors(self, keep: Hashable | None = None) -> None:
        for key in [active for active in self._active if active != keep]:
            try:
                self._deactivate(key)
            except Exception as error:
                raise_if_device_failed(error)
                logger.warning("Deactivating the backend failed for %s", self._name, exc_info=True)

    def _raise_if_device_failed(self, key: Hashable | None, error: BaseException) -> None:
        if is_device_failure(error):
            # `_failed` holds only shapes without a backend.
            if key is not None and key not in self._backends:
                self._failed.add(key)
            raise_if_device_failed(error)

    def _drop_and_raise_if_device_failed(self, key: Hashable, error: Exception) -> None:
        if is_device_failure(error):
            self._drop_backend(key)
            self._raise_if_device_failed(key, error)

    def _mark_failed(self, key: Hashable, step: str) -> None:
        logger.warning(
            "%s failed for %s. This shape runs the module without a backend.", step, self._name, exc_info=True
        )
        self._failed.add(key)
        self._missed_weight_copies.discard(key)

    def _create_private_dir(self) -> None:
        parent = torch_tweak_cache_dir() / self._name
        secure_mkdir(parent)
        _remove_abandoned_private_dirs(parent)
        private_dir = Path(tempfile.mkdtemp(prefix=PRIVATE_DIR_PREFIX, dir=parent))
        try:
            lock = _lock_private_dir(private_dir)
        except OSError:
            shutil.rmtree(private_dir, ignore_errors=True)
            raise
        self._remove_private_dir = weakref.finalize(self, _remove_private_dir, private_dir, lock)
        self._private_dir = private_dir

    def _restore_or_tune(
        self, key: Hashable, graph_spec: GraphSpec, sample: tuple[tuple, dict], output: Any
    ) -> tuple[Backend, Path]:
        # TODO: record the dtypes of the parameters and buffers with the backend and reject it here when they
        # differ, as `TunableModule.tune` does for the recorded calls.
        if self._private_dir is None:
            self._create_private_dir()
        graph_dir = self._private_dir / graph_spec.name
        secure_mkdir(graph_dir)
        try:
            strategy, victim = self._strategy_for_new_shape(key)
            available = strategy.available_backends(self._device)
            published = self._published_dir(key, available)
            if published is not None:
                backend = self._restore(published, available, graph_spec, sample, output, graph_dir)
                if backend is not None:
                    self._remember_published(key, published)
                    self._reclaim_weight_copy(victim, backend)
                    return backend, graph_dir
            self._evict_published(keep=None, started=graph_dir)
            backend = strategy.tune(self._module, self._name, graph_spec, [sample], self._device, graph_dir)
            self._raise_if_moved(backend)
            # `_restore` finds only the keys of `available`, and the tune can select a backend whose check failed for it.
            if published is not None and backend.key() in {candidate.key() for candidate in available}:
                try:
                    _publish(graph_dir / backend.key(), backend.key(), published, self._private_dir)
                except OSError:
                    logger.warning("Publishing %s to %s failed", backend.describe(), published, exc_info=True)
                else:
                    self._remember_published(key, published)
                    self._evict_published(keep=published, started=graph_dir)
            self._reclaim_weight_copy(victim, backend)
            return backend, graph_dir
        except BaseException:
            self._remove_graph_dir(graph_dir)
            raise

    def _remove_graph_dir(self, graph_dir: Path) -> None:
        shutil.rmtree(graph_dir, ignore_errors=True)
        if graph_dir.exists():
            logger.warning("Cannot remove the graph directory %s", graph_dir)

    def _strategy_for_new_shape(self, key: Hashable) -> tuple[TuneStrategy, Hashable | None]:
        """Returns the strategy and weight-copy holder to reclaim once a new shape selects a weight copy.

        Leaves out the weight-copy backends of the default strategy once `max_active_weight_copies` shapes use one,
        unless one of them is idle and inactive. A holder that stayed active after its deactivation failed keeps its
        place, so a new weight copy never exceeds the limit.
        """
        if self._strategy_without_copies is None:
            return self._strategy, None
        if self._weight_copy_count() < self._max_active_weight_copies:
            self._missed_weight_copies.discard(key)
            return self._strategy, None
        victim = self._reclaimable_weight_copy()
        if victim is not None and victim not in self._active:
            self._missed_weight_copies.discard(key)
            return self._strategy, victim
        self._missed_weight_copies.add(key)
        logger.info(
            "%s meets a new shape without the backends that hold a weight copy, since"
            " max_active_weight_copies=%d is reached. Raise it to let another shape select one.",
            self._name,
            self._max_active_weight_copies,
        )
        return self._strategy_without_copies, None

    def _record_call(self, key: Hashable, backend: Backend | None) -> None:
        """Counts a call and remembers the last call with a weight-copy holder."""
        if self._strategy_without_copies is None:
            return
        self._call_count += 1
        if backend is not None and backend.holds_weight_copy:
            self._last_calls[key] = (self._call_count, time.monotonic())
        else:
            self._last_calls.pop(key, None)

    def _remember_weight_copy_holder(self, key: Hashable, backend: Backend) -> None:
        """Starts the idle windows of a shape that just selected a backend."""
        if self._strategy_without_copies is None:
            return
        if backend.holds_weight_copy:
            self._last_calls[key] = (self._call_count, time.monotonic())
        else:
            self._last_calls.pop(key, None)

    def _weight_copy_count(self) -> int:
        return len(self._last_calls)

    def _reclaimable_weight_copy(self) -> Hashable | None:
        """The least recently called weight-copy holder outside both idle windows, or None."""
        oldest = None
        oldest_index = None
        now = None
        for key, (last_index, last_time) in self._last_calls.items():
            if self._call_count - last_index < self._weight_copy_idle_calls:
                continue
            if oldest_index is not None and last_index >= oldest_index:
                continue
            if now is None:
                now = time.monotonic()
            if now - last_time < self._weight_copy_idle_seconds:
                continue
            oldest = key
            oldest_index = last_index
        return oldest

    def _prepare_missed_retune(self, key: Hashable) -> bool:
        """Leaves `key` and an idle weight-copy holder inactive for a retune with the full strategy."""
        if self._weight_copy_count() >= self._max_active_weight_copies:
            victim = self._reclaimable_weight_copy()
            if victim is None or not self._deactivate_for_retune(victim):
                return False
        return self._deactivate_for_retune(key)

    def _deactivate_for_retune(self, key: Hashable) -> bool:
        if key in self._active:
            try:
                self._deactivate(key)
            except Exception as error:
                raise_if_device_failed(error)
                logger.warning("Deactivating the backend failed for %s", self._name, exc_info=True)
        return key not in self._active

    def _reclaim_weight_copy(self, victim: Hashable | None, backend: Backend) -> None:
        """Drops the inactive idle holder `victim` once `backend` takes its weight-copy place."""
        if victim is not None and backend.holds_weight_copy:
            self._drop_backend(victim)
            logger.info(
                "%s reclaims the weight-copy place of a shape that no recent call uses, to tune another shape.",
                self._name,
            )

    def _drop_previous_backend(self, key: Hashable) -> None:
        """Removes the graph directory and records of the backend that retuning replaced."""
        self._contexts.pop(key, None)
        self._last_calls.pop(key, None)
        graph_dir = self._graph_dirs.pop(key, None)
        if graph_dir is not None:
            self._remove_graph_dir(graph_dir)

    def _drop_backend(self, key: Hashable) -> None:
        self._backends.pop(key, None)
        self._published_dirs.pop(key, None)
        self._published_touched.pop(key, None)
        self._contexts.pop(key, None)
        self._last_calls.pop(key, None)
        self._missed_weight_copies.discard(key)
        graph_dir = self._graph_dirs.pop(key, None)
        if graph_dir is not None:
            self._remove_graph_dir(graph_dir)

    def _published_dir(self, key: Hashable, available: list[Backend]) -> Path | None:
        """The directory shared by every process for this model, shapes, device type, strategy and `available`.

        `available` holds the candidate backends this process can run, so a process that cannot run a candidate
        publishes and restores under another directory.

        None when `key` has no stable name: a non-tensor value other than a primitive has no `repr` that names it
        across processes.
        None also when the weights or the settings cannot be fingerprinted, such as a sparse buffer, until `reset`.
        """
        _, _, other_data = key
        if any(type(value) not in CHECKPOINTABLE_VALUE_TYPES for _, _, value in other_data):
            return None
        if self._weights_key is None:
            try:
                self._weights_key = _weights_key(self._module)
            except Exception as error:
                raise_if_device_failed(error)
                logger.warning("Cannot fingerprint %s. Its selections are not published.", self._name, exc_info=True)
                self._weights_key = ""
        if not self._weights_key:
            return None
        # `forward` can write settings on the first call of each shape, such as a scale it calibrates.
        try:
            settings = _settings(self._module)
        except Exception as error:
            raise_if_device_failed(error)
            logger.warning(
                "Cannot fingerprint the settings of %s for this shape. It is not published.", self._name, exc_info=True
            )
            return None
        model_key = hashlib.sha256(json.dumps([self._weights_key, settings], sort_keys=True).encode()).hexdigest()[:16]
        # A strategy with the default backends does not describe them.
        candidates = [backend.describe() for backend in available]
        name = repr((self._device.type, self._strategy.describe(), candidates, key))
        digest = hashlib.sha256(name.encode()).hexdigest()[:16]
        return torch_tweak_cache_dir() / self._name / model_key / digest

    def _restore(
        self,
        published: Path,
        available: list[Backend],
        graph_spec: GraphSpec,
        sample: tuple[tuple, dict],
        output: Any,
        graph_dir: Path,
    ) -> Backend | None:
        """Builds the backend published for these shapes, or returns None to tune them again.

        The restored backend must match `output` of the module, since `<model>` does not cover every attribute
        that `forward` reads. A published OpenVINO IR keeps the `forward` of the process that converted it.
        """
        selected = published / SELECTED_BACKEND_FILE
        try:
            backend_key = selected.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        for candidate in available:
            if candidate.key() == backend_key:
                break
        else:
            return None
        backend = deepcopy(candidate)
        backend_dir = graph_dir / backend_key
        try:
            shutil.copytree(published / backend_key, backend_dir, copy_function=_link_or_copy)
            backend.build(self._module, graph_spec, [sample], self._device, backend_dir)
        except Exception as error:
            raise_if_device_failed(error)
            logger.warning("Restoring %s from %s failed, tuning again", backend.describe(), published, exc_info=True)
            shutil.rmtree(backend_dir, ignore_errors=True)
            # The limit counts the compilations of this process, and availability is a property of this process,
            # so the published files still serve other processes.
            if not isinstance(error, RecompileLimitError | BackendUnavailableError):
                self._discard(published)
            return None
        self._raise_if_moved(backend)
        try:
            self._strategy.check_correctness(backend, self._name, graph_spec, [sample], [output])
        except Exception as error:
            raise_if_device_failed(error)
            if not isinstance(error, CorrectnessMismatchError) or not self._differs_between_calls(sample, output):
                logger.warning(
                    "%s restored from %s does not match the module, tuning again",
                    backend.describe(),
                    published,
                    exc_info=True,
                )
                backend.deactivate()
                shutil.rmtree(backend_dir, ignore_errors=True)
                if not isinstance(error, RecompileLimitError):
                    self._discard(published)
                return None
        # The mtime of `selected` orders the published selections for `_evict_published`.
        with contextlib.suppress(OSError):
            os.utime(selected)
        logger.info("Restored %s from %s", backend.describe(), published)
        return backend

    def _differs_between_calls(self, sample: tuple[tuple, dict], output: Any) -> bool:
        """Whether the module gives an output other than `output` for `sample` again."""
        again = self._run_module_on_a_copy(sample)
        try:
            check_outputs_match(output, again, allow_outliers=False)
        except CorrectnessMismatchError:
            return True
        return False

    def _remember_published(self, key: Hashable, published: Path) -> None:
        """Records the published selection of `key` and when this process last used it."""
        self._published_dirs[key] = published
        self._published_touched[key] = time.monotonic()

    def _evict_published(self, keep: Path | None, *, started: Path) -> None:
        """Removes the oldest published selections under the cache until they fit the limit.

        Removes only selections older than `keep`, or than the mtime of `started` when `keep` is None, so a
        publisher never removes a selection newer than its own. `started` is the directory this tuning created;
        its mtime comes from the file server, like the markers, while the local clock can differ.
        Logs instead of raising, since a failure here must not fail the call.
        """
        if self._published_max_bytes is None:
            return
        try:
            if keep is None:
                newest_kept = (started.stat().st_mtime_ns,)
            else:
                newest_kept = ((keep / SELECTED_BACKEND_FILE).stat().st_mtime_ns, keep)
            total = self._evict_older_than(newest_kept)
        except FileNotFoundError:
            return
        except OSError as error:
            logger.warning("Removing old published selections failed: %s", str(error))
            return
        if total > self._published_max_bytes and not self._warned_over_limit:
            self._warned_over_limit = True
            logger.warning(
                "The published selections under %s take %d bytes on disk, over the limit of %d bytes set by %s",
                torch_tweak_cache_dir(),
                total,
                self._published_max_bytes,
                PUBLISHED_CACHE_MAX_BYTES_VARIABLE,
            )

    def _mark_published_used(self, key: Hashable) -> None:
        """Refreshes the mtime of the published selection of `key`, at most once per interval.

        The mtime orders the published selections for `_evict_published`, so an inference tells eviction that
        this process uses the selection. A selection another process removed drops its record.
        """
        published = self._published_dirs.get(key)
        if published is None:
            return
        now = time.monotonic()
        if now - self._published_touched.get(key, 0.0) < PUBLISHED_MARKER_TOUCH_INTERVAL_SECONDS:
            return
        self._published_touched[key] = now
        try:
            os.utime(published / SELECTED_BACKEND_FILE)
        except FileNotFoundError:
            self._published_dirs.pop(key, None)
            self._published_touched.pop(key, None)
        except OSError:
            logger.debug("Refreshing the published selection %s failed", published, exc_info=True)

    def _evict_older_than(self, newest_kept: tuple) -> int:
        """Removes selections whose `(mtime, path)` sorts before `newest_kept` and returns the bytes left.

        A one-element `newest_kept` keeps every selection from that mtime on.
        A selection whose files a running process links stays, since removing it would free no space.
        """
        cache_dir = torch_tweak_cache_dir()
        for name_dir in cache_dir.iterdir():
            if name_dir.is_dir():
                _remove_abandoned_private_dirs(name_dir)
        entries = _published_entries(cache_dir)
        sizes = {entry: _published_size(entry, inode) for _, inode, entry in entries}
        total = sum(sizes.values())
        for mtime, _, entry in entries:
            if total <= self._published_max_bytes or (mtime, entry) >= newest_kept:
                break
            try:
                restored = (entry / SELECTED_BACKEND_FILE).stat().st_mtime_ns != mtime
            except FileNotFoundError:
                restored = False
            if restored or _has_shared_file(entry):
                continue
            freed = self._discard(entry)
            if freed is None:
                continue
            total -= freed
            logger.info(
                "Removed the published selection %s, freeing %d of its %d bytes, to keep %s under %d bytes",
                entry,
                freed,
                sizes[entry],
                cache_dir,
                self._published_max_bytes,
            )
        return total

    def _discard(self, published: Path) -> int | None:
        """Removes `published` and returns the bytes that the removal frees, or None when it cannot remove it.

        Renames it into the private directory first, so no process restores a half removed selection, and the
        cleanup of abandoned private directories removes what a killed process leaves.
        A file that a running process links keeps its bytes after the removal, so fewer bytes come back.
        """
        trash = self._private_dir / f"discarded-{next(self._discarded_names)}"
        try:
            published.rename(trash)
        except FileNotFoundError:
            # Another process removed it, so count the bytes this process measured as freed.
            return _PUBLISHED_SIZES.pop(published, (0, 0))[1]
        except OSError as error:
            logger.warning("Cannot remove the published selection %s: %s", published, str(error))
            return None
        freed = _unshared_bytes(trash)
        # `published.parent` stays even when empty, since another process may be about to publish into it.
        shutil.rmtree(trash, ignore_errors=True)
        _PUBLISHED_SIZES.pop(published, None)
        return freed

    def _raise_if_moved(self, backend: Backend) -> None:
        misplaced = _misplaced(self._module, self._device)
        if misplaced:
            backend.deactivate()
            raise ValueError(
                f"Tuning moved parameters or buffers off {self._device}: {misplaced[:3]}."
                " Every backend of the strategy must leave the module on its device."
            )


# `torch.compile` sets `_is_torch_compile` on the module it compiles, and `_torchdynamo_wrapper_id`, an address, on
# the module it returns. transformers keeps the hub name or the directory of the weights in `name_or_path`.
_LEFT_OUT_ATTRIBUTES = frozenset(vars(nn.Module())) - {"training"} | {
    "_is_torch_compile",
    "_torchdynamo_wrapper_id",
    "name_or_path",
}
# The `_name_or_path` entry of a diffusers or transformers config holds the directory of the weights. The diffusers
# `_use_default_values` is a list built from a set, whose order differs between processes. The
# `_original_object_hash` of a transformers `GenerationConfig` hashes a string, which differs between processes.
_LEFT_OUT_CONFIG_ENTRIES = frozenset({"_name_or_path", "_use_default_values", "_original_object_hash"})
_TRANSFORMERS_CONFIGS = frozenset({"PretrainedConfig", "PreTrainedConfig", "GenerationConfig"})
_PLAIN_TYPES = (*CHECKPOINTABLE_VALUE_TYPES, complex)
_NO_TEXT = "?"


def _weights_key(module: nn.Module) -> str:
    """Hashes the weights, the architecture, and the library and hardware versions a published backend depends on."""
    described = json.dumps([weights_fingerprint(module), repr(module), tuning_environment()], sort_keys=True)
    return hashlib.sha256(described.encode()).hexdigest()[:16]


def _settings(module: nn.Module) -> list[tuple[str, str, str]]:
    """Describes the attributes and the buffers that `state_dict()` leaves out, by submodule path and name.

    `forward` reads them: a scale, the training mode, the diffusers config in `_internal_dict`.
    """
    settings = []
    for prefix, submodule in module.named_modules(remove_duplicate=False):
        attributes = {name: value for name, value in vars(submodule).items() if name not in _LEFT_OUT_ATTRIBUTES}
        attributes.update(
            (name, buffer)
            for name, buffer in submodule._buffers.items()
            if buffer is None or name in submodule._non_persistent_buffers_set
        )
        settings.extend((prefix, name, _setting_text(value, ())) for name, value in attributes.items())
    return sorted(settings)


def _setting_text(value: Any, enclosing: tuple[int, ...]) -> str:
    """The text of `value`, the same in every process, or `_NO_TEXT` for a value without one, such as a callable.

    Only a type listed here has a text, since the `repr` of any other type can hold an address.
    A dict, list, or tuple of a subclass type counts by its items, and a tuple counts as a list.
    `enclosing` holds the ids of the collections that contain `value`, so a collection that contains itself ends.
    """
    if type(value) in _PLAIN_TYPES or isinstance(value, torch.dtype):
        return repr(value)
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}.{value.name}"
    if isinstance(value, torch.Tensor):
        return tensor_digest(value) if value.layout is torch.strided and not value.is_meta else _NO_TEXT
    if isinstance(value, (np.ndarray, np.generic)):
        array = np.asarray(value)
        # A `longdouble` keeps unused bytes of any content next to its value.
        if array.dtype.kind not in "biufc" or array.dtype.type in (np.longdouble, np.clongdouble):
            return _NO_TEXT
        return f"{array.dtype.str}{array.shape}{hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()}"
    if id(value) in enclosing:
        return _NO_TEXT
    enclosing = (*enclosing, id(value))
    if any(cls.__name__ in _TRANSFORMERS_CONFIGS for cls in type(value).__mro__):
        value = vars(value)
    if isinstance(value, dict):
        items = (
            f"{_setting_text(key, enclosing)}:{_setting_text(item, enclosing)}"
            for key, item in value.items()
            if key not in _LEFT_OUT_CONFIG_ENTRIES
        )
        return "{" + ",".join(items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_setting_text(item, enclosing) for item in value) + "]"
    return _NO_TEXT


def _link_or_copy(source: str, target: str) -> None:
    """Links a large file and copies a small one.

    Backends rewrite small files such as `config.json` in place on every build, and a link would carry that
    write into the published directory.
    """
    if os.path.getsize(source) >= LINKED_FILE_MIN_BYTES:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def _publish(backend_dir: Path, backend_key: str, published: Path, staging_parent: Path) -> None:
    """Publishes the build directory of the selected backend once, with a single rename.

    The files of a published directory never change, since other processes read the IR in them when they
    activate a backend.
    The first process to publish wins, and later ones drop their copy.
    `staging_parent` is the private directory, which other processes remove when this one ends.
    """
    secure_mkdir(published.parent)
    staging = Path(tempfile.mkdtemp(dir=staging_parent))
    try:
        target = staging / backend_key
        if backend_dir.is_dir():
            shutil.copytree(backend_dir, target, copy_function=_link_or_copy)
        else:
            secure_mkdir(target)
        selected = staging / SELECTED_BACKEND_FILE
        selected.write_text(backend_key, encoding="utf-8")
        secure_file(selected)
        try:
            staging.rename(published)
        except OSError:
            if not published.is_dir():
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
