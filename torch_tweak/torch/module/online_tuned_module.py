# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tunes every new input shape on its first call, inside the process that serves it."""

import hashlib
import itertools
import json
import math
import os
import shutil
import tempfile
import weakref
from collections import OrderedDict
from collections.abc import Generator, Hashable
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from logging import getLogger
from pathlib import Path
from time import monotonic
from typing import Any

import torch
import torch.nn as nn

try:
    import fcntl
except ImportError:
    fcntl = None

from torch_tweak.torch.backend.backend import Backend, BackendUnavailableError
from torch_tweak.torch.backend.openvino import OpenVINOBackend, OpenVINOBackendConfig
from torch_tweak.torch.checkpoint.checkpoint_header import tuning_environment
from torch_tweak.torch.config import torch_tweak_cache_dir
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.sample_metadata import CHECKPOINTABLE_VALUE_TYPES, SampleMetadata
from torch_tweak.torch.module.tunable_module import sanitize_model_name
from torch_tweak.torch.tune_strategy import HighestThroughputStrategy, NoCorrectBackendError
from torch_tweak.torch.tune_strategy.default_backends import default_backends
from torch_tweak.torch.tune_strategy.tune_strategy import TuneStrategy
from torch_tweak.torch.utils.compile import RecompileLimitError
from torch_tweak.torch.utils.memory import keep_process_state
from torch_tweak.torch.utils.module import get_module_device, weights_fingerprint
from torch_tweak.utils.permissions import secure_file, secure_mkdir

logger = getLogger(__name__)

SELECTED_BACKEND_FILE = "selected_backend.txt"
PRIVATE_DIR_PREFIX = "private-"
PRIVATE_DIR_LOCK = ".lock"
LINKED_FILE_MIN_BYTES = 1 << 20


def borrowed_module_strategy(device: torch.device, *, weight_copies: bool = True) -> HighestThroughputStrategy:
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
    strategy = HighestThroughputStrategy(backends=backends)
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
    Those shapes hold their places in the limit until `reset`, also when they do not come back.
    A new shape deactivates every backend before it tunes or restores, so the memory of other shapes does not
    decide which backend wins, and an XPU graph never replays weights that a candidate moved and moved back.
    A backend that fails to activate drops its shape and deactivates the other backends.
    Returning to a deactivated shape activates its backend again, which can record or compile it again.
    Tuning, switching shapes, and `reset` leave the torch.compile state and the garbage collector of the process
    alone, since the process owns other compiled code and may be inside a loop that a collection disturbs.
    A shape whose backend would pass `torch._dynamo.config.accumulated_recompile_limit` compilations of one
    `forward` fails to tune and runs `module`.
    A `forward` that dynamo stopped compiling stays in eager for every shape, and so do the backends that compile it.
    Dynamo stops after the process compiled it past `recompile_limit` outside Torch Tweak, or after a shape that it
    could not trace.
    Each new non-tensor value tunes apart, so pass a value that changes on every call as a tensor.
    The backends run under `torch.no_grad`, so only the first call with new shapes records autograd history.

    Inside `with untuned():`, a call with shapes that have no selected backend only runs `module`,
    and a new shape stays new. Each such call uses the caller's grad mode, as `module` does.
    Use it for a call whose shapes no request repeats, such as a warm-up on dummy inputs.

    With `tune_on_call=False`, the first call with new shapes runs `module`, keeps a copy of its inputs, and returns.
    Such a call does not tune, restore, fingerprint the weights, or deactivate a backend.
    `tune_pending` restores or tunes the kept shapes later, when the caller has no request to serve.
    It does so under the inference, grad, and autocast modes and on the stream of the first call of each shape.

    Each instance tunes in a private directory under `<cache>/<name>`, since a backend reads its files again
    when it activates. `reset` removes that directory, and so does the end of the instance or of the process.
    The selected backend and its files are then published to `<cache>/<name>/<model>/<shapes>`.
    `<model>` covers the weights, `repr(module)` and `tuning_environment()`.
    `<shapes>` also covers the device type, the strategy and the descriptions of the candidate backends this process
    can run, so a process that cannot run a candidate, such as OpenVINO on an XPU without Level Zero interop,
    publishes and restores apart.
    With the default strategy, the candidates of a shape also depend on the weight copies the earlier shapes
    selected, so a process that meets the shapes in another order tunes them again.
    A later process with the same model builds the published backend for those shapes and skips tuning.
    A new instance also removes the private directories of processes that ended without removing them.
    It tells them apart with `flock`, so processes on different hosts share the cache only on a file system
    whose `flock` locks across hosts.

    The module stays where it is and keeps its `forward`. Its owner can keep calling and patching it.
    Call `reset` after the owner changes the weights in any way: moves them, replaces them, or patches their
    values in place. A backend serves the weights it was built on. OpenVINO keeps a snapshot
    of their values, and other backends hold their addresses.
    `forward` must not replace a parameter or buffer either, since an active XPU graph of another shape keeps
    reading the replaced one.
    Every parameter and buffer of `module` must already be on `device`, since the backends build on that device and
    leave the module there.

    When no backend of `strategy` runs a shape, or its backend fails to activate again, the call still returns
    the module output. The error is logged, and later calls with that shape run `module` without a backend.
    So do calls whose inputs cannot be copied, and calls with a non-tensor input that cannot be hashed.
    Any other error from tuning reaches the caller, and the next call with that shape tunes again.

    Not thread safe: call it from one thread at a time.
    """

    def __init__(
        self,
        module: nn.Module,
        name: str,
        strategy: TuneStrategy | None = None,
        device: torch.device | None = None,
        *,
        max_active_shapes: int = 4,
        max_active_weight_copies: int = 1,
        tune_on_call: bool = True,
        max_pending_shapes: int = 16,
    ):
        """Initializes module.

        Args:
            module: Module with all its parameters and buffers on `device`.
            name: Names the cache directory of the private and the published graphs.
            strategy: Tunes each new shape. Defaults to `borrowed_module_strategy(device)`.
                Its backends must leave `module` and its weights on `device`.
                `OpenVINOBackendConfig(offload_module=False)` and `TorchAOBackendConfig(offload_module=False)`
                do that.
                A call that tunes and finds a parameter or buffer moved off `device` raises `ValueError`.
            device: Device to tune and run on. Defaults to the device of the module parameters, or of its
                buffers when it has no parameters.
            max_active_shapes: Shapes whose backends stay active at once. Each active XPU graph keeps its own
                memory pool. Lower it when the owner of the module runs out of device memory, or when
                "Activating the backend failed" is logged.
            max_active_weight_copies: Active backends that hold their own copy of the weights, such as OpenVINO.
                With the default strategy, it is also the most shapes that select such a backend until `reset`.
                With another strategy, a shape past it deactivates the copy of another shape to activate its own,
                which compiles it again.
                Raise it when the device has room for more copies.
            tune_on_call: True restores or tunes a new shape inside the call that meets it.
                False runs `module` for a new shape, keeps one copy of its inputs, and returns.
                `tune_pending` restores or tunes that shape later, and until then its calls run `module`.
            max_pending_shapes: The most shapes that wait for `tune_pending`. Each keeps one copy of its inputs
                on their device. Further new shapes run `module` and are not kept, which is logged once.
        """
        if max_active_shapes < 1 or max_active_weight_copies < 1:
            raise ValueError(
                "max_active_shapes and max_active_weight_copies must be at least 1,"
                f" got {max_active_shapes} and {max_active_weight_copies}"
            )
        if max_pending_shapes < 1:
            raise ValueError(f"max_pending_shapes must be at least 1, got {max_pending_shapes}")
        self._max_active_shapes = max_active_shapes
        self._max_active_weight_copies = max_active_weight_copies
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
        self._strategy = strategy or borrowed_module_strategy(self._device)
        self._strategy_is_default = strategy is None
        self._backends: dict[Hashable, Backend] = {}
        # Least recently used first. A key is present only while its backend is active.
        self._active: OrderedDict[Hashable, Backend] = OrderedDict()
        self._failed: set[Hashable] = set()
        self._warned_unkeyed: set[tuple[type, str]] = set()
        self._model_key: str | None = None
        self._graph_names = itertools.count()
        self._untuned_depth = 0
        # Arrival order. A key is in at most one of `_backends`, `_failed`, and `_pending`.
        self._pending: dict[Hashable, _PendingShape] = {}
        # The context of the first call of each shape `tune_pending` tuned, under which its backend activates again.
        self._contexts: dict[Hashable, _CallContext] = {}
        self._warned_full = False
        self._warned_weight_copy_switch = False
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
            return self._call(args, kwargs)

    def tune_pending(self, max_seconds: float | None = None, max_shapes: int | None = None) -> int:
        """Restores or tunes the shapes kept by calls with `tune_on_call=False`, on the calling thread, in arrival order.

        One shape takes as long as a first call with `tune_on_call=True`, and nothing interrupts it, so call this
        when no request is waiting. It must not run while another thread calls this instance.
        Each shape deactivates every backend first, as a new shape does with `tune_on_call=True`.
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
        with keep_process_state():
            try:
                for started, key in enumerate(list(self._pending)):
                    if started == max_shapes or (deadline is not None and monotonic() >= deadline):
                        break
                    shape = self._pending.pop(key)
                    try:
                        backend = self._tune_pending_shape(key, shape)
                    except NoCorrectBackendError:
                        self._mark_failed(key, "Every backend")
                        continue
                    except BaseException:
                        self._pending[key] = shape
                        raise
                    self._active[key] = self._backends[key] = backend
                    self._contexts[key] = shape.context
                    tuned.append(key)
            except Exception:
                self._activate_most_recent(served + tuned)
                raise
            self._activate_most_recent(served + tuned)
        return len(tuned)

    @contextmanager
    def untuned(self) -> Generator[None]:
        """Runs the calls inside the block without tuning their shapes, such as a warm-up on dummy inputs.

        A call with shapes that have no selected backend runs `module` and nothing else.
        It does not copy the inputs, tune, restore a published selection, deactivate the active backend,
        or mark the shapes failed.
        A new shape stays new: its first call after the block restores or tunes it, or keeps it for `tune_pending`.
        A call with shapes that have a selected backend runs that backend, as outside the block.
        Blocks nest. A block covers every call to this instance until it ends, from any thread.
        """
        self._untuned_depth += 1
        try:
            yield
        finally:
            self._untuned_depth -= 1

    def reset(self) -> None:
        """Drops every tuned shape and every pending shape, and removes the private graph directory.

        The next call outside `untuned` restores a published selection for the current weights or tunes again,
        or with `tune_on_call=False` keeps the shape for `tune_pending`.
        The next call that tunes or restores a shape creates a new private directory.
        An error from deactivating an active backend or from removing the directory is logged and not raised,
        so a caller can reset while it handles another exception. The tuned shapes are dropped either way.
        """
        try:
            with keep_process_state():
                self._deactivate_all_logging_errors()
        finally:
            self._active.clear()
            self._backends.clear()
            self._failed.clear()
            self._pending.clear()
            self._contexts.clear()
            self._warned_full = False
            self._warned_weight_copy_switch = False
            self._model_key = None
        self._private_dir = None
        try:
            self._remove_private_dir()
        except OSError:
            logger.warning("Removing the private directory failed for %s", self._name, exc_info=True)

    def _call(self, args: tuple, kwargs: dict) -> Any:
        try:
            inputs = SampleMetadata.from_inputs(args, kwargs, strict=True)
            key = _shapes_key(inputs)
            backend = self._backends.get(key)
        except TypeError as error:
            error_kind = (type(error), str(error))
            if error_kind not in self._warned_unkeyed:
                logger.warning(
                    "Cannot key a call to %s by its inputs. Such calls run the module without a backend.",
                    self._name,
                    exc_info=True,
                )
                self._warned_unkeyed.add(error_kind)
            return self._module(*args, **kwargs)
        if backend is not None:
            return self._infer(key, backend, args, kwargs)
        if self._untuned_depth or key in self._failed or key in self._pending:
            return self._module(*args, **kwargs)
        if not self._tune_on_call:
            return self._defer(key, inputs, args, kwargs)
        sample = self._copy_inputs_and_deactivate_all(key, args, kwargs)
        if sample is None:
            return self._module(*args, **kwargs)
        output = self._module(*args, **kwargs)
        graph_spec = GraphSpec(
            name=str(next(self._graph_names)),
            input_spec=inputs,
            output_spec=SampleMetadata.from_outputs(output, strict=True),
        )
        try:
            backend = self._restore_or_tune(key, graph_spec, sample)
        except NoCorrectBackendError:
            self._mark_failed(key, "Every backend")
        else:
            self._active[key] = self._backends[key] = backend
        return output

    def _defer(self, key: Hashable, inputs: SampleMetadata, args: tuple, kwargs: dict) -> Any:
        """Runs `module` for a new shape and keeps a copy of its inputs for `tune_pending`."""
        if len(self._pending) >= self._max_pending_shapes:
            self._warn_full()
            return self._module(*args, **kwargs)
        context = _CallContext.current(self._device)
        try:
            sample = deepcopy((args, kwargs))
        except Exception:
            self._mark_failed(key, "Copying the inputs")
            return self._module(*args, **kwargs)
        output = self._module(*args, **kwargs)
        self._pending[key] = _PendingShape(sample, inputs, SampleMetadata.from_outputs(output, strict=True), context)
        return output

    def _tune_pending_shape(self, key: Hashable, shape: _PendingShape) -> Backend:
        """Restores or tunes `shape` on a copy, so a failed attempt leaves `shape` as its first call kept it."""
        with shape.context.applied():
            self._deactivate_all()
            sample = deepcopy(shape.sample)
            graph_spec = GraphSpec(
                str(next(self._graph_names)), _copy_tensor_specs(shape.input_spec), shape.output_spec
            )
            return self._restore_or_tune(key, graph_spec, sample)

    def _activate_most_recent(self, keys: list[Hashable]) -> None:
        """Activates the backends of the last `keys` that fit the active limits, the oldest of them first."""
        kept: list[Hashable] = []
        weight_copies = 0
        for key in reversed(keys):
            if len(kept) == self._max_active_shapes:
                break
            if self._backends[key].holds_weight_copy:
                if weight_copies == self._max_active_weight_copies:
                    continue
                weight_copies += 1
            kept.append(key)
        for key in reversed(kept):
            if key in self._active:
                continue
            try:
                with self._contexts[key].applied():
                    self._backends[key].activate()
            except Exception:
                logger.warning("Activating the backend again failed for %s", self._name, exc_info=True)
                break
            self._active[key] = self._backends[key]
        for key in reversed(kept):
            if key in self._active:
                self._active.move_to_end(key)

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
            # The activation may have run out of memory next to the other active backends.
            self._deactivate_all_logging_errors()
            return self._module(*args, **kwargs)
        return backend.infer(*args, **kwargs)

    def _copy_inputs_and_deactivate_all(self, key: Hashable, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
        """Copies the inputs of a new shape, then deactivates every backend. None when the copy fails.

        A failed copy leaves the backends active, unless it ran out of memory: that copy is retried once
        the backends have released their memory.
        """
        try:
            sample = deepcopy((args, kwargs))
        except torch.OutOfMemoryError:
            sample = None
        except Exception:
            self._mark_failed(key, "Copying the inputs")
            return None
        self._deactivate_all()
        if sample is not None:
            return sample
        try:
            return deepcopy((args, kwargs))
        except Exception:
            self._mark_failed(key, "Copying the inputs")
            return None

    def _activate(self, key: Hashable, backend: Backend) -> bool:
        """Activates the backend of `key` after evicting the least recently used ones. False when it fails."""
        if backend.holds_weight_copy:
            while sum(active.holds_weight_copy for active in self._active.values()) >= self._max_active_weight_copies:
                self._warn_weight_copy_switch()
                self._deactivate(next(k for k, active in self._active.items() if active.holds_weight_copy))
        while len(self._active) >= self._max_active_shapes:
            self._deactivate(next(iter(self._active)))
        try:
            backend.activate()
        except Exception:
            del self._backends[key]
            self._mark_failed(key, "Activating the backend")
            return False
        self._active[key] = backend
        return True

    def _deactivate(self, key: Hashable) -> None:
        """Deactivates the backend of `key`. A backend still active after an error stays, and the next eviction retries."""
        backend = self._active[key]
        try:
            backend.deactivate()
        finally:
            if not backend.is_active:
                del self._active[key]

    def _deactivate_all_logging_errors(self) -> None:
        for key in list(self._active):
            try:
                self._deactivate(key)
            except Exception:
                logger.warning("Deactivating the backend failed for %s", self._name, exc_info=True)

    def _mark_failed(self, key: Hashable, step: str) -> None:
        logger.warning(
            "%s failed for %s. This shape runs the module without a backend.", step, self._name, exc_info=True
        )
        self._failed.add(key)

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

    def _restore_or_tune(self, key: Hashable, graph_spec: GraphSpec, sample: tuple[tuple, dict]) -> Backend:
        if self._private_dir is None:
            self._create_private_dir()
        graph_dir = self._private_dir / graph_spec.name
        secure_mkdir(graph_dir)
        strategy = self._strategy_for_new_shape()
        available = strategy.available_backends(self._device)
        published = self._published_dir(key, available)
        if published is not None:
            backend = self._restore(published, available, graph_spec, sample, graph_dir)
            if backend is not None:
                return backend
        backend = strategy.tune(self._module, self._name, graph_spec, [sample], self._device, graph_dir)
        self._raise_if_moved(backend)
        # `_restore` finds only the keys of `available`, and the tune can select a backend whose check failed for it.
        if published is not None and backend.key() in {candidate.key() for candidate in available}:
            try:
                _publish(graph_dir / backend.key(), backend.key(), published)
            except OSError:
                logger.warning("Publishing %s to %s failed", backend.describe(), published, exc_info=True)
        return backend

    def _strategy_for_new_shape(self) -> TuneStrategy:
        """Leaves out the weight-copy backends of the default strategy once `max_active_weight_copies` shapes use one.

        A further shape with such a backend would deactivate another to activate, and compile again on every switch.
        """
        weight_copies = sum(backend.holds_weight_copy for backend in self._backends.values())
        if self._strategy_is_default and weight_copies >= self._max_active_weight_copies:
            return self._strategy_without_copies
        return self._strategy

    @cached_property
    def _strategy_without_copies(self) -> TuneStrategy:
        return borrowed_module_strategy(self._device, weight_copies=False)

    def _published_dir(self, key: Hashable, available: list[Backend]) -> Path | None:
        """The directory shared by every process for this model, shapes, device type, strategy and `available`.

        `available` holds the candidate backends this process can run, so a process that cannot run a candidate
        publishes and restores under another directory.

        None when `key` has no stable name: a non-tensor value other than a primitive has no `repr` that names it
        across processes.
        None also when the weights cannot be fingerprinted, such as a sparse buffer, until `reset`.
        """
        _, _, other_data = key
        if any(type(value) not in CHECKPOINTABLE_VALUE_TYPES for _, _, value in other_data):
            return None
        if self._model_key is None:
            try:
                self._model_key = _model_key(self._module)
            except Exception:
                logger.warning("Cannot fingerprint %s. Its selections are not published.", self._name, exc_info=True)
                self._model_key = ""
        if not self._model_key:
            return None
        # A strategy with the default backends does not describe them.
        candidates = [backend.describe() for backend in available]
        name = repr((self._device.type, self._strategy.describe(), candidates, key))
        digest = hashlib.sha256(name.encode()).hexdigest()[:16]
        return torch_tweak_cache_dir() / self._name / self._model_key / digest

    def _restore(
        self,
        published: Path,
        available: list[Backend],
        graph_spec: GraphSpec,
        sample: tuple[tuple, dict],
        graph_dir: Path,
    ) -> Backend | None:
        selected = published / SELECTED_BACKEND_FILE
        if not selected.exists():
            return None
        backend_key = selected.read_text(encoding="utf-8").strip()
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
            logger.warning("Restoring %s from %s failed, tuning again", backend.describe(), published, exc_info=True)
            shutil.rmtree(backend_dir, ignore_errors=True)
            # The limit counts the compilations of this process, and availability is a property of this process,
            # so the published files still serve other processes.
            if not isinstance(error, RecompileLimitError | BackendUnavailableError):
                shutil.rmtree(published, ignore_errors=True)
            return None
        self._raise_if_moved(backend)
        logger.info("Restored %s from %s", backend.describe(), published)
        return backend

    def _raise_if_moved(self, backend: Backend) -> None:
        misplaced = _misplaced(self._module, self._device)
        if misplaced:
            backend.deactivate()
            raise ValueError(
                f"Tuning moved parameters or buffers off {self._device}: {misplaced[:3]}."
                " Every backend of the strategy must leave the module on its device."
            )


def _model_key(module: nn.Module) -> str:
    """Hashes the weights, the architecture, and the library and hardware versions a published backend depends on."""
    described = json.dumps([weights_fingerprint(module), repr(module), tuning_environment()], sort_keys=True)
    return hashlib.sha256(described.encode()).hexdigest()[:16]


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


def _publish(backend_dir: Path, backend_key: str, published: Path) -> None:
    """Publishes the build directory of the selected backend once, with a single rename.

    A published directory never changes, since other processes read the IR in it when they activate a backend.
    The first process to publish wins, and later ones drop their copy.
    """
    secure_mkdir(published.parent)
    staging = Path(tempfile.mkdtemp(dir=published.parent))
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
