# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tunes every new input shape on its first call, inside the process that serves it."""

import enum
import hashlib
import itertools
import json
import math
import os
import shutil
import tempfile
import weakref
from collections.abc import Generator, Hashable
from contextlib import contextmanager
from copy import deepcopy
from logging import getLogger
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils._pytree import tree_flatten, tree_unflatten

try:
    import fcntl
except ImportError:
    fcntl = None

from torch_tweak.torch.backend.backend import Backend
from torch_tweak.torch.backend.openvino import OpenVINOBackend, OpenVINOBackendConfig
from torch_tweak.torch.checkpoint.checkpoint_header import tuning_environment
from torch_tweak.torch.config import torch_tweak_cache_dir
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.sample_metadata import CHECKPOINTABLE_VALUE_TYPES, SampleMetadata
from torch_tweak.torch.module.tunable_module import sanitize_model_name
from torch_tweak.torch.task.correctness import CorrectnessMismatchError, check_outputs_match
from torch_tweak.torch.tune_strategy import HighestThroughputStrategy, NoCorrectBackendError
from torch_tweak.torch.tune_strategy.default_backends import default_backends
from torch_tweak.torch.tune_strategy.tune_strategy import TuneStrategy
from torch_tweak.torch.utils.compile import RecompileLimitError
from torch_tweak.torch.utils.memory import keep_process_state
from torch_tweak.torch.utils.module import get_module_device, tensor_digest, weights_fingerprint
from torch_tweak.utils.permissions import secure_file, secure_mkdir

logger = getLogger(__name__)

SELECTED_BACKEND_FILE = "selected_backend.txt"
CANARY_FILE = "canary.pt"
PRIVATE_DIR_PREFIX = "private-"
PRIVATE_DIR_LOCK = ".lock"
LINKED_FILE_MIN_BYTES = 1 << 20


def borrowed_module_strategy(device: torch.device) -> HighestThroughputStrategy:
    """Measures every default backend for `device` and keeps the fastest, without moving the module.

    OpenVINO keeps the module on its device after conversion, so the backends tuned for other shapes keep
    pointing at the weights.
    It also reuses the IR that an earlier process converted for the same weights and shapes.
    """
    backends = [
        OpenVINOBackend(OpenVINOBackendConfig(offload_module=False, reuse_ir=True))
        if isinstance(backend, OpenVINOBackend)
        else backend
        for backend in default_backends(device)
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


def _canary_tolerance(dtype: torch.dtype) -> float:
    """The difference two runs of one module may show: a few units in the last place of `dtype`."""
    return 4 * torch.finfo(dtype).eps


def _tensors(tree: Any) -> list[torch.Tensor]:
    return [leaf for leaf in tree_flatten(tree)[0] if isinstance(leaf, torch.Tensor)]


def _on_cpu(tensor: torch.Tensor) -> torch.Tensor:
    """A copy that owns its storage, so saving it does not write the tensor it was sliced from."""
    return tensor.detach().cpu().clone(memory_format=torch.contiguous_format)


def _write_canary(path: Path, canary: dict[str, list[torch.Tensor]]) -> None:
    """Writes the tensors as a length, a JSON header of their dtypes and shapes, and their bytes.

    Reading it runs no unpickler, so a file that another process or host changed cannot run code.
    """
    header = {name: [[str(tensor.dtype), list(tensor.shape)] for tensor in tensors] for name, tensors in canary.items()}
    encoded = json.dumps(header).encode()
    with open(path, "wb") as file:
        file.write(len(encoded).to_bytes(8, "little") + encoded)
        for tensors in canary.values():
            for tensor in tensors:
                file.write(tensor.reshape(-1).view(torch.uint8).numpy())
    secure_file(path)


def _read_canary(path: Path) -> dict[str, list[torch.Tensor]]:
    """Reads what `_write_canary` wrote.

    Raises:
        ValueError: The file is not a canary of the right form.
    """
    data = path.read_bytes()
    try:
        size = int.from_bytes(data[:8], "little")
        header = json.loads(data[8 : 8 + size])
        offset = 8 + size
        canary = {}
        for name in ("inputs", "outputs"):
            canary[name] = []
            for dtype_name, shape in header[name]:
                dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
                if not isinstance(dtype, torch.dtype) or min(shape, default=0) < 0:
                    raise ValueError(f"{name} entry {dtype_name}{shape} is not a tensor")
                nbytes = math.prod(shape) * dtype.itemsize
                if offset + nbytes > len(data):
                    raise ValueError(f"{name} entry {dtype_name}{shape} is past the end of the file")
                buffer = bytearray(data[offset : offset + nbytes])
                tensor = torch.frombuffer(buffer, dtype=dtype) if nbytes else torch.empty(0, dtype=dtype)
                canary[name].append(tensor.reshape(shape))
                offset += nbytes
        if offset != len(data):
            raise ValueError("the file has bytes after the last tensor")
    except (KeyError, TypeError, RuntimeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not a canary") from error
    return canary


def _canary_outputs_match(expected: list[torch.Tensor], actual: list[torch.Tensor]) -> bool:
    try:
        check_outputs_match(expected, actual, tolerance_of=_canary_tolerance, name="canary")
    except CorrectnessMismatchError:
        return False
    return True


def _shapes_key(metadata: SampleMetadata) -> Hashable:
    """Names the place, shape, and dtype of every tensor, and every non-tensor value.

    `SampleMetadata` equality compares only tensor ranks, and only the LLM phase when `cache_position`
    is passed by name, so the key does not rely on it.
    """
    tensors = tuple((locator, spec.name, tuple(spec.shape), spec.dtype) for locator, spec in metadata.tensor_data)
    return metadata.llm_phase, tensors, metadata.other_data


class OnlineTunedModule:
    """Calls `module` through the backend tuned for the exact shapes of each call.

    The first call with new shapes runs `module`, then tunes those shapes with `strategy`.
    Later calls with the same shapes run the selected backend.
    Only the backend of the last call stays active, since an OpenVINO model holds its own copy of the weights.
    Returning to other shapes activates their backend again, which can recompile it.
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

    Each instance tunes in a private directory under `<cache>/<name>`, since a backend reads its files again
    when it activates. `reset` removes that directory, and so does the end of the instance or of the process.
    The selected backend and its files are then published to `<cache>/<name>/<model>/<shapes>`.
    `<model>` covers the weights, the settings, `repr(module)` and `tuning_environment()`.
    The settings are the buffers that `state_dict()` leaves out, the training mode, the
    attributes that hold a number, a string, an enum, a dtype, a tensor, a NumPy array, or a list, tuple, or dict of
    those, and the configs of diffusers and transformers, as they are after the first call with those shapes.
    Any other value, such as a callable, counts as one placeholder.
    `<shapes>` also covers the device type, the strategy and the descriptions of its candidate backends.
    A later process with the same model builds the published backend for those shapes and skips tuning.
    When that backend does not match the module output of the first call, as the correctness check of `strategy`
    decides, the process removes the published directory and tunes the shapes again.
    A module that gives another output for the same input is not compared, as in `TuneStrategy.tune`.
    A new instance also removes the private directories of processes that ended without removing them.
    It tells them apart with `flock`, so processes on different hosts share the cache only on a file system
    whose `flock` locks across hosts.

    The module stays where it is and keeps its `forward`. Its owner can keep calling and patching it.
    Call `reset` after the owner changes the weights in any way: moves them, replaces them, or patches their
    values in place. A backend serves the weights it was built on. OpenVINO keeps a snapshot
    of their values, and other backends hold their addresses. Call it also after the owner changes an attribute
    that `forward` reads.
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
        """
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
        self._backends: dict[Hashable, Backend] = {}
        self._active: Backend | None = None
        self._failed: set[Hashable] = set()
        self._warned_unkeyed: set[tuple[type, str]] = set()
        self._weights_key: str | None = None
        self._graph_names = itertools.count()
        self._untuned_depth = 0
        self._create_private_dir()

    @property
    def backends(self) -> dict[Hashable, Backend]:
        """The selected backend of every tuned shape."""
        return self._backends

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Runs the backend tuned for these shapes. New shapes run `module` and, outside `untuned`, are then tuned."""
        with keep_process_state():
            return self._call(args, kwargs)

    @contextmanager
    def untuned(self) -> Generator[None]:
        """Runs the calls inside the block without tuning their shapes, such as a warm-up on dummy inputs.

        A call with shapes that have no selected backend runs `module` and nothing else.
        It does not copy the inputs, tune, restore a published selection, deactivate the active backend,
        or mark the shapes failed.
        A new shape stays new: its first call after the block tunes it or restores its published selection.
        A call with shapes that have a selected backend runs that backend, as outside the block.
        Blocks nest. A block covers every call to this instance until it ends, from any thread.
        """
        self._untuned_depth += 1
        try:
            yield
        finally:
            self._untuned_depth -= 1

    def reset(self) -> None:
        """Drops every tuned shape and removes the private graph directory.

        The next call outside `untuned` restores a published selection for the current weights and settings or tunes
        again.
        The next call that tunes or restores a shape creates a new private directory.
        An error from deactivating the active backend or from removing the directory is logged and not raised,
        so a caller can reset while it handles another exception. The tuned shapes are dropped either way.
        """
        try:
            with keep_process_state():
                self._deactivate_active()
        except Exception:
            logger.warning("Deactivating the backend failed for %s", self._name, exc_info=True)
        finally:
            self._active = None
            self._backends.clear()
            self._failed.clear()
            self._weights_key = None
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
            if backend is not self._active:
                self._deactivate_active()
                try:
                    backend.activate()
                except Exception:
                    del self._backends[key]
                    self._mark_failed(key, "Activating the backend")
                    return self._module(*args, **kwargs)
                self._active = backend
            return backend.infer(*args, **kwargs)
        if self._untuned_depth or key in self._failed:
            return self._module(*args, **kwargs)
        try:
            sample = deepcopy((args, kwargs))
        except Exception:
            self._mark_failed(key, "Copying the inputs")
            return self._module(*args, **kwargs)
        output = self._module(*args, **kwargs)
        self._deactivate_active()
        graph_spec = GraphSpec(
            name=str(next(self._graph_names)),
            input_spec=inputs,
            output_spec=SampleMetadata.from_outputs(output, strict=True),
        )
        try:
            backend = self._restore_or_tune(key, graph_spec, sample, output)
        except NoCorrectBackendError:
            self._mark_failed(key, "Every backend")
        else:
            self._active = self._backends[key] = backend
        return output

    def _mark_failed(self, key: Hashable, step: str) -> None:
        logger.warning(
            "%s failed for %s. This shape runs the module without a backend.", step, self._name, exc_info=True
        )
        self._failed.add(key)

    def _deactivate_active(self) -> None:
        if self._active is not None:
            self._active.deactivate()
            self._active = None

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
    ) -> Backend:
        if self._private_dir is None:
            self._create_private_dir()
        graph_dir = self._private_dir / graph_spec.name
        secure_mkdir(graph_dir)
        published = self._published_dir(key)
        canary = None
        if published is not None:
            backend = self._restore(published, graph_spec, sample, output, graph_dir)
            if backend is not None:
                return backend
            try:
                canary = self._canary(sample)
            except RuntimeError:
                logger.warning("Recording the canary of %s failed. It is not published.", self._name, exc_info=True)
        backend = self._strategy.tune(self._module, self._name, graph_spec, [sample], self._device, graph_dir)
        self._raise_if_moved(backend)
        if canary is not None:
            try:
                _publish(graph_dir / backend.key(), backend.key(), published, canary)
            except (OSError, RuntimeError):
                logger.warning("Publishing %s to %s failed", backend.describe(), published, exc_info=True)
        return backend

    def _published_dir(self, key: Hashable) -> Path | None:
        """The directory shared by every process for this model, shapes, device type, strategy and candidate backends.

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
            except Exception:
                logger.warning("Cannot fingerprint %s. Its selections are not published.", self._name, exc_info=True)
                self._weights_key = ""
        if not self._weights_key:
            return None
        # `forward` can write settings on the first call of each shape, such as a scale it calibrates.
        try:
            settings = _settings(self._module)
        except Exception:
            logger.warning(
                "Cannot fingerprint the settings of %s for this shape. It is not published.", self._name, exc_info=True
            )
            return None
        model_key = hashlib.sha256(json.dumps([self._weights_key, settings], sort_keys=True).encode()).hexdigest()[:16]
        # A strategy with the default backends does not describe them.
        candidates = [backend.describe() for backend in self._strategy.candidate_backends(self._device)]
        name = repr((self._device.type, self._strategy.describe(), candidates, key))
        digest = hashlib.sha256(name.encode()).hexdigest()[:16]
        return torch_tweak_cache_dir() / self._name / model_key / digest

    def _restore(
        self, published: Path, graph_spec: GraphSpec, sample: tuple[tuple, dict], output: Any, graph_dir: Path
    ) -> Backend | None:
        """Builds the backend published for these shapes, or returns None to tune them again.

        `<model>` does not cover every attribute that `forward` reads, and a published OpenVINO IR keeps the
        `forward` of the process that converted it. So the module must give the outputs that the publisher
        recorded for its inputs, and the restored backend must match `output` of the module.
        """
        selected = published / SELECTED_BACKEND_FILE
        if not selected.exists():
            return None
        backend_key = selected.read_text(encoding="utf-8").strip()
        for candidate in self._strategy.candidate_backends(self._device):
            if candidate.key() == backend_key:
                break
        else:
            return None
        if not self._canary_matches(published, sample):
            shutil.rmtree(published, ignore_errors=True)
            return None
        backend = deepcopy(candidate)
        backend_dir = graph_dir / backend_key
        try:
            shutil.copytree(published / backend_key, backend_dir, copy_function=_link_or_copy)
            backend.build(self._module, graph_spec, [sample], self._device, backend_dir)
        except Exception as error:
            logger.warning("Restoring %s from %s failed, tuning again", backend.describe(), published, exc_info=True)
            shutil.rmtree(backend_dir, ignore_errors=True)
            # The limit counts the compilations of this process, so the published files still serve other processes.
            if not isinstance(error, RecompileLimitError):
                shutil.rmtree(published, ignore_errors=True)
            return None
        self._raise_if_moved(backend)
        try:
            self._strategy.check_correctness(backend, self._name, graph_spec, [sample], [output])
        except Exception as error:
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
                    shutil.rmtree(published, ignore_errors=True)
                return None
        logger.info("Restored %s from %s", backend.describe(), published)
        return backend

    def _canary(self, sample: tuple[tuple, dict]) -> dict[str, list[torch.Tensor]]:
        """The tensors of `sample` and what the module gives for them, for a later process to compare with."""
        inputs = [_on_cpu(tensor) for tensor in _tensors(sample)]
        return {"inputs": inputs, "outputs": self._replay(sample, inputs)}

    def _replay(self, sample: tuple[tuple, dict], inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Runs the module on `sample` with its tensors replaced by `inputs`, and returns the output tensors."""
        leaves, spec = tree_flatten(sample)
        replacements = iter(inputs)
        leaves = [
            next(replacements).to(leaf.device, copy=True) if isinstance(leaf, torch.Tensor) else leaf for leaf in leaves
        ]
        args, kwargs = tree_unflatten(leaves, spec)
        with torch.no_grad():
            return [_on_cpu(tensor) for tensor in _tensors(self._module(*args, **kwargs))]

    def _canary_matches(self, published: Path, sample: tuple[tuple, dict]) -> bool:
        """Whether the module gives the outputs that the publisher recorded for its inputs.

        The publisher recorded them with a run after its first call, so a module that calibrates itself on the first
        call of each shape is in the same state. The tolerance is that of two runs of one module, tighter than the
        one of a backend. A module that differs from itself, such as one with random outputs, has no outputs to
        compare, so it matches.
        """
        try:
            canary = _read_canary(published / CANARY_FILE)
        except (OSError, ValueError) as error:
            logger.warning("Cannot read the canary of %s, so it is not restored: %s", published, error)
            return False
        inputs = canary["inputs"]
        if len(inputs) != len(_tensors(sample)):
            return False
        replayed = self._replay(sample, inputs)
        if _canary_outputs_match(canary["outputs"], replayed):
            return True
        if _canary_outputs_match(replayed, self._replay(sample, inputs)):
            logger.warning("The module of %s does not give the outputs recorded for %s", self._name, published)
            return False
        return True

    def _differs_between_calls(self, sample: tuple[tuple, dict], output: Any) -> bool:
        """Whether the module gives an output other than `output` for `sample` again."""
        args, kwargs = deepcopy(sample)
        with torch.no_grad():
            again = self._module(*args, **kwargs)
        try:
            check_outputs_match(output, again)
        except CorrectnessMismatchError:
            return True
        return False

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


def _publish(backend_dir: Path, backend_key: str, published: Path, canary: dict) -> None:
    """Publishes the build directory of the selected backend once, with a single rename.

    A published directory never changes, since other processes read the IR in it when they activate a backend.
    The first process to publish wins, and later ones drop their copy.
    `canary` is saved next to the backend, for `OnlineTunedModule._canary_matches`.
    """
    secure_mkdir(published.parent)
    staging = Path(tempfile.mkdtemp(dir=published.parent))
    try:
        target = staging / backend_key
        if backend_dir.is_dir():
            shutil.copytree(backend_dir, target, copy_function=_link_or_copy)
        else:
            secure_mkdir(target)
        _write_canary(staging / CANARY_FILE, canary)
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
