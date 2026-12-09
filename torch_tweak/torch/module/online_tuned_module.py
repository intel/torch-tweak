# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tunes every new input shape on its first call, inside the process that serves it."""

import contextvars
import enum
import functools
import hashlib
import itertools
import json
import logging
import os
import shutil
import tempfile
import weakref
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator
from copy import deepcopy
from logging import getLogger
from pathlib import Path, PurePath
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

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
from torch_tweak.torch.utils.module import get_module_device, tensor_digests, weights_fingerprint
from torch_tweak.utils.permissions import secure_file, secure_mkdir

logger = getLogger(__name__)

SELECTED_BACKEND_FILE = "selected_backend.txt"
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

    Each instance tunes in a private directory under `<cache>/<name>`, since a backend reads its files again
    when it activates. `reset` removes that directory, and so does the end of the instance or of the process.
    The selected backend and its files are then published to `<cache>/<name>/<model>/<shapes>`.
    `<model>` covers the weights, the settings that `state_dict()` leaves out, `repr(module)` and
    `tuning_environment()`. The settings are the non-persistent buffers, the tensor attributes, the training mode, the
    attributes of plain values, arrays, and tensors, of objects that hold only those, and the configs of diffusers
    and transformers, as they are after the first call with those shapes.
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
        self._create_private_dir()

    @property
    def backends(self) -> dict[Hashable, Backend]:
        """The selected backend of every tuned shape."""
        return self._backends

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Runs the backend tuned for these shapes, tuning them first if they are new."""
        with keep_process_state():
            return self._call(args, kwargs)

    def reset(self) -> None:
        """Drops every tuned shape and removes the private graph directory.

        The next call with any shape restores a published selection for the current weights and settings or tunes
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
        if key in self._failed:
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
        if published is not None:
            backend = self._restore(published, graph_spec, sample, output, graph_dir)
            if backend is not None:
                return backend
        backend = self._strategy.tune(self._module, self._name, graph_spec, [sample], self._device, graph_dir)
        self._raise_if_moved(backend)
        if published is not None:
            try:
                _publish(graph_dir / backend.key(), backend.key(), published)
            except OSError:
                logger.warning("Publishing %s to %s failed", backend.describe(), published, exc_info=True)
        return backend

    def _published_dir(self, key: Hashable) -> Path | None:
        """The directory shared by every process for this model, shapes, device type, strategy and candidate backends.

        None when `key` has no stable name: a non-tensor value other than a primitive has no `repr` that names it
        across processes.
        None also when the weights or the settings cannot be fingerprinted, such as a sparse buffer, a list that
        contains itself, or a dict with a key that holds a tensor, until `reset`.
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

        The restored backend must match `output` of the module, since `<model>` does not cover every attribute
        that `forward` reads. A published OpenVINO IR keeps the `forward` of the process that converted it.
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
# diffusers keeps the config that `forward` reads in the `_internal_dict` attribute, and transformers in a config
# object. The `_name_or_path` entry of both holds the directory of the weights. The diffusers `_use_default_values`
# is a list built from a set, whose order differs between processes. The `_original_object_hash` of a transformers
# `GenerationConfig` hashes a string, which differs between processes.
_DIFFUSERS_CONFIG = "_internal_dict"
_LEFT_OUT_CONFIG_ENTRIES = frozenset({"_name_or_path", "_use_default_values", "_original_object_hash"})


def _weights_key(module: nn.Module) -> str:
    """Hashes the weights, the architecture, and the library and hardware versions a published backend depends on."""
    described = json.dumps([weights_fingerprint(module), repr(module), tuning_environment()], sort_keys=True)
    return hashlib.sha256(described.encode()).hexdigest()[:16]


def _settings(module: nn.Module) -> dict[str, str]:
    """Fingerprints the settings of every submodule that `state_dict()` leaves out, by submodule path and name.

    Those are the non-persistent buffers, the buffers set to None, the tensor attributes, and the attributes that
    `_config_view` describes, such as plain values, NumPy arrays, and the configs of diffusers and transformers.
    Attributes of other types, such as a callable, are left out, since their `repr` can differ in every process.
    Raises ValueError for a config of diffusers or transformers that holds such a value, so that the module is not
    published, since `forward` reads its entries.
    """
    settings: dict[str, str] = {}
    tensors: dict[str, torch.Tensor] = {}
    objects_without_a_fingerprint = _OBJECTS_WITHOUT_A_FINGERPRINT.set({})
    try:
        _add_settings(module, settings, tensors)
    finally:
        _OBJECTS_WITHOUT_A_FINGERPRINT.reset(objects_without_a_fingerprint)
    unique = list({id(tensor): tensor for tensor in tensors.values()}.values())
    digests = dict(zip(map(id, unique), tensor_digests(unique), strict=True))
    settings.update({name: digests[id(tensor)] for name, tensor in tensors.items()})
    return settings


_OBJECTS_WITHOUT_A_FINGERPRINT: contextvars.ContextVar[dict[int, Any]] = contextvars.ContextVar(
    "objects_without_a_fingerprint"
)


def _add_settings(module: nn.Module, settings: dict[str, str], tensors: dict[str, torch.Tensor]) -> None:
    """Adds the settings of every submodule to `settings`, and its plain tensors to `tensors`."""
    for prefix, submodule in module.named_modules(remove_duplicate=False):
        for name, buffer in submodule._buffers.items():
            if buffer is None:
                settings[json.dumps([prefix, name])] = "None buffer"
            elif name in submodule._non_persistent_buffers_set:
                _add_tensor_setting(settings, tensors, prefix, name, buffer)
        for name, value in vars(submodule).items():
            if name in _LEFT_OUT_ATTRIBUTES:
                continue
            if isinstance(value, torch.Tensor):
                _add_tensor_setting(settings, tensors, prefix, name, value)
                continue
            if (setting := _attribute_setting(name, value)) is not None:
                settings[json.dumps([prefix, name])] = setting


def _add_tensor_setting(
    settings: dict[str, str], tensors: dict[str, torch.Tensor], prefix: str, name: str, tensor: torch.Tensor
) -> None:
    """Adds a plain tensor to `tensors`, to be hashed in one thread pool, and another tensor to `settings`."""
    if _is_plain_tensor(tensor):
        tensors[json.dumps([prefix, name])] = tensor
    elif (setting := _attribute_setting(name, tensor)) is not None:
        settings[json.dumps([prefix, name])] = setting


def _attribute_setting(name: str, value: Any) -> str | None:
    """The `repr` of the plain view of an attribute, or None when the attribute has none."""
    if name == _DIFFUSERS_CONFIG and isinstance(value, dict):
        return repr(_library_config_view(value, tuples_as_lists=True, enclosing=()))
    try:
        view = _config_view(value, tuples_as_lists=False)
    except (_NoFingerprintError, RecursionError):
        return None
    return repr(view)


def _library_config_view(entries: dict[str, Any], tuples_as_lists: bool, enclosing: tuple[int, ...]) -> Any:
    """The `_config_view` of the entries of a diffusers or transformers config, without `_LEFT_OUT_CONFIG_ENTRIES`.

    Raises ValueError when an entry has no fingerprint, so that the module is not published, since `forward` reads
    the entries.
    """
    try:
        view = _config_view(_without_config_metadata(entries), tuples_as_lists, enclosing)
    except (_NoFingerprintError, RecursionError) as error:
        raise ValueError("A config holds a value without a fingerprint") from error
    if any(item is _ATTRIBUTES_WITHOUT_A_FINGERPRINT for item in _view_items(view)):
        raise ValueError("A config holds a value without a fingerprint")
    return view


_NATIVE_BASES = (SimpleNamespace, np.ndarray, torch.Tensor, OrderedDict, dict, list, tuple, object)
_STATELESS_SIZES = {
    native: {
        (native.__basicsize__, native.__itemsize__),
        (type("_Empty", (native,), {}).__basicsize__, native.__itemsize__),
    }
    for native in _NATIVE_BASES
}


def _keeps_state_in_vars(cls: type) -> bool:
    """Whether an instance of `cls` keeps all its state in `vars()`, besides the state of a base in `_NATIVE_BASES`.

    An instance whose size differs from that base and from an empty subclass of it keeps state elsewhere, such as in
    a `__slots__` entry or in a built-in base like `str`, `deque`, or `defaultdict`.
    """
    native = next(base for base in _NATIVE_BASES if issubclass(cls, base))
    return (cls.__basicsize__, cls.__itemsize__) in _STATELESS_SIZES[native]


def _is_config_object(value: Any) -> bool:
    """Whether `value` keeps its state in `vars()`.

    A type, module, enum, collection, array, logger, or callable is no config object.
    """
    return (
        not isinstance(value, (type, nn.Module, enum.Enum, dict, list, tuple, np.ndarray, logging.Logger))
        and not callable(value)
        and isinstance(getattr(value, "__dict__", None), dict)
        and _keeps_state_in_vars(type(value))
    )


def _without_config_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """The entries of the config of diffusers or transformers without `_LEFT_OUT_CONFIG_ENTRIES`."""
    return {key: item for key, item in config.items() if key not in _LEFT_OUT_CONFIG_ENTRIES}


def _is_transformers_config(value: Any) -> bool:
    """Whether `value` is a transformers config or generation config, which hold `_LEFT_OUT_CONFIG_ENTRIES`."""
    return any(cls.__name__ in ("PreTrainedConfig", "GenerationConfig") for cls in type(value).__mro__)


class _NoFingerprintError(Exception):
    """A value whose `repr` can differ between processes."""


class _Fingerprint(str):
    """The fingerprint of an array or a tensor. Its `repr` has no quotes, so no string has the same `repr`."""

    def __repr__(self) -> str:
        return str(self)

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and str.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash((type(self).__name__, str(self)))


class _TensorFingerprint(_Fingerprint):
    """The fingerprint of a tensor."""


class _SelfUnequalFingerprint(_Fingerprint):
    """The fingerprint of a NumPy number that does not equal itself, such as NaN or NaT."""


def _view_items(view: Any) -> Iterator[Any]:
    """`view` and every key and item in it."""
    yield view
    if isinstance(view, dict):
        for key, item in view.items():
            yield from _view_items(key)
            yield from _view_items(item)
    elif isinstance(view, (list, tuple, set, frozenset)):
        for item in view:
            yield from _view_items(item)


# The entries of a view that describe a value, such as its class. Their `repr` has no quotes, so they differ from
# the string keys of a dict attribute.
_CLASS, _VALUE, _VARS, _ITEMS = map(_Fingerprint, ("class", "value", "vars", "items"))

_PLAIN_TYPES = (*CHECKPOINTABLE_VALUE_TYPES, complex, torch.Size)


def _config_view(value: Any, tuples_as_lists: bool, enclosing: tuple[int, ...] = ()) -> Any:
    """Describes an attribute as plain values, whose `repr` is the same in every process.

    A NumPy array or a tensor becomes its fingerprint, an enum its module, class, and name, and a config object its
    class and `vars()`, without `_LEFT_OUT_CONFIG_ENTRIES` for a transformers config or generation config.
    A tuple, list, or dict of a subclass type becomes its class and items, and an array of a subclass type its class,
    fingerprint, and `vars()`.
    A tensor, NumPy number, or path with attributes, such as one of a subclass type, also adds its class and `vars()`.
    With `tuples_as_lists` a tuple becomes a list, since diffusers saves a tuple of its config as a list and loads
    it back as a list.
    Raises _NoFingerprintError for any other value, such as a callable, an object that contains itself, or an object
    that keeps state outside `vars()`.
    Raises ValueError for a tuple, list, or dict that contains itself or has a key that holds a tensor, so that the
    module is not published.
    """
    if type(value) in _PLAIN_TYPES or isinstance(value, torch.dtype):
        return value
    if isinstance(value, enum.Enum):
        member = value.name if value.name is not None else repr(value.value)
        return _Fingerprint(f"enum({_class_name(type(value))}.{member})")
    if isinstance(value, (np.number, np.bool_, PurePath, torch.Tensor, np.ndarray)):
        return _native_view(value, tuples_as_lists, enclosing)
    is_config_object = _is_config_object(value)
    if not is_config_object and not isinstance(value, (dict, list, tuple)):
        raise _NoFingerprintError
    if id(value) in enclosing:
        if is_config_object:
            raise _NoFingerprintError
        raise ValueError(f"A {type(value).__name__} attribute contains itself")
    enclosing = (*enclosing, id(value))
    if is_config_object:
        return _config_object_view(value, tuples_as_lists, enclosing)
    return _collection_view(value, tuples_as_lists, enclosing)


def _hashable(view: Any) -> Any:
    """`view`, or its `repr` as a `_Fingerprint` when `view` cannot be a dict key, such as the view of a named tuple."""
    try:
        hash(view)
    except TypeError:
        return _Fingerprint(repr(view))
    return view


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Whether `tensor` is a `torch.Tensor` or an `nn.Parameter` without attributes."""
    return type(tensor) in (torch.Tensor, nn.Parameter) and not _tensor_attributes(tensor)


def _tensor_attributes(tensor: torch.Tensor) -> dict[str, Any]:
    """The `vars()` of `tensor` without the entries that `torch.compile` sets, such as `_dynamo_static_input_type`."""
    return {name: value for name, value in vars(tensor).items() if not name.startswith("_dynamo")}


def _native_view(value: Any, tuples_as_lists: bool, enclosing: tuple[int, ...]) -> Any:
    """The `_config_view` of a NumPy number or array, a path, or a tensor.

    An array, a tensor, or a NumPy number becomes its fingerprint, by its bytes, since the `repr` of a NumPy number
    depends on `np.set_printoptions`. A value with attributes, or an array or tensor of a subclass type,
    adds its class and `vars()`.
    """
    if id(value) in enclosing:
        raise _NoFingerprintError
    nested = (tuples_as_lists, (*enclosing, id(value)))
    if isinstance(value, torch.Tensor):
        view: Any = _TensorFingerprint(f"tensor({tensor_digests([value])[0]})")
        if _is_plain_tensor(value):
            return view
        attributes = _attributes_view(value, _tensor_attributes(value), *nested)
        return {_CLASS: _class_name(type(value)), _VALUE: view, _VARS: attributes}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise _NoFingerprintError
        values = hashlib.sha256(_value_bytes(value)).hexdigest()
        view = _Fingerprint(f"ndarray({value.dtype},{value.shape},{values})")
        if type(value) is np.ndarray:
            return view
        attributes = _attributes_view(value, getattr(value, "__dict__", {}), *nested)
        return {_CLASS: _class_name(type(value)), _VALUE: view, _VARS: attributes}
    if isinstance(value, PurePath):
        view = value
    else:
        fingerprint = _Fingerprint if value == value else _SelfUnequalFingerprint
        view = fingerprint(f"{value.dtype}({_value_bytes(np.asarray(value)).hex()})")
    attributes = getattr(value, "__dict__", None)
    if not attributes:
        return view
    return {_CLASS: _class_name(type(value)), _VALUE: view, _VARS: _attributes_view(None, attributes, *nested)}


_ATTRIBUTES_WITHOUT_A_FINGERPRINT = _Fingerprint("attributes without a fingerprint")


def _class_name(cls: type) -> str:
    """The module and qualified name of `cls`, since two modules can define classes of the same name."""
    # A process started with `spawn` runs the main script as `__mp_main__`.
    module = "__main__" if cls.__module__ == "__mp_main__" else cls.__module__
    return f"{module}.{cls.__qualname__}"


def _value_bytes(array: np.ndarray) -> bytes:
    """The bytes of the values in `array`.

    A structured array becomes the values of each field, without the padding bytes between its fields.
    A `longdouble` keeps unused bytes of any content next to its value, so its values become text.
    """
    if array.dtype.names is not None:
        fields = (_value_bytes(array[name]) for name in array.dtype.names)
        return b"".join(len(field).to_bytes(8, "little") + field for field in fields)
    if array.dtype.type is np.longdouble:
        parts = array.ravel()
    elif array.dtype.type is np.clongdouble:
        parts = np.concatenate([array.real.ravel(), array.imag.ravel()])
    else:
        return np.ascontiguousarray(array).tobytes()
    return " ".join(
        ("-" if np.signbit(part) else "+") + np.format_float_scientific(abs(part)) for part in parts
    ).encode()


def _is_unequal_to_itself(value: Any) -> bool:
    """Whether `value` is a NaN or NaT, or the view of one."""
    if isinstance(value, _SelfUnequalFingerprint):
        return True
    return isinstance(value, (float, complex, np.inexact, np.timedelta64)) and value != value


def _attributes_view(value: Any, attributes: dict[str, Any], tuples_as_lists: bool, enclosing: tuple[int, ...]) -> Any:
    """The `_config_view` of each attribute of a native value or a collection, a marker for one without one.

    The marker keeps the value and its other attributes in the key. It stands for all the attributes when the
    tensor or array `value` keeps state in `__slots__`. `value` is None for a NumPy number or a path, whose size
    says nothing about its `__slots__`, and for a collection, whose size `_collection_view` checks.
    """
    if value is not None and not _keeps_state_in_vars(type(value)):
        return _ATTRIBUTES_WITHOUT_A_FINGERPRINT
    try:
        views = _views(
            functools.partial(_config_view, item, tuples_as_lists, enclosing) for item in attributes.values()
        )
    except RecursionError:
        return _ATTRIBUTES_WITHOUT_A_FINGERPRINT
    return {
        name: _ATTRIBUTES_WITHOUT_A_FINGERPRINT if view is _MISSING else view
        for name, view in zip(attributes, views, strict=True)
    }


def _is_field_names(fields: Any, length: int) -> bool:
    """Whether `fields` is the tuple of field names of a named tuple with `length` items."""
    return type(fields) is tuple and len(fields) == length and all(type(field) is str for field in fields)


def _key_view(key: Any, enclosing: tuple[int, ...]) -> Any:
    """The hashable `_config_view` of a dict key.

    Raises ValueError for a key that holds a tensor, so that the module is not published, since such a key matches by
    identity and its value can differ in every process. Raises ValueError also for a key with attributes without a
    fingerprint, since its hashable view is text, in which a config cannot find the marker, and for a key that holds
    a NaN or NaT, which also matches by identity, or that contains itself.
    """
    try:
        items = list(_view_items(key))
    except RecursionError:
        raise ValueError("A dict attribute has a key that contains itself") from None
    if any(isinstance(item, torch.Tensor) for item in items):
        raise ValueError("A dict attribute has a key that holds a tensor")
    if any(_is_unequal_to_itself(item) for item in items):
        raise ValueError("A dict attribute has a key that holds a NaN or NaT, which matches by identity")
    view = _config_view(key, False, enclosing)
    if any(isinstance(item, _TensorFingerprint) for item in _view_items(view)):
        raise ValueError("A dict attribute has a key that holds a tensor")
    if any(item is _ATTRIBUTES_WITHOUT_A_FINGERPRINT for item in _view_items(view)):
        raise ValueError("A dict attribute has a key with attributes without a fingerprint")
    if any(_is_unequal_to_itself(item) for item in _view_items(view)):
        raise ValueError("A dict attribute has a key that holds a NaN or NaT, which matches by identity")
    return _hashable(view)


def _config_object_view(value: Any, tuples_as_lists: bool, enclosing: tuple[int, ...]) -> Any:
    """The class and `vars()` of a config object.

    Remembers an object without a fingerprint until `_settings` returns, so that an object that many submodules
    share is walked once. It remembers only an object that is an attribute itself, since an object reached
    through others can lack a fingerprint only because of a cycle through them.
    """
    seen = _OBJECTS_WITHOUT_A_FINGERPRINT.get(None) if enclosing == (id(value),) else None
    if seen is not None and id(value) in seen:
        raise _NoFingerprintError
    try:
        if _is_transformers_config(value):
            state = _library_config_view(vars(value), tuples_as_lists, enclosing)
        else:
            state = _config_view(vars(value), tuples_as_lists, enclosing)
    except _NoFingerprintError:
        if seen is not None:
            seen[id(value)] = value
        raise
    return {_CLASS: _class_name(type(value)), _VARS: state}


def _collection_view(value: dict | list | tuple, tuples_as_lists: bool, enclosing: tuple[int, ...]) -> Any:
    """The `_config_view` of a tuple, list, or dict, with its class when that is a subclass.

    A named tuple adds the names of its fields.
    Raises ValueError, so that the module is not published, for a dict with a key that holds a tensor or has
    attributes without a fingerprint, for a dict whose distinct keys have the same view, since `forward` can tell
    them apart by identity, and for a collection that keeps state outside its items and `vars()`, such as a
    `defaultdict`.
    """
    if not _keeps_state_in_vars(type(value)):
        raise ValueError(f"A {type(value).__name__} attribute keeps state outside its items and vars()")
    if isinstance(value, dict):
        views = _views(
            call
            for key, item in value.items()
            for call in (
                functools.partial(_key_view, key, enclosing),
                functools.partial(_config_view, item, tuples_as_lists, enclosing),
            )
        )
        keys = [key for key in views[::2] if key is not _MISSING]
        if len(set(keys)) < len(keys):
            raise ValueError("A dict attribute has distinct keys with the same view")
    else:
        views = _views(functools.partial(_config_view, item, tuples_as_lists, enclosing) for item in value)
    attributes = getattr(value, "__dict__", None)
    attributes_view = _attributes_view(None, attributes, tuples_as_lists, enclosing) if attributes else None
    if any(view is _MISSING for view in views):
        raise _NoFingerprintError
    if isinstance(value, dict):
        view: Any = dict(zip(views[::2], views[1::2], strict=True))
    else:
        view = views
        if type(value) is tuple and not tuples_as_lists:
            view = tuple(view)
        fields = getattr(type(value), "_fields", None)
        if isinstance(value, tuple) and _is_field_names(fields, len(value)):
            view = dict(zip(fields, view, strict=True))
    if type(value) in (dict, list, tuple):
        return view
    subclass_view = {_CLASS: _class_name(type(value)), _ITEMS: view}
    if attributes:
        subclass_view[_VARS] = attributes_view
    return subclass_view


_MISSING = object()


def _views(calls: Iterable[Callable[[], Any]]) -> list[Any]:
    """The result of each of `calls`, each a view of a key or an item, or `_MISSING` for one without a fingerprint.

    Runs every call, so a ValueError for a later key or item, such as a dict key that holds a tensor, stops the
    publish even after a value without a fingerprint.
    """
    views = []
    for call in calls:
        try:
            views.append(call())
        except _NoFingerprintError:
            views.append(_MISSING)
    return views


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
