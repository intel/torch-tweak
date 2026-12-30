# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""OpenVINO backend for Intel GPU/CPU inference."""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import shutil
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import openvino as ov
import torch
import torch.nn as nn
import torch.utils._pytree as pytree

from torch_tweak.torch.backend.backend import Backend, BackendConfig, BackendState
from torch_tweak.torch.backend.openvino.decompositions import described_decompositions, registered_decompositions
from torch_tweak.torch.backend.openvino.ov_model_converter import (
    OV_MODEL_BIN_NAME,
    OV_MODEL_DECOMPOSED_NAME,
    OV_MODEL_XML_NAME,
    OpenVINOModelConverter,
)
from torch_tweak.torch.backend.openvino.xpu_remote import (
    XpuInferRequest,
    check_level_zero_interop,
    xpu_remote_context,
)
from torch_tweak.torch.checkpoint.checkpoint_header import IncompatibleCheckpointError
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.recording_module import Sample
from torch_tweak.torch.module.tensor_spec import TensorSpec
from torch_tweak.torch.task.correctness import tolerance
from torch_tweak.torch.utils.module import offload
from torch_tweak.utils.hashing import hash_string
from torch_tweak.utils.permissions import secure_mkdir

logger = logging.getLogger(__name__)


def _compiled_dir(model_dir: Path) -> Path:
    # A sibling of model_dir, since a checkpoint copies model_dir and the compiled model fits only this device.
    return model_dir.with_name(model_dir.name + "_compiled")


def _prepared_compiled_dir(model_dir: Path) -> Path | None:
    """The directory of the compiled model, or None when it does not exist and cannot be created.

    OpenVINO raises when it cannot create ``CACHE_DIR``, and skips the write into one it cannot write.
    """
    compiled_dir = _compiled_dir(model_dir)
    try:
        secure_mkdir(compiled_dir)
    except OSError as error:
        if not compiled_dir.is_dir():
            # `str(error)`, because a record whose args hold `error` keeps its frames and the model they reference.
            logger.warning("Cannot create %s, so the compiled model is not kept: %s", compiled_dir, str(error))
            return None
    return compiled_dir


def _modification_times(directory: Path) -> dict[Path, int]:
    times = {}
    for path in directory.iterdir():
        # Another process can remove the file after iterdir lists it.
        with contextlib.suppress(OSError):
            times[path] = path.stat().st_mtime_ns
    return times


def _remove_cache_entry(function, path, exc_info) -> None:
    error = exc_info[1]
    if os.name == "nt" and isinstance(error, PermissionError) and Path(path).is_file():
        try:
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
            function(path)
            return
        except OSError as retry_error:
            error = retry_error
    if not isinstance(error, FileNotFoundError):
        logger.warning("Cannot remove compiled cache entry %s: %s", path, str(error))


def _remove_unchanged(compiled_model: ov.CompiledModel, earlier_files: dict[Path, int]) -> None:
    """Removes the files that a compile which missed the cache left unchanged.

    OpenVINO names a compiled model by a hash of the IR and never removes the one of an older IR.
    """
    if not earlier_files or compiled_model.get_property("LOADED_FROM_CACHE"):
        return
    for path, mtime in earlier_files.items():
        try:
            unchanged = path.stat().st_mtime_ns == mtime
        except FileNotFoundError:
            continue
        except OSError as error:
            logger.warning("Cannot inspect compiled cache entry %s: %s", path, str(error))
            continue
        if not unchanged:
            continue
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as error:
            _remove_cache_entry(os.unlink, path, (type(error), error, error.__traceback__))


def _port_names(ports: Sequence[ov.ConstOutput]) -> set[str]:
    # Compilation can merge a removed node's names into a port.
    # get_any_name may return one of them instead of the original name.
    return {name for port in ports for name in port.get_names()}


def _passed_through_inputs(
    model: ov.Model, input_names: set[str], tensor_specs: Sequence[TensorSpec]
) -> dict[str, tuple[str, torch.dtype]]:
    """Maps each output that only reads a parameter to that input's name and the recorded dtype.

    The CPU plugin computes int64 as int32. The GPU plugin does not write a float64 remote output.
    """
    dtypes = {tensor_spec.name: tensor_spec.dtype for tensor_spec in tensor_specs}
    passed: dict[str, tuple[str, torch.dtype]] = {}
    for index, result in enumerate(model.get_results()):
        value = result.input_value(0)
        node = value.get_node()
        while node.get_type_name() == "Identity":
            value = node.input_value(0)
            node = value.get_node()
        if node.get_type_name() != "Parameter":
            continue
        inputs = [name for name in value.get_names() if name in input_names]
        outputs = [name for name in model.output(index).get_names() if name in dtypes]
        if len(inputs) == 1 and len(outputs) == 1:
            passed[outputs[0]] = (inputs[0], dtypes[outputs[0]])
    return passed


def _tensor_specs_by_port(ports: Sequence[ov.Output], tensor_specs: Sequence[TensorSpec]) -> dict[int, TensorSpec]:
    """The tensor spec of every port that carries the name of one, keyed by port index.

    A port can carry no such name, for example the second of two outputs whose paths flatten to one name.
    """
    by_name = {tensor_spec.name: tensor_spec for tensor_spec in tensor_specs}
    specs: dict[int, TensorSpec] = {}
    for index, port in enumerate(ports):
        names = sorted(name for name in port.get_names() if name in by_name)
        if names:
            specs[index] = by_name[names[0]]
    return specs


_TORCH_DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}


# NumPy has no bfloat16. OpenVINO on the host reads and returns bf16 data as float16 arrays that hold the bf16 bits.
def _host_array(tensor: torch.Tensor, *, bf16_port: bool) -> np.ndarray:
    # CompiledModel reads host inputs as C-contiguous numpy arrays.
    tensor = tensor.detach().cpu().contiguous()
    if bf16_port:
        tensor = tensor.to(torch.bfloat16).view(torch.float16)
    return tensor.numpy()


def openvino_device_for_xpu(core: ov.Core, device: torch.device) -> str:
    """Returns the OpenVINO GPU that is the same physical device as the PyTorch XPU ``device``.

    OpenVINO numbers GPUs independently of PyTorch, so ``GPU`` can be an integrated GPU while PyTorch
    runs on a discrete one.
    """
    uuid = str(torch.xpu.get_device_properties(device).uuid).replace("-", "")
    gpus = [name for name in core.available_devices if name.startswith("GPU")]
    for name in gpus:
        if str(core.get_property(name, "DEVICE_UUID")) == uuid:
            return name
    raise RuntimeError(f"No OpenVINO GPU matches {device} (UUID {uuid}). OpenVINO GPUs: {gpus}.")


class CompiledCache(StrEnum):
    """The devices that keep the compiled model of ``OpenVINOBackend`` next to the IR."""

    NONE = "none"
    XPU = "xpu"
    ALL = "all"


@dataclass(kw_only=True)
class OpenVINOBackendConfig(BackendConfig):
    """Configuration for OpenVINO backend.

    Attributes:
        performance_hint: OpenVINO compile hint (LATENCY, THROUGHPUT, CUMULATIVE_THROUGHPUT).
        offload_module: Move the module to CPU after conversion.
            The compiled model holds its own copy of the weights, so the module's copy on the device is not needed.
            Set False when the module is still used after the build: its owner keeps calling it, or other
            backends built on it hold the addresses of its weights. The module and its weights then stay on
            the build device, and the weights take device memory twice.
            The compiled model does not see later changes to the module's weights. Build it again after them.
        reuse_ir: Compile the IR already in the build directory instead of converting the module.
            The IR holds the weights, so the caller keys that directory by the weights and the shapes.
            An IR that a decomposition from ``register_decomposition`` changed is reused only when the backend
            holds decompositions of the same operators, versions, and fingerprints.
        cache_compiled: The devices that keep the compiled model in ``openvino_compiled`` next to the IR directory,
            and load it instead of compiling the IR again on a later activation or in a later process.
            ``CompiledCache.XPU``, the default, keeps it on an XPU, where compiling takes much longer than loading.
            ``CompiledCache.ALL`` keeps it on a CPU too, where loading takes as long as compiling, and
            ``CompiledCache.NONE`` keeps it on neither device.
            This makes the first call after a restart faster, at up to as much disk as the IR.
            A checkpoint leaves the compiled model out.
    """

    performance_hint: str = "LATENCY"
    offload_module: bool = True
    reuse_ir: bool = False
    cache_compiled: CompiledCache = CompiledCache.XPU

    def __post_init__(self):
        """Accepts the value of a ``CompiledCache`` from a checkpoint as well as the member."""
        self.cache_compiled = CompiledCache(self.cache_compiled)

    def to_dict(self):
        """Returns the state_dict of the backend."""
        state_dict = super().to_dict()
        state_dict["cache_compiled"] = self.cache_compiled.value
        return state_dict

    @classmethod
    def from_dict(cls, state_dict: dict):
        """Convert dict to OpenVINOBackendConfig."""
        return cls(**state_dict)


class OpenVINOBackend(Backend):
    """Runs inference via OpenVINO compiled models (Intel CPU/GPU)."""

    _devices: ClassVar[list[str]] = ["cpu", "xpu"]
    holds_weight_copy = True

    STATE_TYPE = "type"
    STATE_CONFIG = "config"
    STATE_OV_MODEL_DIR = "ov_model_dir"
    STATE_OUTPUT_SPEC = "output_spec"
    STATE_OUTPUT_LEAVES = "output_leaves"
    STATE_GRAPH_SPEC = "graph_spec"
    STATE_DEVICE = "device"

    def __init__(self, config: OpenVINOBackendConfig | None = None):
        """Initializes backend."""
        super().__init__()
        self._config = config or OpenVINOBackendConfig()
        self._decompositions = registered_decompositions()
        self._ov_model_dir: Path | None = None
        self._ov_model_xml: Path | None = None
        self._graph_spec: GraphSpec | None = None
        self._output_object: Any = None
        self._input_names: set[str] = set()
        self._bf16_names: set[str] = set()
        self._compiled_model: ov.CompiledModel | None = None
        self._xpu_request: XpuInferRequest | None = None
        self._shape_model: ov.Model | None = None
        self._xpu_output_shapes: dict[tuple, list[list[int]]] = {}
        self._xpu_output_specs: dict[int, TensorSpec] = {}
        self._passed_through: dict[str, tuple[str, torch.dtype]] = {}

    def key(self) -> str:
        """Returns the key of the backend."""
        key = f"{self.__class__.__name__}_{self._config.key()}"
        if self._decompositions:
            key += f"_{hash_string(','.join(self._decomposition_fields()))}"
        return key

    def describe(self) -> str:
        """Returns the description of the backend."""
        fields = [self._config.describe(), *self._decomposition_fields()]
        return f"{self.__class__.__name__}({','.join(field for field in fields if field)})"

    def _decomposition_fields(self) -> list[str]:
        return [f"decomposed={name}" for name in described_decompositions(self._decompositions)]

    @property
    def output_tolerance(self) -> float:
        """The tolerance of the precision the compiled model computes in, float16 for float32 models on a GPU."""
        if self._compiled_model is None:
            raise RuntimeError("OpenVINO model is not compiled. Call build() or activate() first.")
        precision = self._compiled_model.get_property("INFERENCE_PRECISION_HINT").get_type_name()
        return tolerance(_TORCH_DTYPES[precision])

    def check_available(self, device: torch.device) -> None:
        """Raises `LevelZeroInteropError` on an XPU without OpenCL on Level Zero, which OpenVINO needs to share memory."""
        if device.type == "xpu":
            check_level_zero_interop(device)

    def _build(self, module: nn.Module, graph_spec: GraphSpec, data: list[Sample], cache_dir: Path) -> Backend:
        logger.info("Starting OpenVINO backend build")
        self._graph_spec = graph_spec
        self._config.save_to_file(cache_dir)

        module.to(self._device)
        self._output_object = self._get_output_object(module, data[0])

        model_dir = cache_dir / "openvino"
        secure_mkdir(model_dir)
        self._ov_model_dir = model_dir
        model_xml = model_dir / OV_MODEL_XML_NAME
        if (
            self._config.reuse_ir
            and model_xml.exists()
            and (model_dir / OV_MODEL_BIN_NAME).exists()
            and self._ir_reusable(model_dir)
        ):
            logger.info("Reusing OpenVINO IR: %s", model_xml)
            self._ov_model_xml = model_xml
        else:
            # _remove_unchanged runs only after a compile, so a process that ends before it leaves the old files.
            shutil.rmtree(_compiled_dir(model_dir), onerror=_remove_cache_entry)
            converter = OpenVINOModelConverter(
                output_dir=model_dir,
                decompositions={op: decomposition.function for op, decomposition in self._decompositions.items()},
                decomposed_marker=self._decomposed_marker(),
            )
            self._ov_model_xml = converter.convert(module=module, sample=data[0], graph_spec=graph_spec)
        if self._config.offload_module:
            offload(module, device="cpu")

        self._activate()
        logger.info("OpenVINO backend build finished, model: %s", self._ov_model_xml)
        return self

    def _ir_reusable(self, model_dir: Path) -> bool:
        """Whether no decomposition changed the IR in ``model_dir`` or the decompositions of this backend did."""
        try:
            marker = (model_dir / OV_MODEL_DECOMPOSED_NAME).read_bytes()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        # An interrupted conversion leaves an empty marker, which a backend without decompositions would match.
        return bool(marker) and marker == self._decomposed_marker()

    def _decomposed_marker(self) -> bytes:
        return "\n".join(described_decompositions(self._decompositions)).encode()

    def _compile_model(self):
        if self._ov_model_xml is None:
            raise RuntimeError("OpenVINO model path is not set")
        self.check_available(self._device)
        core = ov.Core()
        ov_model = core.read_model(self._ov_model_xml)
        self._input_names = _port_names(ov_model.inputs)
        self._passed_through = _passed_through_inputs(
            ov_model, self._input_names, self._graph_spec.output_spec.tensor_specs
        )
        self._bf16_names = _port_names([
            port for port in [*ov_model.inputs, *ov_model.outputs] if port.get_element_type() == ov.Type.bf16
        ])
        compile_config = {}
        cache = self._config.cache_compiled
        use_cache = cache == CompiledCache.ALL or (cache == CompiledCache.XPU and self._device.type == "xpu")
        compiled_dir = _prepared_compiled_dir(self._ov_model_xml.parent) if use_cache else None
        earlier_files = {}
        if compiled_dir is not None:
            compile_config["CACHE_DIR"] = str(compiled_dir)
            earlier_files = _modification_times(compiled_dir)
        if self._config.performance_hint:
            compile_config["PERFORMANCE_HINT"] = self._config.performance_hint
        if self._device.type == "xpu":
            context = xpu_remote_context(core, self._device, openvino_device_for_xpu(core, self._device))
            compiled_model = core.compile_model(ov_model, context, compile_config)
            _remove_unchanged(compiled_model, earlier_files)
            self._xpu_request = XpuInferRequest(compiled_model, context, self._device)
            self._shape_model = ov_model
            self._xpu_output_specs = _tensor_specs_by_port(ov_model.outputs, self._graph_spec.output_spec.tensor_specs)
            # _is_compiled reads only _compiled_model, so it is set after the request exists.
            self._compiled_model = compiled_model
        elif self._device.type == "cpu":
            compiled_model = core.compile_model(ov_model, "CPU", compile_config)
            _remove_unchanged(compiled_model, earlier_files)
            self._compiled_model = compiled_model
        else:
            raise ValueError(f"Device {self._device.type} is not supported by OpenVINO backend")

    def _is_compiled(self) -> bool:
        return self._compiled_model is not None

    def _activate(self):
        if not self._is_compiled():
            self._compile_model()

    def _deactivate(self):
        self._xpu_request = None
        self._shape_model = None
        self._xpu_output_shapes.clear()
        self._xpu_output_specs = {}
        self._passed_through = {}
        self._compiled_model = None

    def _deploy(self):
        self._activate()

    def _infer(self, *args: Any, **kwargs: Any) -> Any:
        if not self._is_compiled():
            raise RuntimeError("OpenVINO model is not compiled. Call build() or activate() first.")

        with torch.no_grad():
            inputs = self._prepare_inputs(args, kwargs)
            if not inputs:
                raise ValueError("No input tensors provided for OpenVINO inference")
            if self._xpu_request is not None:
                torch_outputs = self._infer_on_xpu(inputs)
            else:
                torch_outputs = self._infer_on_host(inputs)
            return self._prepare_outputs_for_return(torch_outputs)

    def _infer_on_host(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ov_inputs = {name: _host_array(tensor, bf16_port=name in self._bf16_names) for name, tensor in inputs.items()}
        ov_outputs = self._compiled_model(ov_inputs)
        output_names = _port_names(self._compiled_model.outputs)

        torch_outputs: dict[str, torch.Tensor] = {}
        for _locator, tensor_spec in self._graph_spec.output_spec.tensor_data:
            if tensor_spec.name not in output_names:
                continue
            # The infer request reuses its output buffer on the next call.
            tensor = torch.from_numpy(np.array(ov_outputs[tensor_spec.name]))
            if tensor_spec.name in self._bf16_names:
                tensor = tensor.view(torch.bfloat16)
            torch_outputs[tensor_spec.name] = tensor.to(dtype=tensor_spec.dtype)
        self._use_passed_through_inputs(inputs, torch_outputs)
        return torch_outputs

    def _infer_on_xpu(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.contiguous() for name, tensor in inputs.items()}
        output_shapes = self._output_shapes_for(inputs)
        outputs = {
            index: torch.empty(output_shapes[index], dtype=tensor_spec.dtype, device=self._device)
            for index, tensor_spec in self._xpu_output_specs.items()
        }
        self._xpu_request.infer(inputs, outputs)
        torch_outputs = {self._xpu_output_specs[index].name: tensor for index, tensor in outputs.items()}
        self._use_passed_through_inputs(inputs, torch_outputs)
        return torch_outputs

    def _use_passed_through_inputs(self, inputs: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]) -> None:
        for output_name, (input_name, dtype) in self._passed_through.items():
            source = inputs.get(input_name)
            if source is None or source.dtype != dtype:
                continue
            outputs[output_name].copy_(source)

    def _output_shapes_for(self, inputs: dict[str, torch.Tensor]) -> list[list[int]]:
        input_shapes = tuple((name, tuple(tensor.shape)) for name, tensor in inputs.items())
        output_shapes = self._xpu_output_shapes.get(input_shapes)
        if output_shapes is None:
            self._shape_model.reshape({name: list(shape) for name, shape in input_shapes})
            output_shapes = [list(port.get_shape()) for port in self._shape_model.outputs]
            self._xpu_output_shapes[input_shapes] = output_shapes
        return output_shapes

    def _prepare_inputs(self, args: tuple, kwargs: dict) -> dict[str, torch.Tensor]:
        inputs: dict[str, torch.Tensor] = {}
        for locator, in_args, tensor_spec in self._graph_spec.input_spec.tensor_data_by_root():
            if tensor_spec.name in self._input_names:
                inputs[tensor_spec.name] = locator.get_value(args if in_args else kwargs)
        return inputs

    def _prepare_outputs_for_return(self, outputs: dict[str, torch.Tensor]) -> Any:
        result = copy.deepcopy(self._output_object)
        for locator, tensor_spec in self._graph_spec.output_spec.tensor_data:
            if tensor_spec.name in outputs:
                result = locator.set_value(result, outputs[tensor_spec.name])
        return result

    def _get_output_object(self, module: nn.Module, sample: Sample) -> Any:
        module.to(self._device)
        args, kwargs = sample
        with torch.no_grad():
            output_object = module(*args, **kwargs)
        # `_prepare_outputs_for_return` replaces every tensor with an OpenVINO output.
        return copy.deepcopy(pytree.tree_map_only(torch.Tensor, lambda _: torch.empty(0), output_object))

    def to_dict(self):
        """Returns the state_dict of the backend."""
        if self._ov_model_dir is None or self._graph_spec is None:
            raise RuntimeError("Backend has not been properly initialized. Please call build() first.")
        # A checkpoint cannot hold output classes such as transformers `ModelOutput`. Their `TreeSpec`
        # names the class instead, and loading rebuilds it from the pytree registry.
        output_leaves, output_spec = pytree.tree_flatten(self._output_object)
        try:
            output_spec_str = pytree.treespec_dumps(output_spec)
        except NotImplementedError as e:
            raise ValueError(f"{self.STATE_OUTPUT_SPEC}: forward() output cannot be saved in a checkpoint") from e
        return {
            self.STATE_TYPE: self.__class__.__name__,
            self.STATE_CONFIG: self._config.to_dict(),
            self.STATE_OV_MODEL_DIR: self._ov_model_dir,
            self.STATE_OUTPUT_SPEC: output_spec_str,
            self.STATE_OUTPUT_LEAVES: output_leaves,
            self.STATE_GRAPH_SPEC: self._graph_spec.to_dict(),
            self.STATE_DEVICE: self._device,
        }

    @classmethod
    def from_dict(cls, module: torch.nn.Module | None, state_dict: dict):
        """Creates a backend from a state_dict.

        Raises:
            IncompatibleCheckpointError: If the saved forward() output cannot be restored: it no longer fits its
                class, for example after the class lost a field, or its spec is malformed or of an unknown protocol.
            NotImplementedError: If the class of the saved forward() output is not registered in this process.
        """
        if state_dict.get(cls.STATE_TYPE) != cls.__name__:
            raise ValueError(f"Invalid state_dict type: {state_dict.get(cls.STATE_TYPE)}")

        config = OpenVINOBackendConfig.from_dict(state_dict[cls.STATE_CONFIG])
        backend = cls(config=config)
        if cls.STATE_OV_MODEL_DIR not in state_dict:
            raise ValueError("Checkpoint is missing OpenVINO model path (ov_model_dir).")
        backend._ov_model_dir = Path(state_dict[cls.STATE_OV_MODEL_DIR])
        backend._ov_model_xml = backend._ov_model_dir / OV_MODEL_XML_NAME
        try:
            output_spec = pytree.treespec_loads(state_dict[cls.STATE_OUTPUT_SPEC])
            backend._output_object = pytree.tree_unflatten(state_dict[cls.STATE_OUTPUT_LEAVES], output_spec)
        except (TypeError, ValueError) as e:
            raise IncompatibleCheckpointError(
                f"{cls.STATE_OUTPUT_SPEC}: the saved forward() output cannot be restored ({e}). Tune the model again."
            ) from e
        backend._graph_spec = GraphSpec.from_dict(state_dict[cls.STATE_GRAPH_SPEC])
        backend._set_device(state_dict[cls.STATE_DEVICE])
        backend.state = BackendState.CHECKPOINT_LOADED
        return backend
