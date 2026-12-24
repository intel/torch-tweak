# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Contains SampleMetadata which represents metadata of a function inputs (args and kwargs) or outputs."""

import copy
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

import torch
from tabulate import tabulate

from torch_tweak.global_context import BATCH_SIZE_KEY, global_context
from torch_tweak.torch.config import config
from torch_tweak.torch.module.locator import Locator
from torch_tweak.torch.module.tensor_spec import InfoLevel, TensorSpec

# Non-tensor data is stored verbatim in a checkpoint, so it is limited to primitives
# which deserialize without reconstructing arbitrary Python objects.
CHECKPOINTABLE_VALUE_TYPES = (bool, int, float, str, bytes, type(None))


def _checkpointable_value(name: str, value: Any, hint: str) -> Any:
    """Return value unchanged if it can be stored in a checkpoint.

    Args:
        name: Symbolic name of the non-tensor input, used for error reporting.
        value: Value to validate.
        hint: Advice appended to the error message, since writing and reading call
            for different advice.

    Returns:
        The value unchanged.

    Raises:
        TypeError: If the value is not one of CHECKPOINTABLE_VALUE_TYPES.
    """
    if type(value) in CHECKPOINTABLE_VALUE_TYPES:
        return value

    supported = ", ".join(allowed.__name__ for allowed in CHECKPOINTABLE_VALUE_TYPES)
    raise TypeError(
        f"Non-tensor data '{name}' has unsupported type '{type(value).__name__}'. "
        f"Checkpoints support only the following non-tensor values: {supported}. {hint}"
    )


_TO_DICT_HINT = "Set config.strict_mode to False to omit non-tensor data from metadata."
_FROM_DICT_HINT = "The checkpoint is malformed; rebuild it by tuning the model again."


class SampleMetadata:
    """Metadata description of inputs (args and kwargs) or outputs of a function.

    SampleMetadata captures and tracks metadata about function inputs (args and kwargs) and outputs. It serves
    several important purposes:

    - Tensor Tracking: Automatically discovers and tracks all tensors in nested structures
      (tuples, lists, dicts, dataclasses, custom objects).
    - Shape Inference: Learns about dynamic dimensions and batch axes by observing multiple samples
      with different shapes via `update_shapes_seen()`.
    - Dynamic Batching: Supports scaling tensors to different batch sizes based on learned patterns
      using `make_batch()`.

    Operating Modes:
        The metadata can be created in two modes based on the `strict` flag:

        - Non-strict mode (`strict=False`, default): Only tensors are tracked. Primitives and
          other non-tensor data are ignored.
        - Strict mode (`strict=True`): All data types are tracked, including primitives.

    Equality Rules:
        For non-tensor data, metadata equality is strict - two samples are equal only if all parts
        are equal:
            sample(1) == sample(1)
            sample(1) != sample(2)
            sample(1, 1) != sample(1)

        For PyTorch tensors, equality is determined by rank (number of dimensions):
            # Same rank (equal metadata)
            sample(tensor(1)) == sample(tensor(1))
            sample(tensor(1)) == sample(tensor(2))
            sample(tensor(1, 1)) == sample(tensor(1, 7))
            sample(tensor(1, 4, 2)) == sample(tensor(2, 2, 4))

            # Different rank (different metadata)
            sample(tensor(1)) != sample(tensor(1, 1))
            sample(tensor(1, 1)) != sample(tensor(1, 1, 1))

        These rules ensure that samples differing in structure or tensor rank are treated as having
        different metadata, supporting the creation of distinct multi-graph representations.

    Key Concepts:
        - Dynamic Dimensions: Dimensions that vary across samples (e.g., sequence length in NLP).
          Marked as 'dim0', 'dim1', etc.
        - Batch Axes: Dimensions that scale proportionally with batch size. Marked as 'batch0',
          'batch1', etc. with associated multipliers.

    Example - Basic Usage:
        >>> args = 1, 2, 3, torch.randn(2, 2)
        >>> kwargs = {"t": torch.randn(2, 3), "other": "abc"}
        >>> # Non-strict mode: only tensors tracked
        >>> SampleMetadata.from_inputs(args, kwargs, strict=False)
        Tensors:
        ╒═══════════╤══════════╤═════════╤═════════════╤═════════════╤═══════════════╕
        │ Locator   │ Name     │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
        ╞═══════════╪══════════╪═════════╪═════════════╪═════════════╪═══════════════╡
        │ [3]       │ args_3   │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
        ├───────────┼──────────┼─────────┼─────────────┼─────────────┼───────────────┤
        │ ['t']     │ kwargs_t │ [2, 3]  │ [2, 3]      │ [2, 3]      │ torch.float32 │
        ╘═══════════╧══════════╧═════════╧═════════════╧═════════════╧═══════════════╛
        <BLANKLINE>
        >>> # Strict mode: all data tracked
        >>> SampleMetadata.from_inputs(args, kwargs, strict=True)
        Tensors:
        ╒═══════════╤══════════╤═════════╤═════════════╤═════════════╤═══════════════╕
        │ Locator   │ Name     │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
        ╞═══════════╪══════════╪═════════╪═════════════╪═════════════╪═══════════════╡
        │ [3]       │ args_3   │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
        ├───────────┼──────────┼─────────┼─────────────┼─────────────┼───────────────┤
        │ ['t']     │ kwargs_t │ [2, 3]  │ [2, 3]      │ [2, 3]      │ torch.float32 │
        ╘═══════════╧══════════╧═════════╧═════════════╧═════════════╧═══════════════╛
        Other:
        ╒═══════════╤══════════════╤═════════╕
        │ Locator   │ Name         │ Value   │
        ╞═══════════╪══════════════╪═════════╡
        │ [0]       │ args_0       │ 1       │
        ├───────────┼──────────────┼─────────┤
        │ [1]       │ args_1       │ 2       │
        ├───────────┼──────────────┼─────────┤
        │ [2]       │ args_2       │ 3       │
        ├───────────┼──────────────┼─────────┤
        │ ['other'] │ kwargs_other │ abc     │
        ╘═══════════╧══════════════╧═════════╛
        <BLANKLINE>

    Example - Tensor Rank Equality:
        >>> s1 = SampleMetadata.from_inputs((torch.randn(1, 2, 3),), kwargs={})
        >>> s2 = SampleMetadata.from_inputs((torch.randn(2, 2, 3),), kwargs={})
        >>> s1 == s2  # Same rank, different shape
        True

    Note:
    1. The __init__ method should not be used directly. instead:
        - for inputs - use SampleMetadata.from_inputs(args, kwargs)
        - for outputs - use SampleMetadata.from_outputs(output)

    2. In order to support Hugging Face integrations with kv cache the following behavior is changed:
        - the equality and hash operator ignore all tensors and return value corresponding to the llm_graph_type,
        which is either "prefill" or "decode". This is deduced based on the cache_position tensor. It cannot be
        done otherwise because even though kv cache is lazily initialized, it can be cached on subsequent generate
        calls i.e. it can always have tensors irrespective of the phase.


    See Also:
        - TensorSpec: Underlying representation of individual tensors
        - Locator: Navigation mechanism for nested structures
        - sample_metadata_walkthrough.ipynb: Comprehensive tutorial on using SampleMetadata
    """

    def __init__(
        self,
        tensor_data: tuple[tuple[Locator, TensorSpec]],
        other_data: tuple[tuple[Locator, str, Any]],
        strict: bool = False,
        llm_phase: Literal["prefill", "decode"] | None = None,
    ) -> None:
        """Create SampleMetadata from provided tensor data and other data.

        If strict is False, other data is empty i.e. everything except tensors is ignored.
        """
        self._tensor_data = tensor_data
        self._other_data = other_data
        self._strict = strict
        self._llm_phase = llm_phase

    def __str__(self) -> str:
        """Convert sample metadata to string."""
        return self.describe(InfoLevel.SHORT)

    def __repr__(self):
        """Return representation of metadata."""
        return self.describe(InfoLevel.FULL)

    def __eq__(self, __value: object) -> bool:
        """Equality operator."""
        if not isinstance(__value, type(self)):
            return False

        if self._llm_phase is None:
            return self._tensor_data == __value._tensor_data and self._other_data == __value._other_data
        else:
            # LLM integration: check only LLM phase
            return self._llm_phase == __value._llm_phase

    def __hash__(self) -> int:
        """Compute hash of sample metadata."""
        if self._llm_phase is None:
            return hash(self._tensor_data) ^ hash(self._other_data)
        else:
            # LLM integration: hash only LLM phase
            return hash(self._llm_phase)

    def detected_dynamic_axis(self) -> bool:
        """Check if dynamic axes are detected in the metadata."""
        return any(ts.has_dynamic_axis() or ts.has_batch_axis() for ts in self.tensor_specs)

    def get_names(self) -> Sequence[str]:
        """Get names of tensors."""
        return [ts.name for ts in self.tensor_specs]

    def get_names_mapping(self) -> tuple[list[str], dict[str, list[Any]]]:
        """Get tensor names.

        Returns:
            Tuple of list of tensor names for args and dictionary with key kwarg name, value - list of tensor names under this kwarg
            - for args it returns list of tensor names
            - for kwargs it returns dictionary with key kwarg name, value - list of tensor names under this kwarg

        Example:
            >>> SampleMetadata.from_inputs(args=(torch.randn(2, 2),), kwargs={}).get_names_mapping()
            (['args_0'], {})
            >>> SampleMetadata.from_inputs(args=(1, torch.randn(2, 2), "str"), kwargs={"t": torch.randn(3, 3)}).get_names_mapping()
            (['args_1'], {'t': ['kwargs_t']})
            >>> nested = {"a": [torch.randn(2, 2), torch.randn(3, 3)], "e": torch.randn(6, 6)}
            >>> SampleMetadata.from_inputs(args=(), kwargs=nested).get_names_mapping()
            ([], {'a': ['kwargs_a_0', 'kwargs_a_1'], 'e': ['kwargs_e']})
        """
        args_names: list[str] = []
        kwargs_names: dict[str, list[Any]] = defaultdict(list)
        for locator, in_args, tensor_spec in self.tensor_data_by_root():
            if in_args:
                args_names.append(tensor_spec.name)
            else:
                kwargs_names[locator.root_name].append(tensor_spec.name)

        return args_names, dict(kwargs_names)

    @property
    def llm_phase(self) -> Literal["prefill", "decode", ""]:
        """The LLM graph type."""
        if self._llm_phase is None:
            return ""
        return self._llm_phase

    @property
    def other_data(self) -> tuple[tuple[Locator, str, str]]:
        """The list of other data."""
        return self._other_data

    @property
    def tensor_data(self) -> tuple[tuple[Locator, TensorSpec]]:
        """The list of tensor data."""
        return self._tensor_data

    @property
    def tensor_specs(self) -> list[TensorSpec]:
        """The list of tensor specs."""
        return [ts for _, ts in self._tensor_data]

    def tensor_data_by_root(self) -> list[tuple[Locator, bool, TensorSpec]]:
        """Return ``(locator, in_args, tensor_spec)`` for each tensor.

        *locator* is relative to the positional arguments when *in_args* is true, else to the keyword arguments.

        Example:
            >>> metadata = SampleMetadata.from_inputs(args=(torch.zeros(1),), kwargs={"t": torch.zeros(1)})
            >>> [(str(locator), in_args) for locator, in_args, _ in metadata.tensor_data_by_root()]
            [('[0]', True), ("['t']", False)]
        """
        return [
            (locator, tensor_spec.name.startswith("args"), tensor_spec) for locator, tensor_spec in self._tensor_data
        ]

    @staticmethod
    def from_inputs(
        args: Any, kwargs: dict[str, Any], strict: bool = False, batch_size: int | None = None
    ) -> "SampleMetadata":
        """Create SampleMetadata from inputs: args and kwargs.

        If strict is True, then other data is also included.
        """
        batch_size = batch_size or global_context.get(BATCH_SIZE_KEY, float("nan"))
        tensor_data, other_data, cache_position = [], [], None
        for prefix, data_source in zip(("args", "kwargs"), (args, kwargs), strict=False):
            for locator, value in Locator.find_leaves(data_source):
                name = prefix + locator.sanitized_name
                if torch.is_tensor(value):
                    tensor_data.append((locator, TensorSpec.from_tensor(name, value, batch_size)))
                elif strict:
                    other_data.append((locator, name, value))
                if config.enable_hf_integrations:
                    if locator.root_name == "cache_position":
                        cache_position = value

        if cache_position is None:
            llm_phase = None
        else:
            llm_phase = "prefill" if cache_position[0].item() == 0 else "decode"

        return SampleMetadata(tuple(tensor_data), tuple(other_data), strict, llm_phase)

    @staticmethod
    def from_outputs(output: Any, strict: bool = False, batch_size: int | None = None) -> "SampleMetadata":
        """Create SampleMetadata from outputs.

        If strict is True, then other data is also included.
        """
        batch_size = batch_size or global_context.get(BATCH_SIZE_KEY, float("nan"))
        tensor_data, other_data = [], []
        output_names: set[str] = set()
        for locator, value in Locator.find_leaves(output):
            name = "outputs" + locator.sanitized_name
            if torch.is_tensor(value):
                # Different paths can flatten to the same name. Use a separate prefix
                # so the fallback cannot take the name of a later output.
                if name in output_names:
                    name = f"output_{len(tensor_data)}"
                output_names.add(name)
                tensor_data.append((locator, TensorSpec.from_tensor(name, value, batch_size)))
            elif strict:
                other_data.append((locator, name, value))
        return SampleMetadata(tuple(tensor_data), tuple(other_data), strict, llm_phase=None)

    @staticmethod
    def from_dict(data: dict) -> "SampleMetadata":
        """Create SampleMetadata from dictionary.

        Args:
            data: Dictionary containing serialized metadata

        Returns:
            A SampleMetadata instance

        Raises:
            TypeError: If non-tensor data holds a value which cannot be stored safely.
        """
        tensor_data = tuple(
            (Locator.from_dict(entry["locator"]), TensorSpec.from_dict(entry["tensor_spec"]))
            for entry in data["tensor_data"]
        )
        other_data = tuple(
            (
                Locator.from_dict(entry["locator"]),
                entry["name"],
                _checkpointable_value(entry["name"], entry["value"], _FROM_DICT_HINT),
            )
            for entry in data["other_data"]
        )
        return SampleMetadata(tensor_data, other_data, data["strict"], data["llm_phase"])

    def to_dict(self) -> dict:
        """Convert sample metadata to a serializable dictionary.

        Returns:
            A dictionary representation of the metadata that can be serialized.

        Raises:
            TypeError: If non-tensor data holds a value which cannot be stored safely.
        """
        return {
            "tensor_data": [
                {"locator": locator.to_dict(), "tensor_spec": tensor_spec.to_dict()}
                for locator, tensor_spec in self._tensor_data
            ],
            "other_data": [
                {
                    "locator": locator.to_dict(),
                    "name": name,
                    "value": _checkpointable_value(name, value, _TO_DICT_HINT),
                }
                for locator, name, value in self._other_data
            ],
            "strict": self._strict,
            "llm_phase": self._llm_phase,
        }

    def describe(self, info_level: InfoLevel = InfoLevel.FULL) -> str:
        """Get information describing sample metadata."""
        tensors, tensor_header = [], []
        for locator, ts in sorted(self._tensor_data, key=lambda x: x[1].name):
            if info_level == InfoLevel.SHORT:
                tensors.append(ts.name)
            elif info_level == InfoLevel.MEDIUM:
                tensor_header = ["Locator", "Name", "Shape"]
                tensors.append((str(locator), ts.name, ts.shape))
            elif info_level == InfoLevel.FULL:
                tensor_header = ["Locator", "Name", "Shape", "Min Shape", "Max Shape", "Dtype"]
                tensors.append((str(locator), ts.name, ts.shape, ts.min_shape, ts.max_shape, ts.dtype))

        others, other_header = [], []
        for locator, name, value in sorted(self._other_data, key=lambda x: x[1]):
            if info_level == InfoLevel.SHORT:
                others.append(f"{name}={value}")
            else:
                other_header = ["Locator", "Name", "Value"]
                others.append((str(locator), name, str(value)))

        if info_level == InfoLevel.SHORT:
            result = "Tensors: " + ", ".join(tensors)
            if others:
                result += " Others: " + ", ".join(others)
        else:
            tbl_fmt = "simple" if info_level == InfoLevel.MEDIUM else "fancy_grid"
            result = "Tensors:\n" + tabulate(tensors, headers=tensor_header, tablefmt=tbl_fmt) + "\n"
            if others:
                result += "Other:\n" + tabulate(others, headers=other_header, tablefmt=tbl_fmt) + "\n"

        return result

    def make_batch(self, args: Any, kwargs: dict[str, Any], batch_size: int) -> tuple[Any, dict[str, Any]]:
        """Takes args and kwargs and extrapolates all tensors according to tensor specs to have specified batch size.

        Args:
            args: Args to make batch from
            kwargs: Kwargs to make batch from
            batch_size: Batch size

        Returns:
            args, kwargs with all tensors having specified batch size
        """
        args = copy.deepcopy(args)
        kwargs = copy.deepcopy(kwargs)
        for locator, in_args, tensor_spec in self.tensor_data_by_root():
            if in_args:
                args = locator.with_value(args, batch_tensor(locator.get_value(args), tensor_spec, batch_size))
            else:
                kwargs = locator.with_value(kwargs, batch_tensor(locator.get_value(kwargs), tensor_spec, batch_size))

        return args, kwargs

    def update_shapes_seen(self, other: "SampleMetadata"):
        """Update shapes seen from other SampleMetadata."""
        if hash(self._tensor_data) != hash(other._tensor_data):
            raise ValueError(
                f"Cannot update shapes seen, because tensor data is different, {self.describe(InfoLevel.FULL)} != {other.describe(InfoLevel.FULL)}"
            )
        for i, tensor_spec in enumerate(self.tensor_specs):
            tensor_spec.update_shapes_seen(other.tensor_specs[i])

    def update_max_batch_size(self, sample: Any, max_batch_size: int):
        """Update input spec with max batch size information."""
        args, kwargs = sample
        args, kwargs = self.make_batch(args, kwargs, max_batch_size)
        max_batch_metadata = SampleMetadata.from_inputs(args, kwargs, batch_size=max_batch_size, strict=True)
        self.update_shapes_seen(max_batch_metadata)

    def has_batch_axis(self) -> bool:
        """Check if metadata has batch axis."""
        return all(tensor_spec.has_batch_axis() for tensor_spec in self.tensor_specs)

    def batch_axis_length(self, args: Any, kwargs: dict[str, Any]) -> int:
        """Return the longest batch axis among the input tensors of a call, or 1 without a batch axis.

        The length is not divided by the batch multiplier. The inputs of classifier-free guidance hold two rows per
        sample, and the output holds both.

        Example:
            >>> metadata = SampleMetadata.from_inputs((torch.zeros(1, 3),), {}, batch_size=1)
            >>> metadata.update_shapes_seen(SampleMetadata.from_inputs((torch.zeros(2, 3),), {}, batch_size=2))
            >>> metadata.batch_axis_length((torch.zeros(4, 3),), {})
            4
        """
        return max(
            (
                locator.get_value(args if in_args else kwargs).shape[axis]
                for locator, in_args, tensor_spec in self.tensor_data_by_root()
                for axis in tensor_spec.get_batch_axis_multipliers()
            ),
            default=1,
        )


def batch_tensor(tensor: torch.Tensor, tensor_spec: TensorSpec, batch_size: int) -> torch.Tensor:
    """Batch tensor so that instead of its own batch size it uses specified batch size.

    Args:
        tensor: Tensor to batch
        tensor_spec: Metadata to batch tensor according to
        batch_size: Batch size

    Returns:
        Tensor of specified batch size
    """
    if not tensor_spec.get_batch_axis_multipliers():
        return tensor  # no batch axes, return tensors unchanged

    for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
        effective_batch_size = multiplier * batch_size
        if tensor.shape[axis] > effective_batch_size:
            # Slice the tensor along this axis to match the effective batch size e.g. [:, :bs, :]
            slice_indices = [slice(None)] * len(tensor.shape)
            slice_indices[axis] = slice(effective_batch_size)
            tensor = tensor[tuple(slice_indices)]
        elif tensor.shape[axis] < effective_batch_size:
            # Slice the tensor along this axis to have only 1 element e.g. [:, :1, :]
            slice_indices = [slice(None)] * len(tensor.shape)
            slice_indices[axis] = slice(1)
            tensor = tensor[tuple(slice_indices)]
            # Repeat the tensor along this axis to match the effective batch size
            repeat_indices = [1] * len(tensor.shape)
            repeat_indices[axis] = effective_batch_size
            tensor = tensor.repeat(repeat_indices)
    return tensor
