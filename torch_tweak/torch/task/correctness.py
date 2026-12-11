# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Correctness checking utilities."""

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import torch
from torch.utils._pytree import tree_flatten

from torch_tweak.torch.module.tensor_spec import TensorSpec


class CorrectnessValueError(ValueError):
    """Error raised when value is not finite i.e. NaN or infinity."""


class CorrectnessTensorShapeError(ValueError):
    """Error raised when tensor shapes do not match."""


class CorrectnessMismatchError(ValueError):
    """Error raised when outputs differ from the expected outputs."""


def check_output_correctness(output: Any, name: str = "output", depth: int = 0):  # noqa: C901
    """Check if model outputs contain any NaN or infinity values.

    Args:
        output: Model outputs. Dict, list, tensors or scalars. Strings are ignored.
        name: Name of the output. If not provided, the name will be inferred from the output type.
        depth: Depth of the output. Auxiliary variable for recursive calls.

    Note:
        Numpy arrays are converted to torch tensors.
        Objects raise an error.

    Raises:
        CorrectnessCheckError: If any output contains NaN or infinity values
        ValueError: If output does not contain tensors or scalars
    """
    if output is None:
        return

    if isinstance(output, (int, float)):
        if not math.isfinite(output):
            raise CorrectnessValueError(f"Output(int, float) {name} is not finite")
        return

    if isinstance(output, str):
        return

    if isinstance(output, Sequence):
        for i, value in enumerate(output):
            check_output_correctness(value, f"{name}[{i}]", depth + 1)
        return

    if isinstance(output, dict):
        for key, value in output.items():
            check_output_correctness(value, f"{name}['{key}']", depth + 1)
        return

    if isinstance(output, np.ndarray):
        output = torch.from_numpy(output)

    if isinstance(output, torch.Tensor):
        if torch.isinf(output).any():
            raise CorrectnessValueError(f"Output tensor {name} contains infinity values")

        if torch.isnan(output).any():
            raise CorrectnessValueError(f"Output tensor {name} contains NaN values")


_PYTHON_SCALARS = (bool, int, float, str, bytes)

# A wrong row of one square RGB image up to 1100 pixels wide, or of one square latent of 16 channels up to 200
# wide, is a larger fraction of it than OUTLIER_FRACTION. As a float, 3e-4 times 100000 rounds down to 29.
OUTLIER_FRACTION = Fraction(3, 10_000)
OUTLIER_FACTOR = 4.0
# The Z-Image latent at 512x512, (16, 1, 64, 64). In a smaller item, one element weighs more.
OUTLIER_MIN_ELEMENTS = 65_536


def tolerance(dtype: torch.dtype) -> float:
    """Largest difference from a reference, relative to its largest magnitude, that a `dtype` output may show.

    >>> tolerance(torch.float16)
    0.03125
    """
    return math.sqrt(torch.finfo(dtype).eps)


def check_outputs_match(
    expected: Any,
    actual: Any,
    *,
    tolerance_floor: float = 0.0,
    allow_outliers: bool = True,
    batch_size: int = 1,
    name: str = "output",
):
    """Check that the tensors of `actual` match those of `expected`.

    A floating point tensor may differ by the larger of `tolerance` of its dtype and `tolerance_floor`, times the
    largest magnitude in `expected`. With `allow_outliers`, when one item of the batch, `1 / batch_size` of the
    tensor, has at least `OUTLIER_MIN_ELEMENTS` elements, `OUTLIER_FRACTION` of that count may differ by
    `OUTLIER_FACTOR` times `tolerance` of its dtype, times that magnitude, in the whole tensor. A `batch_size` below 1
    allows no outliers. `tolerance_floor` is not multiplied. Other tensors must be equal. A `float` may
    differ by the larger of `tolerance` of the default dtype and `tolerance_floor`, times its magnitude in `expected`.
    A `bool`, `int`, `str`, or `bytes` value must be equal. Every Python scalar must keep its type. Other values are
    not compared.

    Raises:
        CorrectnessMismatchError: If the structure differs, a tensor differs in shape, dtype, device, or value, or a
            Python scalar differs in type or value.
    """
    expected_leaves, expected_spec = tree_flatten(expected)
    actual_leaves, actual_spec = tree_flatten(actual)
    if actual_spec != expected_spec:
        raise CorrectnessMismatchError(f"{name} has structure {actual_spec}, expected {expected_spec}")
    for index, (reference, value) in enumerate(zip(expected_leaves, actual_leaves, strict=True)):
        if isinstance(reference, _PYTHON_SCALARS):
            if type(value) is not type(reference):
                matches = False
            elif isinstance(reference, float):
                # A Python float has no dtype of its own. PyTorch computes with it in the default dtype.
                allowed = max(tolerance(torch.get_default_dtype()), tolerance_floor) * abs(reference)
                matches = abs(value - reference) <= allowed
            else:
                matches = value == reference
            if not matches:
                raise CorrectnessMismatchError(f"{name} value {index} is {value!r}, expected {reference!r}")
            continue
        if isinstance(reference, torch.Tensor):
            _check_tensor_matches(
                reference,
                value,
                tolerance_floor,
                allow_outliers=allow_outliers,
                batch_size=batch_size,
                name=f"{name} tensor {index}",
            )


def _check_tensor_matches(
    reference: torch.Tensor, value: Any, tolerance_floor: float, *, allow_outliers: bool, batch_size: int, name: str
) -> None:
    allowed = outlier_allowed = 0.0
    if reference.is_floating_point() and reference.numel():
        largest = reference.abs().max().item()
        allowed = max(tolerance(reference.dtype), tolerance_floor) * largest
        outlier_allowed = OUTLIER_FACTOR * tolerance(reference.dtype) * largest
    try:
        torch.testing.assert_close(value, reference, rtol=0, atol=allowed)
    except AssertionError as error:
        budget = _outlier_budget(reference, value, batch_size) if allow_outliers and allowed < outlier_allowed else 0
        if budget and _few_outliers(reference, value, allowed, outlier_allowed, budget):
            return
        details = "; ".join(line for line in str(error).splitlines() if line)
        if budget:
            details += f"; {budget} elements may differ by up to {outlier_allowed:.3g}"
        raise CorrectnessMismatchError(f"{name} differs from the expected output: {details}") from error


def _outlier_budget(reference: torch.Tensor, value: Any, batch_size: int) -> int:
    """`OUTLIER_FRACTION` of `1 / batch_size` of `reference`.

    0 below `OUTLIER_MIN_ELEMENTS` per item, or when `value` differs in type, shape, dtype, device, or layout.
    """
    if (
        batch_size < 1
        or not isinstance(value, torch.Tensor)
        or any(getattr(value, name) != getattr(reference, name) for name in ("shape", "dtype", "device", "layout"))
    ):
        return 0
    elements = reference.numel() // batch_size
    return int(elements * OUTLIER_FRACTION) if elements >= OUTLIER_MIN_ELEMENTS else 0


def _few_outliers(reference: torch.Tensor, value: torch.Tensor, allowed: float, outlier_allowed: float, budget: int):
    """Whether at most `budget` elements of `value` differ past `allowed`, each by at most `outlier_allowed`."""
    outliers = int(torch.isclose(value, reference, rtol=0, atol=allowed).logical_not_().sum())
    return outliers <= budget and bool(torch.isclose(value, reference, rtol=0, atol=outlier_allowed).all())


def check_output_tensor_shapes(expected_tensor_specs: list[TensorSpec], actual_tensor_specs: list[TensorSpec]):
    """Check if the output tensor shapes are the same as the original output tensor shapes."""
    errors = []
    for orig_tensor, tuned_tensor in zip(expected_tensor_specs, actual_tensor_specs, strict=True):
        if not orig_tensor.matches(tuned_tensor):
            errors.append(
                f"Expected tensor {orig_tensor.name} to have shape {orig_tensor.shape} but got {tuned_tensor.shape}"
            )

    if errors:
        raise CorrectnessTensorShapeError(
            f"{len(errors)} error(s) related to output tensor shapes:\n- " + "\n- ".join(errors)
        )
