# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Tests for correctness checking functionality."""

import numpy as np
import pytest
import torch

from torch_tweak.torch.module.tensor_spec import TensorSpec
from torch_tweak.torch.task.correctness import (
    CorrectnessMismatchError,
    CorrectnessTensorShapeError,
    check_output_correctness,
    check_output_tensor_shapes,
    check_outputs_match,
)


def test_check_output_correctness_valid():
    """Test check_output_correctness with valid outputs."""
    outputs = {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, 5.0, 6.0])}
    check_output_correctness(outputs)


def test_check_output_correctness_nan():
    """Test check_output_correctness with NaN values."""
    outputs = {"output1": torch.tensor([1.0, float("nan"), 3.0]), "output2": np.array([4.0, 5.0, 6.0])}
    with pytest.raises(ValueError, match="contains NaN values"):
        check_output_correctness(outputs)


def test_check_output_correctness_inf():
    """Test check_output_correctness with infinity values."""
    outputs = {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, float("inf"), 6.0])}
    with pytest.raises(ValueError, match="contains infinity values"):
        check_output_correctness(outputs)


def test_check_output_correctness_just_a_string():
    """Test check_output_correctness with just a string."""
    outputs = {
        "output1": "not a tensor",
    }
    check_output_correctness(outputs)


def test_check_output_correctness_list():
    """Test check_output_correctness with a list of tensors and numpy arrays."""
    outputs = [torch.tensor([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
    check_output_correctness(outputs)


def test_check_output_correctness_sample():
    """Test check_output_correctness with a sample output."""
    outputs = (
        (torch.tensor([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])),
        {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, 5.0, 6.0])},
    )
    check_output_correctness(outputs)


def test_check_output_correctness_sample_scalar_nan():
    """Test check_output_correctness with a sample output."""
    outputs = (
        (float("nan"), torch.tensor([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])),
        {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, 5.0, 6.0])},
    )
    with pytest.raises(ValueError, match="is not finite"):
        check_output_correctness(outputs)


def test_check_output_tensor_shapes_matching_shapes():
    """Test check_output_tensor_shapes with matching tensor shapes."""
    expected_specs = [
        TensorSpec.from_tensor("output__0", torch.randn(2, 5), batch_size=2),
        TensorSpec.from_tensor("output__1", torch.randn(2, 10), batch_size=2),
    ]
    actual_specs = [
        TensorSpec.from_tensor("output__0", torch.randn(2, 5), batch_size=2),
        TensorSpec.from_tensor("output__1", torch.randn(2, 10), batch_size=2),
    ]

    # Should not raise any exception
    check_output_tensor_shapes(expected_specs, actual_specs)


def test_check_output_tensor_shapes_matching_with_symbolic_dimensions():
    """Test check_output_tensor_shapes with symbolic dimensions that should match."""
    # Create specs with symbolic dimensions that should match
    expected_specs = [
        TensorSpec(
            name="output__0",
            shape=[2, "dim1"],
            min_shape=[2, 5],
            max_shape=[2, 10],
            dtype=torch.float32,
            _bs_multipliers=[1.0, 2.5],
        ),
        TensorSpec(
            name="output__1",
            shape=[2, "batch1"],
            min_shape=[2, 10],
            max_shape=[2, 10],
            dtype=torch.float32,
            _bs_multipliers=[1.0, 5.0],
        ),
    ]
    actual_specs = [
        TensorSpec(
            name="output__0",
            shape=[2, 7],  # Concrete dimension that falls within symbolic range
            min_shape=[2, 7],
            max_shape=[2, 7],
            dtype=torch.float32,
            _bs_multipliers=[1.0, 3.5],
        ),
        TensorSpec(
            name="output__1",
            shape=[2, 10],  # Concrete dimension that matches batch dimension
            min_shape=[2, 10],
            max_shape=[2, 10],
            dtype=torch.float32,
            _bs_multipliers=[1.0, 5.0],
        ),
    ]

    # Should not raise any exception
    check_output_tensor_shapes(expected_specs, actual_specs)


def test_check_output_tensor_shapes_mismatched_shapes():
    """Test check_output_tensor_shapes with mismatched tensor shapes."""
    expected_specs = [
        TensorSpec.from_tensor("output__0", torch.randn(2, 5), batch_size=2),
        TensorSpec.from_tensor("output__1", torch.randn(2, 10), batch_size=2),
        TensorSpec.from_tensor("output__2", torch.randn(2, 10, 20), batch_size=2),
    ]
    actual_specs = [
        TensorSpec.from_tensor("output__0", torch.randn(1, 5), batch_size=1),  # Different batch size
        TensorSpec.from_tensor("output__1", torch.randn(2, 8), batch_size=2),  # Different feature size
        TensorSpec.from_tensor("output__2", torch.randn(2, 10), batch_size=2),
    ]

    with pytest.raises(CorrectnessTensorShapeError) as exc_info:
        check_output_tensor_shapes(expected_specs, actual_specs)

    error_message = str(exc_info.value)
    assert "Expected tensor output__0 to have shape [2, 5] but got [1, 5]" in error_message
    assert "Expected tensor output__1 to have shape [2, 10] but got [2, 8]" in error_message
    assert "Expected tensor output__2 to have shape [2, 10, 20] but got [2, 10]" in error_message
    assert "3 error(s) related to output tensor shapes" in error_message


def test_check_outputs_match_accepts_differences_within_the_dtype_tolerance():
    check_outputs_match(
        {"logits": torch.tensor([4.0, -2.0], dtype=torch.float16)},
        {"logits": torch.tensor([4.1, -2.0], dtype=torch.float16)},
    )


def test_check_outputs_match_rejects_differences_beyond_the_dtype_tolerance():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 2"):
        check_outputs_match(torch.tensor([4.0, -2.0]), torch.tensor([4.1, -2.0]))


def test_check_outputs_match_accepts_differences_within_the_tolerance_floor():
    check_outputs_match(torch.tensor([4.0, -2.0]), torch.tensor([4.4, -2.0]), tolerance_floor=0.25)


def test_check_outputs_match_rejects_nan():
    with pytest.raises(CorrectnessMismatchError, match="Greatest absolute difference: nan"):
        check_outputs_match(torch.tensor([1.0]), torch.tensor([float("nan")]))


def test_check_outputs_match_requires_equal_integer_tensors():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 2"):
        check_outputs_match(torch.tensor([1, 2]), torch.tensor([1, 3]))


def test_check_outputs_match_requires_equal_shapes():
    with pytest.raises(CorrectnessMismatchError, match="'shape' do not match"):
        check_outputs_match(torch.zeros(2), torch.zeros(1, 2))


def test_check_outputs_match_requires_equal_dtypes():
    with pytest.raises(CorrectnessMismatchError, match="'dtype' do not match"):
        check_outputs_match(torch.zeros(2), torch.zeros(2, dtype=torch.float16))


def test_check_outputs_match_requires_equal_python_values():
    with pytest.raises(CorrectnessMismatchError, match="value 1 is 1, expected 2"):
        check_outputs_match({"y": torch.zeros(2), "rows": 2}, {"y": torch.zeros(2), "rows": 1})


def test_check_outputs_match_requires_equal_python_types():
    with pytest.raises(CorrectnessMismatchError, match="value 0 is 2.0, expected 2"):
        check_outputs_match((2,), (2.0,))


def test_check_outputs_match_accepts_a_float_within_the_default_dtype_tolerance():
    check_outputs_match((4.0,), (4.001,))


def test_check_outputs_match_rejects_a_float_beyond_the_default_dtype_tolerance():
    with pytest.raises(CorrectnessMismatchError, match="value 0 is 4.01, expected 4.0"):
        check_outputs_match((4.0,), (4.01,))


def test_check_outputs_match_accepts_a_float_within_the_tolerance_floor():
    check_outputs_match((4.0,), (4.4,), tolerance_floor=0.25)


def test_check_outputs_match_accepts_equal_python_values():
    check_outputs_match({"y": torch.zeros(2), "label": "cat"}, {"y": torch.zeros(2), "label": "cat"})


def test_check_outputs_match_requires_the_same_structure():
    with pytest.raises(CorrectnessMismatchError, match="has structure"):
        check_outputs_match((torch.zeros(2),), (torch.zeros(2), torch.zeros(2)))


def test_check_outputs_match_accepts_a_bfloat16_difference_within_its_tolerance():
    check_outputs_match(
        torch.tensor([4.0], dtype=torch.bfloat16),
        torch.tensor([4.25], dtype=torch.bfloat16),
    )


def test_check_outputs_match_rejects_a_bfloat16_difference_beyond_its_tolerance():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 1"):
        check_outputs_match(
            torch.tensor([4.0], dtype=torch.bfloat16),
            torch.tensor([4.5], dtype=torch.bfloat16),
        )


def test_check_outputs_match_accepts_empty_tensors():
    check_outputs_match(torch.zeros(0, 3), torch.zeros(0, 3))


def test_check_outputs_match_requires_zeros_to_stay_zero():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 2"):
        check_outputs_match(torch.zeros(2), torch.tensor([0.0, 0.001]))


def test_check_outputs_match_takes_the_tolerance_of_each_tensor_from_its_own_magnitude():
    with pytest.raises(CorrectnessMismatchError, match="tensor 1 differs"):
        check_outputs_match(
            (torch.tensor([1000.0]), torch.tensor([1.0])),
            (torch.tensor([1000.0]), torch.tensor([1.1])),
        )


def test_check_outputs_match_does_not_compare_values_that_are_not_tensors_or_scalars():
    check_outputs_match({"y": torch.zeros(2), "state": object()}, {"y": torch.zeros(2), "state": object()})


def ones_with_values(count: int, values: list[float], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    tensor = torch.ones(count, dtype=dtype)
    tensor[: len(values)] = torch.tensor(values)
    return tensor


def test_check_outputs_match_accepts_thirty_outliers_in_100000_elements():
    check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.25] * 30))


def test_check_outputs_match_accepts_sixty_outliers_in_200000_elements():
    check_outputs_match(ones_with_values(200_000, []), ones_with_values(200_000, [1.25] * 60))


def test_check_outputs_match_takes_the_outlier_budget_from_one_item_of_the_batch():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 31 / 200000"):
        check_outputs_match(
            ones_with_values(200_000, []).reshape(2, 100_000),
            ones_with_values(200_000, [1.25] * 31).reshape(2, 100_000),
            batch_size=2,
        )


def test_check_outputs_match_does_not_take_the_first_dimension_for_a_batch():
    check_outputs_match(
        ones_with_values(200_000, []).reshape(2, 100_000), ones_with_values(200_000, [1.25] * 60).reshape(2, 100_000)
    )


def test_check_outputs_match_accepts_an_outlier_in_an_unbatched_latent():
    check_outputs_match(
        ones_with_values(65_536, []).reshape(16, 1, 64, 64), ones_with_values(65_536, [1.25]).reshape(16, 1, 64, 64)
    )


def test_check_outputs_match_accepts_sixty_two_outliers_in_an_unbatched_latent_of_1024_pixels():
    check_outputs_match(
        ones_with_values(262_144, []).reshape(16, 1, 128, 128),
        ones_with_values(262_144, [1.25] * 62).reshape(16, 1, 128, 128),
    )


def test_check_outputs_match_rejects_seventy_nine_outliers_in_an_unbatched_latent_of_1024_pixels():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 79 / 262144"):
        check_outputs_match(
            ones_with_values(262_144, []).reshape(16, 1, 128, 128),
            ones_with_values(262_144, [1.25] * 79).reshape(16, 1, 128, 128),
        )


def test_check_outputs_match_rejects_100000_elements_on_another_device():
    with pytest.raises(CorrectnessMismatchError, match="device"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, []).to("meta"))


def test_check_outputs_match_rejects_a_wrong_row_of_an_unbatched_latent():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 64 / 65536"):
        check_outputs_match(
            ones_with_values(65_536, []).reshape(16, 1, 64, 64),
            ones_with_values(65_536, [1.25] * 64).reshape(16, 1, 64, 64),
        )


def test_check_outputs_match_rejects_thirty_one_outliers_in_100000_elements():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 31 / 100000"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.25] * 31))


def test_check_outputs_match_names_the_outlier_budget_of_a_rejected_tensor():
    with pytest.raises(CorrectnessMismatchError, match="30 elements may differ by up to 0.354"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.25] * 31))


def test_check_outputs_match_rejects_an_outlier_past_four_times_the_dtype_tolerance():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 100000"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.5]))


def test_check_outputs_match_rejects_an_outlier_in_65535_elements():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 65535"):
        check_outputs_match(ones_with_values(65_535, []), ones_with_values(65_535, [1.25]))


def test_check_outputs_match_rejects_an_outlier_of_a_batch_size_of_zero():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 100000"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.25]), batch_size=0)


def test_check_outputs_match_rejects_an_outlier_when_outliers_are_not_allowed():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 100000"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.25]), allow_outliers=False)


def test_check_outputs_match_rejects_an_outlier_of_a_zero_tensor():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 100000"):
        check_outputs_match(torch.zeros(100_000), torch.zeros(100_000).index_fill(0, torch.tensor([0]), 1e-3))


def test_check_outputs_match_rejects_nan_in_100000_elements():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 100000"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [float("nan")]))


def test_check_outputs_match_rejects_a_finite_value_in_place_of_an_infinite_one():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 100000"):
        check_outputs_match(ones_with_values(100_000, [float("inf")]), ones_with_values(100_000, []))


def test_check_outputs_match_requires_equal_dtypes_of_100000_elements():
    with pytest.raises(CorrectnessMismatchError, match="dtype"):
        check_outputs_match(torch.ones(100_000), torch.ones(100_000, dtype=torch.float16))


def test_check_outputs_match_rejects_none_in_place_of_100000_elements():
    with pytest.raises(CorrectnessMismatchError, match="None mismatch"):
        check_outputs_match({"y": torch.ones(100_000)}, {"y": None})


def test_check_outputs_match_does_not_multiply_the_tolerance_floor_for_an_outlier():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 100000"):
        check_outputs_match(
            ones_with_values(100_000, [], torch.float32),
            ones_with_values(100_000, [0.0], torch.float32),
            tolerance_floor=0.25,
        )


def test_check_outputs_match_accepts_an_outlier_past_a_tolerance_floor_below_four_times_the_dtype_tolerance():
    check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.296875]), tolerance_floor=0.25)


def test_check_outputs_match_requires_equal_shapes_of_100000_elements():
    with pytest.raises(CorrectnessMismatchError, match="shape"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, []).reshape(1, 100_000))


def test_check_outputs_match_does_not_name_an_outlier_budget_for_a_value_that_is_not_comparable():
    with pytest.raises(CorrectnessMismatchError) as error:
        check_outputs_match({"y": ones_with_values(100_000, [])}, {"y": None})

    assert "may differ" not in str(error.value)


def test_check_outputs_match_rejects_an_outlier_when_one_item_of_the_batch_has_65535_elements():
    with pytest.raises(CorrectnessMismatchError, match="Mismatched elements: 1 / 131070"):
        check_outputs_match(
            ones_with_values(131_070, []).reshape(2, 65_535),
            ones_with_values(131_070, [1.25]).reshape(2, 65_535),
            batch_size=2,
        )


def test_check_outputs_match_requires_equal_layouts_of_100000_elements():
    with pytest.raises(CorrectnessMismatchError, match="layout"):
        check_outputs_match(ones_with_values(100_000, []), ones_with_values(100_000, [1.25]).to_sparse())
