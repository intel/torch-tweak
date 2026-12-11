# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# NOTE: This file has been modified by Intel Corporation.
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from tests.toy_models.torch_models import ToyTorchModel
from torch_tweak.torch.backend.torch_eager import TorchEagerBackend
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.recording_module import Sample
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.task.correctness import (
    CorrectnessMismatchError,
    CorrectnessTensorShapeError,
    CorrectnessValueError,
)
from torch_tweak.torch.tune_strategy import TuneStrategy


class TuneStrategyTestCorrectness(TuneStrategy):
    def _tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        data: list[Sample],
        device: torch.device,
        cache_dir: Path,
        reference_outputs: list[Any] | None,
    ):
        backend = TorchEagerBackend()
        backend = backend.build(module, graph_spec, data, device, cache_dir)
        self.check_correctness(backend, name, graph_spec, data, reference_outputs)
        return backend

    def _describe_parts(self) -> list[str]:
        return ["TuneStrategyTestCorrectness"]


def test_correctness_extension_torch_eager_backend(torch_device, tmp_path):
    """Test correctness extension with torch eager backend."""

    module = ToyTorchModel()
    graph_spec = module.graph_spec()
    data = module.samples(device=torch_device)

    strategy = TuneStrategyTestCorrectness()

    backend = strategy.tune(module, "test_model", graph_spec, data, torch_device, cache_dir=tmp_path)
    backend.deactivate()


def test_correctness_is_idempotent():
    """Test correctness is idempotent, has no side effects."""

    class MockBackend:
        def infer(self, *args, **kwargs):
            """This mock backend alters cache in args and kwargs."""
            args[0].append("not important, should be discarded")
            kwargs["cache"].append("not important, should be discarded")
            return args, kwargs

        def describe(self):
            return "mock_backend"

    strategy = TuneStrategyTestCorrectness()

    cache = []
    data = [((cache,), {"cache": cache})]
    input_spec = output_spec = SampleMetadata.from_inputs((), {})
    graph_spec = GraphSpec(name="test_model", input_spec=input_spec, output_spec=output_spec)
    strategy.check_correctness(MockBackend(), "test_model", graph_spec, data, None)  # type: ignore
    assert len(cache) == 0, "cache should be empty"


def test_correctness_extension_torch_eager_backend_with_nan(torch_device, tmp_path):
    """Test correctness extension with torch eager backend."""

    module = ToyTorchModel()
    graph_spec = module.graph_spec()
    data = module.samples(device=torch_device)
    data[0][0][0][0] = float("nan")

    strategy = TuneStrategyTestCorrectness()

    with pytest.raises(CorrectnessValueError, match="contains NaN values"):
        backend = strategy.tune(module, "test_model", graph_spec, data, torch_device, cache_dir=tmp_path)
        backend.deactivate()


def test_correctness_extension_torch_eager_backend_with_inf(mocker, torch_device, tmp_path):
    """Test correctness extension with torch eager backend."""
    module = ToyTorchModel()
    graph_spec = module.graph_spec()
    data = module.samples(device=torch_device)
    data[0][0][0][0] = float("inf")

    mocker.patch.object(module, "forward", return_value=torch.tensor([float("inf")]))

    strategy = TuneStrategyTestCorrectness()

    with pytest.raises(CorrectnessValueError, match="contains infinity values"):
        backend = strategy.tune(module, "test_model", graph_spec, data, torch_device, cache_dir=tmp_path)
        backend.deactivate()


def test_correctness_extension_torch_eager_backend_with_wrong_shapes(torch_device, tmp_path):
    """Test correctness extension with torch eager backend."""
    module = ToyTorchModel()
    graph_spec = module.graph_spec()
    data = module.samples(device=torch_device, batch_sizes=[1])

    strategy = TuneStrategyTestCorrectness()

    with pytest.raises(
        CorrectnessTensorShapeError, match=r"Expected tensor outputs to have shape \[2, 5\] but got \[1, 5\]"
    ):
        backend = strategy.tune(module, "test_model", graph_spec, data, torch_device, cache_dir=tmp_path)
        backend.deactivate()


def test_check_correctness_rejects_outputs_that_differ_from_the_reference_outputs(torch_device, tmp_path):
    module = ToyTorchModel()
    graph_spec = module.graph_spec()
    data = module.samples(device=torch_device)
    backend = TorchEagerBackend().build(module, graph_spec, data, torch_device, tmp_path)
    reference_outputs = [module(*args, **kwargs) + 1 for args, kwargs in data]

    with pytest.raises(CorrectnessMismatchError, match="differs from the expected output"):
        TuneStrategyTestCorrectness().check_correctness(backend, "test_model", graph_spec, data, reference_outputs)


def test_check_correctness_accepts_outputs_equal_to_the_reference_outputs(torch_device, tmp_path):
    module = ToyTorchModel()
    graph_spec = module.graph_spec()
    data = module.samples(device=torch_device)
    backend = TorchEagerBackend().build(module, graph_spec, data, torch_device, tmp_path)
    reference_outputs = [module(*args, **kwargs) for args, kwargs in data]

    TuneStrategyTestCorrectness().check_correctness(backend, "test_model", graph_spec, data, reference_outputs)


def check_identity_with_31_outliers(input_spec: SampleMetadata, sample: torch.Tensor, cache_dir: Path):
    graph_spec = GraphSpec(name="identity", input_spec=input_spec, output_spec=SampleMetadata.from_outputs(sample))
    data = [((sample,), {})]
    backend = TorchEagerBackend().build(nn.Identity(), graph_spec, data, sample.device, cache_dir)
    reference = sample.clone()
    reference[0, :31] = 1.25
    TuneStrategyTestCorrectness().check_correctness(backend, "identity", graph_spec, data, [reference])


def test_check_correctness_takes_the_outlier_budget_from_one_item_of_the_input_batch(torch_device, tmp_path):
    sample = torch.ones(2, 100_000, dtype=torch.bfloat16, device=torch_device)
    input_spec = SampleMetadata.from_inputs((sample,), {}, batch_size=2)
    input_spec.update_shapes_seen(SampleMetadata.from_inputs((sample[:1],), {}, batch_size=1))

    with pytest.raises(CorrectnessMismatchError, match="30 elements may differ"):
        check_identity_with_31_outliers(input_spec, sample, tmp_path)


def test_check_correctness_takes_the_outlier_budget_from_the_whole_tensor_without_a_batch_axis(torch_device, tmp_path):
    sample = torch.ones(2, 100_000, dtype=torch.bfloat16, device=torch_device)

    check_identity_with_31_outliers(SampleMetadata.from_inputs((sample,), {}), sample, tmp_path)
