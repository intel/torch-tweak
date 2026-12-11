# SPDX-FileCopyrightText: Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Contract of `DeviceFailedError`, the same for every strategy."""

import pytest
import torch

from tests.toy_backends import LEVEL_ZERO_OUT_OF_DEVICE_MEMORY, DeviceFailsBackend, SleepBackend
from tests.utilities.helpers import requires_xpu
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.tune_strategy import FirstWinsStrategy, HighestThroughputStrategy, OneBackendStrategy
from torch_tweak.torch.utils.xpu import DeviceFailedError


class _OffloadsThenFailsOnTheDevice(DeviceFailsBackend):
    """Moves the module to CPU on build, as `OpenVINOBackend` does, then fails every inference on the device."""

    def _build(self, module, graph_spec, data, cache_dir):
        module.to("cpu")
        return super()._build(module, graph_spec, data, cache_dir)


@requires_xpu
@pytest.mark.parametrize(
    "strategy",
    [
        HighestThroughputStrategy(backends=[_OffloadsThenFailsOnTheDevice()]),
        FirstWinsStrategy(backends=[_OffloadsThenFailsOnTheDevice()]),
        OneBackendStrategy(_OffloadsThenFailsOnTheDevice()),
    ],
    ids=["HighestThroughputStrategy", "FirstWinsStrategy", "OneBackendStrategy"],
)
def test_device_failure_leaves_the_module_where_the_backend_moved_it(strategy, tmp_path):
    module = torch.nn.Linear(2, 2, bias=False).to("xpu")
    sample = torch.tensor([[1.0, 3.0]], device="xpu")
    graph_spec = GraphSpec(
        name="linear",
        input_spec=SampleMetadata.from_inputs((sample,), {}),
        output_spec=SampleMetadata.from_outputs(module(sample)),
    )
    strategy.enable_find_max_batch_size(False)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        strategy.tune(module, "linear", graph_spec, [((sample,), {})], torch.device("xpu"), tmp_path)

    assert module.weight.device.type == "cpu"


class _FailsOnTheDevice(torch.nn.Linear):
    def forward(self, x):
        raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)


def test_device_failure_in_the_reference_outputs_raises_a_device_failure(tmp_path):
    sample = torch.tensor([[1.0, 3.0]])
    graph_spec = GraphSpec(
        name="linear",
        input_spec=SampleMetadata.from_inputs((sample,), {}),
        output_spec=SampleMetadata.from_outputs(torch.tensor([[0.0, 0.0]])),
    )
    strategy = OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)
    strategy.enable_correctness_check(True)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        strategy.tune(
            _FailsOnTheDevice(2, 2, bias=False), "linear", graph_spec, [((sample,), {})], torch.device("cpu"), tmp_path
        )
