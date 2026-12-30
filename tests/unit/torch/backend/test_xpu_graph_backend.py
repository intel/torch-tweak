# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for XPUGraphBackend."""

import copy
import inspect
import logging
import math
from collections.abc import Iterator

import pytest
import torch
import torch.nn as nn

from tests.toy_backends import LEVEL_ZERO_OUT_OF_DEVICE_MEMORY
from tests.utilities.helpers import requires_xpu
from torch_tweak.torch.backend.xpu_graph_backend import XPUGraphBackend, XPUGraphBackendConfig
from torch_tweak.torch.checkpoint.storage_tasks import TorchLoadTask, TorchSaveTask
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.recording_module import Sample
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.module.tunable_module import TunableModule
from torch_tweak.torch.module_registry import MODULE_REGISTRY
from torch_tweak.torch.tune_strategy import HighestThroughputStrategy, OneBackendStrategy
from torch_tweak.torch.tuning import tune
from torch_tweak.torch.utils.xpu import DeviceFailedError


class LinearRelu(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 8)

    def forward(self, x):
        return torch.relu(self.linear(x))


class Scaled(nn.Module):
    def forward(self, x, scale=1.0):
        y = x * scale
        return y, y.sum()


class NanOutput(nn.Module):
    def forward(self, x):
        return torch.sqrt(-x.abs() - 1)


class Noisy(nn.Module):
    def forward(self, x):
        return x * 2 + 0.1 * torch.randn_like(x)


class NoisyWrongInGraph(nn.Module):
    """Noisy, and the recorded graph writes value into the first output element. Eager never does."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        y = x * 2 + 0.1 * torch.randn_like(x)
        if torch.xpu.is_current_stream_capturing():
            y[0, 0] = self.value
        return y


class AlternatingOffset(nn.Module):
    """Adds `noise` to `offset` on alternate eager calls, and `in_graph` in the recorded graph.

    `parity` picks the eager calls that get `noise`, the odd ones by default.
    """

    def __init__(self, offset, noise, in_graph, parity=1, dtype=torch.float32):
        super().__init__()
        self.parity = parity
        self.register_buffer("offset", torch.tensor(offset, dtype=dtype))
        self.register_buffer("noise", torch.tensor(noise, dtype=dtype))
        self.register_buffer("in_graph", torch.tensor(in_graph, dtype=dtype))
        self.calls = 0

    def forward(self, x):
        if torch.xpu.is_current_stream_capturing():
            return x + self.in_graph
        self.calls += 1
        if self.calls % 2 == self.parity:
            return x + self.offset + self.noise
        return x + self.offset


class NoiseInFloat64(nn.Module):
    """Adds 0.0008 in float64 on alternate eager calls, and 0.003 in float32 in the recorded graph."""

    def __init__(self, parity):
        super().__init__()
        self.parity = parity
        self.calls = 0

    def forward(self, x):
        if torch.xpu.is_current_stream_capturing():
            return x + 0.003
        self.calls += 1
        if self.calls % 2 == self.parity:
            return x.double() + 0.0008
        return x


class TinyConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3)

    def forward(self, x):
        return self.conv(x)


@pytest.fixture(autouse=True)
def eager_calls(request, monkeypatch) -> Iterator[list[tuple]]:
    """Records the inputs XPUGraphBackend runs on the original module.

    The fallback output equals eager, so a test that compares to eager cannot see it.
    A test that does not take eager_calls as an argument fails when the fallback runs.
    """
    calls: list[tuple] = []
    infer_eager = XPUGraphBackend._infer_eager

    def recording(self, args, kwargs):
        calls.append(args)
        return infer_eager(self, args, kwargs)

    monkeypatch.setattr(XPUGraphBackend, "_infer_eager", recording)
    yield calls
    if "eager_calls" not in inspect.signature(request.function).parameters:
        assert not calls, "XPU graph backend ran the original module instead of replaying"


@pytest.fixture
def model(torch_device):
    return LinearRelu().to(torch_device).eval()


@pytest.fixture
def sample_data(torch_device) -> list[Sample]:
    args = (torch.randn(2, 16, device=torch_device),)
    return [(args, {})]


def move_to_dtype(sample_data, dtype):
    args, kwargs = sample_data[0]
    return [((args[0].to(dtype),), kwargs)]


def static_graph_spec(module, data) -> GraphSpec:
    args, kwargs = data[0]
    with torch.no_grad():
        outputs = module(*args, **kwargs)
    return GraphSpec(
        name="sample",
        input_spec=SampleMetadata.from_inputs(args, kwargs),
        output_spec=SampleMetadata.from_outputs(outputs),
    )


def backend_build(backend, dtype, model, sample_data, tmp_path, device="xpu"):
    device = torch.device(device)
    model = model.to(device, dtype=dtype).eval()
    data = move_to_dtype(sample_data, dtype)
    return backend.build(model, graph_spec=static_graph_spec(model, data), data=data, device=device, cache_dir=tmp_path)


@requires_xpu
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["float16", "bfloat16", "float32"],
)
def test_replay_matches_eager_on_new_inputs(dtype, model, sample_data, tmp_path):
    backend = backend_build(XPUGraphBackend(), dtype, model, sample_data, tmp_path)
    sample_data = move_to_dtype(sample_data, dtype)
    args, kwargs = sample_data[0]
    new_args = (torch.randn_like(args[0]),)

    with torch.no_grad():
        torch.testing.assert_close(backend.infer(*args, **kwargs), model(*args, **kwargs))
        torch.testing.assert_close(backend.infer(*new_args, **kwargs), model(*new_args, **kwargs))
        torch.testing.assert_close(backend.infer(*args, **kwargs), model(*args, **kwargs))

    backend.deactivate()


@requires_xpu
def test_deactivate_then_activate_records_again(model, sample_data, tmp_path):
    backend = backend_build(XPUGraphBackend(), torch.float32, model, sample_data, tmp_path)
    args, kwargs = sample_data[0]
    backend.deactivate()
    backend.activate()
    new_args = (torch.randn_like(args[0]),)
    with torch.no_grad():
        torch.testing.assert_close(backend.infer(*new_args, **kwargs), model(*new_args, **kwargs))


@requires_xpu
def test_deploy_after_load_records_and_drops_samples(model, sample_data, tmp_path, torch_device):
    backend = backend_build(XPUGraphBackend(), torch.float32, model, sample_data, tmp_path)
    backend.deactivate()
    backend.activate()
    TorchSaveTask().save(tmp_path, backend.to_dict())
    loaded = XPUGraphBackend.from_dict(model, TorchLoadTask().load(tmp_path))
    loaded.deploy(device=torch_device)
    assert loaded._data is None

    args, kwargs = sample_data[0]
    new_args = (torch.randn_like(args[0]),)
    with torch.no_grad():
        torch.testing.assert_close(loaded.infer(*new_args, **kwargs), model(*new_args, **kwargs))


@requires_xpu
def test_kwargs_and_tuple_output(torch_device, tmp_path, eager_calls):
    module = Scaled().to(torch_device).eval()
    args = (torch.randn(3, 5, device=torch_device),)
    kwargs = {"scale": 2.0}
    backend = XPUGraphBackend()
    data = [(args, kwargs)]
    backend = backend.build(module, static_graph_spec(module, data), data, torch_device, tmp_path)

    new_args = (torch.randn_like(args[0]),)
    with torch.no_grad():
        got = backend.infer(*new_args, **kwargs)
        expected = module(*new_args, **kwargs)
    torch.testing.assert_close(got[0], expected[0])
    torch.testing.assert_close(got[1], expected[1])

    with torch.no_grad():
        got = backend.infer(*new_args, scale=3.0)
        expected = module(*new_args, scale=3.0)
    torch.testing.assert_close(got[0], expected[0])
    torch.testing.assert_close(got[1], expected[1])
    assert len(eager_calls) == 1


@requires_xpu
def test_conv_replay(torch_device, tmp_path):
    module = TinyConv().to(torch_device).eval()
    args = (torch.randn(2, 1, 8, 8, device=torch_device),)
    backend = XPUGraphBackend()
    data = [(args, {})]
    backend = backend.build(module, static_graph_spec(module, data), data, torch_device, tmp_path)
    new_args = (torch.randn_like(args[0]),)
    with torch.no_grad():
        torch.testing.assert_close(backend.infer(*new_args), module(*new_args))


@requires_xpu
def test_autocast_keeps_recorded_dtype(model, sample_data, tmp_path):
    config = XPUGraphBackendConfig(autocast_enabled=True, autocast_dtype=torch.float16)
    backend = backend_build(XPUGraphBackend(config), torch.float32, model, sample_data, tmp_path)
    args, kwargs = sample_data[0]
    output = backend.infer(*args, **kwargs)
    assert output.dtype == torch.float16
    with torch.autocast(device_type="xpu", dtype=torch.float16, cache_enabled=False), torch.no_grad():
        expected = model(*args, **kwargs)
    torch.testing.assert_close(output, expected)


@requires_xpu
def test_infer_does_not_record_again(model, sample_data, tmp_path, monkeypatch):
    backend = backend_build(XPUGraphBackend(), torch.float32, model, sample_data, tmp_path)
    calls = {"n": 0}
    real_graph = torch.xpu.graph

    class CountingGraph:
        def __init__(self, *args, **kwargs):
            calls["n"] += 1
            self._graph = real_graph(*args, **kwargs)

        def __enter__(self):
            return self._graph.__enter__()

        def __exit__(self, *exc):
            return self._graph.__exit__(*exc)

    monkeypatch.setattr(torch.xpu, "graph", CountingGraph)
    args, kwargs = sample_data[0]
    backend.infer(*args, **kwargs)
    backend.infer(*(torch.randn_like(args[0]),), **kwargs)
    assert calls["n"] == 0


@requires_xpu
def test_matching_nans_are_accepted(torch_device, tmp_path):
    module = NanOutput().to(torch_device).eval()
    args = (torch.randn(4, device=torch_device),)
    backend = XPUGraphBackend()
    data = [(args, {})]
    backend = backend.build(module, static_graph_spec(module, data), data, torch_device, tmp_path)
    output = backend.infer(*args)
    assert torch.isnan(output).all()


@requires_xpu
def test_empty_recording_is_rejected(torch_device, tmp_path):
    module = nn.Identity().to(torch_device).eval()
    args = (torch.randn(4, device=torch_device),)
    backend = XPUGraphBackend()
    with pytest.raises(RuntimeError, match="no device work"):
        backend.build(module, static_graph_spec(module, [(args, {})]), [(args, {})], torch_device, tmp_path)


def seen_graph_spec(module, small: Sample, large: Sample, large_batch_size: int) -> GraphSpec:
    """Builds the graph spec tuning records after it sees small at batch size 1 and large at large_batch_size."""
    small_args, small_kwargs = small
    large_args, large_kwargs = large
    with torch.no_grad():
        small_outputs = module(*small_args, **small_kwargs)
        large_outputs = module(*large_args, **large_kwargs)
    spec = GraphSpec(
        name="seen",
        input_spec=SampleMetadata.from_inputs(small_args, small_kwargs, batch_size=1),
        output_spec=SampleMetadata.from_outputs(small_outputs, batch_size=1),
    )
    spec.update_shapes_seen(
        SampleMetadata.from_inputs(large_args, large_kwargs, batch_size=large_batch_size),
        SampleMetadata.from_outputs(large_outputs, batch_size=large_batch_size),
    )
    return spec


def rows(*shape: int, device: torch.device) -> torch.Tensor:
    """A tensor whose rows all differ: values spread evenly from -1 to 1."""
    return torch.linspace(-1, 1, math.prod(shape), device=device).reshape(shape)


def batched_build(module, torch_device, tmp_path, largest=64, config=None, features=16):
    """Builds a backend on a graph spec that saw batch sizes 1 and largest."""
    small = ((rows(1, features, device=torch_device),), {})
    large = ((rows(largest, features, device=torch_device),), {})
    spec = seen_graph_spec(module, small, large, largest)
    return XPUGraphBackend(config).build(module, spec, [small, large], torch_device, tmp_path)


def eager(module, x):
    with torch.no_grad():
        return module(x)


class RowMixing(nn.Module):
    def forward(self, x):
        return x - x.mean(dim=0, keepdim=True)


class DependsOnFirstRow(nn.Module):
    def forward(self, x):
        return x + x[:1]


class TensorHolder:
    def __init__(self, value):
        self.value = value


class HoldsOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 8)

    def forward(self, x):
        return TensorHolder(self.linear(x))


class Stacked(nn.Module):
    """Takes a batch stacked twice along axis 0, like classifier-free guidance."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 8)

    def forward(self, x):
        y = self.linear(x)
        return torch.cat([y, y], dim=0)


class BatchLast(nn.Module):
    """Takes features first and the batch on axis 1."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 8)

    def forward(self, x):
        return self.linear(x.T)


class WideToOne(nn.Module):
    """A large input row and a one-value output row, so input buffers dominate the recorded memory."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4096, 1)

    def forward(self, x):
        return self.linear(x)


@requires_xpu
def test_batch_axis_records_the_size_grid(model, torch_device, tmp_path):
    backend = batched_build(model, torch_device, tmp_path, largest=64)

    assert backend.recorded_batch_sizes == [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]


@requires_xpu
def test_grid_ends_at_the_largest_batch_seen(model, torch_device, tmp_path):
    backend = batched_build(model, torch_device, tmp_path, largest=20)

    assert backend.recorded_batch_sizes == [1, 2, 4, 8, 16, 20]


@requires_xpu
def test_max_recorded_batch_size_ends_the_grid(model, torch_device, tmp_path):
    config = XPUGraphBackendConfig(max_recorded_batch_size=12)

    backend = batched_build(model, torch_device, tmp_path, largest=64, config=config)

    assert backend.recorded_batch_sizes == [1, 2, 4, 8, 12]


def test_max_recorded_batch_size_below_1_is_rejected():
    with pytest.raises(ValueError, match="at least 1, got 0"):
        XPUGraphBackendConfig(max_recorded_batch_size=0)


@requires_xpu
@pytest.mark.parametrize("batch_size", [1, 3, 17, 64])
def test_padded_batch_matches_eager(model, torch_device, tmp_path, batch_size):
    x = rows(batch_size, 16, device=torch_device)
    expected = eager(model, x)
    backend = batched_build(model, torch_device, tmp_path, largest=64)

    actual = backend.infer(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_batch_above_the_largest_graph_replays_in_chunks(model, torch_device, tmp_path):
    x = rows(11, 16, device=torch_device)
    expected = eager(model, x)
    backend = batched_build(model, torch_device, tmp_path, config=XPUGraphBackendConfig(max_recorded_batch_size=4))

    actual = backend.infer(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_padding_does_not_leak_rows_of_a_larger_graph(model, torch_device, tmp_path):
    x = rows(5, 16, device=torch_device)
    expected = eager(model, x)
    backend = batched_build(model, torch_device, tmp_path, largest=64)
    backend.infer(torch.full((64, 16), 1e4, device=torch_device))

    actual = backend.infer(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_graphs_share_the_input_memory_of_the_largest_batch(torch_device, tmp_path):
    # A row of 4096 float32 values takes 16 KiB. The tuning samples (65 rows) and one shared input
    # buffer (64 rows) take 2 MiB. One input tensor per graph would take 295 rows instead of 64.
    module = WideToOne().to(torch_device).eval()
    before = torch.xpu.memory_allocated()

    # _backend keeps the graphs and their buffers allocated while memory is read.
    _backend = batched_build(module, torch_device, tmp_path, largest=64, features=4096)

    assert torch.xpu.memory_allocated() - before < 3 * 2**20


@requires_xpu
def test_out_of_memory_keeps_smaller_graphs(model, torch_device, tmp_path, monkeypatch):
    record_size = XPUGraphBackend._record_size

    def out_of_memory_above_8(self, size, *rest):
        if size > 8:
            raise torch.OutOfMemoryError("fake")
        return record_size(self, size, *rest)

    monkeypatch.setattr(XPUGraphBackend, "_record_size", out_of_memory_above_8)

    backend = batched_build(model, torch_device, tmp_path, largest=64)

    assert backend.recorded_batch_sizes == [1, 2, 4, 8]


@requires_xpu
def test_out_of_memory_warning_holds_the_error_message_as_text(model, torch_device, tmp_path, monkeypatch, caplog):
    """A record whose args hold the exception keeps its frames and the device tensors they reference."""
    record_size = XPUGraphBackend._record_size

    def out_of_memory_above_8(self, size, *rest):
        if size > 8:
            raise torch.OutOfMemoryError("XPU out of memory")
        return record_size(self, size, *rest)

    monkeypatch.setattr(XPUGraphBackend, "_record_size", out_of_memory_above_8)

    with caplog.at_level(logging.WARNING):
        batched_build(model, torch_device, tmp_path, largest=16)

    (warning,) = [record for record in caplog.records if "Out of memory" in record.getMessage()]
    assert warning.args == (16, "XPU out of memory")


@requires_xpu
def test_out_of_memory_caused_by_a_device_failure_stops_the_recording(model, torch_device, tmp_path, monkeypatch):
    record_size = XPUGraphBackend._record_size

    def device_failure_above_8(self, size, *rest):
        if size > 8:
            raise torch.OutOfMemoryError("XPU out of memory") from RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return record_size(self, size, *rest)

    monkeypatch.setattr(XPUGraphBackend, "_record_size", device_failure_above_8)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        batched_build(model, torch_device, tmp_path, largest=16)


class FailsOnTheDeviceAtBatchSize8(LinearRelu):
    fails = False

    def forward(self, x):
        if self.fails and x.shape[0] == 8:
            raise RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return super().forward(x)


@requires_xpu
def test_device_failure_while_recording_a_graph_does_not_reset_it(torch_device, tmp_path, mocker):
    module = FailsOnTheDeviceAtBatchSize8().to(torch_device).eval()
    small = ((rows(1, 16, device=torch_device),), {})
    large = ((rows(16, 16, device=torch_device),), {})
    spec = seen_graph_spec(module, small, large, 16)
    module.fails = True
    reset = mocker.spy(torch.xpu.XPUGraph, "reset")

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        XPUGraphBackend().build(module, spec, [small, large], torch_device, tmp_path)

    reset.assert_not_called()


@requires_xpu
def test_device_failure_after_a_recorded_graph_does_not_reset_it(model, torch_device, tmp_path, monkeypatch, mocker):
    record_size = XPUGraphBackend._record_size

    def device_failure_below_16(self, size, *rest):
        if size < 16:
            raise torch.OutOfMemoryError("XPU out of memory") from RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)
        return record_size(self, size, *rest)

    monkeypatch.setattr(XPUGraphBackend, "_record_size", device_failure_below_16)
    reset = mocker.spy(torch.xpu.XPUGraph, "reset")

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        batched_build(model, torch_device, tmp_path, largest=16)

    reset.assert_not_called()


@requires_xpu
def test_output_without_batch_axis_is_rejected(torch_device, tmp_path):
    with pytest.raises(RuntimeError, match="no batch axis"):
        batched_build(Scaled().to(torch_device), torch_device, tmp_path, largest=4, features=5)


@requires_xpu
def test_rows_that_depend_on_other_rows_are_rejected(torch_device, tmp_path):
    with pytest.raises(RuntimeError, match="differs from eager"):
        batched_build(RowMixing().to(torch_device), torch_device, tmp_path, largest=4)


@requires_xpu
def test_rows_that_depend_on_the_first_row_are_rejected(torch_device, tmp_path):
    with pytest.raises(RuntimeError, match="differs from eager"):
        batched_build(DependsOnFirstRow().to(torch_device), torch_device, tmp_path, largest=4)


@requires_xpu
def test_first_row_dependence_is_rejected_when_one_row_is_recorded(torch_device, tmp_path):
    config = XPUGraphBackendConfig(max_recorded_batch_size=1)

    with pytest.raises(RuntimeError, match="differs from eager"):
        batched_build(DependsOnFirstRow().to(torch_device), torch_device, tmp_path, largest=4, config=config)


@requires_xpu
def test_batched_tensor_inside_an_object_is_rejected(torch_device, tmp_path):
    with pytest.raises(RuntimeError, match="not returned as tensors"):
        batched_build(HoldsOutput().to(torch_device).eval(), torch_device, tmp_path, largest=4)


@requires_xpu
def test_object_holding_a_tensor_is_copied(torch_device, tmp_path):
    module = HoldsOutput().to(torch_device).eval()
    first = rows(2, 16, device=torch_device)
    second = first.roll(1, 0)
    expected = eager(module, first).value
    sample = ((first,), {})
    backend = XPUGraphBackend().build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)

    actual = backend.infer(first)
    again = backend.infer(second)

    torch.testing.assert_close(actual.value, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(again.value, eager(module, second).value, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_one_row_graph_replays_a_larger_batch_in_chunks(model, torch_device, tmp_path):
    x = rows(5, 16, device=torch_device)
    expected = eager(model, x)
    config = XPUGraphBackendConfig(max_recorded_batch_size=1)
    backend = batched_build(model, torch_device, tmp_path, largest=8, config=config)

    actual = backend.infer(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_module_that_stacks_its_batch_is_rejected(torch_device, tmp_path):
    with pytest.raises(RuntimeError, match="differs from eager"):
        batched_build(Stacked().to(torch_device).eval(), torch_device, tmp_path, largest=8)


@requires_xpu
def test_input_with_two_rows_per_sample_matches_eager(model, torch_device, tmp_path):
    x = rows(10, 16, device=torch_device)
    expected = eager(model, x)
    small = ((rows(2, 16, device=torch_device),), {})
    large = ((rows(16, 16, device=torch_device),), {})
    spec = seen_graph_spec(model, small, large, 8)
    backend = XPUGraphBackend().build(model, spec, [small, large], torch_device, tmp_path)

    actual = backend.infer(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_input_batched_on_axis_1_matches_eager(torch_device, tmp_path):
    module = BatchLast().to(torch_device).eval()
    x = rows(16, 5, device=torch_device)
    expected = eager(module, x)
    small = ((rows(16, 1, device=torch_device),), {})
    large = ((rows(16, 8, device=torch_device),), {})
    spec = seen_graph_spec(module, small, large, 8)
    backend = XPUGraphBackend().build(module, spec, [small, large], torch_device, tmp_path)

    actual = backend.infer(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_dynamic_axis_is_rejected(model, torch_device, tmp_path):
    short = ((torch.zeros(1, 3, 16, device=torch_device),), {})
    long = ((torch.zeros(2, 7, 16, device=torch_device),), {})
    spec = seen_graph_spec(model, short, long, 2)

    with pytest.raises(RuntimeError, match="dynamic axis"):
        XPUGraphBackend().build(model, spec, [short, long], torch_device, tmp_path)


@requires_xpu
def test_batch_axis_checkpoint_round_trip(model, torch_device, tmp_path):
    x = rows(6, 16, device=torch_device)
    expected = eager(model, x)
    backend = batched_build(model, torch_device, tmp_path, largest=8)
    TorchSaveTask().save(tmp_path, backend.to_dict())

    loaded = XPUGraphBackend.from_dict(model, TorchLoadTask().load(tmp_path))
    loaded.deploy(device=torch_device)
    actual = loaded.infer(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_tune_with_two_batch_sizes_replays_a_third(model, torch_device, tmp_path):
    x = rows(5, 16, device=torch_device)
    expected = eager(model, x)
    strategy = HighestThroughputStrategy(backends=[XPUGraphBackend()]).enable_find_max_batch_size(False)
    wrapped = TunableModule(model, "xpu-graph-batched", strategy=strategy)
    tune(wrapped, rows(16, device=torch_device), batch_sizes=[1, 8], device=torch_device, ignore_failing_modules=False)

    with torch.no_grad():
        actual = wrapped(x)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@requires_xpu
def test_wrong_replay_is_rejected(torch_device, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.xpu.XPUGraph, "replay", lambda graph: None)
    module = LinearRelu().to(torch_device).eval()
    args = (torch.randn(2, 16, device=torch_device),)
    backend = XPUGraphBackend()
    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [(args, {})]), [(args, {})], torch_device, tmp_path)


@requires_xpu
def test_module_that_is_not_deterministic_replays_new_inputs(torch_device, tmp_path):
    torch.manual_seed(0)
    module = Noisy().to(torch_device).eval()
    sample = ((torch.zeros(2, 16, device=torch_device),), {})
    backend = XPUGraphBackend().build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)

    actual = backend.infer(torch.ones(2, 16, device=torch_device))

    torch.testing.assert_close(actual, torch.full((2, 16), 2.0, device=torch_device), rtol=0, atol=1.0)


@requires_xpu
def test_module_with_noise_inside_the_tolerance_replays_new_inputs(torch_device, tmp_path):
    # Two eager runs pass the float32 tolerance of the replay check, and the replay fails it.
    module = AlternatingOffset([0.0] * 16, [0.0008] * 16, [0.0025] * 16).to(torch_device).eval()
    sample = ((torch.zeros(2, 16, device=torch_device),), {})
    backend = XPUGraphBackend().build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)

    actual = backend.infer(torch.ones(2, 16, device=torch_device))

    torch.testing.assert_close(actual, torch.full((2, 16), 1.0025, device=torch_device))


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_noise_does_not_hide_a_finite_replay_of_an_infinite_element(parity, torch_device, tmp_path):
    module = AlternatingOffset([float("inf"), 0.0], [0.0, 0.0008], [5.0, 0.0], parity).to(torch_device).eval()
    sample = ((torch.zeros(1, 2, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_infinite_noise_does_not_hide_an_error(parity, torch_device, tmp_path):
    module = AlternatingOffset([0.0, 0.0], [float("inf"), 0.0], [0.0, 100.0], parity).to(torch_device).eval()
    sample = ((torch.zeros(1, 2, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_infinite_noise_in_some_elements_does_not_hide_an_error_in_the_others(parity, torch_device, tmp_path):
    noise = [0.5] + [float("inf")] * 15
    module = AlternatingOffset([1000.0] * 16, noise, [1001.5] * 16, parity).to(torch_device).eval()
    sample = ((torch.zeros(1, 16, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_noise_whose_mean_overflows_does_not_hide_an_error(parity, torch_device, tmp_path):
    noise = [1e37] * 40 + [0.0] * 60
    module = AlternatingOffset([1000.0] * 100, noise, [3e37] * 100, parity).to(torch_device).eval()
    sample = ((torch.zeros(1, 100, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_noise_that_overflows_does_not_hide_an_error(parity, torch_device, tmp_path):
    module = AlternatingOffset([0.0, 0.0], [1e37, 0.0], [0.0, 3e38], parity).to(torch_device).eval()
    sample = ((torch.zeros(1, 2, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_noise_of_another_dtype_does_not_hide_an_error(parity, torch_device, tmp_path):
    module = NoiseInFloat64(parity).to(torch_device).eval()
    sample = ((torch.zeros(1, 2, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="does not match eager|differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_noise_in_a_float64_element_does_not_hide_a_flipped_sign(parity, torch_device, tmp_path):
    offset, noise, in_graph = [1e40, 0.0], [0.0, 0.0008], [-1e40, 0.0]
    module = AlternatingOffset(offset, noise, in_graph, parity, torch.float64).to(torch_device).eval()
    sample = ((torch.zeros(1, 2, device=torch_device, dtype=torch.float64),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
@pytest.mark.parametrize("parity", [0, 1])
def test_noise_in_a_large_element_does_not_hide_an_error_in_a_small_one(parity, torch_device, tmp_path):
    module = AlternatingOffset([10000.0, 0.0], [5.0, 0.0], [10000.0, 13.0], parity).to(torch_device).eval()
    sample = ((torch.zeros(1, 2, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
def test_wrong_replay_of_a_module_that_is_not_deterministic_is_rejected(torch_device, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.xpu.XPUGraph, "replay", lambda graph: None)
    torch.manual_seed(0)
    module = Noisy().to(torch_device).eval()
    sample = ((torch.ones(2, 16, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
def test_nan_in_replay_of_a_module_that_is_not_deterministic_is_rejected(torch_device, tmp_path):
    torch.manual_seed(0)
    module = NoisyWrongInGraph(float("nan")).to(torch_device).eval()
    sample = ((torch.ones(2, 16, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


@requires_xpu
def test_one_wrong_element_in_replay_of_a_module_that_is_not_deterministic_is_rejected(torch_device, tmp_path):
    torch.manual_seed(0)
    module = NoisyWrongInGraph(10.0).to(torch_device).eval()
    sample = ((torch.ones(64, 1024, device=torch_device),), {})
    backend = XPUGraphBackend()

    with pytest.raises(RuntimeError, match="differs from eager"):
        backend.build(module, static_graph_spec(module, [sample]), [sample], torch_device, tmp_path)


def test_cpu_is_rejected(tmp_path):
    module = LinearRelu()
    args = (torch.randn(2, 16),)
    backend = XPUGraphBackend()
    with pytest.raises(ValueError, match="not supported"):
        backend.build(
            module,
            GraphSpec(
                name="cpu",
                input_spec=SampleMetadata.from_inputs(args, {}),
                output_spec=SampleMetadata.from_outputs(args[0]),
            ),
            [(args, {})],
            torch.device("cpu"),
            tmp_path,
        )


def test_default_backend_has_no_recording_switch():
    assert XPUGraphBackend().describe() == "XPUGraphBackend()"


@requires_xpu
def test_serialization(model, sample_data, tmp_path):
    backend = backend_build(XPUGraphBackend(), torch.float16, model, sample_data, tmp_path)
    TorchSaveTask().save(tmp_path, backend.to_dict())
    loaded = XPUGraphBackend.from_dict(model, TorchLoadTask().load(tmp_path))
    loaded.activate()

    sample_data = move_to_dtype(sample_data, torch.float16)
    args, kwargs = sample_data[0]
    new_args = (torch.randn_like(args[0]),)
    torch.testing.assert_close(backend.infer(*new_args, **kwargs), loaded.infer(*new_args, **kwargs))


@requires_xpu
def test_tune_module(torch_device, tmp_path, eager_calls):
    torch.manual_seed(0)
    module = LinearRelu().to(torch_device).eval()
    # tune routes later calls of module through the selected backend.
    reference = copy.deepcopy(module)
    sample = torch.randn(16, device=torch_device)
    wrapped = TunableModule(
        module,
        "xpu-graph-mlp",
        strategy=OneBackendStrategy(XPUGraphBackend()).enable_find_max_batch_size(False),
    )
    try:
        tune(wrapped, sample, batch_sizes=[2], device=torch_device, ignore_failing_modules=False)
        larger = torch.randn(4, 16, device=torch_device)
        batch = torch.randn(2, 16, device=torch_device)
        with torch.no_grad():
            torch.testing.assert_close(wrapped(larger), reference(larger))
            torch.testing.assert_close(wrapped(batch), reference(batch))
        assert [call[0].shape for call in eager_calls] == [larger.shape]
    finally:
        MODULE_REGISTRY.clear()
