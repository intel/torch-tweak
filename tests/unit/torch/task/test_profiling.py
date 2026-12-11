# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# NOTE: This file has been modified by Intel Corporation.
import logging
import time
import weakref

import pytest
import torch

from tests.toy_backends import LEVEL_ZERO_OUT_OF_DEVICE_MEMORY
from tests.toy_models.torch_models import ToyTorchModel
from torch_tweak.torch import TunableModule
from torch_tweak.torch.backend import TorchEagerBackend
from torch_tweak.torch.dataloader import DataLoaderFactory
from torch_tweak.torch.task.profiling.config import ProfilingConfig
from torch_tweak.torch.task.profiling.events import ProfilingResultEvent
from torch_tweak.torch.task.profiling.measuring_stop_strategy import (
    NumStepsMeasuringStopStrategy,
    StableWindowMeasuringStopStrategy,
)
from torch_tweak.torch.task.profiling.measuring_strategy import (
    MeasuringStrategy,
    ModelExecutionTimeMeasuringStrategy,
)
from torch_tweak.torch.task.profiling.metrics import get_throughput, is_throughput_saturated
from torch_tweak.torch.task.profiling.profiling import ProfilingResult, profile, profile_backend
from torch_tweak.torch.task.profiling.profiling_stop_strategy import ThroughputSaturatedProfilingStopStrategy
from torch_tweak.torch.utils.xpu import DeviceFailedError


def new_event(
    batch_size: int,
    execution_time: float,
    phase: str = "inference",
    backend_details: str = "torch",
    measurement_id: int = 0,
) -> ProfilingResultEvent:
    return ProfilingResultEvent(
        measurement_id=measurement_id,
        timestamp=time.monotonic_ns(),
        batch_size=batch_size,
        execution_time=execution_time,
        phase=phase,
        backend_details=backend_details,
        model_name="test_model:module_name",
    )


def test_get_throughput_batch_size_1():
    profiling_result = [
        new_event(1, 100e6),
        new_event(1, 100e6),
    ]
    assert int(get_throughput(profiling_result)) == 10


def test_get_throughput_batch_size_20():
    profiling_result = [
        new_event(20, 201e6),
        new_event(20, 201e6),
    ]
    assert int(get_throughput(profiling_result)) == 99


def test_first_throughput_is_not_saturated():
    assert is_throughput_saturated(10.0, 0.01, None) is False


def test_smaller_throughput_is_saturated():
    assert is_throughput_saturated(9.95, 0.01, 10.0) is True


def test_throughput_saturated_threshold_strategy():
    strategy = ThroughputSaturatedProfilingStopStrategy(throughput_cutoff_threshold=0.01)

    assert strategy.update_and_should_stop(10.0) is False
    assert strategy.update_and_should_stop(9.95) is True


def test_backoff_stops_on_the_third_saturated_batch():
    strategy = ThroughputSaturatedProfilingStopStrategy(throughput_cutoff_threshold=0.05, throughput_backoff_limit=2)

    assert strategy.update_and_should_stop(100) is False  # no best yet, 100 is stored
    assert strategy.update_and_should_stop(200) is False  # 200 is a new best
    assert strategy.update_and_should_stop(200) is False  # saturated, backoff count becomes 1
    assert strategy.update_and_should_stop(200) is False  # saturated, backoff count becomes 2
    assert strategy.update_and_should_stop(200) is True  # count is already 2, so profiling stops


def test_a_better_batch_resets_the_backoff():
    strategy = ThroughputSaturatedProfilingStopStrategy(throughput_cutoff_threshold=0.05, throughput_backoff_limit=1)

    assert strategy.update_and_should_stop(100) is False  # no best yet, 100 is stored
    assert strategy.update_and_should_stop(200) is False  # 200 is a new best
    assert strategy.update_and_should_stop(200) is False  # saturated, backoff count becomes 1
    assert strategy.update_and_should_stop(400) is False  # 400 is a new best, count returns to 0
    assert strategy.update_and_should_stop(400) is False  # saturated, backoff count becomes 1
    assert strategy.update_and_should_stop(400) is True  # count is already 1, so profiling stops


def test_measurement_stop_strategy_num_steps():
    strategy = NumStepsMeasuringStopStrategy(num_steps=10)
    assert not strategy.update_and_should_stop([new_event(1, 100e6)])
    for i in range(8):
        assert not strategy.update_and_should_stop([new_event(1, 100e6, measurement_id=i)])
    assert strategy._steps_counter == 9
    assert strategy.update_and_should_stop([new_event(1, 100e6)])
    assert strategy.update_and_should_stop([new_event(1, 100e6)])


def test_measurement_stop_strategy_stable_window():
    strategy = StableWindowMeasuringStopStrategy(window_size=10, stability_percentage=90)
    assert not strategy.update_and_should_stop([new_event(1, 100e6)])
    for i in range(8):
        assert not strategy.update_and_should_stop([new_event(1, 100e6, measurement_id=i)])
    assert len(strategy._window) == 9
    assert strategy.update_and_should_stop([new_event(1, 100e6)])
    assert strategy.update_and_should_stop([new_event(1, 100e6)])


def test_measurement_stop_strategy_stable_window_unstable():
    strategy = StableWindowMeasuringStopStrategy(window_size=10, stability_percentage=90)
    assert not strategy.update_and_should_stop([new_event(1, 0)])

    # unstable measurement
    for i in range(8):
        assert not strategy.update_and_should_stop([new_event(1, i, measurement_id=i)])

    # stable measurement
    for i in range(8, 17):
        assert not strategy.update_and_should_stop([new_event(1, 1, measurement_id=i)])

    assert strategy.update_and_should_stop([new_event(1, 1, measurement_id=17)])


@pytest.mark.parametrize(
    "window_size,stability_percentage",
    [
        (10, 90),
        (100, 99),
        (1000, 99.9),
    ],
)
def test_measurement_stop_strategy_stable_window_stability(window_size: int, stability_percentage: float):
    strategy = StableWindowMeasuringStopStrategy(window_size=window_size, stability_percentage=stability_percentage)

    assert not strategy.update_and_should_stop([new_event(1, 300e6, measurement_id=0)])

    for i in range(1, window_size):
        assert not strategy.update_and_should_stop([new_event(1, 100e6, measurement_id=i)])

    assert strategy.update_and_should_stop([new_event(1, 100e6, measurement_id=window_size)])


def test_profile_toy_model():
    profile_config = ProfilingConfig(batch_sizes=[2**n for n in range(1, 5)])

    model = TunableModule(ToyTorchModel())
    dataset = model.samples()

    result = profile(model, dataset, profile_config)
    assert result.status == ProfilingResult.Status.SUCCESS
    assert 2 in result.throughput_per_batch_size


def test_profile_toy_model_no_batching():
    profile_config = ProfilingConfig(batch_sizes=[2**n for n in range(1, 5)], batching=False)

    model = TunableModule(ToyTorchModel())
    dataset = model.samples()

    result = profile(model, dataset, profile_config)
    assert result.status == ProfilingResult.Status.SUCCESS
    assert 2 in result.throughput_per_batch_size


@pytest.mark.parametrize(("batching", "batch_sizes"), [(True, {1, 2}), (False, {1})])
def test_profile_backend(batching: bool, batch_sizes: set[int]):
    model = ToyTorchModel()
    graph_spec = model.graph_spec(batch_sizes=[1])

    class MockBackend(TorchEagerBackend):
        def __init__(self, model):
            self.model = model

        def infer(self, *args, **kwargs):
            """The following function imitates adding something to cache each time it is called.

            If the profile is idempotent, the cache argument should always be empty i.e. any changes should be discarded.
            """
            assert len(kwargs["cache"]) == 0, "Cache should be empty"
            kwargs["cache"].append("not important, should be discarded")
            return self.model(*args)

        def describe(self):
            return "mock_backend"

    backend = MockBackend(model)
    profile_config = ProfilingConfig(batch_sizes=[1, 2], batching=batching)

    samples = [(model.inputs(batch_sizes=[1]), {"cache": []})]
    result = profile_backend(backend, "test_model", graph_spec, samples, profile_config)  # type: ignore

    assert result.status == ProfilingResult.Status.SUCCESS
    assert set(result.throughput_per_batch_size) == batch_sizes


@pytest.mark.parametrize(
    ("error_type", "message"),
    [(torch.OutOfMemoryError, "XPU out of memory"), (ValueError, "Bad input")],
)
def test_profiling_failure_warning_holds_the_error_message_as_text(caplog, error_type, message):
    """A record whose args hold the exception keeps its frames and the device tensors they reference."""
    model = ToyTorchModel()

    def fails(*_args, **_kwargs):
        raise error_type(message)

    with caplog.at_level(logging.WARNING):
        profile(fails, model.samples(), ProfilingConfig(batch_sizes=[1]), model_name="toy", backend_details="eager")

    (warning,) = caplog.records
    assert warning.args == ("toy", "eager", 1, message)


def test_measurement_waits_for_the_device(mocker):
    order = []
    mocker.patch(
        "torch_tweak.torch.task.profiling.measuring_strategy.synchronize",
        side_effect=lambda: order.append("sync"),
    )

    def model(*_args, **_kwargs):
        order.append("model")

    events = ModelExecutionTimeMeasuringStrategy().do_measurement(1, model, ([], {}))

    assert order == ["sync", "model", "sync"]
    assert events[0].execution_time >= 0


def test_compilation_of_a_new_batch_size_does_not_stop_profiling():
    steady_ns = 5_000_000
    compilation_ns = 100_000_000
    times_ns = {
        1: [steady_ns, steady_ns, steady_ns],
        2: [compilation_ns, steady_ns, steady_ns, steady_ns],
        4: [compilation_ns, steady_ns, steady_ns, steady_ns],
        8: [compilation_ns, steady_ns, steady_ns, steady_ns],
    }

    class ScriptedExecutionTime(MeasuringStrategy):
        def do_measurement(self, batch_size, _model, _sample, **_kwargs):
            return [new_event(batch_size, times_ns[batch_size].pop(0))]

    model = ToyTorchModel()
    profile_config = ProfilingConfig(
        batch_sizes=[1, 2, 4, 8],
        measuring_strategy=ScriptedExecutionTime(),
        measurement_stop_strategy=StableWindowMeasuringStopStrategy(window_size=3, stability_percentage=80),
        profiling_stop_strategy=ThroughputSaturatedProfilingStopStrategy(
            throughput_cutoff_threshold=0.05,
            throughput_backoff_limit=0,
        ),
    )

    result = profile(model, model.samples(), profile_config)

    assert result.throughput_per_batch_size == {1: 200.0, 2: 400.0, 4: 800.0, 8: 1600.0}


class ReturnedExecutionTime(MeasuringStrategy):
    """Records the execution time that the model call returns."""

    def do_measurement(self, batch_size, model, sample, **_kwargs):
        args, kwargs = sample
        return [new_event(batch_size, model(*args, **kwargs))]


def test_profiling_skips_five_slow_first_calls_by_default():
    durations_ns = [100_000_000] * 5 + [5_000_000] * 10
    profile_config = ProfilingConfig(batch_sizes=[1], measuring_strategy=ReturnedExecutionTime())

    result = profile(lambda *_args, **_kwargs: durations_ns.pop(0), ToyTorchModel().samples(), profile_config)

    assert result.throughput_per_batch_size == {1: 200.0}


def test_every_batch_size_is_warmed_up():
    durations_ns = [100_000_000] * 5 + [5_000_000] * 10 + [100_000_000] * 5 + [5_000_000] * 10
    profile_config = ProfilingConfig(batch_sizes=[1, 2], measuring_strategy=ReturnedExecutionTime())

    result = profile(lambda *_args, **_kwargs: durations_ns.pop(0), ToyTorchModel().samples(), profile_config)

    assert result.throughput_per_batch_size == {1: 200.0, 2: 400.0}


def test_the_warmup_input_is_freed_before_the_measurement():
    warmup_inputs = []
    freed_at_measurement = []

    class RecordsWhetherTheWarmupInputIsFreed(MeasuringStrategy):
        def do_measurement(self, batch_size, _model, _sample, **_kwargs):
            freed_at_measurement.append(warmup_inputs[0]() is None)
            return [new_event(batch_size, 5_000_000)]

    profile_config = ProfilingConfig(
        batch_sizes=[1],
        measuring_strategy=RecordsWhetherTheWarmupInputIsFreed(),
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1),
        warmup_iterations=1,
    )

    profile(lambda x: warmup_inputs.append(weakref.ref(x)), ToyTorchModel().samples(), profile_config)

    assert freed_at_measurement == [True]


def test_warmup_waits_for_the_device_before_the_next_copy(mocker):
    order = []
    mocker.patch(
        "torch_tweak.torch.task.profiling.profiling.synchronize",
        side_effect=lambda: order.append("sync"),
    )

    class RecordingSample:
        def __deepcopy__(self, _memo):
            order.append("copy")
            return RecordingSample()

    class OneMeasurement(MeasuringStrategy):
        def do_measurement(self, batch_size, _model, _sample, **_kwargs):
            order.append("measure")
            return [new_event(batch_size, 5_000_000)]

    profile_config = ProfilingConfig(
        batch_sizes=[1],
        measuring_strategy=OneMeasurement(),
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1),
        warmup_iterations=2,
    )

    profile(
        lambda *_args, **_kwargs: order.append("model"),
        DataLoaderFactory([RecordingSample()], collate_fn=lambda batch: batch),
        profile_config,
    )

    assert order == ["copy", "model", "sync", "copy", "model", "sync", "copy", "measure"]


def test_profiling_without_warmup_measures_the_first_call():
    durations_ns = [100_000_000, 5_000_000, 5_000_000]
    profile_config = ProfilingConfig(
        batch_sizes=[1],
        measuring_strategy=ReturnedExecutionTime(),
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=3),
        warmup_iterations=0,
    )

    result = profile(lambda *_args, **_kwargs: durations_ns.pop(0), ToyTorchModel().samples(), profile_config)

    assert result.throughput_per_batch_size == {1: pytest.approx(27.27, abs=0.01)}


def test_negative_warmup_is_rejected():
    with pytest.raises(ValueError, match="warmup_iterations must not be negative, got -1"):
        ProfilingConfig(batch_sizes=[1], warmup_iterations=-1)


def test_out_of_memory_caused_by_a_device_failure_stops_profiling():
    model = ToyTorchModel()

    def fails(*_args, **_kwargs):
        raise torch.OutOfMemoryError("XPU out of memory") from RuntimeError(LEVEL_ZERO_OUT_OF_DEVICE_MEMORY)

    with pytest.raises(DeviceFailedError, match="UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"):
        profile(fails, model.samples(), ProfilingConfig(batch_sizes=[1]), model_name="toy", backend_details="eager")
