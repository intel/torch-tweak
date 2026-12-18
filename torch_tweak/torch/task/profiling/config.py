# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Profiling configuration."""

from collections.abc import Generator
from dataclasses import dataclass

from torch_tweak.torch.config import (
    DEFAULT_PROFILING_WARMUP_ITERATIONS,
    DEFAULT_THROUGHPUT_BACKOFF_LIMIT,
    DEFAULT_THROUGHPUT_CUTOFF_THRESHOLD,
)
from torch_tweak.torch.task.profiling.measuring_stop_strategy import (
    MeasuringStopStrategy,
    NumStepsMeasuringStopStrategy,
)
from torch_tweak.torch.task.profiling.measuring_strategy import MeasuringStrategy, ModelExecutionTimeMeasuringStrategy
from torch_tweak.torch.task.profiling.profiling_stop_strategy import (
    ProfilingStopStrategy,
    ThroughputSaturatedProfilingStopStrategy,
)


@dataclass(kw_only=True)
class ProfilingConfig:
    """Configuration for profiling.

    Note: all profiling configuration strategies are deepcopied before use.

    Attributes:
        batch_sizes: List of batch sizes to profile.
        measuring_strategy: Strategy to measure the model. Default is ModelExecutionTimeMeasuringStrategy().
        measurement_stop_strategy: Strategy to stop collecting measurements. Default is NumStepsMeasuringStopStrategy(num_steps=10).
        profiling_stop_strategy: Strategy to stop profiling. Default is ThroughputSaturatedProfilingStopStrategy(throughput_cutoff_threshold=0.05).
        warmup_iterations: Untimed calls of the model before the measurements of every batch size.
            The measuring strategy does not see them. Default is 5.
    """

    batch_sizes: list[int] | Generator[int, None, None]

    batching: bool = True
    measuring_strategy: MeasuringStrategy | None = None
    measurement_stop_strategy: MeasuringStopStrategy | None = None
    profiling_stop_strategy: ProfilingStopStrategy | None = None
    warmup_iterations: int = DEFAULT_PROFILING_WARMUP_ITERATIONS

    def __post_init__(self):
        """Post-init."""
        if not self.batch_sizes:
            raise ValueError("batch_sizes must be provided")

        if self.warmup_iterations < 0:
            raise ValueError(f"warmup_iterations must not be negative, got {self.warmup_iterations}")

        if self.measuring_strategy is None:
            self.measuring_strategy = ModelExecutionTimeMeasuringStrategy()

        if self.measurement_stop_strategy is None:
            self.measurement_stop_strategy = NumStepsMeasuringStopStrategy(num_steps=10)

        if self.profiling_stop_strategy is None:
            self.profiling_stop_strategy = ThroughputSaturatedProfilingStopStrategy(
                throughput_cutoff_threshold=DEFAULT_THROUGHPUT_CUTOFF_THRESHOLD,
                throughput_backoff_limit=DEFAULT_THROUGHPUT_BACKOFF_LIMIT,
            )
