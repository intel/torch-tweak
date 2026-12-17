# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tune a model at several cut depths and keep the fastest one."""

import copy
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from logging import getLogger
from typing import Any

import torch

from torch_tweak.torch.config import DEFAULT_DEVICE
from torch_tweak.torch.dataloader import DataLoaderFactory, DatasetLike, samples_generator
from torch_tweak.torch.inspecting.inspecting import (
    DEFAULT_INSPECT_ITERATIONS,
    DEFAULT_WARMUP_ITERATIONS,
    modules_info_for,
    run_inspection,
)
from torch_tweak.torch.inspecting.module_info import ModuleInfo
from torch_tweak.torch.inspecting.module_inspector import ModuleInspector, cut_at
from torch_tweak.torch.inspecting.wrapping import wrap
from torch_tweak.torch.module.tunable_module import ModuleState, TunableModule
from torch_tweak.torch.module_registry import MODULE_REGISTRY
from torch_tweak.torch.tune_strategy import default_strategy
from torch_tweak.torch.tune_strategy.tune_strategy import TuneStrategy
from torch_tweak.torch.tuning import (
    record_and_tune_registered_modules,
    remove_cache_dir,
    validate_and_normalize_batch_sizes,
    validate_device,
)
from torch_tweak.torch.utils.xpu import is_device_failure, raise_if_device_failed, stop_on_device_failure, synchronize
from torch_tweak.utils.logging import libraries_logging, setup_logging
from torch_tweak.utils.trace import annotate

logger = getLogger(__name__)

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"

DEFAULT_MAX_DEPTH = 2
DEFAULT_MEASURE_ITERATIONS = 10
DEFAULT_TIE_TOLERANCE = 0.03
TIME_BUDGET_ERROR = "time budget used up"

SampleKey = tuple[int, int]
"""Batch size and the index of the batch among batches of that size."""


@dataclass
class DepthResult:
    """Outcome of tuning the model cut at one depth."""

    depth: int
    module_paths: list[str]
    latencies: dict[SampleKey, float] = field(default_factory=dict)
    error: str | None = None

    @property
    def total_latency(self) -> float:
        """Sum of median latencies over all samples in seconds, infinite when the depth failed."""
        if self.error is not None or not self.latencies:
            return math.inf
        return sum(self.latencies.values())


@dataclass
class TweakResult:
    """Outcome of `tweak`."""

    obj: Any
    """The object to call for inference and to pass to `save`. It is a `TunableModule` when the root module won."""
    best_depth: int | None
    baseline: dict[SampleKey, float]
    """Median latency per sample in seconds before tuning."""
    depths: list[DepthResult]

    def best_depth_per_sample(self) -> dict[SampleKey, int | None]:
        """The fastest depth for each sample, ignoring the tie tolerance. None when the untuned model is faster."""
        measured = [result for result in self.depths if result.error is None and result.latencies]
        if not measured:
            return {}
        best = {key: min(measured, key=lambda result: result.latencies[key]) for key in measured[0].latencies}
        return {
            key: result.depth if result.latencies[key] < self.baseline[key] else None for key, result in best.items()
        }

    def __str__(self) -> str:
        """The latency of every depth and the winner, as a table."""
        lines = ["Tweak Summary:", "=" * 80]
        lines.append(f"{'Depth':>6}  {'# modules':>10}  {'Total latency (ms)':>20}  {'Speedup':>8}  {'Status':<20}")
        lines.append("-" * 80)
        baseline_total = sum(self.baseline.values())
        if self.baseline:
            lines.append(f"{'eager':>6}  {'-':>10}  {baseline_total * 1e3:>20.3f}  {1.0:>8.2f}  {'baseline':<20}")
        for result in self.depths:
            if result.error is not None:
                status, total, speedup = f"failed: {result.error}"[:40], "-", "-"
            elif not result.latencies:
                status, total, speedup = "not measured", "-", "-"
            else:
                status = "selected" if result.depth == self.best_depth else ""
                total = f"{result.total_latency * 1e3:.3f}"
                speedup = f"{baseline_total / result.total_latency:.2f}" if baseline_total else "-"
            lines.append(f"{result.depth:>6}  {len(result.module_paths):>10}  {total:>20}  {speedup:>8}  {status:<20}")
        lines.append("-" * 80)
        for (batch_size, index), depth in self.best_depth_per_sample().items():
            fastest = "untuned" if depth is None else f"depth {depth}"
            lines.append(f"Fastest for batch size {batch_size}, batch {index}: {fastest}")
        lines.append("=" * 80)
        return "\n".join(line.rstrip() for line in lines)


@annotate(domain="Torch Tweak")
def tweak(
    obj: Callable | torch.nn.Module,
    dataset: DatasetLike | DataLoaderFactory | torch.Tensor,
    *,
    inference_function: Callable | None = None,
    strategy: TuneStrategy | None = None,
    min_depth: int = 0,
    max_depth: int = DEFAULT_MAX_DEPTH,
    batch_sizes: list[int] | None = None,
    max_num_batches_per_batch_size: int | None = None,
    device: str | torch.device = DEFAULT_DEVICE,
    min_execution_percentage: float | None = None,
    inspect_iterations: int = DEFAULT_INSPECT_ITERATIONS,
    measure_iterations: int = DEFAULT_MEASURE_ITERATIONS,
    warmup_iterations: int = DEFAULT_WARMUP_ITERATIONS,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
    time_budget: float | None = None,
    dry_run: bool = False,
    disable_external_logging: bool = False,
    clear_cache: bool = False,
) -> TweakResult:
    """Tune `obj` cut at every depth from `min_depth` to `max_depth` and keep the fastest cut.

    Depth is defined as in `inspect`. Each distinct cut is wrapped, tuned, and measured end to end
    on `dataset`. A module tuned at one depth is reused at deeper depths where it appears again.
    The untuned model is measured before and after the search, and the lower latency is the baseline.
    The second measurement is skipped when no depth was measured.
    Only depths faster than the untuned model by more than `tie_tolerance` are candidates. The winner has the
    lowest sum of median latencies over all samples. A shallower candidate wins when it is within `tie_tolerance`
    of the fastest one. The model is left untuned when there is no candidate.

    This is the main entry point. `inspect`, `wrap`, and `tune` tune one cut at a chosen depth and take less time.

    Args:
        obj: Model or pipeline to tune.
        dataset: Samples for inspection, tuning, and measurement.
        inference_function: Function that runs inference on `obj`, `obj` is called by default.
        strategy: Strategy for every wrapped module. When None, `default_strategy(device)` without the search
            for the maximum batch size is used: every backend for the device is measured and the fastest wins.
            A given strategy searches the maximum batch size unless `enable_find_max_batch_size(False)` was called.
        min_depth: Shallowest depth to try.
        max_depth: Deepest depth to try.
        batch_sizes: Batch sizes for tuning and measurement.
        max_num_batches_per_batch_size: Maximum number of batches per batch size.
        device: Device to tune on. "auto" selects xpu:0 when PyTorch has XPU support or the system has an Intel GPU,
            and cpu otherwise.
        min_execution_percentage: Modules below this fraction, from 0 to 1, of inspected execution time are
            not wrapped.
        inspect_iterations: Number of inference runs during inspection.
        measure_iterations: Number of timed runs per sample at every depth.
        warmup_iterations: Number of untimed runs before inspection and before every measurement.
        tie_tolerance: Relative latency difference treated as a tie.
        time_budget: Seconds from the call after which no new depth is started. The depth in progress finishes.
        dry_run: If True, only report the modules of each cut.
        disable_external_logging: If True, libraries logging will be suppressed.
        clear_cache: If True, the cache will be cleared before tuning.

    Returns:
        The result. Use `result.obj` for inference and for `save`: when the whole model wins, `result.obj` is a
        `TunableModule` around `obj`, and saving `obj` stores no tuning. `print(result)` shows the latency of every
        depth.

    Raises:
        ValueError: When `min_depth` is negative or above `max_depth`, `measure_iterations` is below 1,
            or `tie_tolerance` is negative.
        DeviceFailedError: When the XPU runtime fails. The next work on the device can hang the process.
    """
    start = time.monotonic()
    setup_logging(format_string=LOG_FORMAT)
    _validate_search(min_depth, max_depth, measure_iterations, tie_tolerance)
    if clear_cache:
        remove_cache_dir()

    func = obj if inference_function is None else inference_function
    batch_sizes = validate_and_normalize_batch_sizes(batch_sizes)
    device = validate_device(device)
    if strategy is None:
        # Searching the maximum batch size of every small module at every depth costs more than the tuning
        # itself, and batch sizes far above `batch_sizes` can hang the device.
        strategy = default_strategy(device).enable_find_max_batch_size(False)

    with libraries_logging(disable_external_logging), stop_on_device_failure():
        inspector, total_execution_time = run_inspection(
            obj, dataset, inference_function, inspect_iterations, warmup_iterations, max_depth
        )
        cuts = _distinct_cuts(
            inspector, min_depth, max_depth, total_execution_time, inspect_iterations, min_execution_percentage
        )
        for depth, modules in cuts:
            logger.info("Depth %d cuts the model into %d modules: %s", depth, len(modules), _paths(modules))
        if not cuts:
            logger.warning(
                "No executed module at depths %d to %d passes min_execution_percentage=%s. The model is left untuned.",
                min_depth,
                max_depth,
                min_execution_percentage,
            )
            return TweakResult(obj, None, {}, [])
        if dry_run:
            return TweakResult(obj, None, {}, [DepthResult(depth, _paths(modules)) for depth, modules in cuts])

        # Every depth is tuned and measured on the same batches, even when `dataset` shuffles or draws random samples.
        # Every call gets a copy, because a call can change its arguments in place, as a KV cache does.
        samples = _keyed_samples(dataset, batch_sizes, max_num_batches_per_batch_size)

        def measure() -> dict[SampleKey, float]:
            return _measure(func, samples, warmup_iterations, measure_iterations)

        logger.info("Measuring the model before tuning.")
        baseline = measure()

        tuned: dict[str, TunableModule] = {}

        def tune_depth(depth: int, modules: list[ModuleInfo]) -> DepthResult:
            return _tune_and_measure_depth(obj, func, depth, modules, tuned, strategy, measure, samples, device)

        try:
            results = _tune_every_depth(cuts, tune_depth, start, time_budget)
            if any(result.latencies for result in results):
                # The first measurement can run before the device reaches its full clock, which favors every depth.
                logger.info("Measuring the model before tuning again.")
                baseline = _faster(baseline, measure())
        finally:
            MODULE_REGISTRY.clear()
        return _install_best(obj, cuts, tuned, baseline, results, tie_tolerance)


def _validate_search(min_depth: int, max_depth: int, measure_iterations: int, tie_tolerance: float) -> None:
    if not 0 <= min_depth <= max_depth:
        raise ValueError(f"Expected 0 <= min_depth <= max_depth, got min_depth={min_depth}, max_depth={max_depth}")
    if measure_iterations < 1:
        raise ValueError(f"measure_iterations must be at least 1, got {measure_iterations}")
    if not tie_tolerance >= 0:
        raise ValueError(f"tie_tolerance must be non-negative, got {tie_tolerance}")


def _install_best(
    obj: Any,
    cuts: list[tuple[int, list[ModuleInfo]]],
    tuned: dict[str, TunableModule],
    baseline: dict[SampleKey, float],
    results: list[DepthResult],
    tie_tolerance: float,
) -> TweakResult:
    """Install the best depth faster than `baseline` by more than `tie_tolerance`, otherwise leave `obj` untuned.

    A depth that fails to install gets an error, and the next best depth is installed.
    """
    if all(math.isinf(result.total_latency) for result in results):
        logger.warning("No depth was tuned successfully. The model is left untuned.")
        return TweakResult(obj, None, baseline, results)
    threshold = sum(baseline.values()) / (1 + tie_tolerance)
    while best := _pick_best([r for r in results if r.total_latency < threshold], tie_tolerance):
        logger.info("Selected depth %d.", best.depth)
        best_modules = next(modules for depth, modules in cuts if depth == best.depth)
        try:
            return TweakResult(_install(obj, best_modules, tuned), best.depth, baseline, results)
        except Exception as e:
            raise_if_device_failed(e)
            logger.exception("Depth %d failed to install.", best.depth)
            best.error = f"{type(e).__name__}: {e}"
    logger.warning("No depth is faster than the untuned model by more than tie_tolerance. The model is left untuned.")
    return TweakResult(obj, None, baseline, results)


def _distinct_cuts(
    inspector: ModuleInspector,
    min_depth: int,
    max_depth: int,
    total_execution_time: float,
    inspect_iterations: int,
    min_execution_percentage: float | None,
) -> list[tuple[int, list[ModuleInfo]]]:
    """Cuts from `min_depth` to `max_depth`. A cut equal to the previous one is skipped."""
    cuts: list[tuple[int, list[ModuleInfo]]] = []
    previous_cut: list[ModuleInfo] | None = None
    for depth in range(min_depth, max_depth + 1):
        cut = cut_at(inspector.modules, depth)
        if previous_cut is not None and _paths(cut) == _paths(previous_cut):
            # Every module of `cut` is a leaf, so deeper cuts are equal too.
            break
        previous_cut = cut
        selected = modules_info_for(cut, total_execution_time, inspect_iterations).get_modules(
            min_execution_percentage=min_execution_percentage
        )
        if selected and (not cuts or set(_paths(selected)) != set(_paths(cuts[-1][1]))):
            cuts.append((depth, selected))
    return cuts


def _tune_every_depth(
    cuts: list[tuple[int, list[ModuleInfo]]],
    tune_depth: Callable[[int, list[ModuleInfo]], DepthResult],
    start: float,
    time_budget: float | None,
) -> list[DepthResult]:
    """Tune every cut from the shallowest. No cut is started after `time_budget` seconds from `start`."""
    results = []
    for depth, modules in cuts:
        if time_budget is not None and time.monotonic() - start > time_budget:
            logger.warning("Time budget of %ss is used up. Depth %d is not tuned.", time_budget, depth)
            results.append(DepthResult(depth, _paths(modules), error=TIME_BUDGET_ERROR))
            continue
        logger.info("Tuning the model cut at depth %d.", depth)
        results.append(tune_depth(depth, modules))
    return results


def _tune_and_measure_depth(
    obj: Any,
    func: Callable,
    depth: int,
    modules: list[ModuleInfo],
    tuned: dict[str, TunableModule],
    strategy: TuneStrategy,
    measure: Callable[[], dict[SampleKey, float]],
    samples: dict[SampleKey, tuple[list[Any], dict[str, Any]]],
    device: torch.device,
) -> DepthResult:
    """Tune the modules of one cut that are not in `tuned`, measure the model, and detach every wrapper.

    The model is left as it was before the call. Newly tuned wrappers are added to `tuned`.
    """
    result = DepthResult(depth, _paths(modules))
    new_modules = [m for m in modules if _path(m) not in tuned]
    reused_modules = [m for m in modules if _path(m) in tuned]
    installed: dict[str, TunableModule] = {}
    device_failed = False
    try:
        if new_modules:
            wrap(obj, new_modules, strategy=strategy)
            installed.update(zip(_paths(new_modules), MODULE_REGISTRY.modules.values(), strict=True))
            record_and_tune_registered_modules(
                func,
                ((batch_size, *_copy(sample)) for (batch_size, _), sample in samples.items()),
                device,
                dry_run=False,
                ignore_failing_modules=True,
                offload=False,
            )
            tuned.update(installed)
        for module_info in reused_modules:
            wrapper = tuned[_path(module_info)]
            _attach(module_info, wrapper)
            installed[_path(module_info)] = wrapper
            wrapper.activate()
        failed = [path for path, wrapper in installed.items() if wrapper.state != ModuleState.TUNED]
        if len(failed) == len(modules):
            result.error = "every module failed to tune"
            logger.warning("Depth %d: every module failed to tune.", depth)
            return result
        if failed:
            logger.warning("Depth %d: %d modules failed to tune and run eagerly: %s", depth, len(failed), failed)
        result.latencies = measure()
    except Exception as e:
        device_failed = is_device_failure(e)
        raise_if_device_failed(e)
        logger.exception("Depth %d failed.", depth)
        result.error = f"{type(e).__name__}: {e}"
    finally:
        attached = [(m, installed[_path(m)]) for m in modules if _path(m) in installed]
        try:
            if device_failed:
                _detach_all(attached)
            else:
                _detach_and_deactivate(attached)
        finally:
            for wrapper in installed.values():
                wrapper.cleanup()
    return result


def _keyed_samples(
    dataset: DatasetLike | DataLoaderFactory | torch.Tensor,
    batch_sizes: list[int],
    max_num_batches_per_batch_size: int | None,
) -> dict[SampleKey, tuple[list[Any], dict[str, Any]]]:
    """Every batch produced from `dataset`, as positional and keyword arguments."""
    samples: dict[SampleKey, tuple[list[Any], dict[str, Any]]] = {}
    batch_index: defaultdict[int, int] = defaultdict(int)
    for batch_size, args, kwargs in samples_generator(dataset, batch_sizes, max_num_batches_per_batch_size):
        samples[batch_size, batch_index[batch_size]] = (args, kwargs)
        batch_index[batch_size] += 1
    return samples


def _copy(sample: tuple[list[Any], dict[str, Any]]) -> tuple[list[Any], dict[str, Any]]:
    try:
        return copy.deepcopy(sample)
    except RuntimeError as e:
        # `Tensor.__deepcopy__` raises this error for a tensor with autograd history.
        if "(graph leaves) support the deepcopy protocol" not in str(e):
            raise
        raise RuntimeError(
            "Cannot copy a sample. A sample that is part of an autograd graph needs `x.detach()`."
        ) from e


def _measure(
    func: Callable,
    samples: dict[SampleKey, tuple[list[Any], dict[str, Any]]],
    warmup_iterations: int,
    iterations: int,
) -> dict[SampleKey, float]:
    """Median latency of `func` in seconds for every sample."""
    latencies: dict[SampleKey, float] = {}
    for key, sample in samples.items():
        times = []
        with torch.no_grad():
            for _ in range(warmup_iterations):
                args, kwargs = _copy(sample)
                func(*args, **kwargs)
            for _ in range(iterations):
                args, kwargs = _copy(sample)
                synchronize()
                start = time.perf_counter()
                func(*args, **kwargs)
                synchronize()
                times.append(time.perf_counter() - start)
        latencies[key] = statistics.median(times)
    return latencies


def _faster(first: dict[SampleKey, float], second: dict[SampleKey, float]) -> dict[SampleKey, float]:
    """The lower latency of every sample."""
    return {key: min(first[key], second[key]) for key in first}


def _pick_best(results: list[DepthResult], tie_tolerance: float) -> DepthResult | None:
    """The shallowest result within `tie_tolerance` of the fastest one."""
    fastest = min((result.total_latency for result in results), default=math.inf)
    if math.isinf(fastest):
        return None
    return next(result for result in results if result.total_latency <= fastest * (1 + tie_tolerance))


def _install(obj: Any, modules: list[ModuleInfo], tuned: dict[str, TunableModule]) -> Any:
    """Attach and activate the tuned wrappers of `modules`, then offload what they no longer need.

    Modules that failed to tune keep their original forward. When a wrapper fails to activate, every wrapper
    is detached and deactivated, and the error is raised. Nothing is offloaded before every wrapper is active.
    A failed offload is logged, and the wrapper stays installed.
    A failure of the XPU runtime raises `DeviceFailedError` with no further work on the device.
    """
    attached = [(m, tuned[_path(m)]) for m in modules if tuned[_path(m)].state == ModuleState.TUNED]
    try:
        for module_info, wrapper in attached:
            _attach(module_info, wrapper)
            MODULE_REGISTRY.register(wrapper.name, wrapper)
            wrapper.activate()
    except Exception as error:
        MODULE_REGISTRY.clear()
        if is_device_failure(error):
            _detach_all(attached)
            raise_if_device_failed(error)
        _detach_and_deactivate(attached)
        raise
    for _, wrapper in attached:
        try:
            wrapper.offload_after_tuning()
        except Exception as error:
            if is_device_failure(error):
                MODULE_REGISTRY.clear()
                _detach_all(attached)
                raise_if_device_failed(error)
            logger.exception("Offloading module %s failed. Its weights may stay on the device.", wrapper.name)
    return next((wrapper for module_info, wrapper in attached if module_info.parent is None), obj)


def _attach(module_info: ModuleInfo, wrapper: TunableModule) -> None:
    wrapper.attach_forward()
    if module_info.parent is not None:
        module_info.parent.set_wrapped(module_info.name, wrapper)


def _detach(module_info: ModuleInfo, wrapper: TunableModule) -> None:
    wrapper.detach_forward()
    if module_info.parent is not None:
        module_info.parent.set_wrapped(module_info.name, module_info.module)


def _detach_all(attached: list[tuple[ModuleInfo, TunableModule]]) -> None:
    for module_info, wrapper in attached:
        _detach(module_info, wrapper)


def _detach_and_deactivate(attached: list[tuple[ModuleInfo, TunableModule]]) -> None:
    """Detach every wrapper, then deactivate every backend, then move every module back to its device.

    A failing `deactivate` or device move leaves the model detached. Moves run after `deactivate` frees the backends,
    and also when `deactivate` fails, because a backend may have moved a module on activation.
    A failure of the XPU runtime in `deactivate` raises `DeviceFailedError` without moving any module.
    """
    _detach_all(attached)
    try:
        for _, wrapper in attached:
            wrapper.deactivate()
    except BaseException as error:
        raise_if_device_failed(error)
        _restore_devices(attached)
        raise
    _restore_devices(attached)


def _restore_devices(attached: list[tuple[ModuleInfo, TunableModule]]) -> None:
    for _, wrapper in attached:
        wrapper.restore_device()


def _path(module_info: ModuleInfo) -> str:
    return module_info.object_path or ""


def _paths(modules: list[ModuleInfo]) -> list[str]:
    return [_path(m) for m in modules]
