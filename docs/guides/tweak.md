<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Tweak Guide

`tweak` is the main entry point of Torch Tweak.
It picks the depth at which a model is cut into tuned modules.
It tunes the model at every depth from `min_depth` to `max_depth` and keeps the fastest one.

A shallow cut gives a backend one large graph.
A deep cut tunes many small modules separately, and each wrapped call adds overhead.
The best depth depends on the model, the backends, and the inputs, so `tweak` measures it.
`max_depth` is 2 by default. Pass a larger `max_depth` to search deeper.

When you know the depth, `inspect`, `wrap`, and `tune` tune that one cut.
Tuning one cut takes less time than `tweak`, see the [Tuning guide](tuning.md).

## Basic Usage

```python
import torch_tweak.torch as tt

result = tt.tweak(model, input_data)
print(result)

model = result.obj
tt.save(model, "tuned_model.tt")
```

Use `result.obj` after tuning.
It is a `TunableModule` wrapper when the whole model wins, and `model` itself otherwise.
When the whole model wins, `model` runs the tuned backends too, but `tt.save(model)` stores no tuning.

`print(result)` shows the latency of every depth, the speedup over the untuned model, and the selected depth.
Every parameter after `dataset` is keyword-only.

## How It Works

1. One inspection finds the executed modules and their depth, as in [Inspect](inspect.md).
2. Every depth gives a cut. A cut equal to the previous one is skipped.
3. The untuned model is measured as the baseline. It is measured again after the last depth, and the lower latency counts, so a device that is still clocking up does not favor tuning.
4. For every cut, the modules are wrapped, tuned, and the whole model is measured on `dataset`.
   The wrappers are then detached, so the next depth starts from the original model.
5. Only depths faster than the baseline by more than `tie_tolerance` (3% by default) are candidates.
   The candidate with the lowest sum of median latencies over all samples wins.
   A shallower candidate wins when it is within `tie_tolerance` of the fastest one.
   When there is no candidate, the model is left untuned and `best_depth` is None.

A module that appears in several cuts is tuned once.
For example, a leaf module such as `head` is in every cut below its own depth.

Weights stay on the device during the search.
Only the winning modules are offloaded at the end, as `tune` does.

Without `strategy`, `tweak` uses `tt.default_strategy(device)` without the search for the maximum batch size.
It measures every backend that runs on the device and keeps the fastest one for every module.
On XPU these are XPU graph, Torch Inductor, OpenVINO, and eager. On CPU these are Torch Inductor, OpenVINO, and eager.
TorchAO is left out because quantization changes the results.

The search for the maximum batch size is off by default.
That search runs for every module at every depth and probes batch sizes far above `batch_sizes`.
A strategy you pass searches the maximum batch size unless you turn the search off:

```python
from torch_tweak.torch.backend import OpenVINOBackend, TorchEagerBackend

strategy = tt.HighestThroughputStrategy(backends=[OpenVINOBackend(), TorchEagerBackend()])
result = tt.tweak(model, input_data, strategy=strategy.enable_find_max_batch_size(False))
```

## Inputs

`dataset` and `batch_sizes` are used for tuning and for measurement.
The batches are drawn once and kept in memory during the search, so every depth is measured on the same batches.
`print(result)` also shows the fastest depth for every sample, or `untuned` when the untuned model is faster.
When different inputs prefer different depths, run `tweak` separately for each group of inputs on a fresh copy of the model, and save each result to its own checkpoint.
`tweak` on a model it already tuned wraps the tuned modules again.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `min_depth` | 0 | Shallowest depth to try |
| `max_depth` | 2 | Deepest depth to try |
| `min_execution_percentage` | None | Modules below this fraction (0 to 1) of inspected time are not wrapped |
| `measure_iterations` | 10 | Timed runs per sample at every depth |
| `tie_tolerance` | 0.03 | Relative latency difference treated as a tie |
| `time_budget` | None | Seconds from the call after which no new depth is started |
| `dry_run` | False | Only report the modules of each cut |

A depth that fails is reported in `result.depths` and skipped.
A module that fails to tune runs its original forward and is not installed.
A depth where every module fails to tune is skipped.
When the winning depth fails to install, it is reported in `result.depths`, and the next best depth is installed.
A failure of the XPU runtime, such as `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`, raises `DeviceFailedError` and stops `tweak`.
The next work on that device can hang, so start a new process.

## Cost

Every depth runs a full tuning pass for its new modules.
Measurement runs every batch `warmup_iterations + measure_iterations` times at every depth, and twice more for the baseline.
`max_num_batches_per_batch_size` limits the number of batches.
Start with `dry_run=True` to see how many modules each depth wraps.

`time_budget` limits the search.
Depths run from the shallowest, and the depth in progress always finishes.
Depths not started are reported in `result.depths` with the error `time budget used up`.
