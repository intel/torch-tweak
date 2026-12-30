<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0

NOTE: This file has been modified by Intel Corporation.
-->

# Tuning Guide

You choose which modules to tune, which strategy to use, and which backends to try.
To let Torch Tweak choose the modules, use [`tweak`](tweak.md).

## Overview

Tuning follows a four-step workflow:

1. **Inspect**: Analyze your model or pipeline to identify tuneable modules
2. **Wrap**: Wrap selected modules for tuning
3. **Tune**: Execute the tuning process across different backends
4. **Persist**: Save and load tuned models for later deployment

Tuning provides:

- **Control**: Explicitly choose which modules to tune, pick strategies and backends, and mix different technologies
- **Performance**: Benchmark and select optimal configurations
- **Speed**: Save the tuned model to a deployable artifact to be loaded on the production environment
- **Reproducibility**: Deterministic tuning results

## Quick Start

Here's a complete example using Stable Diffusion:

```python
import torch_tweak.torch as tt
from diffusers import DiffusionPipeline

# Initialize pipeline
pipe = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-3-medium-diffusers")
pipe.to("xpu")

# Prepare input data
input_data = [{"prompt": "A beautiful landscape with mountains and a lake"}]

# Step 1: Inspect pipeline to discover modules
modules_info = tt.inspect(pipe, input_data)

# Display discovered modules
modules_info.describe()

# Step 2: Wrap modules for tuning
modules = modules_info.get_modules()
pipe = tt.wrap(pipe, modules)

# Step 3: Tune the pipeline
tt.tune(pipe, input_data)

# Step 4: Save the tuned pipeline
tt.save(pipe, "tuned_pipe.tt")

# Use the tuned pipeline
images = pipe(["A beautiful landscape with mountains and a lake"])
```

## Detailed Workflow

### 1. Inspection Phase

The `inspect` function analyzes your model or pipeline to identify PyTorch modules that can be tuned. For a detailed guide on inspection, see the [Inspect Guide](inspect.md).

### 2. Wrapping Phase

Given the list of modules from the previous step, you can wrap them for tuning. Under the hood, each `torch.nn.Module` is wrapped (imagine a proxy object) with Torch Tweak `Module` which intercepts all `forward` calls to get data, tune the module and serve the tuned version.

The following line shows how to wrap modules.

```python
model = tt.wrap(model, modules)
```

You can also specify tuning strategies during wrapping:

```python
import torch_tweak.torch as tt

strategy = tt.OneBackendStrategy(backend=tt.backend.TorchInductorBackend())
model = tt.wrap(model, modules, strategy=strategy)
```

If you would like to have more control over picking the modules, you can manually wrap `torch.nn.Module`. When wrapping, you can specify a strategy for each module separately; i.e., you can combine different strategies backends into one model.

```python
pipe = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-3-medium-diffusers")
pipe.to("xpu")

pipe.unet = tt.TunableModule(pipe.unet, strategy=strategy_for_unet)
pipe.transformer = tt.TunableModule(pipe.transformer, strategy=strategy_for_transformer)
```


### 3. Tuning Phase

The `tune` function executes the actual tuning:

```python
tt.tune(
    func=model,  # The wrapped callable module or pipeline to tune
    dataset=input_data,  # Dataset to use for tuning (list, Dataset, DataLoaderFactory, or Tensor)
    batch_sizes=[1, 4, 8],  # Optional: Multiple batch sizes. Defaults to [1, 2]
    max_num_batches_per_batch_size=10,  # Max batches per size. Defaults to None (all)
    device="xpu",  # Device for tuning. Defaults to "auto"
    dry_run=False,  # Set True to test without tuning
    disable_external_logging=False,  # Disable third-party logs
    clear_cache=False,  # Clear Torch Tweak cache before tuning
)
```

#### Tuning Parameters

- **func**: The wrapped callable (model or pipeline)
- **dataset**: Dataset for tuning. It can be a list of samples, `torch.utils.data.Dataset`, `DataLoaderFactory`,  `Tensor` or sequence of tensors, dictionaries, strings
- **batch_sizes**: List of batch sizes to tune against. If not specified, values [1, 2] will be used
- **max_num_batches_per_batch_size**: Maximum number of batches per batch size. If None, all batches will be used
- **device**: Device to use for tuning. Defaults to "auto", which you can override with `TORCH_TWEAK_DEVICE`.
  "auto" selects "xpu:0" when PyTorch has XPU support or the system has an Intel GPU, and "cpu" otherwise.
  When "auto" selects "xpu:0" and XPU is not available, `tune` raises an error. Pass "cpu" to tune on CPU anyway.
- **dry_run**: If True, performs a dry run without actual tuning
- **disable_external_logging**: Disable logging from external libraries
- **clear_cache**: Clear Torch Tweak cache before tuning

Tuning time depends on the tuned modules' size, used strategy, and number of backends. Modules are tuned one by one. If a strategy has many backends to pick from, it takes the one that fulfills specific strategy criteria. Each backend is validated against returning proper numeric results (check against NANs and infinity), output shapes, and the outputs of the original module.

Note: If you specify a batch size that is not a power of 2, it will be used to gather samples but the actual search for the highest throughput will round it up to the nearest power of 2.

#### Weights After Tuning

A tuned module serves the weights it had when it was tuned.
OpenVINO compiles its own copy of them.
An XPU graph replays the tensors it captured, so it does not see a parameter replaced after tuning.
Both also keep the `forward` they were built on, so they do not see a later change of an attribute that `forward` reads, such as the FreeU factors of a diffusers UNet.
When no selected backend needs the original module, the module moves to `config.device_after_tuning`, which is `meta` by default.
A `load_state_dict` into a module on `meta` changes nothing and raises no error.
A module loaded from a checkpoint serves the weights saved in it, and an OpenVINO IR saved in it keeps the `forward` it was converted from.

Load the weights and adapters such as LoRA, and set such attributes, before `tune` or `tweak`.
Tune again after any later change to them.
`OnlineTunedModule` follows these changes when its owner calls `reset()`, see [Tuning on the First Call](#tuning-on-the-first-call).

### 4. Persistence Phase

Once tuned, you can save your model for later use. This is crucial for production deployments to avoid re-tuning every time:

```python
# Save the tuned model/pipeline
tt.save(pipe, "tuned_model.tt")
```

The tuned artifact will be saved in the `checkpoints` folder. The `save` function creates several files:

- `tuned_model.tt`: The compressed checkpoint containing tuned and original weights
- `tuned_model_sha256_sums.txt`: SHA256 hashes for verification

To do inference, you can load the tuned model/pipeline:

```python
# Note: Initializing the original object is required before loading
pipe = DiffusionPipeline.from_pretrained(...)
pipe = tt.load(pipe, "tuned_model.tt")
# pipe is ready for use
```

## Custom Inference Functions

For complex pipelines, you can provide a custom inference function:

```python
def custom_inference(prompt, num_steps=50):
    """Function forces width, height and number of steps."""
    return pipe(
        prompt=prompt,
        num_inference_steps=num_steps,
        height=1024,
        width=1024,
    )


modules_info = tt.inspect(pipe, input_data, inference_function=custom_inference)
```

## Configuration Options

Torch Tweak has configuration for the tuning process, and each backend has its configuration.

### Global Configuration

You can configure Torch Tweak globally:

```python
from torch_tweak.torch import config

# Set cache directory
config.cache_dir = "/path/to/cache"

# Set minimum samples for tuning
config.min_num_samples = 5

# Set maximum stored samples per graph
config.max_num_samples_stored = 100

# Device to move model after tuning
config.device_after_tuning = "xpu"

# Enable/disable strict mode for input validation
config.strict_mode = True

# Enable HuggingFace integrations
config.enable_hf_integrations = True
```

### Backend-Specific Configuration

Each backend has its own corresponding configuration:

```python
from torch_tweak.torch.backend import TorchInductorBackendConfig, TorchInductorBackend

config = TorchInductorBackendConfig(mode="default")
backend = TorchInductorBackend(config)
```

See backend-specific documentation:

- [Torch-Inductor Backend](backends/torch_inductor_backend.md)
- [TorchAO Backend](backends/torchao_backend.md)

## Tuning on the First Call

`OnlineTunedModule` serves a module that a framework owns and keeps calling, such as the diffusion model in ComfyUI.
It has no separate tuning step.
The first call with new input shapes runs the module, then tunes those shapes.
Later calls with the same shapes run the selected backend.

```python
import torch
from torch import nn

import torch_tweak.torch as tt

model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8)).eval().to("xpu")
module = tt.OnlineTunedModule(model, name="mlp")
with torch.no_grad():
    module(torch.randn(4, 32, device="xpu"))  # runs the model, then tunes shape [4, 32]
    module(torch.randn(4, 32, device="xpu"))  # runs the selected backend
```

`OnlineTunedModule` tunes with `HighestThroughputStrategy` by default.
Another backend beats eager only when it is at least `min_speedup` (default 1.01) times faster.
Pass `min_speedup=1.04` to require 4% over eager, or pass a custom `strategy` instead.

A server often runs one call on dummy inputs at startup, to warm up or to profile memory.
Run it inside `untuned()`, so shapes that no request repeats are not tuned:

```python
with torch.no_grad():
    with module.untuned():
        module(torch.randn(1, 32, device="xpu"))  # runs the model, does not tune shape [1, 32]
    module(torch.randn(1, 32, device="xpu"))  # runs the model, then tunes shape [1, 32]
```

Inside the block, a call with shapes that are not tuned yet runs the model and nothing else.
It does not copy the inputs, does not tune, and does not drop the tuned shapes of a weight change.
A call with shapes that are already tuned checks the weights as outside the block: on a change it drops every shape and runs the model without tuning, otherwise it runs their backend.
A weight change is therefore found on the next call outside the block, or by the next tuned-shape call inside it.
Blocks nest, and a block covers one `OnlineTunedModule`.

The backends of up to `max_active_shapes` shapes (default 4) stay active, and the least recently used shape is deactivated first.
Alternating between active shapes does not activate their backends again.
Each active XPU graph keeps its own memory pool. Lower `max_active_shapes` when the rest of the pipeline runs out of device memory, or when the log shows "Lower max_active_shapes".
Backends that hold their own copy of the weights, such as OpenVINO, are also limited by `max_active_weight_copies` (default 1).
With the default strategy, once that many shapes have selected such a backend, a new shape chooses among the other backends, so this limit never deactivates one copy to activate another.
A shape holds its place in the limit while recent calls use it.
Calls inside `untuned()` count toward the call window and keep the place of a shape with a backend.
A new shape can reclaim the place of a shape that no call used for `weight_copy_idle_calls` calls (default 10) and `weight_copy_idle_seconds` seconds (default 5 minutes).
A new shape drops the backend of that shape only when the new shape selects a weight-copy backend; otherwise the old shape keeps its backend and its place.
A shape whose backend stays active after a failed deactivation also keeps its place.
With `tune_on_call=True`, a shape that chose another backend because the limit was reached also reclaims a place and tunes again when a call meets it and a place frees.
That call pays for a full tune before it returns.
When that tune fails, the shape keeps its backend and does not tune again until `reset`.
With `tune_on_call=False`, a shape keeps the backend it tuned with until `reset` or until another shape reclaims its place.
After another shape reclaims its place, its next call makes it pending again.
A call with the reclaimable shape before its place is reclaimed keeps its place.
With a strategy you pass, a shape past the limit deactivates the copy of another shape to activate its own, which compiles it again, and the log says so the first time.
Raise the limit when the device has room for more copies of the weights, and lower it when the log shows "or max_active_weight_copies".
A new shape deactivates every backend before it tunes or restores, so the memory of other shapes does not decide which backend wins.
A backend that fails to activate next to other active backends deactivates them and activates once more, unless one of them stays active.
A backend that fails alone drops its shape.
A call that raises `torch.OutOfMemoryError` next to other active backends, in a backend or in the module, deactivates them and runs once more, unless one of them stays active.
A `forward` that changes the module state or its inputs repeats the changes made before the error.
A deactivated shape activates its backend again on its next call, which can record or compile it again.
`forward` must not replace a parameter or buffer, since an active graph of another shape keeps reading the replaced one.
Each new non-tensor value tunes apart, so pass a value that changes on every call as a tensor.
The backends run under `torch.no_grad`, so use `OnlineTunedModule` for inference.
The module stays on its device and keeps its `forward`.
All its parameters and buffers must already be on the device.
A backend serves the weights it was built on.
Every call compares the address and the autograd version counter of every parameter of the last build with the values it recorded, and drops the affected tuned shapes after one changes.
A change a backend makes while building or activating keeps that shape and drops every other tuned shape.
It reads two values per parameter, about 0.2 ms for 2000 parameters.
This finds an in-place write through the tensor API, such as `weight.add_(...)`, including under `torch.no_grad` and through a view, and a parameter that moved or was replaced and freed.
Call `mark_dirty(reason)` or `reset()` for what the check cannot see: an in-place write through `.data`, a write to an inference tensor inside `inference_mode`, a parameter that was added, a change to a buffer that is part of the weights, an attribute that `forward` reads, such as a scale or a mode, or a replaced parameter that the owner still references.
`track_weights=False` turns off the per-parameter check; the backends keep the weights they were built on, so call `mark_dirty` when a change must reach them.
A module that changes its parameters on every call, such as test-time adaptation, can turn it off.
A `revision` callable is still read.

Pass `revision` when the code that changes the weights cannot reach the `OnlineTunedModule`.
It is a zero-argument callable that returns an integer counter the caller owns:

```python
online = OnlineTunedModule(model, "model", revision=lambda: engine.revision)

# Elsewhere, in code that does not import Torch Tweak:
engine.revision += 1
```

A different value drops every tuned shape, like `mark_dirty()`.
The counter is read on each checked call, and `reset()` records its current value.
The first value is read on the first checked call.
Bump the counter after the change is complete, and keep the callback cheap, thread-safe, and non-raising.
Use one counter per model, so an update to another model does not drop these shapes.

A failure of the XPU runtime, such as `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`, raises `DeviceFailedError` from the call.
The next work on that device can hang, so a server restarts the worker instead of serving the next request.
An ordinary `torch.OutOfMemoryError` from the allocator is not such a failure.

Each instance tunes in a private directory under `<cache dir>/<name>/`, which `reset()` and the end of the process remove.
The selected backend is then published once to `<cache dir>/<name>/<model key>/<digest>/`.
The model key covers every weight value the owner supplies, `repr(module)`, and the library and hardware versions.
A value a backend changes while building or activating it is not in the key; the correctness check below covers a restore built on other values.
It also covers, in every submodule, the training mode, the buffers that `state_dict()` leaves out, and the attributes that hold a number, a string, an enum, a dtype, a tensor, a NumPy array, or a list, tuple, or dict of those.
It also covers the config of a diffusers or transformers model, such as `center_input_sample` or `output_attentions`, without the directory the weights came from.
It takes them as they are after the first call with each new shape, so a scale that `forward` calibrates on that call counts too.
Any other value, such as a callable, a path, or a set, counts as one placeholder.
The digest covers the shapes, the device type, the strategy description and the descriptions of the candidate backends this process can run.
A process that cannot run a candidate, such as OpenVINO on XPU without LEO, publishes and restores under another digest.
With the default strategy, the candidates of a shape also depend on the weight copies the earlier shapes selected, so a process that meets the shapes in another order tunes them again.
A later process with the same model key and digest builds that backend without tuning.
It compares that backend with the module output of the first call with each shape.
On a mismatch it removes the published backend and tunes again.
A change in a placeholder value is caught only when it changes that output.
Give such a module another `name` when that value changes.
A module that gives another output for the same input is not compared, nor is one whose strategy has the correctness check disabled.
A call inside `untuned()` does not build the published backend. The next call outside the block does.
OpenVINO loads the compiled model published there, or compiles the published IR, instead of converting the module again.

Before it tunes and after it publishes, an instance removes the published selections under `<cache dir>` that were restored, inferred, or published longest ago, until they fit `TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES` bytes.
The limit is 64 GiB when the variable is unset, and `0` sets no limit.
A successful restore and an inference refresh that order, the inference at most once a minute.
The selection just published and newer ones stay even over the limit, and the instance then logs a warning.
A process keeps running a backend whose published selection another process removed.
A published file of 1 MiB or more is a hard link to the file of the process that published or restored it.
Removing such a selection would free no space, so eviction keeps it while those processes run.

### Tuning When the Process Is Idle

Tuning one shape can take minutes, and a server cannot hold a request that long.
With `tune_on_call=False`, the first call with new shapes runs the model, keeps one copy of its inputs, and returns.
`tune_pending()` restores or tunes the kept shapes later, on the calling thread:

```python
module = tt.OnlineTunedModule(model, name="mlp-idle", tune_on_call=False)
with torch.no_grad():
    module(torch.randn(4, 32, device="xpu"))  # runs the model, keeps shape [4, 32]
    module(torch.randn(4, 32, device="xpu"))  # runs the model
module.tune_pending()  # tunes shape [4, 32]
with torch.no_grad():
    module(torch.randn(4, 32, device="xpu"))  # runs the selected backend
```

Call `tune_pending()` when no request is waiting, for example after the request queue stayed empty for a few seconds.
Nothing interrupts a shape once it started, so a request that arrives meanwhile waits for it.
`max_shapes=1` tunes one shape and returns, so the server can look at its queue again.
`max_seconds` starts no new shape after that time. A started shape still finishes.
Neither limit counts the activations at the end, described below.
`pending_shapes` tells whether there is anything to tune.
`tune_pending()` must not run while another thread calls the module.

A call with a new shape in this mode does not tune or restore a published selection and does not fingerprint the weights for publishing.
It still runs the weight check: a changed weight or revision drops every tuned and pending shape.
Otherwise it does not deactivate a backend, except for the out-of-memory retry of the module call.
`tune_pending()` does all of that, so a shape published by another process also waits for it.
It works under the inference, grad, and autocast modes and on the stream of the first call of each shape, so the backend matches the calls that follow.
Only the stream of the module's device is recorded. An input on another device is read on the current stream of that device.
Other context of the call, such as a framework's own forward context, is the caller's to set around `tune_pending()`, and it must suit every shape of the module.
Each shape deactivates every backend before it tunes, as on the first call.
At the end, also after an error, the backends that were active before `tune_pending()` and those it tuned activate again as far as `max_active_shapes` and `max_active_weight_copies` allow.
The limits keep the shapes it tuned before those that were active, and the most recent first within each group.
An activation that fails there is logged and ends the activations. Each remaining shape activates on its next call.
An interrupt such as Ctrl+C skips these activations, and each backend activates on the next call of its shape.
`max_pending_shapes` (default 16) bounds the kept shapes, each one copy of its inputs on their device.
Further new shapes run the model and are not kept until a kept shape is tuned. This is logged once.
A shape whose inputs cannot be copied, or that no backend runs, runs the model from then on.
Any other error reaches the caller of `tune_pending()`, and its shape goes to the back of the queue.
Calls inside `untuned()` keep nothing, and `reset()` drops the kept shapes.

## Dry Run Mode

You can run tuning in dry-run mode. It records samples of data, detects batch and dynamic axes, and detects graphs of execution but does not call the actual backend to tune. This allows debugging if everything is working as expected.

The dry-run mode can be turned on with the `dry_run` argument. This example tunes a small MLP on Intel XPU and stops before any backend is built:

```python
import torch
from torch import nn

import torch_tweak.torch as tt

model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8)).eval()
module = tt.TunableModule(model, name="mlp")
sample = torch.randn(32)
tt.tune(module, sample, batch_sizes=[1, 4], device="xpu", dry_run=True)
```

Example output from that command, with the cache directory set to `/tmp/torch-tweak`:

```text
2026-10-01 06:19:51,358 - INFO - ════════════════════════════════════════════════════════════════
2026-10-01 06:19:51,358 - INFO - 🎯 Tuning module: `mlp` (all graphs)
2026-10-01 06:19:51,359 - INFO - ------------------------------------------------------------
2026-10-01 06:19:51,359 - INFO - 🚀 Tuning graph `0` for module `mlp` (DRY RUN):
2026-10-01 06:19:51,359 - INFO -   number of parameters: 1320
2026-10-01 06:19:51,359 - INFO -   number of layers: 3
2026-10-01 06:19:51,359 - INFO -   precisions: torch.float32
2026-10-01 06:19:51,359 - INFO -   graph_spec:
2026-10-01 06:19:51,359 - INFO -     input_spec:
 Tensors:
╒═══════════╤════════╤════════════════╤═════════════╤═════════════╤═══════════════╕
│ Locator   │ Name   │ Shape          │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════╪════════╪════════════════╪═════════════╪═════════════╪═══════════════╡
│ [0]       │ args_0 │ ['batch0', 32] │ [1, 32]     │ [4, 32]     │ torch.float32 │
╘═══════════╧════════╧════════════════╧═════════════╧═════════════╧═══════════════╛

2026-10-01 06:19:51,359 - INFO -     output_spec:
 Tensors:
╒═══════════╤═════════╤═══════════════╤═════════════╤═════════════╤═══════════════╕
│ Locator   │ Name    │ Shape         │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════╪═════════╪═══════════════╪═════════════╪═════════════╪═══════════════╡
│           │ outputs │ ['batch0', 8] │ [1, 8]      │ [4, 8]      │ torch.float32 │
╘═══════════╧═════════╧═══════════════╧═════════════╧═════════════╧═══════════════╛

2026-10-01 06:19:51,359 - INFO -   num samples: 1
2026-10-01 06:19:51,359 - INFO -   device: xpu:0
2026-10-01 06:19:51,359 - INFO -   cache_dir: /tmp/torch-tweak/mlp/0
2026-10-01 06:19:51,359 - INFO -   strategy:
2026-10-01 06:19:51,359 - INFO -     name: First Wins Strategy
2026-10-01 06:19:51,359 - INFO -     description: evaluate backends in order, return first working backend
2026-10-01 06:19:51,360 - INFO -     backends:
2026-10-01 06:19:51,360 - INFO -       XPUGraphBackend()
2026-10-01 06:19:51,360 - INFO -       TorchInductorBackend()
2026-10-01 06:19:51,360 - INFO -       OpenVINOBackend()
2026-10-01 06:19:51,360 - INFO -       TorchEagerBackend()
2026-10-01 06:19:51,360 - INFO - ✅ Tuning module: `mlp` (all graphs) completed.
```

## Next Steps

- Learn about [Inspect](inspect.md) for detailed module analysis
- Explore [Backend Configuration](backends/torch_inductor_backend.md)
- Review [Tune Strategies](tune_strategies/tune_strategies.md)
- See [Deployment Guide](deployment/deployment.md)
