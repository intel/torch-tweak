<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# OpenVINO Backend Guide

The OpenVINO backend converts a PyTorch module to an OpenVINO model and runs it on an Intel CPU or GPU.

## Overview

- **Conversion**: `torch.export` by default, with a legacy trace path when export cannot capture the module
- **Devices**: `cpu` compiles for the OpenVINO CPU device, `xpu` compiles for the OpenVINO GPU that is the same physical device as the PyTorch XPU device
- **Compile hint**: `LATENCY` (default), `THROUGHPUT`, or `CUMULATIVE_THROUGHPUT`

## Quick Start

```python
from torch_tweak.torch.backend import OpenVINOBackend, OpenVINOBackendConfig
import torch_tweak.torch as tt

config = OpenVINOBackendConfig(use_dynamo=False, performance_hint="THROUGHPUT")
backend = OpenVINOBackend(config)

strategy = tt.OneBackendStrategy(backend=backend)
model = tt.TunableModule(model, "my-model", strategy=strategy)
tt.tune(model, input_data)
```

`OpenVINOBackend()` with no config uses `torch.export` and the `LATENCY` hint.

## XPU

On `xpu` the backend binds PyTorch tensors as OpenVINO GPU tensors.
Inputs and outputs stay in device memory and nothing is copied through the host.

This needs the Intel GPU driver to run OpenCL on Level Zero (LEO).

On Battlemage (Intel Arc B-series), LEO is off by default.
Start the process with `EnableLEO=1`:

```bash
EnableLEO=1 python my_pipeline.py
```

The driver reads the variable when the process first uses OpenCL, so setting it later has no effect.
Without LEO, building the backend on XPU raises `LevelZeroInteropError`.

On newer Intel GPUs (driver 26.35 or newer), the driver enables LEO by default and the variable is not needed.

## Configuration

```python
config = OpenVINOBackendConfig(
    use_dynamo=True,  # False selects the legacy trace conversion
    performance_hint="THROUGHPUT",
)
```

Use `use_dynamo=False` when `torch.export` cannot capture the module.

The backend moves the module to CPU after conversion, since the compiled model holds its own copy of the weights.
`offload_module=False` leaves the module on its device, for a framework that keeps calling it.
The weights then exist twice on the device: in the module and in the compiled model.

The flag controls only the backend build.
`TunableModule` replaces the module's forward, so after tuning it still moves the module to `config.device_after_tuning`.

`reuse_ir=True` compiles the IR already in the build directory instead of converting the module.
The IR holds the weights, so the caller keys that directory by the weights and the shapes, as `OnlineTunedModule` does.

On XPU, the backend keeps the compiled model in `openvino_compiled` next to the IR directory, and a later activation or process loads it instead of compiling the IR again.
On an Arc B70, the SDXL UNet compiles in 4.9 s and loads in 1.6 s.
The compiled model takes up to as much disk as the IR, 4.9 GB for that UNet.
A new IR replaces it, and a checkpoint leaves it out, since it fits only the device that compiled it.
On CPU, loading takes as long as compiling: 1.06 s and 1.05 s for the SD1.5 UNet on a Xeon w9-3575X.
`cache_compiled=True` keeps the compiled model on CPU too, and `cache_compiled=False` keeps it on neither device.
The backend does not offer the OpenVINO cache mode that leaves the weights out of the compiled model.
On an Arc B580, the SD1.5 UNet loads from such a cache in 2.8 to 5.1 s and compiles in 2.8 to 3.5 s, so `cache_compiled=False` saves the same disk at no extra cost.

## Custom Operators

OVC has no conversion rule for a custom operator, so a module that calls one fails to convert.
`register_decomposition` replaces the operator with PyTorch operators that OVC converts:

```python
import torch

from torch_tweak.torch.backend.openvino import register_decomposition


def layer_norm(input, weight=None, bias=None, eps=1e-5):
    return torch.nn.functional.layer_norm(input, [input.shape[-1]], weight, bias, eps)


register_decomposition(torch.ops.mylib.layer_norm.default, layer_norm)
```

The decomposition receives keyword-only arguments by name and the others positionally, in the order of the operator schema.
A keyword-only argument whose value equals its default is left out.
So is a positional argument whose value equals its default, when the same holds for every positional argument after it.
The decomposition therefore repeats the operator signature with its names and defaults.
Each `OpenVINOBackend` created after the registration applies it.
Register before creating a strategy or an `OnlineTunedModule`, because they create their backends up front.
The backend description names the operator, the version of the decomposition, and a hash of its code, constants, and defaults.
A backend selected with another version or hash is therefore not restored for the same shapes, and they tune again.
`reuse_ir` compiles an IR that a decomposition of the same version and hash changed, in any process.
`OnlineTunedModule` builds OpenVINO with `reuse_ir`, so a restored selection loads the published compiled model, or compiles the published IR, instead of converting the module again.

The version is `initialversion` unless you pass another one:

```python
register_decomposition(torch.ops.mylib.layer_norm.default, layer_norm, version="2")
```

The version holds letters, digits, `.`, `_`, `+`, and `-`.
The hash covers the defaults and constants that are None, numbers, strings, bytes, slices, `torch.dtype`, `torch.device`, `torch.layout`, and `torch.memory_format`, and tuples, lists, sets, and dicts of those.
It does not cover captured values, globals, the functions the decomposition calls, or a default of another type, such as a tensor.
A callable that is not a Python function, such as a builtin, a `functools.partial`, or an object with `__call__`, hashes only its type.
Change the version when one of those changes the result.
Otherwise a later process restores the selection and compiles the IR converted with the old decomposition.
A backend created earlier keeps the old version, and it publishes what it converts under that version.
So change what the decomposition reads before creating the strategy or the `OnlineTunedModule` that uses it.
Change the version together with the code too, so the description says which version the backend runs.
The conversion with `use_dynamo=False` keeps the operator.

## Next Steps

- Compare with the [Torch Inductor backend](torch_inductor_backend.md)
- API reference: [OpenVINO Backend](../../api/backends/openvino_backend.md)
