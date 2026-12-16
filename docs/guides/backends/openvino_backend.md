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

This needs OpenCL on Level Zero (LEO).

On Battlemage (Intel Arc B-series), LEO is off by default.
Start the process with `EnableLEO=1`:

```bash
EnableLEO=1 python my_pipeline.py
```

The variable counts only when it is set before the process first uses the GPU, through PyTorch XPU, OpenVINO, or OpenCL.
Setting it later, for example in `os.environ`, has no effect.

Torch Tweak checks whether LEO works, not the variable.
Newer Intel GPUs enable LEO by default and do not need the variable.

Without LEO, building the backend on XPU raises `LevelZeroInteropError` before it converts the module.
A strategy with several backends skips OpenVINO and logs that error once per process.
`OneBackendStrategy(OpenVINOBackend())` fails the tune.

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

On XPU, the backend keeps the compiled model in `openvino_compiled` next to the IR directory, so a later activation or a restarted process loads it instead of compiling the IR again.
That makes the first call after a restart faster, and the compiled model takes up to as much disk as the IR.
A new IR replaces it, and a checkpoint leaves it out, since it fits only the device that compiled it.
`cache_compiled` selects the devices that keep it: `CompiledCache.XPU`, the default, keeps it on an XPU only.
`CompiledCache.ALL` keeps it on a CPU too, and `CompiledCache.NONE` keeps it on neither device.
On a CPU, loading takes as long as compiling, so keeping it there is not worth the disk by default.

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
