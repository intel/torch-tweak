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
The backend description names the operator and a hash of the code and defaults of the decomposition.
A backend selected before the registration is therefore not restored for the same shapes, and they tune again.
The hash does not cover captured values, globals, or the functions the decomposition calls.
A change there can restore a selection measured with the old decomposition.
The backend still converts that module with the current decomposition, because `reuse_ir` skips an IR that a decomposition changed, unless that decomposition is pure.

A decomposition whose result depends only on its arguments and its code can be registered with `pure=True`:

```python
register_decomposition(torch.ops.mylib.layer_norm.default, layer_norm, pure=True)
```

It captures no value, and the globals it reads and the functions it calls do not change.
`reuse_ir` then compiles an IR that it changed, in any process, as it does for an IR that no decomposition changed.
`OnlineTunedModule` builds OpenVINO with `reuse_ir`, so a restored selection compiles the published IR instead of converting the module again.
The description of such a backend names its decompositions `pure_decomposed`, so it publishes its own selections and does not restore one published without `pure=True`.
Every registered decomposition must be pure.
One that is not, for any operator, makes each backend convert every module that a decomposition changes.
When the backend builds, it checks the functions it holds again.
A value the hash does not identify, added to one of them, turns reuse off.
A decomposition registered after the backend was created does not change that backend.
`pure=True` needs a function.
A bound method, a classmethod, `functools.partial`, and a function that captures a value are rejected, because the hash misses the bound value.
A function wrapped by `functools.wraps`, such as one decorated with `torch.no_grad()`, is rejected too.
A subclass of a hashed type, such as `enum.IntEnum` or a `NamedTuple`, is rejected, because the hash does not identify the subclass.
The hash includes None, numbers, strings, bytes, slices, `torch.dtype`, `torch.device`, `torch.layout`, and `torch.memory_format`, and tuples of those.
A `set` or `frozenset` is rejected, because its iteration order is not in the hash.
A set literal of constants in the function body compiles to a `frozenset`, so `mode in {"sum", "mean"}` is rejected.
A set built at runtime, such as `{2, 3}` or `{*items, *more}`, is rejected too.
Write a tuple there.
A default or constant outside that list, such as a list or a tensor, hashes only its type.
`pure=True` rejects a function that contains one.
The conversion with `use_dynamo=False` keeps the operator.

## Next Steps

- Compare with the [Torch Inductor backend](torch_inductor_backend.md)
- API reference: [OpenVINO Backend](../../api/backends/openvino_backend.md)
