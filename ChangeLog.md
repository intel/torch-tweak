<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Changelog

## 0.6.0rc1

<!-- Draft: curate these entries before merging; see RELEASE_STEPS.md. -->

**Features**:
- perf(tweak): try cut depths up to 2 by default (#179)
- feat(openvino): reuse a decomposed IR of the same version (#174)
- feat(module): run OnlineTunedModule calls without tuning (#188)
- feat(module): keep the backends of several shapes active (#189)
- feat(openvino): keep the compiled model next to the IR (#194)
- feat(module): limit the disk that published selections take (#195)
- feat(module): defer tuning out of the call that meets a new shape (#190)
- feat(config): make backend and profiling configs keyword-only (#208)
- feat(utils): report XPU temperature and clock rate (#206)
- feat(module): detect weight changes in OnlineTunedModule (#200)
- feat(openvino): remove use_dynamo, always convert with torch.export (#204)
- feat(module): let OnlineTunedModule override min_speedup (#209)

**Fixes**:
- fix(task): warm up each batch size before profiling (#180)
- fix(deps): require non-forking OpenVINO telemetry (#172)
- fix(tune): tip x.detach() only for the autograd deepcopy error (#157)
- fix(openvino): build modules that return an input or one tensor twice (#160)
- fix(logging): log why tuning failed, as text (#156)
- fix(module): restore a published backend only when the module matches (#170)
- fix(tune): select eager over a backend within 1% of its throughput (#192)
- fix(openvino): probe Level Zero interop before conversion (#187)
- fix(inspect): keep a wrapped forward a bound method (#158)
- fix(tune): run eagerly a module whose layers collect hidden states (#159)
- fix(correctness): accept a few outliers in a large output tensor (#193)
- fix(tune): refuse a module whose dtype changed since recording (#161)
- fix(openvino): report an incompatible checkpoint (#205)
- fix(online): keep weight copies within their limit at selection (#191)
- fix(tune): stop tuning when the XPU runtime fails (#196)

## 0.5.1

**Features**:
- feat: `register_decomposition` replaces a custom operator that OVC cannot convert
  with operators that it converts, so `OpenVINOBackend` builds modules that call it

**Fixes**:
- fix(module): `OnlineTunedModule` keeps the host's `torch.compile` state and no longer runs
  `gc.collect()` while it tunes, switches shapes or resets. Before, inside a host such as ComfyUI
  it broke the host's model unloading and recompiled every other compiled model in the process (#140)
- fix(openvino): `OpenVINOBackend` exports a forward that takes `*args`,
  e.g. `forward(x, *args, mask=None)`. `torch.export` rejected its `dynamic_shapes` (#132)

## 0.5.0

**Breaking changes**:
- feat: a module without a strategy is tuned with `tt.default_strategy(device)`.
  It measures every backend that runs on the device and keeps the fastest (#55)
- feat: OpenVINO on XPU binds PyTorch tensors as GPU remote tensors
  without copying them through the host (#102)
- feat: every strategy raises `NoCorrectBackendError`, a `RuntimeError`,
  when none of its backends works for a graph (#97).
- feat: the correctness check rejects backends whose outputs differ from the module outputs (#99)
- fix: `profile` returns `ProfilingResult` with measured throughput per batch size (#64)

**Features**:
- feat: `tweak` is the main entry point. It tunes a model at every depth up to `max_depth` and keeps the fastest cut (#56)
- feat: `OpenVINOBackendConfig(offload_module=False)` leaves the module on its device after conversion,
  for a module that a framework keeps calling. The weights then exist twice on the device (#117)
- feat: `OnlineTunedModule` tunes every new input shape on its first call,
  for a module that a framework owns and keeps calling.
  Only the backend of the last call stays active, so tuned shapes do not each keep a copy of the weights (#87)
- feat: `TorchAOBackendConfig(offload_module=False)` leaves the module on its device after quantization,
  for a module that a framework keeps calling. The weights then exist twice on the device (#101)
- feat: `OnlineTunedModule` saves the selected backend per model, shapes, device type and strategy,
  and a later process restores it without tuning (#88)

**Fixes**:
- fix(openvino): inputs that compilation renames are fed again.
  A diffusers UNet ran with an unset timestep and returned wrong outputs without an error (#95)
- fix: bf16 and f8 weights on XPU, and non-contiguous ones on CPU, keep their values in the OpenVINO IR (#103)
- fix(openvino): bf16 inputs and outputs on CPU keep their values. A bf16 input raised a TypeError.
  A bf16 output, or a float16 input of a bf16 graph, came back as other numbers (#100)
- fix: a module with buffers and no parameters has the device of its buffers.
  `TunableModule` tuned it on CPU, and `OnlineTunedModule` required `device` for it (#135)

## 0.4.1

- feat: add an XPU graph backend (#33)
- feat (breaking): `inspect` measures module depth in executed modules (#36)
  Containers such as `nn.ModuleList` and modules that never run no longer add a level.
  `min_depth` is renamed to `depth`.
  `depth` keeps shallower executed modules without executed children, so a cut covers the whole model.
  `max_depth` is removed, the traversal limit follows from `depth`.
  A diffusers pipeline that used `min_depth=1` to reach its components now uses `depth=0`.
  `inspect` warns when the walk stops before any module is registered.
  `warn_if_no_modules=False` turns that warning off.
- feat: `save` warns about tuned modules it does not save, e.g. a module the pipeline holds in a plain list (#42)
- fix: a passthrough module without parameters keeps its inputs on their device instead of moving them to CPU (#43)
- fix: `save` stores tuned modules nested in pipeline components under their dotted path, e.g. `vae.decoder`.
  Modules that are not tuned are not saved (#42)
- fix: a tuned module that a pipeline holds under several paths is saved once and restored as one module (#42)
- fix(openvino): save outputs of transformers models (#38)
- fix(openvino): run on the GPU that PyTorch uses (#39)
- fix(checkpoint): leave out samples a checkpoint cannot hold (#37)
- chore: change the build backend to Hatchling (#21)

## 0.4.0

This is the first release of **Torch Tweak**. Torch Tweak is focused on Intel GPU (XPU) support.
This release introduces i.a. new backend, tighter dependency and security updates,
code cleanups, and new continuous integration system.

This is a pre-release (pre-1.0) version and not yet production-quality.

Please note, this project was forked from repository https://github.com/ai-dynamo/aitune,
from version 0.3.0. To see its changelog go to the upstream repository.

Details:
- feat: add XPU support with Intel GPU-focused installation requirements and device handling throughout the toolkit
- feat: add OpenVINO backend with tests
- feat: improve tuning flow for XPU workloads, including hybrid XPU benchmark support
- fix: improve robustness for safety-critical file handling and I/O operations
- fix: update dependency constraints and security patches for vulnerable packages and compatibility issues
- misc: streamline docs, CI, and environment setup for XPU-based development and deployment
- misc: change default save extension from .ait to .tt
- misc: unblock latest Python 3.13+
