<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Torch Tweak performance

Torch Tweak 0.5.1 on 23 cases, on two Intel GPUs: the Arc Pro B70 and the Arc B580.
The cases cover 15 models across image classification, segmentation, depth estimation, text and protein encoders, speech, and text-to-image generation.
Each runs at one or two input sizes.

Most of each speedup comes from the backends: XPU graph capture, Torch Inductor, and OpenVINO.
Torch Tweak measures them on each model, with one call to `tweak`, and keeps the fastest one whose output matches eager PyTorch.
In 4 cases on the B70 and 2 on the B580, Torch Tweak adds speed of its own: it cuts the model into parts and runs each part in its fastest backend.
That adds 0.05x to 0.15x over the fastest single backend on the whole model.
The backends it selects run these models 1.48x faster than eager PyTorch on the Arc Pro B70 and 1.63x faster on the Arc B580, as a geometric mean over the cases it could tune.
Small convolutional networks gain the most: ResNet-50 at batch size 1 runs 4.6x faster in OpenVINO on the B70, and MobileNetV3 8.5x faster in OpenVINO on the B580.
Large transformers at large batch sizes gain little: ViT-Base at batch size 32 stays in eager PyTorch, because no backend beats it.

No backend wins everywhere.
On the whole model, XPU graph capture is fastest in 8 cases on the B70, Torch Inductor and OpenVINO in 4 each, and eager PyTorch in 2.
The same model can pick a different backend on the other GPU.
A backend that is 6x slower than eager on one model therefore costs tuning time, not speed.

Torch Tweak 0.5.1 cannot tune 2 cases on the B70 and 4 on the B580.
[Where backends fail](#where-backends-fail) lists every failure.

Performance varies by use, configuration and other factors.
Every number below can be reproduced with the commands in [Reproduce](#reproduce).

## Summary

![Speedup of the selected backends on the Arc Pro B70](benchmarks/performance/results/0.5.1/figures/speedup-arc-pro-b70.svg)

![Speedup of the selected backends on the Arc B580](benchmarks/performance/results/0.5.1/figures/speedup-arc-b580.svg)

*Figure 1. Speedup of the backends that `tweak` selected over the same model in eager PyTorch, one chart per GPU.
Each bar names the backends that run the selected cut and the cut depth when it is deeper than the whole model.
The green end of a bar, and "incl. TT" in its label, is the part of the speedup above the fastest single backend on the whole model.
It comes from the cut: Torch Tweak runs the parts of the model in different backends.
`Eager ×6` means that eager PyTorch runs six modules of the cut; a backend without a count runs the whole cut.
End-to-end latency of one batch, median of 10 runs.
The cases that failed are left out; the table lists them.*

<!-- BEGIN summary -->
| Case | Task | Input | Batch | Arc Pro B70 | Arc B580 |
|---|---|---|---|---|---|
| [resnet50-b1](#resnet50-b1) | Image classification | 224x224 | 1 | **4.63x**, depth 0: OpenVINO | **4.37x**, depth 0: OpenVINO |
| [resnet50-b32](#resnet50-b32) | Image classification | 224x224 | 32 | **3.09x**, depth 0: OpenVINO | **3.43x**, depth 0: OpenVINO |
| [vit-base-b1](#vit-base-b1) | Image classification | 224x224 | 1 | **1.66x** (incl. TT 0.05x), depth 1: Eager ×6, XPU graph ×2, Inductor ×1 | **1.64x**, depth 0: XPU graph |
| [vit-base-b32](#vit-base-b32) | Image classification | 224x224 | 32 | **1.00x**, left in eager | **1.00x**, left in eager |
| [convnext-tiny-b32](#convnext-tiny-b32) | Image classification | 224x224 | 32 | **1.21x**, depth 0: Inductor | **1.20x**, depth 0: OpenVINO |
| [efficientnet-b0-b32](#efficientnet-b0-b32) | Image classification | 224x224 | 32 | **2.77x**, depth 0: OpenVINO | **3.28x**, depth 0: OpenVINO |
| [mobilenetv3-b1](#mobilenetv3-b1) | Image classification | 224x224 | 1 | **2.76x**, depth 0: XPU graph | **8.49x**, depth 0: OpenVINO |
| [segformer-512](#segformer-512) | Semantic segmentation | 512x512 | 1 | **2.79x**, depth 0: XPU graph | **2.61x**, depth 0: XPU graph |
| [segformer-1024](#segformer-1024) | Semantic segmentation | 1024x1024 | 1 | **1.13x**, depth 0: XPU graph | **1.00x**, left in eager |
| [depth-anything-518](#depth-anything-518) | Depth estimation | 518x518 | 1 | **1.37x**, depth 0: XPU graph | **1.29x**, depth 0: XPU graph |
| [depth-anything-784](#depth-anything-784) | Depth estimation | 784x784 | 1 | **1.03x**, depth 0: Inductor | **1.09x**, depth 0: Inductor |
| [bert-base-s128](#bert-base-s128) | Text encoder | 128 tokens | 8 | **1.26x**, depth 0: XPU graph | **1.24x**, depth 0: XPU graph |
| [bert-base-s512](#bert-base-s512) | Text encoder | 512 tokens | 8 | **1.08x** (incl. TT 0.07x), depth 1: OpenVINO ×1, Inductor ×1, Eager ×1 | **1.11x** (incl. TT 0.11x), depth 1: OpenVINO ×1, Inductor ×1, XPU graph ×1 |
| [distilbert-s128](#distilbert-s128) | Text encoder | 128 tokens | 32 | **1.08x**, depth 0: Inductor | **1.09x**, depth 0: Inductor |
| [e5-large-s512](#e5-large-s512) | Text embedding | 512 tokens | 8 | **1.06x** (incl. TT 0.06x), depth 1: Inductor ×2, Eager ×1 | **1.06x** (incl. TT 0.06x), depth 1: Inductor ×2, XPU graph ×1 |
| [esm2-150m-s256](#esm2-150m-s256) | Protein language model | 256 residues | 8 | failed | failed |
| [esm2-150m-s1024](#esm2-150m-s1024) | Protein language model | 1024 residues | 2 | failed | failed |
| [wav2vec2-5s](#wav2vec2-5s) | Speech recognition | 5 s audio | 1 | **1.07x**, depth 0: XPU graph | **1.27x**, depth 0: Inductor |
| [wav2vec2-20s](#wav2vec2-20s) | Speech recognition | 20 s audio | 1 | **1.15x** (incl. TT 0.15x), depth 2: Eager ×2, Inductor ×1, OpenVINO ×1, XPU graph ×1 | failed |
| [whisper-small-encoder](#whisper-small-encoder) | Speech encoder | 30 s log-mel | 4 | **1.30x**, depth 0: OpenVINO | **1.29x**, depth 0: OpenVINO |
| [sd15-512](#sd15-512) | Text to image | 512x512, 20 steps | 1 | **1.22x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 | **1.27x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 (`max_depth=2`) |
| [sd15-768](#sd15-768) | Text to image | 768x768, 20 steps | 1 | **1.13x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 | **1.12x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 (`max_depth=2`) |
| [sdxl-1024](#sdxl-1024) | Text to image | 1024x1024, 20 steps | 1 | **1.08x**, depth 0: untuned ×2, XPU graph ×2, OpenVINO ×1 | failed |
| **Geometric mean** |  |  |  | **1.48x** over 21 cases | **1.63x** over 19 cases |
<!-- END summary -->

Each cell gives the speedup, the cut depth that `tweak` selected, and the backends that run the modules of that cut, with the number of modules of each.
"incl. TT" is the part of the speedup above the fastest single backend on the whole model, which is the speedup measured at depth 0, or 1x when no backend beats eager there.
A pipeline has several modules already at depth 0, and no measurement runs it in one backend, so its cells show no such part.
"Left in eager" means no depth beat eager PyTorch by more than 3%.
The geometric means cover different case sets, because each GPU failed on different cases.
Over the 19 cases that ran on both GPUs, the means are 1.52x on the B70 and 1.63x on the B580.

Speedups shrink as the work per call grows.
At batch size 1, ResNet-50 gains 4.6x on the B70; at batch size 32, 3.1x.
SegFormer gains 2.8x at 512x512 and 1.1x at 1024x1024.
Stable Diffusion 1.5 gains 1.22x at 512x512 and 1.13x at 768x768.
Small inputs leave the GPU waiting for the CPU to launch kernels.
XPU graph capture and OpenVINO remove most of that wait; large inputs keep the GPU busy anyway.

## Which backend wins

![Throughput of every backend on the whole model](benchmarks/performance/results/0.5.1/figures/backends.svg)

*Figure 2. Throughput of every backend on the whole model, relative to eager PyTorch.
Blue is faster than eager, red is slower, gray marks a backend that failed.
Cases whose whole model has more than one input graph are left out.*

<!-- BEGIN wins -->
| GPU | XPU graph | Inductor | OpenVINO | Eager | Cases |
|---|---|---|---|---|---|
| Arc Pro B70, fastest on the whole model | 8 | 4 | 4 | 2 | 18 |
| Arc Pro B70, modules of the selected cuts | 15 | 10 | 11 | 10 |  |
| Arc B580, fastest on the whole model | 5 | 4 | 6 | 2 | 17 |
| Arc B580, modules of the selected cuts | 10 | 8 | 11 | 0 |  |
<!-- END wins -->

The first row of each GPU counts the backend that profiled fastest on the whole model.
The second counts the backends of every module in the cuts that `tweak` selected.

Each backend has its own territory.
OpenVINO wins ResNet-50, EfficientNet, and the Whisper encoder on both GPUs.
XPU graph capture wins small inputs where launch time dominates: MobileNetV3 on the B70, SegFormer, Depth Anything at 518x518, and BERT at 128 tokens.
Torch Inductor wins Depth Anything at 784x784 and DistilBERT.

The territories move with the GPU.
MobileNetV3 picks XPU graph capture on the B70 and OpenVINO on the B580.
ConvNeXt picks Inductor on the B70 and OpenVINO on the B580.
wav2vec2 on 5 s of audio picks XPU graph capture on the B70 and Inductor on the B580.

A backend that wins one model can lose badly on the next.
OpenVINO runs Depth Anything at 784x784 at 0.17x of eager speed on the B70, and wav2vec2 on 20 s of audio at 0.49x.
On ViT-Base at batch size 32 it reaches 0.67x, and no other backend beats eager by more than 3%.

The cuts mix backends.
ViT-Base at batch size 1 on the B70 runs its patch embedding and transformer blocks in XPU graph capture, its final norm in Inductor, and six small modules in eager PyTorch.
Stable Diffusion 1.5 splits its five modules over three backends on both GPUs.

## Where to cut

![Speedup at every cut depth](benchmarks/performance/results/0.5.1/figures/depths.svg)

*Figure 3. End-to-end speedup of the tuned model at every cut depth.
The box marks the depth that `tweak` selected.
Gray marks a depth that failed or was not measured.*

The whole model, depth 0, wins 16 of the 20 tuned cases on the B70 and 15 of 17 on the B580.
Deeper cuts split the model at more module boundaries.
Each boundary returns to Python, and it stops a backend from fusing across it.
ResNet-50 at batch size 1 runs at 4.6x as one module and at 0.29x as 191 modules.

Deeper cuts win in two situations.
When a backend gives a wrong output on the whole model, a deeper cut tunes the parts it handles correctly.
Inductor and OpenVINO both differ from eager beyond the bfloat16 tolerance on the whole E5-Large model, so `tweak` picks depth 1 there.
When parts of a model favor different backends, a deeper cut gives each part its own.
BERT at 512 tokens runs its embeddings, encoder, and pooler in three different backends.

In both situations the cut beats the backend that runs the whole model at depth 0, and the green end of the bars in Figure 1 shows by how much.
wav2vec2 on 20 s of audio on the B70 runs at 1.01x as one module and at 1.15x at depth 2, the largest such gain.
The gains are 0.05x to 0.15x, close to the variation between runs that [Limitations](#limitations) gives.

## Where backends fail

A backend that fails on a module costs tuning time, not speed: the strategy keeps another backend for that module.
A case fails only when `tweak` itself stops.

**Whole cases.**

- ESM2 fails on both GPUs before tuning starts.
  The Hugging Face `kernels` package, a dependency of `transformers`, replaces the `forward` of some layers and expects a bound method.
  The module inspector of Torch Tweak wraps `forward` in a plain function, and `kernels` raises `AttributeError`.
- wav2vec2 on 20 s of audio fails on the B580.
  Tuning the cut at depth 5 runs out of device resources.
  `tweak` drops that depth, but the device memory does not come back, and the final eager measurement runs out of memory.
  The error message suggests `x.detach()`, which does not apply.
- Stable Diffusion XL at 1024x1024 runs out of the 12 GB of the B580 on its first call, before tuning starts.
- On the B580 the Stable Diffusion cases run with `max_depth=2`.
  With the default `max_depth=3`, tuning the cut at depth 3 of Stable Diffusion 1.5 at 512x512 runs out of device resources.
  The next call to the GPU did not return within 90 minutes.

**Parts of cases.**

- On Stable Diffusion XL no backend tunes the VAE decoder, at any depth.
  The pipeline casts the VAE to float32 for the decode and back to float16 after it.
  `tweak` records the float32 input and computes the reference output after the call, with float16 weights.
  The VAE decoder runs in eager PyTorch.
- On Stable Diffusion XL the cuts at depths 1 and 2 fail.
  The pipeline reads `hidden_states[-2]` from the text encoder, and the tuned encoder returns no hidden states.

**Backends.**
Most backend failures come from modules that do no work on the device: `Dropout`, `Identity`, `Flatten`.
XPU graph capture refuses them because the capture records no device work.
OpenVINO raises an error in `infer_request.cpp` on the same modules.
Where the full message survives, on the down blocks of the Stable Diffusion XL UNet, it reads `Port for tensor name outputs_0 was not found`.
Those blocks return the same tensor twice.
The tables count every tuned module at every depth.

<!-- BEGIN failures -->
| Case | GPU | Error |
|---|---|---|
| [esm2-150m-s256](#esm2-150m-s256) | Arc Pro B70 | `AttributeError: 'function' object has no attribute '__func__'` |
| [esm2-150m-s1024](#esm2-150m-s1024) | Arc Pro B70 | `AttributeError: 'function' object has no attribute '__func__'` |
| [esm2-150m-s256](#esm2-150m-s256) | Arc B580 | `AttributeError: 'function' object has no attribute '__func__'` |
| [esm2-150m-s1024](#esm2-150m-s1024) | Arc B580 | `AttributeError: 'function' object has no attribute '__func__'` |
| [wav2vec2-20s](#wav2vec2-20s) | Arc B580 | `RuntimeError: Cannot copy a sample: level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY) A sample that is part of an autograd graph n` |
| [sdxl-1024](#sdxl-1024) | Arc B580 | `OutOfMemoryError: XPU out of memory. Tried to allocate 1.00 GiB. GPU 0 has a total capacity of 11.93 GiB of which 167.11 MiB is free. Of the allocated memory 9.` |

| Backend | Error | Tuned modules | Case runs |
|---|---|---|---|
| OpenVINO | `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:N:` | 1759 | 38 |
| XPU graph | `RuntimeError: XPU graph capture recorded no device work` | 1722 | 37 |
| XPU graph | `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis` | 77 | 7 |
| OpenVINO | `ValueError: N is not in the graph` | 16 | 4 |
| XPU graph | `RuntimeError: XPU graph inputs do not match the captured call` | 12 | 4 |
| OpenVINO | `output differs from eager beyond the tolerance` | 9 | 3 |
| XPU graph | `RuntimeError: XPU graph found no batch axis in the inputs` | 4 | 4 |
| OpenVINO | `ValueError: No batch axes found in tensor specs; cannot determine logical batch bounds.` | 4 | 4 |
| XPU graph | `RuntimeError: level_zero backend failed with error: N (UR_RESULT_ERROR_UNKNOWN)` | 4 | 4 |
| OpenVINO | `RuntimeError: .numpy() is not supported for tensor subclasses.` | 4 | 4 |
| OpenVINO | `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:N: Port for tensor name outputs_N was not found.` | 4 | 1 |
| Inductor | `output differs from eager beyond the tolerance` | 2 | 2 |
<!-- END failures -->

## Method

**What runs.**
Every case calls the public API once, as a user would:

```python
tweaked = tt.tweak(model_or_pipeline, dataset, batch_sizes=[batch_size], clear_cache=True)
```

`tweak` cuts the model at every depth from 0 to `max_depth` (5 by default, 3 for image generation).
Depth 0 is the whole model.
Depth 1 is its direct submodules, and so on.
At every depth it tunes each module with the default strategy.
The strategy profiles four backends on the module and keeps the one with the highest throughput:
XPU graph capture, Torch Inductor, OpenVINO, and eager PyTorch.
A backend whose output differs from eager PyTorch beyond the tolerance of the dtype is rejected.
Then `tweak` measures the whole tuned model end to end at every depth.
Only depths faster than eager by more than 3% are candidates.
The shallowest candidate within 3% of the fastest one wins.
With no candidate, the model stays in eager PyTorch.

**What is measured.**
Latency is the wall time of one call on one batch, after 5 warmup calls, median of 10 calls.
The eager baseline is the lower of two eager measurements, one before and one after tuning.
The speedup is the eager latency over the tuned latency.
For image generation, one call is the whole pipeline: text encoders, every denoising step, and the VAE decoder.

**Per-module numbers.**
The backend tables per case come from the profiling inside the strategy, not from end-to-end timing.
The strategy measures each module alone.
A tuned model can be faster than its modules suggest, for example when XPU graph capture removes the launch gaps between them.

**Inputs.**
Inputs are synthetic and fixed by seed 0.
Image models get random pixels, text models get random token ids.
Image generation uses the prompt "A photograph of an astronaut riding a horse on the moon".
Each case uses one input shape and one batch size.

**Isolation.**
Every case runs in its own process with an empty Torch Tweak cache.
One GPU is visible to the process.
The cases run one after another, with no other GPU work on the host.

## Setup

The package under test is a wheel of Torch Tweak 0.5.1, built from commit [`04a2ec3`](https://github.com/intel/torch-tweak/commit/04a2ec3)
the way the release workflow builds it, and installed with `pip` into a fresh Python environment.
Both hosts have identical Python packages, pinned in
[`constraints.txt`](benchmarks/performance/results/0.5.1/constraints.txt).

<!-- BEGIN environment -->
|  | Arc Pro B70 | Arc B580 |
|---|---|---|
| GPU | Intel(R) Arc(TM) Pro B70 Graphics | Intel(R) Arc(TM) B580 Graphics |
| GPU memory | 31.9 GiB | 11.9 GiB |
| Level Zero driver | 1.17.39758+17 | 1.17.39758+17 |
| `libze-intel-gpu1` | 26.35.39758.17-1~24.04~ppa1 | 26.35.39758.17-1~26.04~ppa1 |
| `intel-opencl-icd` | 26.35.39758.17-1~24.04~ppa1 | 26.35.39758.17-1~26.04~ppa1 |
| `libze1` | 1.32.0-1~24.04~ppa1 | 1.32.0-1~26.04~ppa1 |
| CPU | Intel(R) Core(TM) i9-14900K | Intel(R) Xeon(R) w9-3575X |
| OS | Linux Mint 22.3 | Ubuntu 26.04 LTS |
| Linux kernel | 6.18.17-061817-generic | 7.0.0-14-generic |
| Python | 3.14.8 | 3.14.8 |
| EnableLEO | 1 | 1 |
| `torch-tweak` | 0.5.1 | 0.5.1 |
| `torch` | 2.15.0+xpu | 2.15.0+xpu |
| `torchao` | 0.18.0+xpu | 0.18.0+xpu |
| `openvino` | 2026.5.0 | 2026.5.0 |
| `triton-xpu` | 3.9.0 | 3.9.0 |
| `intel-sycl-rt` | 2026.1.2 | 2026.1.2 |
| `timm` | 1.0.31 | 1.0.31 |
| `transformers` | 5.26.0 | 5.26.0 |
| `diffusers` | 0.43.0 | 0.43.0 |
| `numpy` | 2.5.5 | 2.5.5 |
<!-- END environment -->

## Reproduce

Install Torch Tweak 0.5.1 with the XPU dependencies, and the libraries of the models.
Before 0.5.1 reaches PyPI, build its wheel from commit `04a2ec3` and install the wheel file instead:

```bash
git checkout 04a2ec3
SETUPTOOLS_SCM_PRETEND_VERSION=0.5.1 uv build
```

Then:

```bash
python3.14 -m venv venv
venv/bin/pip install --index-url https://download.pytorch.org/whl/xpu \
  --extra-index-url https://pypi.org/simple \
  -c benchmarks/performance/results/0.5.1/constraints.txt \
  "torch-tweak[xpu]==0.5.1" torchvision timm transformers diffusers accelerate pillow sentencepiece
```

Run every case, or single cases with `--case`:

```bash
cd benchmarks/performance
EnableLEO=1 ZE_AFFINITY_MASK=0 ../../venv/bin/python run.py --output results/mine
EnableLEO=1 ZE_AFFINITY_MASK=0 ../../venv/bin/python run.py --output results/mine --case resnet50-b32
```

`EnableLEO=1` turns on OpenCL on Level Zero in the GPU driver.
OpenVINO needs it on Battlemage GPUs.
Without it OpenVINO fails on every module and the speedups are lower.
`ZE_AFFINITY_MASK=0` keeps one GPU visible.

Each case writes a JSON file with the environment, the latency of every depth, and the result of every backend on every tuned module.
Build the tables and figures of this page from your own results:

```bash
pip install matplotlib
python report.py --results results/mine --report ../../PERFORMANCE.md
```

The cases are defined in [`benchmarks/performance/cases.py`](benchmarks/performance/cases.py).

## Limitations

- One input shape and one batch size per case.
  `tweak` tunes for the shapes it sees; other shapes can select other backends.
- Synthetic inputs.
  Models whose speed depends on the data, such as early exit, are not covered.
- The time spent tuning is reported per case but not included in the speedup.
  Each case starts with an empty Torch Tweak cache.
  The Inductor and Triton caches persist between cases, so a case that shares kernels with an earlier one tunes faster.
- Image generation is measured at 20 denoising steps.
  More steps raise the share of the UNet in the total time.
- The two GPUs sit in different hosts, with a different CPU, OS, and kernel.
  The results compare `tweak` with eager PyTorch on each host, not one GPU with the other.
- The two GPUs sit in different hosts, with a different CPU, OS, and kernel.
  The results compare `tweak` with eager PyTorch on each host, not one GPU with the other.
- The B580 has 12 GB of memory.
  The Stable Diffusion cases on it use `max_depth=2`, so the B70 and B580 results of those cases tune different depths.
- Each number comes from one run of `tweak`.
  A repeat of two cases on the B70, with warm compile caches and `max_depth=0`, gave 2.96x instead of 2.76x for MobileNetV3 at batch size 1.
  It gave 0.99x instead of 1.08x for DistilBERT, where Inductor profiled 17% slower and lost to eager.
  Speedups below about 1.1x are within the variation between runs.

## Results per case

Each case lists the eager and tuned latency, the end-to-end latency at every depth, and the backends on the modules of the selected cut.
The module table shows the throughput of every backend relative to eager, from the profiling of the strategy.
"failed" marks a backend that raised an error or produced a wrong result on that module.
"-" marks a backend that was not tried.

<!-- BEGIN details -->
### resnet50-b1

Image classification. `resnet50.a1_in1k`, 224x224, batch size 1, bfloat16.

**Arc Pro B70**

Eager 2.43 ms, tuned 0.53 ms, speedup 4.63x, selected depth 0, tuning took 12.1 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.53 | 4.63x | selected |
| 1 | 10 | 1.80 | 1.35x |  |
| 2 | 23 | 4.46 | 0.55x |  |
| 3 | 187 | 7.99 | 0.30x |  |
| 4 | 191 | 8.49 | 0.29x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 2.806 | 2.56x | 1.66x | **3.20x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 33 of 217 tuned modules (`global_pool.flatten`, `layer1.1.drop_block`, `layer2.0.aa`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 32 of 217 tuned modules (`layer1.1.drop_block`, `layer2.0.aa`, `layer1.0.drop_block`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 2.71 ms, tuned 0.62 ms, speedup 4.37x, selected depth 0, tuning took 10.9 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.62 | 4.37x | selected |
| 1 | 10 | 1.51 | 1.79x |  |
| 2 | 23 | 1.70 | 1.59x |  |
| 3 | 187 | 8.51 | 0.32x |  |
| 4 | 191 | 9.06 | 0.30x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 3.080 | 2.42x | 1.39x | **5.10x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 33 of 217 tuned modules (`global_pool.flatten`, `layer4.2.drop_block`, `layer2.2.aa`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 32 of 217 tuned modules (`layer4.2.drop_block`, `layer2.2.aa`, `layer2.0.aa`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### resnet50-b32

Image classification. `resnet50.a1_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 13.41 ms, tuned 4.34 ms, speedup 3.09x, selected depth 0, tuning took 14.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.34 | 3.09x | selected |
| 1 | 10 | 8.82 | 1.52x |  |
| 2 | 23 | 9.15 | 1.47x |  |
| 3 | 187 | 13.25 | 1.01x |  |
| 4 | 191 | 13.54 | 0.99x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 13.595 | 1.03x | 1.82x | **3.10x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 33 of 217 tuned modules (`global_pool.flatten`, `layer2.2.drop_block`, `layer4.1.aa`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 32 of 217 tuned modules (`layer2.2.drop_block`, `layer4.1.aa`, `layer1.0.drop_block`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 19.72 ms, tuned 5.75 ms, speedup 3.43x, selected depth 0, tuning took 12.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 5.75 | 3.43x | selected |
| 1 | 10 | 9.12 | 2.16x |  |
| 2 | 23 | 14.95 | 1.32x |  |
| 3 | 187 | 18.82 | 1.05x |  |
| 4 | 191 | 19.52 | 1.01x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 19.740 | 1.01x | 2.10x | **3.45x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 33 of 217 tuned modules (`global_pool.flatten`, `layer1.0.drop_block`, `layer4.1.drop_block`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 32 of 217 tuned modules (`layer1.0.drop_block`, `layer4.1.drop_block`, `layer3.2.drop_block`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### vit-base-b1

Image classification. `vit_base_patch16_224.augreg2_in21k_ft_in1k`, 224x224, batch size 1, bfloat16.

**Arc Pro B70**

Eager 2.17 ms, tuned 1.30 ms, speedup 1.66x, selected depth 1, tuning took 12.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.34 | 1.61x |  |
| 1 | 9 | 1.30 | 1.66x | selected |
| 2 | 21 | 2.83 | 0.77x |  |
| 3 | 105 | 6.66 | 0.33x |  |
| 4 | 225 | 10.37 | 0.21x |  |

<details>
<summary>Backends on the 9 modules of the selected cut (9 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `blocks` | 2.318 | **1.57x** | 1.22x | 0.95x | 1.00x |
| `patch_embed` | 0.106 | **1.15x** | 0.88x | 0.48x | 1.00x |
| `head` | 0.072 | 0.76x | 0.72x | 0.32x | **1.00x** |
| `norm` | 0.069 | 0.65x | **1.20x** | 0.38x | 1.00x |
| `pos_drop` | 0.012 | failed | 0.42x | failed | **1.00x** |
| `head_drop` | 0.012 | failed | 0.43x | failed | **1.00x** |
| `fc_norm` | 0.010 | failed | 0.64x | failed | **1.00x** |
| `norm_pre` | 0.010 | failed | 0.59x | failed | **1.00x** |
| `patch_drop` | 0.009 | failed | 0.52x | failed | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `patch_drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `patch_drop`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 2.56 ms, tuned 1.56 ms, speedup 1.64x, selected depth 0, tuning took 11.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.56 | 1.64x | selected |
| 1 | 9 | 1.71 | 1.49x |  |
| 2 | 21 | 1.92 | 1.33x |  |
| 3 | 105 | 4.55 | 0.56x |  |
| 4 | 225 | 10.80 | 0.24x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `VisionTransformer` | 2.819 | **1.83x** | 1.20x | 1.61x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `fc_norm`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `fc_norm`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### vit-base-b32

Image classification. `vit_base_patch16_224.augreg2_in21k_ft_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 14.22 ms, tuned 14.22 ms, speedup 1.00x, selected depth None, tuning took 12.4 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 14.47 | 0.98x |  |
| 1 | 9 | 14.78 | 0.96x |  |
| 2 | 21 | 14.50 | 0.98x |  |
| 3 | 105 | 14.40 | 0.99x |  |
| 4 | 225 | 14.30 | 0.99x |  |

Backend failures during tuning, at any depth:

- XPU graph failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `norm_pre`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `norm_pre`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 20.04 ms, tuned 20.04 ms, speedup 1.00x, selected depth None, tuning took 11.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 19.69 | 1.02x |  |
| 1 | 9 | 19.75 | 1.01x |  |
| 2 | 21 | 19.76 | 1.01x |  |
| 3 | 105 | 19.62 | 1.02x |  |
| 4 | 225 | 19.68 | 1.02x |  |

Backend failures during tuning, at any depth:

- XPU graph failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `patch_drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 138 of 264 tuned modules (`pos_drop`, `head_drop`, `patch_drop`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### convnext-tiny-b32

Image classification. `convnext_tiny.fb_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 9.53 ms, tuned 7.88 ms, speedup 1.21x, selected depth 0, tuning took 12.4 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 7.88 | 1.21x | selected |
| 1 | 4 | 7.94 | 1.20x |  |
| 2 | 13 | 8.70 | 1.10x |  |
| 3 | 18 | 8.46 | 1.13x |  |
| 4 | 35 | 9.01 | 1.06x |  |
| 5 | 107 | 9.56 | 1.00x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ConvNeXt` | 9.416 | 1.00x | **1.19x** | 1.17x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 42 of 141 tuned modules (`norm_pre`, `head.flatten`, `head.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 41 of 141 tuned modules (`norm_pre`, `head.drop`, `head.pre_logits`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 13.18 ms, tuned 11.00 ms, speedup 1.20x, selected depth 0, tuning took 9.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 11.00 | 1.20x | selected |
| 1 | 4 | 11.23 | 1.17x |  |
| 2 | 13 | 11.28 | 1.17x |  |
| 3 | 18 | 12.15 | 1.08x |  |
| 4 | 35 | 11.28 | 1.17x |  |
| 5 | 107 | 13.92 | 0.95x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ConvNeXt` | 13.194 | 1.01x | 1.19x | **1.20x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 42 of 141 tuned modules (`norm_pre`, `head.flatten`, `head.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 41 of 141 tuned modules (`norm_pre`, `head.drop`, `head.pre_logits`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### efficientnet-b0-b32

Image classification. `efficientnet_b0.ra_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 8.58 ms, tuned 3.10 ms, speedup 2.77x, selected depth 0, tuning took 23.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.10 | 2.77x | selected |
| 1 | 7 | 4.60 | 1.87x |  |
| 2 | 16 | 6.45 | 1.33x |  |
| 3 | 25 | 8.25 | 1.04x |  |
| 4 | 144 | 11.96 | 0.72x |  |
| 5 | 239 | 12.48 | 0.69x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `EfficientNet` | 8.812 | 1.05x | 1.53x | **2.80x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 91 of 330 tuned modules (`global_pool.flatten`, `bn1.drop`, `bn2.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 90 of 330 tuned modules (`bn1.drop`, `bn2.drop`, `blocks.1.0.aa`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 12.47 ms, tuned 3.80 ms, speedup 3.28x, selected depth 0, tuning took 20.9 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.80 | 3.28x | selected |
| 1 | 7 | 4.81 | 2.59x |  |
| 2 | 16 | 6.09 | 2.05x |  |
| 3 | 25 | 7.46 | 1.67x |  |
| 4 | 144 | 12.07 | 1.03x |  |
| 5 | 239 | 15.12 | 0.82x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `EfficientNet` | 12.580 | 1.02x | 1.72x | **3.33x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 91 of 330 tuned modules (`global_pool.flatten`, `bn1.drop`, `bn2.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 90 of 330 tuned modules (`bn1.drop`, `bn2.drop`, `blocks.0.0.aa`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### mobilenetv3-b1

Image classification. `mobilenetv3_large_100.ra_in1k`, 224x224, batch size 1, bfloat16.

**Arc Pro B70**

Eager 2.59 ms, tuned 0.94 ms, speedup 2.76x, selected depth 0, tuning took 15.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.94 | 2.76x | selected |
| 1 | 9 | 0.92 | 2.81x |  |
| 2 | 17 | 2.14 | 1.21x |  |
| 3 | 26 | 4.50 | 0.58x |  |
| 4 | 141 | 8.51 | 0.30x |  |
| 5 | 210 | 9.89 | 0.26x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `MobileNetV3` | 3.137 | **4.25x** | 1.38x | 3.12x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 97 of 290 tuned modules (`flatten`, `norm_head`, `bn1.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 96 of 290 tuned modules (`norm_head`, `bn1.drop`, `global_pool.flatten`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 3.37 ms, tuned 0.40 ms, speedup 8.49x, selected depth 0, tuning took 15.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.40 | 8.49x | selected |
| 1 | 9 | 0.95 | 3.53x |  |
| 2 | 17 | 1.46 | 2.31x |  |
| 3 | 26 | 1.47 | 2.30x |  |
| 4 | 141 | 6.28 | 0.54x |  |
| 5 | 210 | 10.64 | 0.32x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `MobileNetV3` | 3.479 | 4.57x | 1.33x | **8.38x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 97 of 290 tuned modules (`flatten`, `norm_head`, `bn1.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 96 of 290 tuned modules (`norm_head`, `bn1.drop`, `global_pool.flatten`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### segformer-512

Semantic segmentation. `nvidia/segformer-b0-finetuned-ade-512-512`, 512x512, batch size 1, bfloat16.

**Arc Pro B70**

Eager 4.24 ms, tuned 1.52 ms, speedup 2.79x, selected depth 0, tuning took 11.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.52 | 2.79x | selected |
| 1 | 2 | 1.56 | 2.71x |  |
| 2 | 13 | 2.57 | 1.65x |  |
| 3 | 25 | 4.43 | 0.96x |  |
| 4 | 69 | 8.10 | 0.52x |  |
| 5 | 131 | 11.44 | 0.37x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `SegformerForSemanticSegmentation` | 4.647 | **3.11x** | 1.50x | 2.58x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 17 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.3.blocks.0.hidden_dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.3.blocks.0.hidden_dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.0.patch_embeddings`): `ValueError: 128 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.1.patch_embeddings`): `ValueError: 64 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.3.patch_embeddings`): `ValueError: 16 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.2.patch_embeddings`): `ValueError: 32 is not in the graph`
- XPU graph failed on 8 of 170 tuned modules (`segformer.stages.3.blocks.0.mlp.dropout`, `segformer.stages.0.blocks.0.mlp.dropout`, `segformer.stages.0.blocks.1.mlp.dropout`, ...): `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis`

**Arc B580**

Eager 4.81 ms, tuned 1.84 ms, speedup 2.61x, selected depth 0, tuning took 9.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.84 | 2.61x | selected |
| 1 | 2 | 1.88 | 2.56x |  |
| 2 | 13 | 2.02 | 2.38x |  |
| 3 | 25 | 2.21 | 2.18x |  |
| 4 | 69 | 5.24 | 0.92x |  |
| 5 | 131 | 9.45 | 0.51x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `SegformerForSemanticSegmentation` | 5.479 | **3.00x** | 1.52x | 2.59x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 17 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.2.blocks.0.hidden_dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.2.blocks.0.hidden_dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.0.patch_embeddings`): `ValueError: 128 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.3.patch_embeddings`): `ValueError: 16 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.1.patch_embeddings`): `ValueError: 64 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.2.patch_embeddings`): `ValueError: 32 is not in the graph`
- XPU graph failed on 8 of 170 tuned modules (`segformer.stages.1.blocks.0.mlp.dropout`, `segformer.stages.0.blocks.0.mlp.dropout`, `segformer.stages.3.blocks.0.mlp.dropout`, ...): `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis`

### segformer-1024

Semantic segmentation. `nvidia/segformer-b0-finetuned-ade-512-512`, 1024x1024, batch size 1, bfloat16.

**Arc Pro B70**

Eager 5.56 ms, tuned 4.94 ms, speedup 1.13x, selected depth 0, tuning took 12.8 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.94 | 1.13x | selected |
| 1 | 2 | 5.01 | 1.11x |  |
| 2 | 13 | 6.28 | 0.88x |  |
| 3 | 25 | 7.15 | 0.78x |  |
| 4 | 69 | 9.12 | 0.61x |  |
| 5 | 131 | 11.97 | 0.46x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `SegformerForSemanticSegmentation` | 6.277 | **1.26x** | 1.10x | 0.88x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 17 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.0.blocks.1.hidden_dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.0.blocks.1.hidden_dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.0.patch_embeddings`): `ValueError: 256 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.3.patch_embeddings`): `ValueError: 32 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.1.patch_embeddings`): `ValueError: 128 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.2.patch_embeddings`): `ValueError: 64 is not in the graph`
- XPU graph failed on 8 of 170 tuned modules (`segformer.stages.0.blocks.0.mlp.dropout`, `segformer.stages.0.blocks.1.mlp.dropout`, `segformer.stages.2.blocks.0.mlp.dropout`, ...): `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis`

**Arc B580**

Eager 7.12 ms, tuned 7.12 ms, speedup 1.00x, selected depth None, tuning took 10.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 7.00 | 1.02x |  |
| 1 | 2 | 6.98 | 1.02x |  |
| 2 | 13 | 6.94 | 1.03x |  |
| 3 | 25 | 7.28 | 0.98x |  |
| 4 | 69 | 7.42 | 0.96x |  |
| 5 | 131 | 12.08 | 0.59x |  |

Backend failures during tuning, at any depth:

- XPU graph failed on 17 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.1.blocks.0.hidden_dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 170 tuned modules (`decode_head.dropout`, `segformer.stages.0.blocks.0.hidden_dropout`, `segformer.stages.1.blocks.0.hidden_dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.0.patch_embeddings`): `ValueError: 256 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.1.patch_embeddings`): `ValueError: 128 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.3.patch_embeddings`): `ValueError: 32 is not in the graph`
- OpenVINO failed on 1 of 170 tuned modules (`segformer.stages.2.patch_embeddings`): `ValueError: 64 is not in the graph`
- XPU graph failed on 8 of 170 tuned modules (`segformer.stages.0.blocks.0.mlp.dropout`, `segformer.stages.2.blocks.0.mlp.dropout`, `segformer.stages.0.blocks.1.mlp.dropout`, ...): `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis`

### depth-anything-518

Depth estimation. `depth-anything/Depth-Anything-V2-Small-hf`, 518x518, batch size 1, bfloat16.

**Arc Pro B70**

Eager 4.83 ms, tuned 3.53 ms, speedup 1.37x, selected depth 0, tuning took 15.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.53 | 1.37x | selected |
| 1 | 3 | 3.62 | 1.34x |  |
| 2 | 14 | 3.93 | 1.23x |  |
| 3 | 32 | 6.07 | 0.80x |  |
| 4 | 115 | 11.96 | 0.40x |  |
| 5 | 196 | 13.53 | 0.36x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DepthAnythingForDepthEstimation` | 5.026 | **1.44x** | 1.24x | 0.85x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- OpenVINO failed on 15 of 256 tuned modules (`backbone.encoder`, `backbone.embeddings.dropout`, `backbone.encoder.layer.1.drop_path`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 3 of 256 tuned modules (`neck.fusion_stage.layers.2`, `neck.fusion_stage.layers.1`, `neck.fusion_stage.layers.0`): `RuntimeError: XPU graph inputs do not match the captured call`
- XPU graph failed on 14 of 256 tuned modules (`backbone.embeddings.dropout`, `backbone.encoder.layer.1.drop_path`, `backbone.encoder.layer.6.drop_path`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 5.38 ms, tuned 4.17 ms, speedup 1.29x, selected depth 0, tuning took 14.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.17 | 1.29x | selected |
| 1 | 3 | 4.24 | 1.27x |  |
| 2 | 14 | 4.53 | 1.19x |  |
| 3 | 32 | 5.21 | 1.03x |  |
| 4 | 115 | 7.66 | 0.70x |  |
| 5 | 196 | 13.03 | 0.41x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DepthAnythingForDepthEstimation` | 6.032 | **1.45x** | 1.41x | 0.79x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- OpenVINO failed on 15 of 256 tuned modules (`backbone.encoder`, `backbone.embeddings.dropout`, `backbone.encoder.layer.0.drop_path`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 3 of 256 tuned modules (`neck.fusion_stage.layers.2`, `neck.fusion_stage.layers.1`, `neck.fusion_stage.layers.0`): `RuntimeError: XPU graph inputs do not match the captured call`
- XPU graph failed on 14 of 256 tuned modules (`backbone.embeddings.dropout`, `backbone.encoder.layer.0.drop_path`, `backbone.encoder.layer.3.drop_path`, ...): `RuntimeError: XPU graph capture recorded no device work`

### depth-anything-784

Depth estimation. `depth-anything/Depth-Anything-V2-Small-hf`, 784x784, batch size 1, bfloat16.

**Arc Pro B70**

Eager 8.12 ms, tuned 7.86 ms, speedup 1.03x, selected depth 0, tuning took 17.1 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 7.86 | 1.03x | selected |
| 1 | 3 | 12.39 | 0.66x |  |
| 2 | 14 | 8.10 | 1.00x |  |
| 3 | 32 | 8.51 | 0.95x |  |
| 4 | 115 | 12.15 | 0.67x |  |
| 5 | 196 | 15.22 | 0.53x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DepthAnythingForDepthEstimation` | 8.185 | 1.02x | **1.02x** | 0.17x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- OpenVINO failed on 15 of 256 tuned modules (`backbone.encoder`, `backbone.embeddings.dropout`, `backbone.encoder.layer.4.drop_path`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 3 of 256 tuned modules (`neck.fusion_stage.layers.2`, `neck.fusion_stage.layers.1`, `neck.fusion_stage.layers.0`): `RuntimeError: XPU graph inputs do not match the captured call`
- XPU graph failed on 14 of 256 tuned modules (`backbone.embeddings.dropout`, `backbone.encoder.layer.4.drop_path`, `backbone.encoder.layer.0.drop_path`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 10.57 ms, tuned 9.68 ms, speedup 1.09x, selected depth 0, tuning took 16.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 9.68 | 1.09x | selected |
| 1 | 3 | 10.65 | 0.99x |  |
| 2 | 14 | 11.39 | 0.93x |  |
| 3 | 32 | 11.92 | 0.89x |  |
| 4 | 115 | 11.50 | 0.92x |  |
| 5 | 196 | 15.02 | 0.70x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DepthAnythingForDepthEstimation` | 10.591 | 1.01x | **1.10x** | 0.15x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- OpenVINO failed on 15 of 256 tuned modules (`backbone.encoder`, `backbone.embeddings.dropout`, `backbone.encoder.layer.9.drop_path`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 3 of 256 tuned modules (`neck.fusion_stage.layers.2`, `neck.fusion_stage.layers.1`, `neck.fusion_stage.layers.0`): `RuntimeError: XPU graph inputs do not match the captured call`
- XPU graph failed on 14 of 256 tuned modules (`backbone.embeddings.dropout`, `backbone.encoder.layer.9.drop_path`, `backbone.encoder.layer.10.drop_path`, ...): `RuntimeError: XPU graph capture recorded no device work`

### bert-base-s128

Text encoder. `bert-base-uncased`, 128 tokens, batch size 8, bfloat16.

**Arc Pro B70**

Eager 3.60 ms, tuned 2.86 ms, speedup 1.26x, selected depth 0, tuning took 10.1 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 2.86 | 1.26x | selected |
| 1 | 3 | 2.96 | 1.22x |  |
| 2 | 19 | 3.92 | 0.92x |  |
| 3 | 43 | 6.30 | 0.57x |  |
| 4 | 91 | 8.41 | 0.43x |  |
| 5 | 139 | 9.77 | 0.37x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `BertModel` | 4.494 | **1.59x** | 1.35x | 1.26x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.6.output.dropout`, `encoder.layer.0.output.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.6.output.dropout`, `encoder.layer.0.output.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 4.24 ms, tuned 3.41 ms, speedup 1.24x, selected depth 0, tuning took 9.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.41 | 1.24x | selected |
| 1 | 3 | 3.54 | 1.20x |  |
| 2 | 19 | 3.90 | 1.09x |  |
| 3 | 43 | 4.60 | 0.92x |  |
| 4 | 91 | 6.40 | 0.66x |  |
| 5 | 139 | 10.54 | 0.40x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `BertModel` | 4.660 | **1.38x** | 1.18x | 1.29x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.9.output.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.9.output.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### bert-base-s512

Text encoder. `bert-base-uncased`, 512 tokens, batch size 8, bfloat16.

**Arc Pro B70**

Eager 10.21 ms, tuned 9.49 ms, speedup 1.08x, selected depth 1, tuning took 10.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 10.18 | 1.00x |  |
| 1 | 3 | 9.49 | 1.08x | selected |
| 2 | 19 | 10.57 | 0.97x |  |
| 3 | 43 | 10.32 | 0.99x |  |
| 4 | 91 | 11.41 | 0.89x |  |
| 5 | 139 | 11.26 | 0.91x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 9.742 | 0.99x | 1.08x | **1.10x** | 1.00x |
| `embeddings` | 0.415 | 1.78x | **1.83x** | 0.61x | 1.00x |
| `pooler` | 0.120 | 0.81x | 0.95x | 0.24x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.10.output.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.10.output.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 13.60 ms, tuned 12.25 ms, speedup 1.11x, selected depth 1, tuning took 10.1 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 13.74 | 0.99x |  |
| 1 | 3 | 12.25 | 1.11x | selected |
| 2 | 19 | 16.36 | 0.83x |  |
| 3 | 43 | 13.92 | 0.98x |  |
| 4 | 91 | 13.57 | 1.00x |  |
| 5 | 139 | 14.31 | 0.95x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 13.186 | 1.00x | 1.08x | **1.14x** | 1.00x |
| `embeddings` | 0.207 | 1.23x | **2.15x** | 0.78x | 1.00x |
| `pooler` | 0.079 | **1.67x** | 0.57x | 0.49x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.11.output.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 25 of 215 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.11.output.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### distilbert-s128

Text encoder. `distilbert-base-uncased`, 128 tokens, batch size 32, bfloat16.

**Arc Pro B70**

Eager 4.73 ms, tuned 4.38 ms, speedup 1.08x, selected depth 0, tuning took 3.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.38 | 1.08x | selected |
| 1 | 2 | 4.70 | 1.01x |  |
| 2 | 10 | 4.97 | 0.95x |  |
| 3 | 28 | 4.83 | 0.98x |  |
| 4 | 64 | 5.22 | 0.91x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DistilBertModel` | 4.886 | 1.05x | **1.13x** | 0.95x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 7 of 85 tuned modules (`embeddings.dropout`, `transformer.layer.0.ffn.dropout`, `transformer.layer.3.ffn.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 7 of 85 tuned modules (`embeddings.dropout`, `transformer.layer.0.ffn.dropout`, `transformer.layer.3.ffn.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 6.41 ms, tuned 5.90 ms, speedup 1.09x, selected depth 0, tuning took 3.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 5.90 | 1.09x | selected |
| 1 | 2 | 5.79 | 1.11x |  |
| 2 | 10 | 6.08 | 1.06x |  |
| 3 | 28 | 6.81 | 0.94x |  |
| 4 | 64 | 7.02 | 0.91x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DistilBertModel` | 6.506 | 1.02x | **1.11x** | 1.00x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 7 of 85 tuned modules (`embeddings.dropout`, `transformer.layer.0.ffn.dropout`, `transformer.layer.1.ffn.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 7 of 85 tuned modules (`embeddings.dropout`, `transformer.layer.0.ffn.dropout`, `transformer.layer.1.ffn.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### e5-large-s512

Text embedding. `intfloat/e5-large-v2`, 512 tokens, batch size 8, bfloat16.

**Arc Pro B70**

Eager 28.72 ms, tuned 27.01 ms, speedup 1.06x, selected depth 1, tuning took 25.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 28.75 | 1.00x |  |
| 1 | 3 | 27.01 | 1.06x | selected |
| 2 | 31 | 30.07 | 0.96x |  |
| 3 | 79 | 28.60 | 1.00x |  |
| 4 | 175 | 27.90 | 1.03x |  |
| 5 | 271 | 28.32 | 1.01x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 27.948 | 0.99x | **1.02x** | wrong output | 1.00x |
| `embeddings` | 0.415 | 2.19x | **3.09x** | 0.67x | 1.00x |
| `pooler` | 0.074 | 0.46x | 0.73x | 0.40x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- Inductor gave a wrong output on 1 of 419 tuned modules (`BertModel`).
- OpenVINO gave a wrong output on 4 of 419 tuned modules (`BertModel`, `encoder`, `encoder.layer.22.attention.self`, ...).
- XPU graph failed on 49 of 419 tuned modules (`embeddings.dropout`, `encoder.layer.1.output.dropout`, `encoder.layer.22.output.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 49 of 419 tuned modules (`embeddings.dropout`, `encoder.layer.1.output.dropout`, `encoder.layer.22.output.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

**Arc B580**

Eager 42.26 ms, tuned 39.97 ms, speedup 1.06x, selected depth 1, tuning took 26.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 42.43 | 1.00x |  |
| 1 | 3 | 39.97 | 1.06x | selected |
| 2 | 31 | 44.81 | 0.94x |  |
| 3 | 79 | 42.21 | 1.00x |  |
| 4 | 175 | 40.75 | 1.04x |  |
| 5 | 271 | 41.63 | 1.02x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 41.790 | 1.00x | **1.06x** | wrong output | 1.00x |
| `embeddings` | 0.238 | 1.00x | **2.35x** | 0.82x | 1.00x |
| `pooler` | 0.082 | **1.54x** | 0.64x | 0.48x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- Inductor gave a wrong output on 1 of 419 tuned modules (`BertModel`).
- OpenVINO gave a wrong output on 4 of 419 tuned modules (`BertModel`, `encoder`, `encoder.layer.23.attention.self`, ...).
- XPU graph failed on 49 of 419 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.3.output.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 49 of 419 tuned modules (`embeddings.dropout`, `encoder.layer.0.output.dropout`, `encoder.layer.3.output.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### esm2-150m-s256

Protein language model. `facebook/esm2_t30_150M_UR50D`, 256 residues, batch size 8, bfloat16.

**Arc Pro B70**

The case failed: `AttributeError: 'function' object has no attribute '__func__'`

**Arc B580**

The case failed: `AttributeError: 'function' object has no attribute '__func__'`

### esm2-150m-s1024

Protein language model. `facebook/esm2_t30_150M_UR50D`, 1024 residues, batch size 2, bfloat16.

**Arc Pro B70**

The case failed: `AttributeError: 'function' object has no attribute '__func__'`

**Arc B580**

The case failed: `AttributeError: 'function' object has no attribute '__func__'`

### wav2vec2-5s

Speech recognition. `facebook/wav2vec2-base-960h`, 5 s audio, batch size 1, bfloat16.

**Arc Pro B70**

Eager 3.20 ms, tuned 2.98 ms, speedup 1.07x, selected depth 0, tuning took 11.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 2.98 | 1.07x | selected |
| 1 | 3 | 2.94 | 1.09x |  |
| 2 | 5 | 3.23 | 0.99x |  |
| 3 | 27 | 5.51 | 0.58x |  |
| 4 | 85 | 7.96 | 0.40x |  |
| 5 | 169 | 10.81 | 0.30x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `Wav2Vec2ForCTC` | 4.232 | **1.47x** | 1.35x | 0.80x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 40 of 219 tuned modules (`dropout`, `wav2vec2.feature_projection.dropout`, `wav2vec2.encoder.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 39 of 219 tuned modules (`dropout`, `wav2vec2.feature_projection.dropout`, `wav2vec2.encoder.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 1 of 219 tuned modules (`wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight`): `RuntimeError: XPU graph found no batch axis in the inputs`
- OpenVINO failed on 1 of 219 tuned modules (`wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight`): `ValueError: No batch axes found in tensor specs; cannot determine logical batch bounds.`

**Arc B580**

Eager 4.36 ms, tuned 3.43 ms, speedup 1.27x, selected depth 0, tuning took 12.4 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.43 | 1.27x | selected |
| 1 | 3 | 3.40 | 1.28x |  |
| 2 | 5 | 3.58 | 1.22x |  |
| 3 | 27 | 3.58 | 1.22x |  |
| 4 | 85 | 6.18 | 0.71x |  |
| 5 | 169 | 10.52 | 0.41x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `Wav2Vec2ForCTC` | 4.441 | 1.06x | **1.31x** | 0.88x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 40 of 219 tuned modules (`dropout`, `wav2vec2.feature_projection.dropout`, `wav2vec2.encoder.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 39 of 219 tuned modules (`dropout`, `wav2vec2.feature_projection.dropout`, `wav2vec2.encoder.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 1 of 219 tuned modules (`wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight`): `RuntimeError: XPU graph found no batch axis in the inputs`
- OpenVINO failed on 1 of 219 tuned modules (`wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight`): `ValueError: No batch axes found in tensor specs; cannot determine logical batch bounds.`

### wav2vec2-20s

Speech recognition. `facebook/wav2vec2-base-960h`, 20 s audio, batch size 1, bfloat16.

**Arc Pro B70**

Eager 7.10 ms, tuned 6.14 ms, speedup 1.15x, selected depth 2, tuning took 12.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 7.05 | 1.01x |  |
| 1 | 3 | 6.89 | 1.03x |  |
| 2 | 5 | 6.14 | 1.15x | selected |
| 3 | 27 | 6.47 | 1.10x |  |
| 4 | 85 | 10.30 | 0.69x |  |
| 5 | 169 | 10.94 | 0.65x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `wav2vec2.encoder` | 4.162 | 1.03x | **1.07x** | 0.33x | 1.00x |
| `wav2vec2.feature_extractor` | 3.122 | 1.13x | 1.13x | **1.16x** | 1.00x |
| `wav2vec2.feature_projection` | 0.105 | 0.87x | 0.66x | 0.45x | **1.00x** |
| `lm_head` | 0.068 | **1.61x** | 0.76x | 0.40x | 1.00x |
| `dropout` | 0.012 | failed | 0.41x | failed | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 40 of 219 tuned modules (`dropout`, `wav2vec2.feature_projection.dropout`, `wav2vec2.encoder.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`
- OpenVINO failed on 39 of 219 tuned modules (`dropout`, `wav2vec2.feature_projection.dropout`, `wav2vec2.encoder.dropout`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 1 of 219 tuned modules (`wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight`): `RuntimeError: XPU graph found no batch axis in the inputs`
- OpenVINO failed on 1 of 219 tuned modules (`wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight`): `ValueError: No batch axes found in tensor specs; cannot determine logical batch bounds.`

**Arc B580**

The case failed: `RuntimeError: Cannot copy a sample: level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY) A sample that is part of an autograd graph needs `x.detach()`.`

### whisper-small-encoder

Speech encoder. `openai/whisper-small`, 30 s log-mel, batch size 4, bfloat16.

**Arc Pro B70**

Eager 20.23 ms, tuned 15.55 ms, speedup 1.30x, selected depth 0, tuning took 6.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 15.55 | 1.30x | selected |
| 1 | 16 | 20.43 | 0.99x |  |
| 2 | 76 | 19.86 | 1.02x |  |
| 3 | 112 | 20.19 | 1.00x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `WhisperEncoder` | 19.915 | 0.99x | 1.08x | **1.32x** | 1.00x |

</details>

**Arc B580**

Eager 28.90 ms, tuned 22.39 ms, speedup 1.29x, selected depth 0, tuning took 6.0 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 22.39 | 1.29x | selected |
| 1 | 16 | 26.01 | 1.11x |  |
| 2 | 76 | 28.32 | 1.02x |  |
| 3 | 112 | 27.69 | 1.04x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `WhisperEncoder` | 29.027 | 1.00x | 1.08x | **1.34x** | 1.00x |

</details>

### sd15-512

Text to image. `stable-diffusion-v1-5/stable-diffusion-v1-5`, 512x512, 20 steps, batch size 1, float16, `tweak` arguments `{'max_depth': 3}`.

**Arc Pro B70**

Eager 850.46 ms, tuned 694.52 ms, speedup 1.22x, selected depth 0, tuning took 77.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 694.52 | 1.22x | selected |
| 1 | 30 | 813.89 | 1.04x |  |
| 2 | 95 | 930.80 | 0.91x |  |
| 3 | 426 | 1229.09 | 0.69x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 37.768 | 0.96x | 1.17x | **1.28x** | 1.00x |
| `unet` | 37.361 | 1.02x | 0.85x | **1.24x** | 1.00x |
| `safety_checker` | 7.376 | failed | **1.09x** | failed | 1.00x |
| `text_encoder` | 3.700 | **4.01x** | 1.64x | 1.85x | 1.00x |
| `vae.post_quant_conv` | 0.058 | **1.33x** | 0.52x | 0.47x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 546 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)`
- OpenVINO failed on 1 of 546 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`
- OpenVINO failed on 41 of 546 tuned modules (`unet.down_blocks.0`, `unet.down_blocks.2`, `unet.down_blocks.1`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- OpenVINO gave a wrong output on 1 of 546 tuned modules (`safety_checker.vision_model`).
- XPU graph failed on 16 of 546 tuned modules (`unet.up_blocks.3.resnets.0.nonlinearity`, `unet.up_blocks.3.resnets.2.nonlinearity`, `unet.up_blocks.3.resnets.1.nonlinearity`, ...): `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis`
- XPU graph failed on 37 of 546 tuned modules (`unet.down_blocks.0.resnets.0.dropout`, `unet.up_blocks.1.resnets.0.dropout`, `unet.up_blocks.2.resnets.0.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

`tweak` arguments on this GPU: `{'max_depth': 2}`.

Eager 1031.93 ms, tuned 812.21 ms, speedup 1.27x, selected depth 0, tuning took 14.0 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 812.21 | 1.27x | selected |
| 1 | 30 | 932.99 | 1.11x |  |
| 2 | 95 | 1034.69 | 1.00x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 52.841 | 0.98x | 1.08x | **1.34x** | 1.00x |
| `unet` | 44.851 | 1.00x | 0.89x | **1.29x** | 1.00x |
| `safety_checker` | 8.084 | failed | **1.38x** | failed | 1.00x |
| `text_encoder` | 3.907 | **3.76x** | 1.44x | 2.16x | 1.00x |
| `vae.post_quant_conv` | 0.081 | **1.58x** | 0.54x | 0.59x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)`
- OpenVINO failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`
- OpenVINO failed on 4 of 117 tuned modules (`unet.down_blocks.0`, `unet.down_blocks.2`, `unet.down_blocks.1`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`

### sd15-768

Text to image. `stable-diffusion-v1-5/stable-diffusion-v1-5`, 768x768, 20 steps, batch size 1, float16, `tweak` arguments `{'max_depth': 3}`.

**Arc Pro B70**

Eager 1937.62 ms, tuned 1721.63 ms, speedup 1.13x, selected depth 0, tuning took 74.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 1721.63 | 1.13x | selected |
| 1 | 30 | 1858.47 | 1.04x |  |
| 2 | 95 | 2014.40 | 0.96x |  |
| 3 | 426 | 2174.30 | 0.89x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 87.106 | 0.99x | 1.08x | **1.22x** | 1.00x |
| `unet` | 86.126 | 0.98x | 0.95x | **1.13x** | 1.00x |
| `safety_checker` | 6.895 | failed | **1.26x** | failed | 1.00x |
| `text_encoder` | 3.480 | **3.65x** | 1.52x | 1.77x | 1.00x |
| `vae.post_quant_conv` | 0.053 | **1.21x** | 0.33x | 0.41x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 546 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)`
- OpenVINO failed on 1 of 546 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`
- OpenVINO failed on 41 of 546 tuned modules (`unet.down_blocks.0`, `unet.down_blocks.1`, `unet.down_blocks.2`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 16 of 546 tuned modules (`unet.up_blocks.3.resnets.0.nonlinearity`, `unet.up_blocks.3.resnets.1.nonlinearity`, `unet.up_blocks.3.resnets.2.nonlinearity`, ...): `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis`
- XPU graph failed on 37 of 546 tuned modules (`unet.up_blocks.3.resnets.0.dropout`, `unet.down_blocks.0.resnets.0.dropout`, `unet.down_blocks.1.resnets.0.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

`tweak` arguments on this GPU: `{'max_depth': 2}`.

Eager 2681.93 ms, tuned 2387.74 ms, speedup 1.12x, selected depth 0, tuning took 23.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 2387.74 | 1.12x | selected |
| 1 | 30 | 2530.97 | 1.06x |  |
| 2 | 95 | 2634.20 | 1.02x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 125.977 | 0.99x | 1.12x | **1.34x** | 1.00x |
| `unet` | 119.047 | 0.97x | 0.99x | **1.12x** | 1.00x |
| `safety_checker` | 8.117 | failed | **1.35x** | failed | 1.00x |
| `text_encoder` | 3.908 | **3.75x** | 1.41x | 2.15x | 1.00x |
| `vae.post_quant_conv` | 0.061 | **1.40x** | 0.44x | 0.47x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)`
- OpenVINO failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`
- OpenVINO failed on 4 of 117 tuned modules (`unet.down_blocks.0`, `unet.down_blocks.1`, `unet.down_blocks.2`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75: Port for tensor name outputs_0 was not found.`

### sdxl-1024

Text to image. `stabilityai/stable-diffusion-xl-base-1.0`, 1024x1024, 20 steps, batch size 1, float16, `tweak` arguments `{'max_depth': 3}`.

**Arc Pro B70**

Eager 4326.69 ms, tuned 4022.30 ms, speedup 1.08x, selected depth 0, tuning took 78.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 4022.30 | 1.08x | selected |
| 1 | 30 | - | failed | IndexError: tuple index out of range |
| 2 | 86 | - | failed | IndexError: tuple index out of range |
| 3 | 436 | 4468.19 | 0.97x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `unet` | 173.125 | 0.99x | 1.00x | **1.10x** | 1.00x |
| `text_encoder_2` | 9.780 | **2.49x** | 1.48x | 1.48x | 1.00x |
| `text_encoder` | 3.949 | **4.23x** | 1.49x | 1.50x | 1.00x |
| `vae.decoder` | - | - | - | - | - |
| `vae.post_quant_conv` | - | - | - | - | - |

</details>

Backend failures during tuning, at any depth:

- OpenVINO failed on 35 of 444 tuned modules (`unet.down_blocks.2`, `unet.down_blocks.1`, `unet.down_blocks.0`, ...): `RuntimeError: Exception from src/inference/src/cpp/infer_request.cpp:75:`
- XPU graph failed on 13 of 444 tuned modules (`unet.up_blocks.2.resnets.0.nonlinearity`, `vae.decoder.up_blocks.3.resnets.0.nonlinearity`, `unet.up_blocks.2.resnets.1.nonlinearity`, ...): `RuntimeError: XPU graph replay cannot change a dynamic axis other than the batch axis`
- XPU graph failed on 32 of 444 tuned modules (`unet.up_blocks.2.resnets.0.dropout`, `unet.up_blocks.1.resnets.0.dropout`, `unet.down_blocks.0.resnets.0.dropout`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

`tweak` arguments on this GPU: `{'max_depth': 2}`.

The case failed: `OutOfMemoryError: XPU out of memory. Tried to allocate 1.00 GiB. GPU 0 has a total capacity of 11.93 GiB of which 167.11 MiB is free. Of the allocated memory 9.48 GiB is allocated by PyTorch, and 2.07 GiB is reserved by PyTorch but unallocated. Please use `empty_cache` to release all unoccupied cach`
<!-- END details -->
