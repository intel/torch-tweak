<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->
# Performance

This page lists speedups of `tweak` over eager PyTorch on Intel GPUs.
Every result names the Torch Tweak release it was measured with.
New results are added as rows, and earlier rows stay.

## ResNet-50

| Torch Tweak | GPU | Precision | Batch size | Eager (ms) | Tuned (ms) | Speedup |
|---|---|---|---|---|---|---|
| 0.5.0 | Intel Arc Pro B70 | BF16 | 32 | 13.72 | 4.19 | 3.27x |

The 0.5.0 result was measured with:

- PyTorch 2.15.0+xpu
- OpenVINO 2026.4.1
- Intel GPU driver (compute runtime) 26.35.39758.17
- Ubuntu 24.04, Python 3.14

The model is `resnet50` from `timm` with pretrained weights, cast to BF16.
`tweak` runs with its default strategy, which measures XPU graph, Torch Inductor, OpenVINO, and eager.
Each latency is the median of 10 timed runs of one batch.
The eager latency is measured before and after tuning, and the lower one counts.
The speedup is the eager latency divided by the latency of the selected depth.
The selected depth is 0: OpenVINO runs the whole model.

### Reproduce

Run from `examples/ResNet` in a clone of the repository:

```bash
pip install \
    --index-url https://download.pytorch.org/whl/xpu \
    --extra-index-url https://pypi.org/simple \
    "torch-tweak[xpu]==0.5.0" "torch==2.15.0" "openvino==2026.4.1" .
EnableLEO=1 benchmark --image-path dog.webp
```

OpenVINO on an Arc Pro B70 with this driver needs `EnableLEO=1`.
Without it, OpenVINO fails to build, Torch Inductor is selected, and the speedup is 1.97x.

`benchmark` prints the latency and the speedup of every depth.
The options are `--model-name`, `--batch-size`, and `--image-path`.

Performance varies by use, configuration and other factors.
Learn more at [intel.com/PerformanceIndex](https://www.intel.com/PerformanceIndex).
