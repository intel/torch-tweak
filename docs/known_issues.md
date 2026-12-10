<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
NOTE: This file has been modified by Intel Corporation.
-->

# Known Issues and Limitations

- Torch Tweak currently only supports single-GPU configurations - no multi-GPU support.
- A script without an `if __name__ == "__main__":` guard can run more than once on Linux with Python 3.14 and newer.
OpenVINO telemetry sends an event when Torch Tweak imports OpenVINO and when it converts a model.
It sends each event from a `multiprocessing` process, and with the default `forkserver` start method or with `spawn`, Python imports the script again for that process.
The code outside the guard then runs again, `tune` and `save` included, once or several times depending on how the script starts.
On Windows, OpenVINO sends the events without a process.
Keep the work, model loading included, under that guard, as the scripts in `examples/` do, or set `OPENVINO_TELEMETRY_OPTOUT=1` before the script imports Torch Tweak.
- OpenVINO conversion or compilation may fail for models with unsupported operators,
complex dynamic control flow, symbolic shape constraints, or memory requirements beyond available resources.
- Torch Inductor may encounter graph breaks on unsupported Python constructs or operations,
resulting in partial or failed compilation.
- These backend-specific limitations depend on the model.
See [backend limitations](guides/tune_strategies/tune_strategies.md#why-backends-can-fail).
