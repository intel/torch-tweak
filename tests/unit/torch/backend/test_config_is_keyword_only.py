# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from torch_tweak.torch.backend import (
    OpenVINOBackendConfig,
    TorchEagerBackendConfig,
    TorchInductorBackendConfig,
    XPUGraphBackendConfig,
)
from torch_tweak.torch.task.profiling import ProfilingConfig
from torch_tweak.torch.tune_strategy.extension import FindMaxBatchSizeExtensionConfig


@pytest.mark.parametrize(
    ("config_class", "value"),
    [
        (OpenVINOBackendConfig, "THROUGHPUT"),
        (TorchEagerBackendConfig, True),
        (TorchInductorBackendConfig, "default"),
        (XPUGraphBackendConfig, True),
        (ProfilingConfig, [1, 2]),
        (FindMaxBatchSizeExtensionConfig, False),
    ],
)
def test_a_config_rejects_a_positional_argument(config_class, value):
    with pytest.raises(TypeError, match="positional argument"):
        config_class(value)


def test_torchao_config_rejects_a_positional_argument():
    torchao_backend = pytest.importorskip("torch_tweak.torch.backend.torchao_backend")

    with pytest.raises(TypeError, match="positional argument"):
        torchao_backend.TorchAOBackendConfig("int8wo")
