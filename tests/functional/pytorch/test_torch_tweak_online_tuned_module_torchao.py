# SPDX-FileCopyrightText: Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from torch_tweak.torch import OneBackendStrategy, OnlineTunedModule
from torch_tweak.torch.backend.torchao_backend import TorchAOBackend, TorchAOBackendConfig


@pytest.mark.functional
def test_online_tuned_module_keeps_two_torchao_shapes_active():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU()).eval()
    strategy = OneBackendStrategy(
        TorchAOBackend(TorchAOBackendConfig(quantization="int8wo", offload_module=False))
    ).enable_find_max_batch_size(False)
    online = OnlineTunedModule(
        model,
        "online-torchao",
        strategy=strategy,
        max_active_shapes=2,
        max_active_weight_copies=2,
    )
    one = torch.randn(1, 64)
    two = torch.randn(2, 64)
    with torch.no_grad():
        expected_one = model(one)
        expected_two = model(two)

    online(one)
    online(two)
    online(one)
    online(two)
    online(one)

    torch.testing.assert_close(online(one), expected_one, rtol=0.2, atol=0.2)
    torch.testing.assert_close(online(two), expected_two, rtol=0.2, atol=0.2)
    assert [backend.is_active for backend in online.backends.values()] == [True, True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
