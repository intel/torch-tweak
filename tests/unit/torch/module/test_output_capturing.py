# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for modules whose submodules add to the outputs transformers collects."""

import logging

import pytest
import torch
from transformers import CLIPTextConfig, CLIPTextModel

from tests.toy_backends import SleepBackend
from torch_tweak.torch import OnlineTunedModule
from torch_tweak.torch.module.tunable_module import ModuleState, TunableModule
from torch_tweak.torch.tune_strategy import OneBackendStrategy

IDS = torch.tensor([[0, 5, 6, 1]])


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_TWEAK_CACHE_DIR", str(tmp_path))


def _text_model() -> CLIPTextModel:
    torch.manual_seed(0)
    config = CLIPTextConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=4,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    return CLIPTextModel(config).eval()


def _sleep_strategy() -> OneBackendStrategy:
    return OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)


@pytest.mark.parametrize("output_hidden_states", [True, [0]], ids=["every-layer", "first-layer"])
def test_encoder_that_adds_hidden_states_for_the_caller_is_not_tuned(output_hidden_states):
    model = _text_model()
    model.encoder = TunableModule(model.encoder, "encoder")
    with torch.no_grad():
        model(IDS, output_hidden_states=output_hidden_states)

    with pytest.raises(ValueError, match="add to the `hidden_states` or `attentions`"):
        model.encoder.tune(device=torch.device("cpu"), strategy=_sleep_strategy())


def test_dry_run_warns_about_an_encoder_that_adds_hidden_states_for_the_caller(caplog):
    model = _text_model()
    model.encoder = TunableModule(model.encoder, "encoder")
    with torch.no_grad():
        model(IDS, output_hidden_states=True)

    with caplog.at_level(logging.WARNING):
        model.encoder.tune(device=torch.device("cpu"), strategy=_sleep_strategy(), dry_run=True)

    assert "add to the `hidden_states` or `attentions`" in caplog.text


def test_encoder_called_without_hidden_states_is_tuned():
    model = _text_model()
    model.encoder = TunableModule(model.encoder, "encoder")
    with torch.no_grad():
        model(IDS)

    model.encoder.tune(device=torch.device("cpu"), strategy=_sleep_strategy())

    assert model.encoder.state == ModuleState.TUNED


def test_text_model_that_returns_its_hidden_states_is_tuned():
    module = TunableModule(_text_model(), "text-model")
    with torch.no_grad():
        module(IDS, output_hidden_states=True)

    module.tune(device=torch.device("cpu"), strategy=_sleep_strategy())

    assert module.state == ModuleState.TUNED


class _Calls(torch.nn.Module):
    def __init__(self, online: OnlineTunedModule):
        super().__init__()
        self.online = online

    def forward(self, *args, **kwargs):
        return self.online(*args, **kwargs)


def test_online_encoder_that_adds_hidden_states_for_the_caller_runs_without_a_backend():
    model = _text_model()
    # transformers installs its hooks on the first call, while `_Calls` does not hide the layers yet.
    with torch.no_grad():
        model(IDS, output_hidden_states=True)
    online = OnlineTunedModule(model.encoder, "encoder", strategy=_sleep_strategy())
    model.encoder = _Calls(online)
    with torch.no_grad():
        model(IDS, output_hidden_states=True)

    assert online.backends == {}


def test_deferred_online_encoder_that_adds_hidden_states_for_the_caller_keeps_no_shape():
    model = _text_model()
    # transformers installs its hooks on the first call, while `_Calls` does not hide the layers yet.
    with torch.no_grad():
        model(IDS, output_hidden_states=True)
    online = OnlineTunedModule(model.encoder, "encoder", strategy=_sleep_strategy(), tune_on_call=False)
    model.encoder = _Calls(online)
    with torch.no_grad():
        model(IDS, output_hidden_states=True)

    assert (online.pending_shapes, online.backends, online.tune_pending()) == (0, {}, 0)
