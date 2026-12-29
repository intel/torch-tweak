# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Models and inputs measured by the performance report."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

DEVICE = "xpu"
SEED = 0
ESM2_AMINO_ACIDS = (4, 24)
"""Token ids of the 20 standard amino acids in the ESM2 vocabulary."""
REVISIONS = {
    "timm/resnet50.a1_in1k": "767268603ca0cb0bfe326fa87277f19c419566ef",
    "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k": "063c6c38a5d8510b2e57df480445e94b231dad2c",
    "timm/convnext_tiny.fb_in1k": "b43a6303c9fcf176d2d707478a128c2c91e93528",
    "timm/efficientnet_b0.ra_in1k": "1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a",
    "timm/mobilenetv3_large_100.ra_in1k": "96f46a1c52932f27492dff66c72378eb99b443a7",
    "nvidia/segformer-b0-finetuned-ade-512-512": "489d5cd81a0b59fab9b7ea758d3548ebe99677da",
    "depth-anything/Depth-Anything-V2-Small-hf": "5426e4f0f36572d16453bbda7a8389317b1bef99",
    "bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "distilbert-base-uncased": "12040accade4e8a0f71eabdb258fecc2e7e948be",
    "intfloat/e5-large-v2": "f169b11e22de13617baa190a028a32f3493550b6",
    "facebook/esm2_t30_150M_UR50D": "a695f6045e2e32885fa60af20c13cb35398ce30c",
    "facebook/wav2vec2-base-960h": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
    "openai/whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
    "stable-diffusion-v1-5/stable-diffusion-v1-5": "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    "stabilityai/stable-diffusion-xl-base-1.0": "462165984030d82259a11f4367a4eed129e94a7b",
}
"""Hugging Face Hub commit of every model."""


@dataclass(frozen=True)
class Case:
    """One model with one input configuration."""

    name: str
    family: str
    model: str
    inputs: str
    dtype: torch.dtype
    batch_size: int
    build: Callable[["Case"], tuple[Any, Any, dict[str, Any]]]
    """Returns the object to tune, the dataset, and extra `tweak` arguments."""
    tweak_kwargs: dict[str, Any] = field(default_factory=dict)


def _random(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(*shape, generator=generator).to(DEVICE, dtype)


def _token_ids(length: int, low: int, high: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(SEED)
    return {
        "input_ids": torch.randint(low, high, (length,), generator=generator).to(DEVICE),
        "attention_mask": torch.ones(length, dtype=torch.long, device=DEVICE),
    }


def _timm(resolution: int) -> Callable[[Case], tuple[Any, Any, dict[str, Any]]]:
    def build(case: Case) -> tuple[Any, Any, dict[str, Any]]:
        import timm

        hub_id = f"timm/{case.model}"
        overlay = {"hf_hub_id": f"{hub_id}@{REVISIONS[hub_id]}"}
        model = timm.create_model(case.model, pretrained=True, pretrained_cfg_overlay=overlay)
        model = model.eval().to(DEVICE, case.dtype)
        return model, _random(3, resolution, resolution, dtype=case.dtype), {}

    return build


def _hf_vision(model_class: str, resolution: int) -> Callable[[Case], tuple[Any, Any, dict[str, Any]]]:
    def build(case: Case) -> tuple[Any, Any, dict[str, Any]]:
        import transformers

        model = getattr(transformers, model_class).from_pretrained(
            case.model, revision=REVISIONS[case.model], dtype=case.dtype
        )
        model = model.eval().to(DEVICE)
        return model, [{"pixel_values": _random(3, resolution, resolution, dtype=case.dtype)}], {}

    return build


def _hf_text(
    length: int, token_ids: tuple[int, int | None] = (1000, None)
) -> Callable[[Case], tuple[Any, Any, dict[str, Any]]]:
    """`token_ids` is the range of the random input ids; None as the end means the vocabulary size."""

    def build(case: Case) -> tuple[Any, Any, dict[str, Any]]:
        from transformers import AutoModel

        model = AutoModel.from_pretrained(case.model, revision=REVISIONS[case.model], dtype=case.dtype)
        model = model.eval().to(DEVICE)
        low, high = token_ids
        return model, [_token_ids(length, low, high or model.config.vocab_size)], {}

    return build


def _wav2vec2(seconds: int) -> Callable[[Case], tuple[Any, Any, dict[str, Any]]]:
    def build(case: Case) -> tuple[Any, Any, dict[str, Any]]:
        from transformers import Wav2Vec2ForCTC

        model = Wav2Vec2ForCTC.from_pretrained(case.model, revision=REVISIONS[case.model], dtype=case.dtype)
        model = model.eval().to(DEVICE)
        return model, [{"input_values": _random(16000 * seconds, dtype=case.dtype)}], {}

    return build


def _whisper_encoder(case: Case) -> tuple[Any, Any, dict[str, Any]]:
    from transformers import WhisperModel

    model = WhisperModel.from_pretrained(case.model, revision=REVISIONS[case.model], dtype=case.dtype)
    model = model.get_encoder().eval().to(DEVICE)
    return model, [{"input_features": _random(model.config.num_mel_bins, 3000, dtype=case.dtype)}], {}


def _diffusion(resolution: int, steps: int) -> Callable[[Case], tuple[Any, Any, dict[str, Any]]]:
    def build(case: Case) -> tuple[Any, Any, dict[str, Any]]:
        from diffusers import DiffusionPipeline

        pipeline = DiffusionPipeline.from_pretrained(case.model, revision=REVISIONS[case.model], torch_dtype=case.dtype)
        pipeline = pipeline.to(DEVICE)
        pipeline.set_progress_bar_config(disable=True)

        def generate(prompt: list[str]) -> Any:
            generator = torch.Generator(DEVICE).manual_seed(SEED)
            return pipeline(
                prompt=prompt,
                height=resolution,
                width=resolution,
                num_inference_steps=steps,
                generator=generator,
                output_type="np",
            ).images

        dataset = [{"prompt": "A photograph of an astronaut riding a horse on the moon"}]
        return pipeline, dataset, {"inference_function": generate}

    return build


_PIPELINE_SEARCH = {"max_depth": 3}

CASES = [
    Case("resnet50-b1", "Image classification", "resnet50.a1_in1k", "224x224", torch.bfloat16, 1, _timm(224)),
    Case("resnet50-b32", "Image classification", "resnet50.a1_in1k", "224x224", torch.bfloat16, 32, _timm(224)),
    Case(
        "vit-base-b1",
        "Image classification",
        "vit_base_patch16_224.augreg2_in21k_ft_in1k",
        "224x224",
        torch.bfloat16,
        1,
        _timm(224),
    ),
    Case(
        "vit-base-b32",
        "Image classification",
        "vit_base_patch16_224.augreg2_in21k_ft_in1k",
        "224x224",
        torch.bfloat16,
        32,
        _timm(224),
    ),
    Case(
        "convnext-tiny-b32", "Image classification", "convnext_tiny.fb_in1k", "224x224", torch.bfloat16, 32, _timm(224)
    ),
    Case(
        "efficientnet-b0-b32",
        "Image classification",
        "efficientnet_b0.ra_in1k",
        "224x224",
        torch.bfloat16,
        32,
        _timm(224),
    ),
    Case(
        "mobilenetv3-b1",
        "Image classification",
        "mobilenetv3_large_100.ra_in1k",
        "224x224",
        torch.bfloat16,
        1,
        _timm(224),
    ),
    Case(
        "segformer-512",
        "Semantic segmentation",
        "nvidia/segformer-b0-finetuned-ade-512-512",
        "512x512",
        torch.bfloat16,
        1,
        _hf_vision("SegformerForSemanticSegmentation", 512),
    ),
    Case(
        "segformer-1024",
        "Semantic segmentation",
        "nvidia/segformer-b0-finetuned-ade-512-512",
        "1024x1024",
        torch.bfloat16,
        1,
        _hf_vision("SegformerForSemanticSegmentation", 1024),
    ),
    Case(
        "depth-anything-518",
        "Depth estimation",
        "depth-anything/Depth-Anything-V2-Small-hf",
        "518x518",
        torch.bfloat16,
        1,
        _hf_vision("AutoModelForDepthEstimation", 518),
    ),
    Case(
        "depth-anything-784",
        "Depth estimation",
        "depth-anything/Depth-Anything-V2-Small-hf",
        "784x784",
        torch.bfloat16,
        1,
        _hf_vision("AutoModelForDepthEstimation", 784),
    ),
    Case("bert-base-s128", "Text encoder", "bert-base-uncased", "128 tokens", torch.bfloat16, 8, _hf_text(128)),
    Case("bert-base-s512", "Text encoder", "bert-base-uncased", "512 tokens", torch.bfloat16, 8, _hf_text(512)),
    Case("distilbert-s128", "Text encoder", "distilbert-base-uncased", "128 tokens", torch.bfloat16, 32, _hf_text(128)),
    Case("e5-large-s512", "Text embedding", "intfloat/e5-large-v2", "512 tokens", torch.bfloat16, 8, _hf_text(512)),
    Case(
        "esm2-150m-s256",
        "Protein language model",
        "facebook/esm2_t30_150M_UR50D",
        "256 residues",
        torch.bfloat16,
        8,
        _hf_text(256, ESM2_AMINO_ACIDS),
    ),
    Case(
        "esm2-150m-s1024",
        "Protein language model",
        "facebook/esm2_t30_150M_UR50D",
        "1024 residues",
        torch.bfloat16,
        2,
        _hf_text(1024, ESM2_AMINO_ACIDS),
    ),
    Case(
        "wav2vec2-5s", "Speech recognition", "facebook/wav2vec2-base-960h", "5 s audio", torch.bfloat16, 1, _wav2vec2(5)
    ),
    Case(
        "wav2vec2-20s",
        "Speech recognition",
        "facebook/wav2vec2-base-960h",
        "20 s audio",
        torch.bfloat16,
        1,
        _wav2vec2(20),
    ),
    Case(
        "whisper-small-encoder",
        "Speech encoder",
        "openai/whisper-small",
        "30 s log-mel",
        torch.bfloat16,
        4,
        _whisper_encoder,
    ),
    Case(
        "sd15-512",
        "Text to image",
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "512x512, 20 steps",
        torch.float16,
        1,
        _diffusion(512, 20),
        _PIPELINE_SEARCH,
    ),
    Case(
        "sd15-768",
        "Text to image",
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "768x768, 20 steps",
        torch.float16,
        1,
        _diffusion(768, 20),
        _PIPELINE_SEARCH,
    ),
    Case(
        "sdxl-1024",
        "Text to image",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "1024x1024, 20 steps",
        torch.float16,
        1,
        _diffusion(1024, 20),
        _PIPELINE_SEARCH,
    ),
]

CASES_BY_NAME = {case.name: case for case in CASES}
