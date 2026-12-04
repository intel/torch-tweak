# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Measure the speedup of tweak on a ResNet model over eager PyTorch."""

import argparse
import os
from logging import basicConfig

import torch
from PIL import Image

import torch_tweak.torch as tt
from resnet.cmd_args import default_image_path
from resnet.model import get_model, get_transform


def get_parser():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Measure the speedup of tweak on a ResNet model")
    parser.add_argument("--model-name", type=str, default="resnet50", help="Name of the model to tune")
    parser.add_argument("--image-path", type=str, default=default_image_path, help="Path to the input image file")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    return parser


def main():
    """Entry point for the script."""
    log_level = os.environ.get("TORCH_TWEAK_LOG_LEVEL", "INFO")
    basicConfig(level=log_level, format="%(asctime)s.%(msecs)03d %(name)s %(message)s", datefmt="%H:%M:%S", force=True)
    args = get_parser().parse_args()

    model = get_model(model_name=args.model_name).to(torch.bfloat16)
    sample = get_transform(model)(Image.open(args.image_path)).to("xpu", torch.bfloat16)

    result = tt.tweak(model, sample, batch_sizes=[args.batch_size])
    print(result)


if __name__ == "__main__":
    main()
