# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Ubuntu with the Intel GPU driver stack for the jobs on the BMG runner.
# Built and published by .github/workflows/ci_image_gpu.yml.

FROM ubuntu:26.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update -y \
    && apt-get install -y software-properties-common \
    && add-apt-repository -y ppa:kobuk-team/intel-graphics \
    && apt-get update -y \
    && apt-get install -y \
        build-essential \
        clinfo \
        git \
        hwinfo \
        intel-gsc \
        intel-media-va-driver-non-free \
        intel-metrics-discovery \
        intel-ocloc \
        intel-opencl-icd \
        libmfx-gen1 \
        libva-glx2 \
        libvpl2 \
        libvpl-tools \
        libze1 \
        libze-dev \
        libze-intel-gpu1 \
        va-driver-all \
        vainfo \
    && rm -rf /var/lib/apt/lists/*
