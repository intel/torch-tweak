# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Ubuntu with the Intel GPU driver stack for the jobs on the BMG runner.
# Built and published by .github/workflows/rebuild_docker_images.yml.

FROM registry.hub.docker.com/library/ubuntu:26.04@sha256:d66b366dac61b575bee2aef07e9c26e8070096fbe84a3d4d3eb0da069b5d76db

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
    && apt-get clean all \
    && rm -rf /var/lib/apt/lists/*
