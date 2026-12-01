# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Ubuntu with the Intel GPU driver stack for the jobs on the BMG runner.

# Note: digest/hash is taken from: https://hub.docker.com/_/ubuntu/tags
FROM registry.hub.docker.com/library/ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update -y \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends ca-certificates software-properties-common \
    && add-apt-repository -y ppa:kobuk-team/intel-graphics \
    # main/debug holds the -dbgsym packages.
    && sed -i 's|^Components: main$|Components: main main/debug|' \
        /etc/apt/sources.list.d/kobuk-team-ubuntu-intel-graphics-*.sources \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends \
        build-essential \
        clinfo \
        gdb \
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
        vainfo

# Debug symbols for the gdb stacks of run_with_watchdog.sh.
# libigc2-dbgsym and libigdfcl2-dbgsym are left out: they would add 2.5 GB.
# Each -dbgsym package pins the exact version of its library, and the PPA can publish it later.
RUN apt-get install -y --no-install-recommends \
    intel-opencl-icd-dbgsym \
    libc6-dbg \
    libigdgmm12-dbgsym \
    libze1-dbgsym \
    libze-intel-gpu1-dbgsym \
    || echo "::warning::Debug symbols not installed; gdb stacks of a hung example lack file and line."

RUN apt-get clean all \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --user-group runner

USER runner
WORKDIR /home/runner
