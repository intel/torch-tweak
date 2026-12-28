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
        lshw \
        pciutils \
        python3 \
        python3-dev \
        python3-venv \
        va-driver-all \
        vainfo \
    && apt-get clean all

# Debug symbols for the gdb stacks of run_with_watchdog.sh.
# libigc2-dbgsym and libigdfcl2-dbgsym are left out: they would add 2.5 GB.
# Each -dbgsym package pins the exact version of its library, and the PPA can publish it later,
# so only the installable ones are installed; get_system_info.sh lists them in the test jobs.
RUN for pkg in \
        intel-opencl-icd-dbgsym \
        libc6-dbg \
        libigdgmm12-dbgsym \
        libze1-dbgsym \
        libze-intel-gpu1-dbgsym; \
    do \
        if apt-get install --simulate -y --no-install-recommends "$pkg" > /dev/null 2>&1; then \
            pkgs="${pkgs:-} $pkg"; \
        else \
            echo "Skipping $pkg: not installable now."; \
        fi; \
    done \
    && if [ -n "${pkgs:-}" ]; then apt-get install -y --no-install-recommends $pkgs; fi \
    && apt-get clean all

RUN useradd --create-home --user-group runner

USER runner
WORKDIR /home/runner
