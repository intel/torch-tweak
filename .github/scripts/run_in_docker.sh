#!/usr/bin/env bash

# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Runs a workflow step script ($1) in $BMG_IMAGE as the runner user, with the step's environment.
# The GPU (BMG_GPU) and the SYS_PTRACE capability (BMG_SYS_PTRACE) are on unless set to 0.
# HOME is $BMG_HOME, by default $RUNNER_TEMP/container-home.

set -euo pipefail

home=${BMG_HOME:-$RUNNER_TEMP/container-home}
mkdir -p "$home" "$RUNNER_TEMP/container-tmp"

env_args=()
while IFS= read -r name; do
  env_args+=(--env "$name")
done < <(compgen -e)

docker_args=(--user "$(id -u):$(id -g)")
if [ "${BMG_GPU:-1}" != 0 ]; then
  render_gid=$(stat -c %g /dev/dri/renderD* | sort -u)
  if [ "$(echo "$render_gid" | wc -l)" -ne 1 ]; then
    echo "::error::/dev/dri/renderD* belong to more than one group: $render_gid"
    exit 1
  fi
  docker_args+=(--device=/dev/dri --group-add "$render_gid")
fi
if [ "${BMG_SYS_PTRACE:-1}" != 0 ]; then
  # Lets gdb in run_with_watchdog.sh attach to a hung example.
  docker_args+=(--cap-add=SYS_PTRACE)
fi

exec docker run --rm \
  "${docker_args[@]}" \
  --volume "$RUNNER_WORKSPACE:$RUNNER_WORKSPACE" \
  --volume "$RUNNER_TEMP:$RUNNER_TEMP" \
  --volume "$RUNNER_TOOL_CACHE:$RUNNER_TOOL_CACHE" \
  --volume "$RUNNER_TEMP/container-tmp:/tmp" \
  --workdir "$PWD" \
  "${env_args[@]}" \
  --env "HOME=$home" \
  --env "USER=$(id -un)" \
  --entrypoint /bin/bash \
  "$BMG_IMAGE" --noprofile --norc -e -o pipefail "$1"
