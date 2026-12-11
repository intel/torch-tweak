#!/usr/bin/env bash

# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Job containers start before steps can read the runner's user and GPU group.
env_args=()
while IFS= read -r name; do
  env_args+=(--env "$name")
done < <(compgen -e)

options=()
if [ "${BMG_GPU:-false}" = true ]; then
  options+=(--device=/dev/dri --group-add "$BMG_RENDER_GID")
fi
if [ "${BMG_SYS_PTRACE:-false}" = true ]; then
  options+=(--cap-add=SYS_PTRACE)
fi

exec docker run --rm \
  --user "$BMG_UID:$BMG_GID" \
  "${options[@]}" \
  --volume "$RUNNER_WORKSPACE:$RUNNER_WORKSPACE" \
  --volume "$RUNNER_TEMP:$RUNNER_TEMP" \
  --volume "$RUNNER_TOOL_CACHE:$RUNNER_TOOL_CACHE" \
  --volume "$RUNNER_TEMP/container-tmp:/tmp" \
  --workdir "$PWD" \
  "${env_args[@]}" \
  --env "HOME=${BMG_HOME:-$RUNNER_TEMP/container-home}" \
  --entrypoint /bin/bash \
  "$BMG_IMAGE" --noprofile --norc -e -o pipefail "$1"
