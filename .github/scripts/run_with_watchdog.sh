#!/bin/sh

# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Usage: run_with_watchdog.sh SECONDS COMMAND [ARG...]
#
# Runs COMMAND and fails with exit code 124 when it runs longer than SECONDS.
# On timeout, prints the native stack of every thread of COMMAND and of its children with gdb.
# Then sends SIGABRT, so a Python child started with PYTHONFAULTHANDLER=1 prints its Python stack.
# gdb needs ptrace, which a container gets with --cap-add=SYS_PTRACE.
#
# WATCHDOG_DEBUG_PACKAGES lists apt packages with debug symbols, installed only on timeout.
# Each one gets its own apt-get call, so a failed download does not cost the others.

set -u

limit=$1
shift
command_line="$*"
marker=$(mktemp -u)

install_debug_packages() {
    for package in ${WATCHDOG_DEBUG_PACKAGES:-}; do
        echo "Installing $package"
        DEBIAN_FRONTEND=noninteractive timeout 600 apt-get install -y -qq "$package" > /dev/null 2>&1 ||
            echo "::warning::Could not install $package"
    done
}

dump_and_abort() {
    targets="$1 $(cat /proc/"$1"/task/*/children)"
    echo "::error::Did not finish in $limit seconds: $command_line"
    install_debug_packages
    for target in $targets; do
        echo "Native stack of process $target: $(tr '\0' ' ' < "/proc/$target/cmdline")"
        gdb -p "$target" -batch -nx -iex "set debuginfod enabled off" -ex "thread apply all bt" 2>&1
    done
    touch "$marker"
    # shellcheck disable=SC2086
    kill -ABRT $targets
}

"$@" &
pid=$!

(
    sleep "$limit" &
    sleep_pid=$!
    trap 'kill "$sleep_pid" 2>/dev/null; exit' TERM
    wait "$sleep_pid" && dump_and_abort "$pid"
) &
watcher=$!

wait "$pid"
status=$?
kill "$watcher" 2>/dev/null
wait "$watcher"

if [ -e "$marker" ]; then
    rm -f "$marker"
    exit 124
fi
exit "$status"
