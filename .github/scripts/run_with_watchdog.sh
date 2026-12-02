#!/bin/sh

# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Usage: run_with_watchdog.sh SECONDS COMMAND [ARG...]
#
# Runs COMMAND and fails with exit code 124 when it runs longer than SECONDS.
# On timeout, prints the native stack of every thread of COMMAND and of its children with gdb.
# Then sends SIGABRT to the descendants of COMMAND, so a Python process started with PYTHONFAULTHANDLER=1
# prints its Python stack, and after a grace period sends SIGKILL to COMMAND and its descendants.
# gdb needs ptrace, which a container gets with --cap-add=SYS_PTRACE.

set -u

limit=$1
shift
command_line="$*"
# gdb waits forever to attach to a process in an uninterruptible wait.
gdb_limit=120
abort_grace=10

children() {
    cat /proc/"$1"/task/*/children 2>/dev/null
}

descendants() {
    for child in $(children "$1"); do
        echo "$child"
        descendants "$child"
    done
}

dump_and_kill() {
    echo "::error::Did not finish in $limit seconds: $command_line"
    for target in "$1" $(children "$1"); do
        echo "Native stack of process $target: $(tr '\0' ' ' < "/proc/$target/cmdline" 2>/dev/null)"
        timeout -k 5 "$gdb_limit" \
            gdb -p "$target" -batch -nx -iex "set debuginfod enabled off" -ex "thread apply all bt" 2>&1
    done
    # SIGABRT skips a COMMAND with descendants, so uv exits only after its Python child has printed its stack.
    # The list is taken first, because descendants of an exited process move to init.
    tree=$(descendants "$1")
    # shellcheck disable=SC2086
    kill -ABRT ${tree:-$1} 2>/dev/null
    sleep "$abort_grace"
    tree="$tree $(descendants "$1")"
    # shellcheck disable=SC2086
    kill -KILL "$1" $tree 2>/dev/null
}

"$@" &
pid=$!

(
    elapsed=0
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$elapsed" -ge "$limit" ]; then
            dump_and_kill "$pid"
            exit 124
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
) &
watcher=$!

wait "$pid"
status=$?
wait "$watcher" || status=124
exit "$status"
