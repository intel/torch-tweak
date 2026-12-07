# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""A cache directory that belongs to one module in one process."""

import os
import shutil
import tempfile
import threading
import weakref
from logging import getLogger
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

logger = getLogger(__name__)

PRIVATE_DIR_PREFIX = "private-"
PRIVATE_DIR_LOCK = ".lock"
_MAX_NAME_PREFIX_BYTES = 200


class _ProcessLifetime:
    """Owner of the private directories of this process, alive until the interpreter exits."""


_PROCESS_LIFETIME = _ProcessLifetime()
_process_dirs: dict[Path, tuple[Path, weakref.finalize]] = {}
_process_dirs_lock = threading.Lock()
_process_dirs_lock_pid = os.getpid()
_forks = 0


def create_private_dir(parent: Path, owner: object) -> tuple[Path, weakref.finalize]:
    """Creates a directory in the existing `parent` that no other module or process uses, removed with `owner`.

    Directories under `parent` left by processes that ended without removing them are removed first.
    The returned finalizer removes the directory when called, and at the latest when the interpreter exits.
    Only the process that created the directory removes it, so a forked child that exits leaves it to the parent.
    """
    _remove_abandoned_private_dirs(parent)
    private_dir = Path(tempfile.mkdtemp(prefix=PRIVATE_DIR_PREFIX, dir=parent))
    try:
        lock = _lock_private_dir(private_dir)
    except OSError:
        shutil.rmtree(private_dir, ignore_errors=True)
        raise
    return private_dir, weakref.finalize(owner, _remove_own_private_dir, private_dir, lock, os.getpid())


def _remove_own_private_dir(path: Path, lock: int | None, creator: int) -> None:
    if os.getpid() == creator:
        _remove_private_dir(path, lock)


def create_module_dir(root: Path, name: str, owner: object) -> Path:
    """Creates a directory for `owner` in the private directory of this process under `root`.

    The directory is removed when `owner` is garbage collected, only in the process that created it,
    and only if that process did not fork since: the child may still use it.
    All modules of a process share one private directory, so the process keeps one lock open however many tune.
    A forked child shares the directory and its lock, so the directory stays while the parent or the child runs.
    The next process that uses `root` removes the private directory of processes that ended.
    """
    root = Path(os.path.realpath(root))
    with _registry_lock():
        _forget_removed_process_dirs()
        process_dir, _ = _process_dirs.get(root, (None, None))
        if process_dir is None:
            root.mkdir(parents=True, exist_ok=True)
            process_dir, remove = create_private_dir(root, _PROCESS_LIFETIME)
            # No later process removes a directory without a lock, so this process removes it at exit.
            remove.atexit = not (process_dir / PRIVATE_DIR_LOCK).exists()
            _process_dirs[root] = process_dir, remove
    prefix = os.fsencode(name)[:_MAX_NAME_PREFIX_BYTES].decode(errors="ignore")
    path = Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=process_dir))
    # At exit, a callback registered before this one may still save `owner` from this directory.
    weakref.finalize(owner, _remove_own_module_dir, path, os.getpid(), _forks).atexit = False
    return path


def release_process_dirs(parent: Path) -> None:
    """Closes the locks of the private directories of this process under `parent`, before `parent` is removed.

    An NFS client keeps a removed file that is still open, so removing `parent` with the lock open fails.
    """
    parent = Path(os.path.realpath(parent))
    with _registry_lock():
        for root, (_, remove) in list(_process_dirs.items()):
            if root.is_relative_to(parent):
                remove()
                del _process_dirs[root]


def _forget_removed_process_dirs() -> None:
    """Closes the locks of process directories that were removed."""
    for root, (process_dir, remove) in list(_process_dirs.items()):
        if not process_dir.is_dir():
            remove()
            del _process_dirs[root]


def _registry_lock() -> threading.Lock:
    """The lock of `_process_dirs`, replaced once in a forked child, where another thread may have held it at the fork.

    A fork callback registered before this module may run before `_after_fork_in_child`, so the lock is replaced on
    first use in the child. `_after_fork_in_child` replaces it before the child starts other threads.
    """
    global _process_dirs_lock, _process_dirs_lock_pid
    if _process_dirs_lock_pid != os.getpid():
        _process_dirs_lock = threading.Lock()
        _process_dirs_lock_pid = os.getpid()
    return _process_dirs_lock


def _count_fork() -> None:
    global _forks
    _forks += 1


def _after_fork_in_child() -> None:
    _count_fork()
    _registry_lock()


if hasattr(os, "register_at_fork"):
    # Odd while a fork runs, so a directory that another fork callback creates is never removed.
    os.register_at_fork(before=_count_fork, after_in_parent=_count_fork, after_in_child=_after_fork_in_child)


def _remove_own_module_dir(path: Path, creator: int, forks: int) -> None:
    if os.getpid() == creator and _forks == forks and forks % 2 == 0:
        shutil.rmtree(path, ignore_errors=True)


def _lock_private_dir(path: Path) -> int | None:
    """Locks `path` until the process closes the returned descriptor or ends in any way, SIGKILL included.

    The lock file gets its final name only after it is locked, so no other process sees it unlocked.
    None when the file system cannot lock it. `path` then has no lock file, and no other process removes it.
    """
    if fcntl is None:
        return None
    pending = path / f"{PRIVATE_DIR_LOCK}-pending"
    descriptor = os.open(pending, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        logger.warning("Cannot lock %s. A process killed before removing it leaves it behind.", path, exc_info=True)
        return None
    try:
        os.rename(pending, path / PRIVATE_DIR_LOCK)
    except OSError:
        os.close(descriptor)
        raise
    return descriptor


def _remove_private_dir(path: Path, lock: int | None) -> None:
    # An NFS client keeps an unlinked file that is still open as `.nfs*`, so `rmtree` would leave `path`.
    try:
        if lock is not None:
            os.close(lock)
    finally:
        shutil.rmtree(path, ignore_errors=True)
    if os.path.exists(path):
        logger.warning("Cannot remove the private directory %s", path)


def _remove_abandoned_private_dirs(parent: Path) -> None:
    """Removes the private directories of processes that ended without removing them, for example on SIGTERM.

    A directory without a lock file is kept: its owner may not have locked it yet.
    """
    if fcntl is None:
        return
    for path in parent.glob(f"{PRIVATE_DIR_PREFIX}*"):
        try:
            descriptor = os.open(path / PRIVATE_DIR_LOCK, os.O_RDWR)
        except OSError:
            continue
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(descriptor)
            continue
        logger.info("Removing the private directory of an ended process: %s", path)
        _remove_private_dir(path, descriptor)
