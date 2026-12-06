# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for the private cache directory of a module."""

import os
import shutil
import subprocess  # nosec B404
import sys
import threading
import time
from pathlib import Path

import pytest

from torch_tweak.torch.module import private_dir
from torch_tweak.torch.module.private_dir import (
    PRIVATE_DIR_LOCK,
    create_module_dir,
    create_private_dir,
    release_process_dirs,
)


class Owner:
    pass


def test_the_finalizer_removes_the_directory_in_the_process_that_created_it(tmp_path):
    owner = Owner()
    path, remove = create_private_dir(tmp_path, owner)

    remove()

    assert not path.exists()


def test_the_finalizer_keeps_the_directory_in_a_forked_child(tmp_path, monkeypatch):
    owner = Owner()
    path, remove = create_private_dir(tmp_path, owner)
    monkeypatch.setattr(private_dir.os, "getpid", lambda: os.getppid())

    remove()

    assert path.is_dir()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc/self/fd")
def test_modules_of_one_process_share_one_lock(tmp_path):
    owners = [Owner() for _ in range(3)]
    create_module_dir(tmp_path, "warmup", Owner())
    open_before = len(os.listdir("/proc/self/fd"))

    module_dirs = [create_module_dir(tmp_path, "linear", owner) for owner in owners]

    assert len(os.listdir("/proc/self/fd")) == open_before
    assert len({module_dir.parent for module_dir in module_dirs}) == 1
    assert (module_dirs[0].parent / PRIVATE_DIR_LOCK).is_file()


def test_a_module_directory_is_removed_when_its_owner_is_collected(tmp_path):
    owner = Owner()
    module_dir = create_module_dir(tmp_path, "linear", owner)

    del owner

    assert not module_dir.exists()
    assert module_dir.parent.is_dir()


COLLECT_AFTER_FORK = """
import os
import sys
from pathlib import Path
from torch_tweak.torch.module import private_dir

owner = private_dir._ProcessLifetime()
module_dir = private_dir.create_module_dir(Path(sys.argv[1]), "linear", owner)
child = os.fork()
if child == 0:
    os._exit(0)
os.waitpid(child, 0)
del owner
print(module_dir.is_dir())
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_module_directory_stays_when_its_owner_is_collected_after_a_fork(tmp_path):
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", COLLECT_AFTER_FORK, str(tmp_path)], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "True"


COLLECT_IN_AN_EARLIER_FORK_CALLBACK = """
import os
import sys
from pathlib import Path

owners = []
os.register_at_fork(after_in_parent=owners.clear)
from torch_tweak.torch.module import private_dir

owners.append(private_dir._ProcessLifetime())
module_dir = private_dir.create_module_dir(Path(sys.argv[1]), "linear", owners[0])
child = os.fork()
if child == 0:
    os._exit(0)
os.waitpid(child, 0)
print(module_dir.is_dir())
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_module_directory_stays_when_a_fork_callback_registered_earlier_collects_its_owner(tmp_path):
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", COLLECT_IN_AN_EARLIER_FORK_CALLBACK, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "True"


CREATE_IN_AN_EARLIER_BEFORE_FORK_CALLBACK = """
import os
import sys
from pathlib import Path

created = {}


def tune_before_fork():
    created["owner"] = private_dir._ProcessLifetime()
    created["module_dir"] = private_dir.create_module_dir(Path(sys.argv[1]), "linear", created["owner"])


os.register_at_fork(before=tune_before_fork)
from torch_tweak.torch.module import private_dir

child = os.fork()
if child == 0:
    os._exit(0)
os.waitpid(child, 0)
module_dir = created.pop("module_dir")
created.clear()
print(module_dir.is_dir())
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_module_directory_created_by_a_before_fork_callback_stays_when_its_owner_is_collected(tmp_path):
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", CREATE_IN_AN_EARLIER_BEFORE_FORK_CALLBACK, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "True"


CREATE_AND_COLLECT_IN_EARLIER_FORK_CALLBACKS = """
import os
import sys
from pathlib import Path

created = {}


def tune_before_fork():
    created["owner"] = private_dir._ProcessLifetime()
    created["module_dir"] = private_dir.create_module_dir(Path(sys.argv[1]), "linear", created["owner"])


os.register_at_fork(before=tune_before_fork, after_in_parent=lambda: created.pop("owner"))
from torch_tweak.torch.module import private_dir

child = os.fork()
if child == 0:
    os._exit(0)
os.waitpid(child, 0)
print(created["module_dir"].is_dir())
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_module_directory_stays_when_earlier_fork_callbacks_create_it_and_collect_its_owner(tmp_path):
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", CREATE_AND_COLLECT_IN_EARLIER_FORK_CALLBACKS, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "True"


KEEP_THE_LOCK_TAKEN_IN_AN_EARLIER_CHILD_CALLBACK = """
import os

locks = []
os.register_at_fork(after_in_child=lambda: locks.append(private_dir._registry_lock()))
from torch_tweak.torch.module import private_dir

child = os.fork()
if child == 0:
    os._exit(0 if private_dir._registry_lock() is locks[0] else 1)
_, status = os.waitpid(child, 0)
print(os.waitstatus_to_exitcode(status) == 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_keeps_the_registry_lock_that_an_earlier_child_callback_took():
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", KEEP_THE_LOCK_TAKEN_IN_AN_EARLIER_CHILD_CALLBACK],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "True"


COLLECT_IN_A_FORKED_CHILD = """
import os
import sys
from pathlib import Path
from torch_tweak.torch.module import private_dir

child = os.fork()
if child == 0:
    owner = private_dir._ProcessLifetime()
    module_dir = private_dir.create_module_dir(Path(sys.argv[1]), "linear", owner)
    del owner
    os._exit(1 if module_dir.exists() else 0)
_, status = os.waitpid(child, 0)
print(os.waitstatus_to_exitcode(status) == 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_removes_the_module_directory_it_created_when_its_owner_is_collected(tmp_path):
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", COLLECT_IN_A_FORKED_CHILD, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "True"


CREATE_WITHOUT_LOCK_AND_EXIT = """
import sys
from pathlib import Path
from torch_tweak.torch.module import private_dir

private_dir.fcntl = None
owner = private_dir._ProcessLifetime()
private_dir.create_module_dir(Path(sys.argv[1]), "linear", owner)
"""


def test_a_process_removes_its_directory_at_exit_when_it_cannot_lock_it(tmp_path):
    subprocess.run([sys.executable, "-c", CREATE_WITHOUT_LOCK_AND_EXIT, str(tmp_path)], check=True)  # nosec B603

    assert list(tmp_path.iterdir()) == []


def test_creating_a_module_directory_keeps_the_mode_of_the_cache_directory(tmp_path):
    tmp_path.chmod(0o755)

    create_module_dir(tmp_path, "linear", Owner())

    assert tmp_path.stat().st_mode & 0o777 == 0o755


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc/self/fd")
def test_a_new_process_directory_closes_the_lock_of_the_removed_one(tmp_path):
    first = create_module_dir(tmp_path, "linear", Owner())
    open_before = len(os.listdir("/proc/self/fd"))
    shutil.rmtree(first.parent)

    second = create_module_dir(tmp_path, "linear", Owner())

    assert second.parent != first.parent
    assert len(os.listdir("/proc/self/fd")) == open_before


def test_a_relative_cache_directory_follows_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    owner = Owner()
    monkeypatch.chdir(tmp_path / "a")
    create_module_dir(Path("cache"), "linear", owner)
    monkeypatch.chdir(tmp_path / "b")

    module_dir = create_module_dir(Path("cache"), "linear", owner)

    assert module_dir.parent.parent == tmp_path / "b" / "cache"


def test_threads_that_tune_at_once_share_one_process_directory(tmp_path, monkeypatch):
    create = private_dir.create_private_dir

    def slow_create(parent, owner):
        time.sleep(0.1)
        return create(parent, owner)

    monkeypatch.setattr(private_dir, "create_private_dir", slow_create)
    owners = [Owner(), Owner()]
    threads = [threading.Thread(target=create_module_dir, args=(tmp_path, "linear", owner)) for owner in owners]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(list(tmp_path.glob("private-*"))) == 1


FORK_WHILE_LOCKED = """
import os
import sys
import threading
from pathlib import Path
from torch_tweak.torch.module import private_dir

held = threading.Event()
release = threading.Event()


def hold():
    with private_dir._process_dirs_lock:
        held.set()
        release.wait()


thread = threading.Thread(target=hold)
thread.start()
held.wait()
pid = os.fork()
if pid == 0:
    private_dir.create_module_dir(Path(sys.argv[1]), "linear", private_dir._PROCESS_LIFETIME)
    os._exit(0)
release.set()
thread.join()
_, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status))
"""


CREATE_IN_AN_EARLIER_CHILD_CALLBACK_WHILE_LOCKED = """
import os
import sys
import threading
from pathlib import Path


def create_in_child():
    private_dir.create_module_dir(Path(sys.argv[1]), "linear", private_dir._PROCESS_LIFETIME)


os.register_at_fork(after_in_child=create_in_child)
from torch_tweak.torch.module import private_dir

held = threading.Event()
release = threading.Event()


def hold():
    with private_dir._process_dirs_lock:
        held.set()
        release.wait()


thread = threading.Thread(target=hold)
thread.start()
held.wait()
pid = os.fork()
if pid == 0:
    os._exit(0)
release.set()
thread.join()
_, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status))
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("script", [FORK_WHILE_LOCKED, CREATE_IN_AN_EARLIER_CHILD_CALLBACK_WHILE_LOCKED])
def test_a_child_forked_while_another_thread_holds_the_registry_can_create_a_directory(tmp_path, script):
    subprocess.run(  # nosec B603
        [sys.executable, "-c", script, str(tmp_path)], check=True, timeout=30
    )


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc/self/fd")
def test_releasing_the_cache_directory_closes_the_lock_and_removes_the_directory(tmp_path):
    open_before = len(os.listdir("/proc/self/fd"))
    module_dir = create_module_dir(tmp_path / "cache" / "tunable-modules", "linear", Owner())

    release_process_dirs(tmp_path / "cache")

    assert len(os.listdir("/proc/self/fd")) == open_before
    assert not module_dir.parent.exists()


def test_a_cache_path_through_a_symlink_and_dot_dot_is_resolved_as_the_kernel_does(tmp_path):
    (tmp_path / "right" / "subdir").mkdir(parents=True)
    (tmp_path / "left").mkdir()
    (tmp_path / "left" / "alias").symlink_to(tmp_path / "right" / "subdir")
    owner = Owner()

    module_dir = create_module_dir(tmp_path / "left" / "alias" / ".." / "cache", "linear", owner)

    assert module_dir.parent.parent == tmp_path / "right" / "cache"


def test_a_long_module_name_fits_in_a_directory_name(tmp_path):
    owner = Owner()

    module_dir = create_module_dir(tmp_path, "x" * 250, owner)

    assert module_dir.is_dir()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc/self/fd")
def test_a_new_process_directory_closes_the_locks_of_removed_ones_under_other_cache_directories(tmp_path):
    first = create_module_dir(tmp_path / "first", "linear", Owner())
    open_before = len(os.listdir("/proc/self/fd"))
    shutil.rmtree(first.parent)

    create_module_dir(tmp_path / "second", "linear", Owner())

    assert len(os.listdir("/proc/self/fd")) == open_before


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc/self/fd")
def test_creating_a_directory_closes_the_lock_of_a_removed_one_under_another_live_cache_directory(tmp_path):
    owner = Owner()
    create_module_dir(tmp_path / "second", "linear", owner)
    first = create_module_dir(tmp_path / "first", "linear", Owner())
    open_before = len(os.listdir("/proc/self/fd"))
    shutil.rmtree(first.parent)

    create_module_dir(tmp_path / "second", "linear", owner)

    assert len(os.listdir("/proc/self/fd")) == open_before - 1
