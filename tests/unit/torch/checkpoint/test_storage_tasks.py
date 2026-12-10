# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Tests for model state storage functionality."""

import dataclasses
import os
import shutil
import stat
import threading
import zipfile
from collections import OrderedDict, namedtuple
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from tests.toy_models.torch_models import ToyTorchModel
from torch_tweak.torch.checkpoint.checkpoint_header import write_header
from torch_tweak.torch.checkpoint.storage_tasks import (
    _WEIGHTS_ONLY_SAFE_LEAF_TYPES,
    EXTRACTION_PREFIX,
    STATE_DICT_FILE,
    TT_EXTENSION,
    CopyBackendArtifactsTask,
    MakeFolderTask,
    ShaSumsLoadTask,
    ShaSumsSaveTask,
    TorchLoadTask,
    TorchSaveTask,
    UnzipLoadTask,
    ZipSaveTask,
    _assert_weights_only_safe,
    _paths_as_str,
    check_checkpoint_valid,
    get_sha_sums_path,
    is_weights_only_safe,
    torch_load_checkpoint,
)
from torch_tweak.utils.permissions import SECURE_DIR_MODE, SECURE_FILE_MODE

try:
    import fcntl
except ImportError:
    fcntl = None


@contextmanager
def permissive_umask():
    """Temporarily remove umask restrictions so tests catch inherited permissions."""
    old_umask = os.umask(0)
    try:
        yield
    finally:
        os.umask(old_umask)


def file_mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_save_load_torch_task(tmp_path):
    model = ToyTorchModel(is_linear=True)
    save_task = TorchSaveTask()
    load_task = TorchLoadTask()

    orig_state_dict = model.state_dict()
    orig_state_dict["extra_data"] = "for testing"

    save_task.save(tmp_path, orig_state_dict)
    state_dict = load_task.load(tmp_path)

    assert state_dict.keys() == orig_state_dict.keys()
    assert state_dict["extra_data"] == orig_state_dict["extra_data"]


def test_torch_save_task_stores_paths_as_str(tmp_path):
    artifact = tmp_path / "model.xml"

    TorchSaveTask().save(tmp_path, {"artifact": artifact})
    state_dict = TorchLoadTask().load(tmp_path)

    assert type(state_dict["artifact"]) is str
    assert state_dict["artifact"] == str(artifact)


def test_torch_save_task_converts_nested_paths(tmp_path):
    state_dict = {"backends": [{"artifact": tmp_path / "a.xml"}, {"artifact": tmp_path / "b.xml"}]}

    TorchSaveTask().save(tmp_path, state_dict)
    loaded = TorchLoadTask().load(tmp_path)

    assert [entry["artifact"] for entry in loaded["backends"]] == [str(tmp_path / "a.xml"), str(tmp_path / "b.xml")]


def test_torch_save_task_does_not_mutate_state_dict(tmp_path):
    artifact = tmp_path / "model.xml"
    state_dict = {"artifact": artifact, "backends": [{"artifact": artifact}]}

    TorchSaveTask().save(tmp_path, state_dict)

    assert state_dict["artifact"] is artifact
    assert state_dict["backends"][0]["artifact"] is artifact


def test_torch_save_task_output_loads_weights_only(tmp_path):
    model = ToyTorchModel(is_linear=True)
    state_dict = {
        "artifact": tmp_path / "model.xml",
        "module": model.state_dict(),
        "device": torch.device("cpu"),
    }

    TorchSaveTask().save(tmp_path, state_dict)
    loaded = torch.load(tmp_path / STATE_DICT_FILE, weights_only=True)

    assert loaded["artifact"] == str(tmp_path / "model.xml")


@dataclasses.dataclass
class _UserData:
    """Stands in for a custom object that only its own class can reconstruct."""

    x: int = 1


class _DictSubclass(dict):
    """Stands in for transformers ModelOutput, which forward() returns for HF models."""


@pytest.mark.parametrize(
    "state_dict,expected_path",
    [
        pytest.param({"data": _UserData()}, r"state_dict\['data'\]", id="dataclass"),
        pytest.param({"record": namedtuple("Record", "x")(1)}, r"state_dict\['record'\]", id="namedtuple"),
        pytest.param({"out": _DictSubclass(logits=1)}, r"state_dict\['out'\]", id="dict-subclass"),
        pytest.param({"samples": [(torch.zeros(2), _UserData())]}, r"state_dict\['samples'\]\[0\]\[1\]", id="nested"),
        pytest.param({namedtuple("Record", "x")(1): "v"}, r"state_dict\[<key Record\(x=1\)>\]", id="dict-key"),
    ],
)
def test_torch_save_task_rejects_unloadable_values(state_dict, expected_path, tmp_path):
    """Values needing their own class at load time must be named by path and never reach the disk."""
    with pytest.raises(ValueError, match=rf"{expected_path}.*weights_only=True"):
        TorchSaveTask().save(tmp_path, state_dict)

    assert not (tmp_path / STATE_DICT_FILE).exists()


# One sample per entry of _WEIGHTS_ONLY_SAFE_LEAF_TYPES, plus every container the guard
# traverses. Shared by the soundness test and the coverage test below so they cannot drift.
_SAFE_SAMPLE_VALUES = {
    "none": None,
    "bool": True,
    "int": 1,
    "float": 1.0,
    "complex": 1 + 2j,
    "str": "hello",
    "bytes": b"hi",
    "bytearray": bytearray(b"hi"),
    "tensor": torch.zeros(2),
    "parameter": torch.nn.Parameter(torch.zeros(2)),
    "size": torch.Size([1, 2]),
    "dtype": torch.float32,
    "device": torch.device("cpu"),
    "list": [1, 2, torch.ones(3)],
    "tuple": (1, "a"),
    "ordered-dict": OrderedDict(weight=torch.zeros(2)),
    "nested": {"a": [1, (2, 3)]},
}


@pytest.mark.parametrize("value", _SAFE_SAMPLE_VALUES.values(), ids=_SAFE_SAMPLE_VALUES.keys())
def test_accepted_values_really_survive_a_weights_only_load(value, tmp_path):
    """Whatever the guard accepts, torch must load.

    The guard may be stricter than torch, but never laxer: accepting something torch then
    refuses is what produces a checkpoint that fails hours later, at load time. This pins
    the allowlist to the real torch behaviour, so a torch upgrade that narrows it breaks
    the build instead of a user's checkpoint.
    """
    state_dict = {"value": value}
    _assert_weights_only_safe(state_dict)

    path = tmp_path / "probe.pt"
    torch.save(state_dict, path)
    torch.load(path, weights_only=True)


def test_every_safe_leaf_type_is_checked_against_torch():
    """Adding a leaf type without a sample value above would leave it unverified."""
    sampled = {type(value) for value in _SAFE_SAMPLE_VALUES.values()}

    assert set(_WEIGHTS_ONLY_SAFE_LEAF_TYPES) <= sampled


def test_paths_as_str_converts_every_container_the_guard_traverses(tmp_path):
    """_paths_as_str and _assert_weights_only_safe must agree on what is reachable."""
    state_dict = {
        "mapping": OrderedDict(artifact=tmp_path / "a.xml"),
        "list": [tmp_path / "b.xml"],
        "tuple": (tmp_path / "c.xml",),
        "untouched": (1, "a"),
    }

    result = _paths_as_str(state_dict)

    assert result["mapping"] == {"artifact": str(tmp_path / "a.xml")}
    assert type(result["mapping"]) is OrderedDict
    assert result["list"] == [str(tmp_path / "b.xml")]
    assert result["tuple"] == (str(tmp_path / "c.xml"),)
    assert result["untouched"] == (1, "a")
    _assert_weights_only_safe(result)


def test_paths_as_str_leaves_dict_keys_alone(tmp_path):
    """Rewriting a key would silently change it, so keys are reported by the guard instead."""
    key = tmp_path / "a.xml"

    assert _paths_as_str({key: 1}) == {key: 1}
    with pytest.raises(ValueError, match="weights_only=True"):
        TorchSaveTask().save(tmp_path, {key: 1})


def _write_pre_weights_only_checkpoint(path):
    """Write a checkpoint in the old format, holding a PosixPath that torch now refuses."""
    torch.save({"ov_model_dir": path.parent / "ov"}, path)


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(_write_pre_weights_only_checkpoint, id="pre-weights-only"),
        pytest.param(lambda path: path.write_bytes(b"not a checkpoint at all"), id="garbage"),
        pytest.param(lambda path: path.write_bytes(b""), id="empty"),
    ],
)
def test_torch_load_checkpoint_reports_unreadable_files_uniformly(write, tmp_path):
    """torch raises UnpicklingError, EOFError or RuntimeError here; all must reach the user alike."""
    path = tmp_path / STATE_DICT_FILE
    write(path)

    with pytest.raises(ValueError, match="have to be rebuilt") as excinfo:
        torch_load_checkpoint(path)

    # Chained, so the wrapper cannot hide which object torch actually refused.
    assert excinfo.value.__cause__ is not None


def test_torch_load_task_explains_pre_weights_only_checkpoints(tmp_path):
    _write_pre_weights_only_checkpoint(tmp_path / STATE_DICT_FILE)

    with pytest.raises(ValueError, match="have to be rebuilt"):
        TorchLoadTask().load(tmp_path)


def test_make_folder_task_overwrite(tmp_path):
    """Test MakeFolderTask with overwrite=True."""
    folder_path = tmp_path / "test_folder"

    # Create the folder task with overwrite=True
    make_folder_task = MakeFolderTask(overwrite=True)

    # Test creating a new folder
    make_folder_task.save(folder_path, {})
    assert folder_path.exists()
    assert folder_path.is_dir()

    # Test that trying to create the same folder again overwrites it
    make_folder_task.save(folder_path, {})
    assert folder_path.exists()
    assert folder_path.is_dir()


def test_make_folder_task_no_overwrite(tmp_path):
    """Test MakeFolderTask with overwrite=False."""
    folder_path = tmp_path / "test_folder"

    # Create the folder task with overwrite=False
    make_folder_task = MakeFolderTask(overwrite=False)

    # Test creating a new folder
    make_folder_task.save(folder_path, {})
    assert folder_path.exists()
    assert folder_path.is_dir()

    # Test that trying to create the same folder again raises FileExistsError
    with pytest.raises(FileExistsError, match=f"Folder {folder_path} already exists"):
        make_folder_task.save(folder_path, {})


def test_make_folder_task_uses_secure_permissions(tmp_path):
    """Test MakeFolderTask does not inherit permissive directory permissions."""
    folder_path = tmp_path / "test_folder"

    with permissive_umask():
        MakeFolderTask().save(folder_path, {})

    assert file_mode(folder_path) == SECURE_DIR_MODE


def test_copy_backend_artifacts_uses_secure_permissions(tmp_path):
    """Test copied backend artifacts do not preserve permissive source permissions."""
    source_file = tmp_path / "artifact.bin"
    source_file.write_text("artifact")
    source_file.chmod(0o666)

    target_path = tmp_path / "checkpoint"
    with permissive_umask():
        MakeFolderTask().save(target_path, {})
        state_dict = {"artifact": source_file}
        CopyBackendArtifactsTask().save(target_path, state_dict)

    copied_file = state_dict["artifact"]
    assert file_mode(target_path) == SECURE_DIR_MODE
    assert file_mode(copied_file) == SECURE_FILE_MODE


def test_copy_backend_artifact_directory_uses_secure_permissions(tmp_path):
    """Test copied artifact directories are normalized to secure permissions."""
    source_dir = tmp_path / "artifact_dir"
    source_dir.mkdir()
    nested_file = source_dir / "nested.bin"
    nested_file.write_text("artifact")
    source_dir.chmod(0o777)
    nested_file.chmod(0o666)

    target_path = tmp_path / "checkpoint"
    with permissive_umask():
        MakeFolderTask().save(target_path, {})
        state_dict = {"artifact_dir": source_dir}
        CopyBackendArtifactsTask().save(target_path, state_dict)

    copied_dir = state_dict["artifact_dir"]
    assert file_mode(copied_dir) == SECURE_DIR_MODE
    assert file_mode(copied_dir / "nested.bin") == SECURE_FILE_MODE


@pytest.mark.parametrize("sha_type", ["256", "512"])
def test_sha_sums_save_task(tmp_path, sha_type):
    # Create test files
    test_file1 = tmp_path / "test_file1.txt"
    test_file2 = tmp_path / "test_file2.txt"
    test_file1.write_text("content1")
    test_file2.write_text("content2")

    sha_sums_save_task = ShaSumsSaveTask(sha_type=sha_type)
    sha_sums_save_task.save(tmp_path, {})

    # Check that sha_sums.txt was created (default)
    sha_sums_file = get_sha_sums_path(tmp_path, sha_type)
    assert sha_sums_file.exists()

    sha_sums_load_task = ShaSumsLoadTask(sha_type=sha_type)
    result = sha_sums_load_task.load(tmp_path)

    # Should return empty dict on success
    assert result == {}

    # modify content of a file
    test_file1.write_text("modified_content")

    with pytest.raises(ValueError, match="Failed to verify SHA hashes for files"):
        sha_sums_load_task.load(tmp_path)

    # remove sha_sums.txt
    sha_sums_file.unlink()

    with pytest.raises(FileNotFoundError, match="SHA hash file not found"):
        sha_sums_load_task.load(tmp_path)


def test_sha_sums_save_task_uses_secure_permissions(tmp_path):
    """Test SHA sums files do not inherit permissive file permissions."""
    test_file = tmp_path / "test_file.txt"
    test_file.write_text("content")

    with permissive_umask():
        ShaSumsSaveTask().save(tmp_path, {})

    assert file_mode(get_sha_sums_path(tmp_path, "256")) == SECURE_FILE_MODE


@pytest.mark.parametrize("checkpoint", ["valid", "invalid", "missing"])
def test_zip_unzip_tasks(tmp_path, checkpoint):
    """Test ZipSaveTask and UnzipLoadTask functionality."""
    # Create test files and subdirectories
    test_file1 = tmp_path / "test_file1.txt"
    test_file2 = tmp_path / "test_file2.txt"
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    test_file3 = subdir / "test_file3.txt"

    test_file1.write_text("content1")
    test_file2.write_text("content2")
    test_file3.write_text("content3")

    # Sha256 file should be copied aside zip
    sha_sums = ShaSumsSaveTask()
    sha_sums.save(tmp_path, {})

    # Test zip save task
    zip_save_task = ZipSaveTask()
    zip_save_task.save(tmp_path, {})

    # Check that zip file was created
    zip_file = tmp_path.with_suffix(TT_EXTENSION)
    assert zip_file.exists()
    sha_sums_file = get_sha_sums_path(tmp_path, "256")
    assert sha_sums_file.exists()

    if checkpoint == "missing":
        # remove completely
        shutil.rmtree(tmp_path)  # noqa: F821
    elif checkpoint == "invalid":
        # remove one file
        test_file1.unlink()  # noqa: F821
        # modify sha_sums file
        sha_sums_file.write_text("invalid_sha_sums")
    else:
        pass  # leave checkpoint as is

    # Test unzip load task
    unzip_load_task = UnzipLoadTask()
    result = unzip_load_task.load(tmp_path)

    # Should return empty dict on success
    assert result == {}

    # Check that files were extracted correctly
    extract_path = tmp_path.with_suffix("")
    assert extract_path.exists()
    assert extract_path.is_dir()

    # Verify all files are present and have correct content
    extracted_file1 = extract_path / "test_file1.txt"
    extracted_file2 = extract_path / "test_file2.txt"
    extracted_subdir = extract_path / "subdir"
    extracted_file3 = extracted_subdir / "test_file3.txt"

    assert extracted_file1.exists()
    assert extracted_file2.exists()
    assert extracted_subdir.exists()
    assert extracted_file3.exists()

    assert extracted_file1.read_text() == "content1"
    assert extracted_file2.read_text() == "content2"
    assert extracted_file3.read_text() == "content3"

    # Test that non-existent zip file raises FileNotFoundError
    non_existent_path = tmp_path / "non_existent"
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        unzip_load_task.load(non_existent_path)


def test_zip_unzip_tasks_use_secure_permissions(tmp_path):
    """Test zip checkpoints and extracted objects do not inherit permissive permissions."""
    source_file = tmp_path / "test_file.txt"
    source_file.write_text("content")
    ShaSumsSaveTask().save(tmp_path, {})

    with permissive_umask():
        ZipSaveTask().save(tmp_path, {})

    zip_file = tmp_path.with_suffix(TT_EXTENSION)
    aside_sha_file = tmp_path.parent / get_sha_sums_path(tmp_path, "256").name
    assert file_mode(zip_file) == SECURE_FILE_MODE
    assert file_mode(aside_sha_file) == SECURE_FILE_MODE

    shutil.rmtree(tmp_path)
    with permissive_umask():
        UnzipLoadTask().load(tmp_path)

    assert file_mode(tmp_path) == SECURE_DIR_MODE
    assert file_mode(tmp_path / "test_file.txt") == SECURE_FILE_MODE


def test_check_checkpoint_valid_nonexistent_path(tmp_path):
    """Test check_checkpoint_valid with a path that doesn't exist."""
    nonexistent_path = tmp_path / "nonexistent_checkpoint"

    result = check_checkpoint_valid(nonexistent_path)
    assert result is False


def test_check_checkpoint_valid_no_sha_sums_files(tmp_path):
    """Test check_checkpoint_valid with no sha_sums files."""
    # Create a directory but no sha files
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()

    result = check_checkpoint_valid(test_dir)
    assert result is False


def _write_archive(path: Path, files: dict[str, str]) -> None:
    with path.with_name(path.name + TT_EXTENSION).open("wb") as fp:
        write_header(fp, {})
        with zipfile.ZipFile(fp, "w") as zip_fp:
            for name, content in files.items():
                zip_fp.writestr(name, content)


def test_check_checkpoint_valid_no_archive(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    get_sha_sums_path(test_dir).write_text("test_content")

    assert check_checkpoint_valid(test_dir) is False


def test_check_checkpoint_valid_same_files(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    (test_dir / "1_openvino").mkdir(parents=True)
    (test_dir / "1_openvino" / "model.bin").write_text("weights")
    _write_archive(test_dir, {"1_openvino/": "", "1_openvino/model.bin": "weights"})

    assert check_checkpoint_valid(test_dir) is True


def test_check_checkpoint_valid_a_missing_file(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    (test_dir / "state_dict.pt").write_text("state")
    _write_archive(test_dir, {"state_dict.pt": "state", "weights.bin": "weights"})

    assert check_checkpoint_valid(test_dir) is False


def test_check_checkpoint_valid_a_file_with_other_content_of_the_same_size(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    (test_dir / "weights.bin").write_text("content2")
    _write_archive(test_dir, {"weights.bin": "content1"})

    assert check_checkpoint_valid(test_dir) is False


def test_check_checkpoint_valid_a_symlink_to_a_file_outside(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    (tmp_path / "outside.bin").write_text("weights")
    (test_dir / "weights.bin").symlink_to(tmp_path / "outside.bin")
    _write_archive(test_dir, {"weights.bin": "weights"})

    assert check_checkpoint_valid(test_dir) is False


def _save_compressed(path: Path, weights: bytes, sha_type: str = "256") -> None:
    path.mkdir(parents=True)
    (path / STATE_DICT_FILE).write_bytes(weights)
    ShaSumsSaveTask(sha_type=sha_type).save(path, {})
    ZipSaveTask(environment={}).save(path, {})


@pytest.mark.parametrize("sha_type", ["256", "512"])
def test_loading_an_extracted_checkpoint_does_not_extract_it_again(tmp_path, sha_type):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"weights", sha_type)
    os.utime(test_dir / STATE_DICT_FILE, (1, 1))
    before = (test_dir / STATE_DICT_FILE).stat()

    assert check_checkpoint_valid(test_dir) is True
    assert UnzipLoadTask(environment={}).load(test_dir) == {}
    after = (test_dir / STATE_DICT_FILE).stat()
    assert (after.st_ino, after.st_mtime) == (before.st_ino, before.st_mtime)


def test_loading_extracts_a_replaced_archive(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"v1")
    other_dir = tmp_path / "other" / "test_checkpoint"
    _save_compressed(other_dir, b"v2")
    shutil.copy(other_dir.with_name(other_dir.name + TT_EXTENSION), test_dir.with_name(test_dir.name + TT_EXTENSION))

    UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / STATE_DICT_FILE).read_bytes() == b"v2"


def test_loading_extracts_a_file_changed_after_extraction_again(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"v1")
    (test_dir / STATE_DICT_FILE).write_bytes(b"v2")

    UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / STATE_DICT_FILE).read_bytes() == b"v1"


def test_loading_secures_an_extracted_checkpoint(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"weights")
    test_dir.chmod(0o777)
    (test_dir / STATE_DICT_FILE).chmod(0o666)

    UnzipLoadTask(environment={}).load(test_dir)

    assert file_mode(test_dir) == SECURE_DIR_MODE
    assert file_mode(test_dir / STATE_DICT_FILE) == SECURE_FILE_MODE


def test_loading_secures_the_subfolders_of_an_extracted_checkpoint(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _write_archive(test_dir, {"subdir/weights.bin": "weights"})
    UnzipLoadTask(environment={}).load(test_dir)
    (test_dir / "subdir").chmod(0o755)

    UnzipLoadTask(environment={}).load(test_dir)

    assert file_mode(test_dir / "subdir") == SECURE_DIR_MODE


def test_loading_keeps_the_modes_it_cannot_change(tmp_path, monkeypatch):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"weights")
    (test_dir / STATE_DICT_FILE).chmod(0o644)

    def read_only(self, mode):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(Path, "chmod", read_only)

    UnzipLoadTask(environment={}).load(test_dir)

    assert file_mode(test_dir / STATE_DICT_FILE) == 0o644


def test_loading_an_entry_with_dot_dot_keeps_the_modes_outside(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o755)
    outside.chmod(0o755)
    test_dir = tmp_path / "test_checkpoint"
    (test_dir / "subdir").mkdir(parents=True)
    (test_dir / "weights.bin").write_text("weights")
    _write_archive(test_dir, {"subdir/../../outside/../test_checkpoint/weights.bin": "weights"})

    with pytest.raises(ValueError, match="Zip slip"):
        UnzipLoadTask(environment={}).load(test_dir)

    assert file_mode(outside) == 0o755


@pytest.mark.skipif(fcntl is None, reason="needs fcntl")
def test_loading_waits_for_another_load_of_the_same_checkpoint(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"weights")
    loader = threading.Thread(target=UnzipLoadTask(environment={}).load, args=(test_dir,))

    with test_dir.with_name(test_dir.name + TT_EXTENSION).open("rb") as other_load:
        fcntl.flock(other_load.fileno(), fcntl.LOCK_EX)
        loader.start()
        loader.join(timeout=0.5)
        waited = loader.is_alive()
    loader.join(timeout=10)

    assert waited
    assert not loader.is_alive()


def test_check_checkpoint_valid_a_missing_empty_folder(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    (test_dir / "state_dict.pt").write_text("state")
    _write_archive(test_dir, {"state_dict.pt": "state", "empty/": ""})

    assert check_checkpoint_valid(test_dir) is False


def test_check_checkpoint_valid_a_folder_entry_that_is_a_symlink_to_a_folder_outside(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    (tmp_path / "outside").mkdir()
    (test_dir / "1_openvino").symlink_to(tmp_path / "outside", target_is_directory=True)
    _write_archive(test_dir, {"1_openvino/": ""})

    assert check_checkpoint_valid(test_dir) is False


def test_loading_leaves_the_old_file_of_a_running_model_unchanged(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"v1")
    os.link(test_dir / STATE_DICT_FILE, tmp_path / "mapped_by_a_running_model")
    other_dir = tmp_path / "other" / "test_checkpoint"
    _save_compressed(other_dir, b"v2")
    shutil.copy(other_dir.with_name(other_dir.name + TT_EXTENSION), test_dir.with_name(test_dir.name + TT_EXTENSION))

    UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / STATE_DICT_FILE).read_bytes() == b"v2"
    assert (tmp_path / "mapped_by_a_running_model").read_bytes() == b"v1"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_loading_extracts_a_file_that_cannot_be_read_again(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"v1")
    (test_dir / STATE_DICT_FILE).chmod(0o200)

    UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / STATE_DICT_FILE).read_bytes() == b"v1"
    assert file_mode(test_dir / STATE_DICT_FILE) == SECURE_FILE_MODE


def test_loading_an_extracted_checkpoint_with_secure_modes_changes_no_mode(tmp_path, monkeypatch):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"weights")
    UnzipLoadTask(environment={}).load(test_dir)

    def fail_chmod(*args, **kwargs):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(Path, "chmod", fail_chmod)

    assert UnzipLoadTask(environment={}).load(test_dir) == {}


@pytest.mark.skipif(fcntl is None, reason="needs fcntl")
def test_loading_extracts_when_the_file_system_cannot_lock(tmp_path, monkeypatch):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"v1")
    shutil.rmtree(test_dir)

    def fail_flock(*args):
        raise OSError(9, "Bad file descriptor")

    monkeypatch.setattr(fcntl, "flock", fail_flock)

    UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / STATE_DICT_FILE).read_bytes() == b"v1"


@pytest.mark.skipif(fcntl is None, reason="needs fcntl")
def test_loading_an_extracted_checkpoint_does_not_wait_for_another_load_that_checks_it(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"weights")
    loader = threading.Thread(target=UnzipLoadTask(environment={}).load, args=(test_dir,))

    with test_dir.with_name(test_dir.name + TT_EXTENSION).open("rb") as other_load:
        fcntl.flock(other_load.fileno(), fcntl.LOCK_SH)
        loader.start()
        loader.join(timeout=10)
        finished = not loader.is_alive()

    assert finished


def test_a_failed_extraction_keeps_the_old_files_it_did_not_reach(tmp_path, monkeypatch):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    (test_dir / "a.bin").write_text("old a")
    (test_dir / "b.bin").write_text("old b")
    _write_archive(test_dir, {"a.bin": "new a", "b.bin": "new b"})
    zip_open = zipfile.ZipFile.open

    def fail_on_b(self, member, *args, **kwargs):
        if getattr(member, "filename", member) == "b.bin":
            raise OSError("No space left on device")
        return zip_open(self, member, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", fail_on_b)

    with pytest.raises(OSError, match="No space left on device"):
        UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / "a.bin").read_text() == "new a"
    assert (test_dir / "b.bin").read_text() == "old b"
    assert [p.name for p in test_dir.iterdir() if p.name.startswith(EXTRACTION_PREFIX)] == []


def test_loading_rejects_an_absolute_entry_before_it_changes_a_file(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    (test_dir / "legacy.bin").write_text("user")
    _write_archive(test_dir, {"legacy.bin": "new", str(test_dir / "legacy.bin"): "new"})

    with pytest.raises(ValueError, match="Zip slip"):
        UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / "legacy.bin").read_text() == "user"


def test_loading_creates_the_empty_folders_of_the_archive(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _write_archive(test_dir, {"weights.bin": "weights", "empty/": ""})

    UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / "empty").is_dir()


def test_loading_renames_each_file_from_a_temporary_file_in_its_folder(tmp_path, monkeypatch):
    test_dir = tmp_path / "test_checkpoint"
    _write_archive(test_dir, {"weights.bin": "weights", "subdir/more.bin": "more"})
    renames = []
    replace = os.replace

    def record(source, destination):
        renames.append((Path(source), Path(destination)))
        replace(source, destination)

    monkeypatch.setattr(os, "replace", record)

    UnzipLoadTask(environment={}).load(test_dir)

    assert len(renames) == 2
    for source, destination in renames:
        assert source.parent == destination.parent
        assert source.name.startswith(".tt-extract-")


def test_extraction_keeps_the_mode_of_a_file_that_is_not_in_the_archive(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    test_dir.mkdir()
    other = test_dir / ".tt-extract-other"
    other.write_text("other")
    other.chmod(0o644)
    _write_archive(test_dir, {"weights.bin": "weights"})

    UnzipLoadTask(environment={}).load(test_dir)

    assert file_mode(other) == 0o644


def test_loading_rejects_an_entry_named_dot(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _write_archive(test_dir, {".": "body"})

    with pytest.raises(ValueError, match="Zip slip"):
        UnzipLoadTask(environment={}).load(test_dir)

    assert not test_dir.exists()


def test_loading_extracts_into_a_folder_whose_parent_is_read_only(tmp_path):
    parent = tmp_path / "parent"
    test_dir = parent / "test_checkpoint"
    _save_compressed(test_dir, b"weights")
    (test_dir / STATE_DICT_FILE).write_bytes(b"changed")
    parent.chmod(0o555)

    try:
        UnzipLoadTask(environment={}).load(test_dir)
    finally:
        parent.chmod(0o755)

    assert (test_dir / STATE_DICT_FILE).read_bytes() == b"weights"


def test_loading_rejects_an_entry_with_dot_dot_before_it_changes_a_file(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    (test_dir / "subdir").mkdir(parents=True)
    (test_dir / "legacy.bin").write_text("user")
    _write_archive(test_dir, {"legacy.bin": "new", "subdir/../legacy.bin": "new"})

    with pytest.raises(ValueError, match="Zip slip"):
        UnzipLoadTask(environment={}).load(test_dir)

    assert (test_dir / "legacy.bin").read_text() == "user"


@pytest.mark.skipif(fcntl is None, reason="needs fcntl")
def test_loading_waits_for_another_load_that_extracts_and_keeps_its_files(tmp_path):
    test_dir = tmp_path / "test_checkpoint"
    _save_compressed(test_dir, b"weights")
    shutil.rmtree(test_dir)
    results = []
    loader = threading.Thread(target=lambda: results.append(UnzipLoadTask(environment={}).load(test_dir)))

    with test_dir.with_name(test_dir.name + TT_EXTENSION).open("rb") as other_load:
        fcntl.flock(other_load.fileno(), fcntl.LOCK_SH)
        loader.start()
        loader.join(timeout=0.5)
        extracted_while_checked = test_dir.exists()
        with zipfile.ZipFile(other_load) as zip_fp:
            zip_fp.extractall(test_dir)
        inode = (test_dir / STATE_DICT_FILE).stat().st_ino
    loader.join(timeout=10)

    assert not extracted_while_checked
    assert results == [{}]
    assert (test_dir / STATE_DICT_FILE).stat().st_ino == inode


@pytest.mark.parametrize("sha_type", ["256", "512"])
def test_get_sha_sums_path(sha_type):
    """Test get_sha_sums_path function."""
    path = Path("/test/path")

    # Test SHA-256 (default)
    sha_path = get_sha_sums_path(path, sha_type)
    assert sha_path == path / (path.stem + f"_sha{sha_type}_sums.txt")


class _Opaque:
    pass


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        ({"x": [torch.ones(1), Path("a")]}, True),
        ({"x": [torch.ones(1), _Opaque()]}, False),
    ],
    ids=["tensors-and-paths", "opaque-object"],
)
def test_is_weights_only_safe(obj, expected):
    assert is_weights_only_safe(obj) is expected
