# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Tests for model state storage functionality."""

import shutil
from collections import namedtuple
from pathlib import Path

import pytest
import torch

from torch_tweak.torch.checkpoint.local_torch_storage import LocalTorchStorage
from torch_tweak.torch.checkpoint.storage_tasks import (
    ARTIFACT_PREFIX,
    STATE_DICT_FILE,
    TT_EXTENSION,
    SaveTask,
    ShaSumsLoadTask,
    ShaSumsSaveTask,
    TorchLoadTask,
    TorchSaveTask,
    calculate_file_sha_hash,
    get_sha_sums_path,
)


def do_test_save_load_torch_task(storage, checkpoint_path, compress_checkpoint=True, sha_type="256"):
    state_dict = {"a": 1, "b": 2}

    storage.save(checkpoint_path, state_dict)

    if compress_checkpoint:
        assert (checkpoint_path.with_name(checkpoint_path.name + TT_EXTENSION)).exists()
        internal_sha_sums = get_sha_sums_path(checkpoint_path, sha_type)
        assert internal_sha_sums.exists()
        external_sha_sums = internal_sha_sums.parent.parent / internal_sha_sums.name
        assert external_sha_sums.exists()
    else:
        assert checkpoint_path.exists()

    loaded_state_dict = storage.load(checkpoint_path)
    assert loaded_state_dict == state_dict


def test_save_load_torch_task_defaults(tmp_path):
    checkpoint_path = tmp_path / "test"
    do_test_save_load_torch_task(LocalTorchStorage(), checkpoint_path)


def test_save_load_torch_task_custom_base_path(tmp_path):
    checkpoint_path = Path("test")
    do_test_save_load_torch_task(LocalTorchStorage(base_folder=tmp_path), tmp_path / checkpoint_path)


def test_save_load_torch_task_custom_extension(tmp_path):
    checkpoint_path = tmp_path / "test.my_extension"
    do_test_save_load_torch_task(LocalTorchStorage(base_folder=checkpoint_path), checkpoint_path)


def test_save_load_torch_task_without_compression(tmp_path):
    checkpoint_path = tmp_path / "test"
    do_test_save_load_torch_task(
        LocalTorchStorage(compress_checkpoint=False), checkpoint_path, compress_checkpoint=False
    )


@pytest.mark.parametrize("sha_type", ["256", "512"])
def test_save_load_torch_task_sha(tmp_path, sha_type):
    """Test LocalTorchStorage with SHA-512."""
    checkpoint_path = tmp_path / "test"
    do_test_save_load_torch_task(
        LocalTorchStorage(sha_type=sha_type),
        checkpoint_path,
        sha_type=sha_type,
    )


def _save_with_artifact(base_folder: Path, artifact_dir: Path, state_dict: dict | None = None) -> dict:
    artifact = artifact_dir / "openvino"
    artifact.mkdir(parents=True)
    (artifact / "model.xml").write_text("ir")
    state_dict = {"backends": [{"ov_model_dir": artifact}], **(state_dict or {})}
    LocalTorchStorage(base_folder=base_folder).save("model.tt", state_dict)
    return state_dict


@pytest.mark.parametrize(("compress_checkpoint", "saved"), [(True, "model.tt"), (False, "model")])
def test_a_moved_checkpoint_loads_its_artifacts_from_where_it_is(tmp_path, compress_checkpoint, saved):
    storage = LocalTorchStorage(base_folder=tmp_path / "dev", compress_checkpoint=compress_checkpoint)
    artifact = tmp_path / "cache" / "openvino"
    artifact.mkdir(parents=True)
    (artifact / "model.xml").write_text("ir")
    storage.save("model.tt", {"backends": [{"ov_model_dir": artifact}]})
    shutil.move(tmp_path / "dev" / saved, tmp_path / saved)
    shutil.rmtree(tmp_path / "dev")

    loaded = LocalTorchStorage(base_folder=tmp_path, compress_checkpoint=compress_checkpoint).load("model.tt")

    ov_model_dir = Path(loaded["backends"][0]["ov_model_dir"])
    assert ov_model_dir == tmp_path / "model" / "1_openvino"
    assert (ov_model_dir / "model.xml").read_text() == "ir"


def test_a_checkpoint_loads_from_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _save_with_artifact(Path("checkpoints"), tmp_path / "cache")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    loaded = LocalTorchStorage(base_folder=tmp_path / "checkpoints").load("model.tt")

    assert (Path(loaded["backends"][0]["ov_model_dir"]) / "model.xml").read_text() == "ir"


def test_loading_keeps_a_string_that_equals_an_artifact_name(tmp_path):
    _save_with_artifact(tmp_path, tmp_path / "cache", {"name": "1_openvino"})

    assert LocalTorchStorage(base_folder=tmp_path).load("model.tt")["name"] == "1_openvino"


def test_saving_keeps_the_artifact_paths_of_the_caller(tmp_path):
    artifact = tmp_path / "cache" / "openvino"
    artifact.mkdir(parents=True)
    (artifact / "model.xml").write_text("ir")
    backend = {"ov_model_dir": artifact}

    LocalTorchStorage(base_folder=tmp_path).save("model.tt", {"backends": [({}, backend)]})

    assert backend["ov_model_dir"] == artifact


def test_a_rejected_save_keeps_the_artifact_paths_of_the_caller_in_a_named_tuple(tmp_path):
    artifact = tmp_path / "cache" / "openvino"
    artifact.mkdir(parents=True)
    (artifact / "model.xml").write_text("ir")
    backend = {"ov_model_dir": artifact}
    entry = namedtuple("Entry", ["config", "backend"])

    with pytest.raises(ValueError, match="weights_only"):
        LocalTorchStorage(base_folder=tmp_path).save("model.tt", {"backends": [entry({}, backend)]})

    assert backend["ov_model_dir"] == artifact


def test_loading_a_checkpoint_without_its_artifact_raises(tmp_path):
    _save_with_artifact(tmp_path, tmp_path / "cache")
    shutil.rmtree(tmp_path / "model" / "1_openvino")

    with pytest.raises(FileNotFoundError, match="missing from the checkpoint"):
        TorchLoadTask().load(tmp_path / "model")


def test_loading_an_artifact_path_out_of_the_checkpoint_raises(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (tmp_path / "outside").mkdir()
    TorchSaveTask().save(folder, {"backends": [{"ov_model_dir": f"{ARTIFACT_PREFIX}../outside"}]})

    with pytest.raises(ValueError, match="outside of the checkpoint"):
        TorchLoadTask().load(folder)


def test_the_sha_sums_file_names_files_relative_to_the_checkpoint_folder(tmp_path):
    _save_with_artifact(tmp_path, tmp_path / "cache")

    lines = get_sha_sums_path(tmp_path / "model").read_text(encoding="utf-8").splitlines()

    assert {"1_openvino/model.xml", "state_dict.pt"} <= {line.split("  ", 1)[1] for line in lines}


def test_the_sha_check_passes_for_files_in_a_subfolder_named_like_the_checkpoint(tmp_path):
    folder = tmp_path / "model"
    (folder / "model").mkdir(parents=True)
    (folder / "model" / "weights.bin").write_text("weights")
    ShaSumsSaveTask().save(folder, {})

    ShaSumsLoadTask().load(folder)


def _write_sums(folder: Path, lines: dict[str, Path]) -> None:
    sums = "".join(f"{calculate_file_sha_hash(file)}  {stored}\n" for stored, file in lines.items())
    get_sha_sums_path(folder).write_text(sums, encoding="utf-8")


def test_a_sha_sums_file_that_names_a_file_outside_the_checkpoint_is_rejected(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / STATE_DICT_FILE).write_text("state")
    (tmp_path / "outside.txt").write_text("outside")
    _write_sums(folder, {STATE_DICT_FILE: folder / STATE_DICT_FILE, "../outside.txt": tmp_path / "outside.txt"})

    with pytest.raises(ValueError, match="outside of it"):
        ShaSumsLoadTask().load(folder)


def test_saving_passes_the_state_dict_metadata_of_a_module_to_the_save_tasks(tmp_path):
    received = []

    class RecordTask(SaveTask):
        def save(self, path, state_dict):
            received.append(state_dict["module"])

    module_state = torch.nn.Linear(1, 1).state_dict()
    storage = LocalTorchStorage(base_folder=tmp_path)
    storage.save_tasks.append(RecordTask())

    storage.save("model.tt", {"module": module_state})

    assert received[0]._metadata == module_state._metadata


class _Pair(tuple):
    def __new__(cls, first, second):
        return super().__new__(cls, (first, second))


class _NamedDict(dict):
    def __init__(self, name, items):
        super().__init__(items)
        self.name = name


class _FrozenDict(dict):
    def __setitem__(self, key, value):
        raise TypeError("frozen")


class _NamedList(list):
    def __init__(self, name, items):
        super().__init__(items)
        self.name = name


@pytest.mark.parametrize("value", [_Pair(1, 2), _NamedDict("a", {"b": 1}), _FrozenDict(b=1), _NamedList("a", [1])])
def test_a_container_subclass_in_a_rejected_save_keeps_its_error(tmp_path, value):
    with pytest.raises(ValueError, match="weights_only"):
        LocalTorchStorage(base_folder=tmp_path).save("model.tt", {"value": value})


def test_a_checkpoint_saved_with_paths_at_save_time_is_rejected(tmp_path):
    old_folder = tmp_path / "old" / "model"
    old_folder.mkdir(parents=True)
    (old_folder / STATE_DICT_FILE).write_text("state")
    folder = tmp_path / "model"
    shutil.copytree(old_folder, folder)
    _write_sums(folder, {str(old_folder / STATE_DICT_FILE): old_folder / STATE_DICT_FILE})

    with pytest.raises(ValueError, match="outside of it"):
        ShaSumsLoadTask().load(folder)


def test_the_sha_check_ignores_a_copy_of_a_missing_file_in_the_working_directory(tmp_path, monkeypatch):
    folder = tmp_path / "model"
    (folder / "backup").mkdir(parents=True)
    (folder / STATE_DICT_FILE).write_text("state")
    (folder / "backup" / "weights.bin").write_text("weights")
    _write_sums(folder, {STATE_DICT_FILE: folder / STATE_DICT_FILE, "weights.bin": folder / "backup" / "weights.bin"})
    monkeypatch.chdir(folder / "backup")

    with pytest.raises(FileNotFoundError, match="weights.bin"):
        ShaSumsLoadTask().load(folder)
