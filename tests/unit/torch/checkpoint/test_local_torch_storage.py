# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Tests for model state storage functionality."""

from pathlib import Path

import pytest

from torch_tweak.torch.checkpoint.local_torch_storage import LocalTorchStorage
from torch_tweak.torch.checkpoint.storage_tasks import (
    STATE_DICT_FILE,
    TT_EXTENSION,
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


def test_saving_again_replaces_the_checkpoint_folder(tmp_path):
    storage = LocalTorchStorage(base_folder=tmp_path)
    storage.save("model.tt", {"a": 1})

    storage.save("model.tt", {"a": 2})

    assert storage.load("model.tt") == {"a": 2}


def test_saving_next_to_a_model_folder_keeps_its_files(tmp_path):
    model_folder = tmp_path / "sdxl"
    model_folder.mkdir()
    (model_folder / "diffusion_pytorch_model.safetensors").write_text("weights")

    with pytest.raises(FileExistsError):
        LocalTorchStorage().save(tmp_path / "sdxl.tt", {"a": 1})

    assert [p.name for p in model_folder.iterdir()] == ["diffusion_pytorch_model.safetensors"]


def test_loading_next_to_a_model_folder_keeps_its_files(tmp_path):
    LocalTorchStorage(base_folder=tmp_path / "saved").save("sdxl.tt", {"a": 1})
    (tmp_path / "saved" / "sdxl.tt").rename(tmp_path / "sdxl.tt")
    model_folder = tmp_path / "sdxl"
    model_folder.mkdir()
    (model_folder / STATE_DICT_FILE).write_text("weights")

    with pytest.raises(FileExistsError, match="is not a Torch Tweak checkpoint folder"):
        LocalTorchStorage(base_folder=tmp_path).load("sdxl.tt")

    assert (model_folder / STATE_DICT_FILE).read_text() == "weights"


def test_loading_extracts_through_a_symlink_to_an_empty_folder(tmp_path):
    LocalTorchStorage(base_folder=tmp_path / "saved").save("model.tt", {"a": 1})
    (tmp_path / "saved" / "model.tt").rename(tmp_path / "model.tt")
    (tmp_path / "other_disk").mkdir()
    (tmp_path / "model").symlink_to(tmp_path / "other_disk")

    assert LocalTorchStorage(base_folder=tmp_path).load("model.tt") == {"a": 1}


def test_saving_again_after_a_failed_save_replaces_the_partial_folder(tmp_path):
    artifact = tmp_path / "openvino"
    artifact.mkdir()
    (artifact / "model.bin").write_text("ir")
    storage = LocalTorchStorage(base_folder=tmp_path / "checkpoints")
    with pytest.raises(ValueError, match="weights_only=True"):
        storage.save("model.tt", {"ov": artifact, "bad": object()})

    storage.save("model.tt", {"a": 1})

    assert storage.load("model.tt") == {"a": 1}
