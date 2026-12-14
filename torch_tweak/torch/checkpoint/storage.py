# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Storage abstract base class."""

from pathlib import Path

from torch_tweak.torch.checkpoint.storage_tasks import TT_EXTENSION, LoadTask, SaveTask, copy_containers


class Storage:
    """Base class to save/load state dict."""

    def __init__(self, save_tasks: list[SaveTask], load_tasks: list[LoadTask]):
        """Initialize the storage.

        Args:
            save_tasks: The tasks to perform when saving.
            load_tasks: The tasks to perform when loading.
        """
        self.save_tasks = list(filter(None, save_tasks))
        self.load_tasks = list(filter(None, load_tasks))

    def save(self, path: str | Path, state_dict: dict) -> None:
        """Save the state dictionary to the specified path.

        Args:
            path: The path where the state dictionary should be saved - either a directory or a checkpoint file.
            state_dict: The state dictionary to save.
        """
        path = self._get_target_folder_path(path)
        # Save tasks rewrite the dicts in place, and a module may return dicts it keeps using.
        state_dict = copy_containers(state_dict)
        for task in self.save_tasks:
            task.save(path, state_dict)

    def load(self, path: str | Path) -> dict:
        """Load a state dictionary from the specified path.

        Args:
            path: The path from where the state dictionary should be loaded- either a directory or a checkpoint file.

        Returns:
            dict: The loaded state dictionary.
        """
        path = self._get_target_folder_path(path)

        state_dict = {}
        for task in self.load_tasks:
            state_dict.update(task.load(path))
        return state_dict

    def _get_target_folder_path(self, path: str | Path) -> Path:
        """Get the target folder path.

        Args:
            path: The folder or a checkpoint file.

        Returns:
            The target folder path.
        """
        if not isinstance(path, Path):
            path = Path(path)

        if path.suffix == TT_EXTENSION:
            path = path.with_suffix("")
        return path
