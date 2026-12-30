# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Runtime dependency patches for the Parakeet RNNT example."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch

_NV_ONE_LOGGER_MODULE = "nv_one_logger.training_telemetry.integration.pytorch_lightning"
_NV_ONE_LOGGER_OLD_SIGNATURE = (
    "    def save_checkpoint(self, filepath: Union[str, Path], weights_only: bool = False, "
    "storage_options: Optional[Any] = None) -> None:"
)
_NV_ONE_LOGGER_NEW_SIGNATURE = (
    "    def save_checkpoint(\n"
    "        self, filepath: Union[str, Path], weights_only: Optional[bool] = None, "
    "storage_options: Optional[Any] = None\n"
    "    ) -> None:"
)


def _nv_one_logger_module_path() -> Path:
    spec = find_spec(_NV_ONE_LOGGER_MODULE)
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError(f"Unable to locate {_NV_ONE_LOGGER_MODULE}")
    return Path(spec.origin)


def patch_nv_one_logger() -> bool:
    """Patch the installed nv-one-logger integration if needed.

    Returns True when the file was modified and False when it was already patched.
    """
    path = _nv_one_logger_module_path()
    source = path.read_text()

    if _NV_ONE_LOGGER_NEW_SIGNATURE in source:
        return False
    if _NV_ONE_LOGGER_OLD_SIGNATURE not in source:
        raise RuntimeError(f"Unexpected {_NV_ONE_LOGGER_MODULE} save_checkpoint signature in {path}")

    path.write_text(source.replace(_NV_ONE_LOGGER_OLD_SIGNATURE, _NV_ONE_LOGGER_NEW_SIGNATURE, 1))
    return True


def nv_one_logger_patch_status() -> str:
    """Return the installed nv-one-logger integration path and patch status."""
    path = _nv_one_logger_module_path()
    modified = patch_nv_one_logger()
    status = "patched" if modified else "already patched"
    return f"{path}: {status}"


def _run_eagerly(obj: Any, *_args: Any, **_kwargs: Any) -> Any:
    return obj


def patch_torch_jit_script() -> bool:
    """Make torch.jit.script return its argument on PyTorch builds without TorchScript.

    NeMo decorates functions with @torch.jit.script at import time, and PyTorch 2.16 removed torch.jit.script.
    Returns True when torch.jit was modified.
    """
    if hasattr(torch.jit, "script"):
        return False
    torch.jit.script = _run_eagerly
    return True


def torch_jit_script_patch_status() -> str:
    """Return the torch.jit.script patch status for this process."""
    if getattr(torch.jit, "script", None) is _run_eagerly:
        return "torch.jit.script: already patched (process-local)"
    if patch_torch_jit_script():
        return "torch.jit.script: patched (process-local)"
    return "torch.jit.script: no patch needed"


def patch_dependencies() -> list[str]:
    """Apply all runtime dependency patches and return their statuses."""
    return [nv_one_logger_patch_status(), torch_jit_script_patch_status()]
