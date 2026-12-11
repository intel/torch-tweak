# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""PyTorch module utilities for parameter counting, device management, and memory offloading."""

import hashlib
import itertools
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

import torch
import torch.nn as nn

from torch_tweak.torch.utils.memory import cleanup_memory


def format_num_parameters(num: int) -> str:
    """Formats a number into human-readable format with appropriate suffixes.

    Args:
        num: The number to format.

    Returns:
        A string representation of the number in human-readable format
        (e.g., "1.2B", "500M", "100K", "50").

    Examples:
        >>> format_num_parameters(1_200_000_000)
        '1.2B'
        >>> format_num_parameters(500_000)
        '500.0K'
        >>> format_num_parameters(50)
        '50'
    """
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.1f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M"
    elif num >= 1_000:
        return f"{num / 1_000:.1f}K"
    else:
        return f"{num}"


FINGERPRINT_THREADS = 4


def _host_values(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().resolve_conj().resolve_neg().reshape(-1).contiguous().cpu()


def _host_digest(values: torch.Tensor) -> bytes:
    return hashlib.sha256(values.view(torch.uint8).numpy()).digest()


def _values_digest(tensor: torch.Tensor) -> bytes:
    return _host_digest(_host_values(tensor))


def weights_fingerprint(module: nn.Module) -> str:
    """Hashes the name, shape, dtype, and every value of every tensor in `module.state_dict()`.

    The values are hashed in logical order, so the memory layout and the device do not change the fingerprint.
    The tensors are hashed in name order, so the order in which the module registered them does not change it either.
    The calling thread copies the tensors to the host one at a time. After a failure of the XPU runtime the next copy
    can hang, and a pool thread that hangs keeps the process from exiting.
    `FINGERPRINT_THREADS` threads hash the copies, since hashing releases the GIL. At most that many copies wait.

    >>> layer = nn.Linear(2, 2)
    >>> before = weights_fingerprint(layer)
    >>> before == weights_fingerprint(layer)
    True
    >>> with torch.no_grad():
    ...     _ = layer.weight.add_(1.0)
    >>> before == weights_fingerprint(layer)
    False
    """
    digest = hashlib.sha256()
    pending: deque[tuple[bytes, Future[bytes]]] = deque()

    def add_oldest() -> None:
        header, values_digest = pending.popleft()
        digest.update(header)
        digest.update(values_digest.result())

    with ThreadPoolExecutor(max_workers=FINGERPRINT_THREADS) as pool:
        for name, tensor in sorted(module.state_dict().items()):
            if len(pending) == FINGERPRINT_THREADS:
                add_oldest()
            header = f"{name}:{tuple(tensor.shape)}:{tensor.dtype};".encode()
            pending.append((header, pool.submit(_host_digest, _host_values(tensor))))
        while pending:
            add_oldest()
    return digest.hexdigest()[:16]


def tensor_digest(tensor: torch.Tensor) -> str:
    """Hashes the shape, dtype, and every value of `tensor`, as `weights_fingerprint` does."""
    return f"{tuple(tensor.shape)}:{tensor.dtype}:{_values_digest(tensor).hex()}"


def count_parameters(module: nn.Module) -> int:
    """Counts the total number of parameters and returns the count as an integer.

    Args:
        module: The PyTorch module to count parameters for.

    Returns:
       The total number of parameters as an integer (e.g., 1200000, 500000, 100).

    Examples:
        >>> import torch.nn as nn
        >>> module = nn.Linear(1000, 100)
        >>> count_parameters(module)
        100100
    """
    num_params = sum(p.numel() for p in module.parameters())
    return num_params


def get_module_device(module: nn.Module) -> Optional["torch.device"]:
    """Get the device of the given module.

    Args:
        module: Module to get the device of.

    Returns:
        The device of the first parameter, or of the first buffer when the module has no parameters.
        None when the module has neither.
    """
    tensor = next(itertools.chain(module.parameters(), module.buffers()), None)
    return None if tensor is None else tensor.device


def offload(model: nn.Module, device: str | torch.device = "meta") -> None:
    """Offload model to meta device and freeing all memory.

    Args:
        model: Model to offload and destroy
        device: Device to offload to
    """
    # Step 1: Move model to meta device
    model.to(device)

    # Step 2: Memory cleanup
    cleanup_memory()
