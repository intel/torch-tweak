# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for temporary library logging settings."""

import warnings

import pytest

from torch_tweak.utils.logging import libraries_logging


def test_libraries_logging_keeps_warning_filters():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="set before")

        with libraries_logging(True):
            warnings.filterwarnings("error", message="set inside")

        with pytest.raises(UserWarning, match="set before"):
            warnings.warn("set before", stacklevel=1)
        with pytest.raises(UserWarning, match="set inside"):
            warnings.warn("set inside", stacklevel=1)
