# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for temporary library logging settings."""

import warnings

import pytest

from torch_tweak.utils.logging import libraries_logging


@pytest.mark.parametrize("fail", [False, True])
def test_libraries_logging_restores_warning_policy(fail):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        if fail:
            with pytest.raises(ValueError, match="load failed"), libraries_logging(True):
                raise ValueError("load failed")
        else:
            with libraries_logging(True):
                pass

        with pytest.raises(RuntimeWarning, match="invalid result"):
            warnings.warn("invalid result", RuntimeWarning, stacklevel=1)
