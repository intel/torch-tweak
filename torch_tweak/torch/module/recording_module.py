# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# NOTE: This file has been modified by Intel Corporation.
"""Inplace wrap modules."""

import atexit
import itertools
import logging
import tempfile
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from torch_tweak.torch.config import TorchTweakConfig
from torch_tweak.torch.config import config as global_config
from torch_tweak.torch.module.graph_spec import GraphSpec
from torch_tweak.torch.module.output_capturing import call_and_check_collected_outputs
from torch_tweak.torch.module.sample_metadata import SampleMetadata
from torch_tweak.torch.utils.path_utils import sanitize_filename
from torch_tweak.utils.permissions import secure_file

INPUT_METADATA_PREFIX = "input"
OUTPUT_METADATA_PREFIX = "output"

logger = logging.getLogger(__name__)

Sample = tuple[tuple, dict]

_LIVE_RECORDINGS: "weakref.WeakSet[RecordingModule]" = weakref.WeakSet()


@atexit.register
def _cleanup_live_recordings() -> None:
    """Releases the samples of every recording still alive when the process exits."""
    for recording in list(_LIVE_RECORDINGS):
        recording.cleanup()


class RecordingModule:
    """Module that records samples for tuning."""

    def __init__(
        self,
        module: torch.nn.Module,
        name: str,
        config: TorchTweakConfig | None = None,
    ) -> None:
        """Initialize BaseModule.

        Args:
            module: module to be tuned.
            name: name of the module.
            config: Configuration for the module, if not provided, global config is used.
        """
        super().__init__()
        if not isinstance(module, torch.nn.Module):
            raise TypeError("Only torch modules are supported.")

        self._module = module
        self._name = name
        self._config = config if config is not None else global_config
        self._forward_call = module.__call__

        self._samples = defaultdict(list)
        self._total_num_samples = 0

        # make temp directory to store samples, it has to be a field so that is not prematurely removed
        tempdir_prefix = sanitize_filename(self._name)
        self._temp_dir = tempfile.TemporaryDirectory(prefix=f"{tempdir_prefix}_")
        _LIVE_RECORDINGS.add(self)
        self._samples_dir = Path(self._temp_dir.name)
        self._graph_specs: OrderedDict[SampleMetadata, GraphSpec] = OrderedDict()
        self._graphs_counter = itertools.count()
        self.adds_to_collected_outputs = False
        self._dtypes_before_calls: defaultdict[str, set[torch.dtype]] = defaultdict(set)
        self._dtypes_after_calls: defaultdict[str, set[torch.dtype]] = defaultdict(set)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Record a sample and run the module.

        Before calling forward, we need to make input sample metadata and a copy of args and kwargs, since the
        forward call may have side effects on the inputs (like KV cache in LLM models).
        """
        logger.debug("Calling recording %s module.", self._name)
        inputs_metadata = SampleMetadata.from_inputs(args, kwargs, strict=self._config.strict_mode)
        original_args, original_kwargs = self._copy_inputs(args, kwargs)
        dtypes_before_call = [(name, tensor.dtype) for name, tensor in self._named_tensors()]
        # `TunableModule` removes the hooks of the module itself for this call, so only its submodules add here.
        outputs, adds = call_and_check_collected_outputs(lambda: self._forward_call(*args, **kwargs))
        self.adds_to_collected_outputs |= adds
        outputs_metadata = SampleMetadata.from_outputs(outputs, strict=self._config.strict_mode)

        self.record_sample((original_args, original_kwargs), inputs_metadata, outputs_metadata)
        # A forward can cast its own weights, as the router of SwitchTransformers does, and its caller can cast them
        # back after the call.
        for name, dtype in dtypes_before_call:
            self._dtypes_before_calls[name].add(dtype)
        for name, tensor in self._named_tensors():
            self._dtypes_after_calls[name].add(tensor.dtype)

        return outputs

    def _named_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        return itertools.chain(self._module.named_parameters(), self._module.named_buffers())

    def dtype_changes(self) -> list[str]:
        """Parameters and buffers whose dtype is neither the one they had before every recorded call nor after it.

        Each entry names the tensor, the dtypes it had in the recorded calls, and its dtype now.
        """
        changes = []
        for name, tensor in self._named_tensors():
            before = self._dtypes_before_calls.get(name, set())
            after = self._dtypes_after_calls.get(name, set())
            if not (before or after) or {tensor.dtype} in (before, after):
                continue
            recorded = ", ".join(sorted(str(dtype) for dtype in before | after))
            changes.append(f"{name}: {recorded} -> {tensor.dtype}")
        return changes

    @property
    def device(self) -> torch.device:
        """The device of the module."""
        return next(self._module.parameters()).device

    def record_sample(self, inputs, inputs_metadata, outputs_metadata) -> None:
        """Record a sample from the module."""
        if inputs_metadata in self._graph_specs:
            # graphs share same hash but can have different min, max seen shapes
            self._graph_specs[inputs_metadata].update_shapes_seen(inputs_metadata, outputs_metadata)
        else:
            # create a new graph spec for the sample metadata
            graph_name = f"{next(self._graphs_counter)}"
            if inputs_metadata.llm_phase:
                graph_name += f" (LLM phase {inputs_metadata.llm_phase})"
            self._graph_specs[inputs_metadata] = GraphSpec(
                name=graph_name, input_spec=inputs_metadata, output_spec=outputs_metadata
            )

        if len(self._samples[inputs_metadata]) < self._config.max_num_samples_stored:
            sample_path = self._samples_dir / f"{self._total_num_samples}.pt"
            self._total_num_samples += 1
            torch.save(inputs, sample_path)
            secure_file(sample_path)
            self._samples[inputs_metadata].append(sample_path)

    @property
    def is_ready_for_optimization(self) -> bool:
        """Check if the module is ready for tuning.

        All graphs would have proper amount of samples.
        """
        return all(len(samples) >= self._config.min_num_samples for samples in self._samples.values())

    @property
    def graph_specs(self) -> list[GraphSpec]:
        """The graph specs."""
        return list(self._graph_specs.values())

    def samples_for_graph_spec(self, graph_spec: GraphSpec) -> list[Sample]:
        """Get the samples.

        Samples are arbitrary forward() arguments, so they cannot be restored
        weights-only. Unlike a checkpoint, these files are written by this instance into
        its own temporary directory and never come from outside the process.
        """
        result = []
        for path in self._samples[graph_spec.input_spec]:
            result.append(torch.load(path, weights_only=False))  # nosec B614
        return result

    def cleanup(self) -> None:
        """Release the temporary directory holding recorded samples."""
        self._temp_dir.cleanup()

    @staticmethod
    def _copy_inputs(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        """Create deep copies of args and kwargs.

        Args:
            args: Positional arguments tuple.
            kwargs: Keyword arguments dict.

        Returns:
            Tuple containing deep copies of args and kwargs.

        Raises:
            RuntimeError: If cannot copy model inputs with tip to fix it
        """
        try:
            return deepcopy(args), deepcopy(kwargs)
        except RuntimeError as e:
            # raise helpful error message
            raise RuntimeError(
                "Cannot copy model inputs. Model is not in inference mode. "
                "Tip: you can use \n---\nwith torch.no_grad():\n    model()\n---\ncontext manager to fix this."
            ) from e
