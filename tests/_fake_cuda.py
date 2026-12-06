# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fake CUDA tensors on a CPU-only torch allocate, but slicing or indexing one (in FakeTensorMode or under
make_fx(tracing_mode="fake")) raises "PyTorch is not linked with support for cuda devices". Tests that run real
ops over fake CUDA operands need a CUDA-built torch; a GPU is not required."""

import pytest
import torch

_CPU_ONLY = "not linked with support for cuda"


def require_fake_cuda_ops(mode):
    """Skip only on a CPU-only torch build; any other failure of the probe is raised."""
    try:
        with mode:
            probe = torch.empty(2, device = "cuda")
            probe.reshape(-1)[:1] * 2.0
    except RuntimeError as error:
        if _CPU_ONLY in str(error):
            pytest.skip("ops over fake CUDA tensors need a CUDA-built torch; this one is CPU-only")
        raise
