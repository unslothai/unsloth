# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

_CPU_ONLY = "not linked with support for cuda"


def require_fake_cuda_ops(mode):
    try:
        with mode:
            probe = torch.empty(2, device = "cuda")
            probe.reshape(-1)[:1] * 2.0
    except RuntimeError as error:
        if _CPU_ONLY in str(error):
            pytest.skip(reason = "fake CUDA ops need a CUDA-built torch; this is CPU-only")
        raise
