# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest

IL = pytest.importorskip("unsloth.kernels.int8_lora")


def test_chunk_rows_cap_without_free_memory():
    rows = IL._dgrad_chunk_rows(16384, 2560, 9728)
    assert rows % IL._UNROT_BLOCK_M == 0 and rows * (2560 + 4 * 9728) <= IL._DGRAD_ACC_BYTES
    assert (rows + IL._UNROT_BLOCK_M) * (2560 + 4 * 9728) > IL._DGRAD_ACC_BYTES


@pytest.mark.parametrize("free_mb", [64, 300, 1000, 1 << 20])
def test_chunk_rows_follow_free_memory(free_mb):
    N, K = 2560, 9728
    free = free_mb << 20
    rows = IL._dgrad_chunk_rows(16384, N, K, free)
    budget = min(IL._DGRAD_ACC_BYTES, free // IL._DGRAD_FREE_SHARE)
    assert rows % IL._UNROT_BLOCK_M == 0 and rows * (N + 4 * K) <= budget
    assert rows <= IL._dgrad_chunk_rows(16384, N, K)


@pytest.mark.parametrize("free", [0, -5, 1000])
def test_chunk_rows_floor_is_one_block(free):
    assert IL._dgrad_chunk_rows(16384, 2560, 9728, free) == IL._UNROT_BLOCK_M


def test_wide_layers_keep_the_16bit_base():
    import torch

    def why(i, o):
        lin = torch.nn.Linear(i, o, bias = False, device = "meta", dtype = torch.float16)
        lin.weight.requires_grad_(False)
        return IL.eligible_base(lin) or ""

    wide = IL._INT32_SAFE_REDUCE + IL.GROUP
    assert "int32-safe" in why(wide, 4096)
    assert "int32-safe" in why(4096, wide)
    assert "int32-safe" not in why(4096, IL._INT32_SAFE_REDUCE)
