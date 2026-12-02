# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU check of the sm_75 int8 input-gradient chunk sizing (no GPU needed)."""

import pytest

IL = pytest.importorskip("unsloth.kernels.int8_lora")


def test_chunk_rows_cap_without_free_memory():
    # Qwen3-4B down_proj input gradient: N = 2560, K = 9728, 41472 bytes per row under the 256 MB cap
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
