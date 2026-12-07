# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CPU check of how many decode rows one NF4 GEMV program takes: up to 4 rows share a program everywhere; above 4,
CUDA groups by the largest of 4, 3, 2 dividing M, ROCm runs one row per program (gfx1151 got 3-row groups wrong)."""

import pytest

pytest.importorskip("triton")
nf4_gemv = pytest.importorskip("unsloth.kernels.nf4_gemv")


@pytest.mark.parametrize("rocm", [False, True], ids = ["cuda", "rocm"])
def test_rows_per_program(rocm, monkeypatch):
    monkeypatch.setattr(nf4_gemv, "_ROCM", rocm)
    for M in (1, 2, 3, 4):
        assert nf4_gemv._rows_per_program(M) == M
    want = (
        {5: 1, 6: 3, 8: 4, 9: 3, 10: 2, 12: 4} if not rocm else {M: 1 for M in (5, 6, 8, 9, 10, 12)}
    )
    for M, rows in want.items():
        assert nf4_gemv._rows_per_program(M) == rows, M
        assert M % rows == 0


def test_cuda_rows_unchanged(monkeypatch):
    # The expression _launch used before this route existed, for every row count a row cap can reach.
    monkeypatch.setattr(nf4_gemv, "_ROCM", False)
    for M in range(0, 129):
        old = max(M, 1) if M <= 4 else next(r for r in (4, 3, 2, 1) if M % r == 0)
        assert nf4_gemv._rows_per_program(M) == old, M


def test_stand_in_rows_per_program(monkeypatch):
    # The bitsandbytes stand-in passes max_rows: programs of up to max_rows rows (the kernels unroll at most 8),
    # the last group masked; ROCm keeps its one-row rule above 4.
    monkeypatch.setattr(nf4_gemv, "_ROCM", False)
    for max_rows in (2, 4, 8, 16):
        for M in range(1, 17):
            assert nf4_gemv._rows_per_program(M, max_rows) == max(min(M, max_rows, 8), 1), (
                M,
                max_rows,
            )
    monkeypatch.setattr(nf4_gemv, "_ROCM", True)
    assert nf4_gemv._rows_per_program(6, 8) == 1
    assert nf4_gemv._rows_per_program(3, 8) == 3


def test_wide_rows_tile_t4_only():
    # Programs of 5 to 8 stand-in rows on T4 take 8 output rows and 2 warps with the widest K tile padding K by
    # at most 1/8; other GPUs and K >= 8192 keep the batch 1 tile.
    tile = nf4_gemv._wide_rows_tile
    assert tile(1024, 1152, 64, (7, 5)) == ((128,), 8, 256, 2)
    assert tile(1152, 6912, 64, (7, 5)) == ((144,), 8, 1024, 2)
    assert tile(8192, 3072, 64, (7, 5)) == ((1024,), 8, 1024, 2)
    assert tile(1000, 1152, 64, (7, 5)) == ((125,), 8, 256, 2)
    assert tile(3072, 8192, 64, (7, 5)) is None
    for cap in ((8, 0), (8, 9), (9, 0), (10, 0), (12, 0)):
        assert tile(1024, 1152, 64, cap) is None
    # Tiles never go below the quantization block.
    assert tile(1024, 1152, 256, (7, 5))[2] >= 256


def test_rows_mma_split_k():
    # The tl.dot rows kernel (sm80+, stand-in only) splits K over divisors of its K steps (3 and 6 included) until
    # 96 programs, keeping at least 3 steps per split; every split covers whole BLOCK_K steps.
    rows = pytest.importorskip("unsloth.kernels.nf4_gemm_rows")
    want = {
        (1024, 1152): 3,  # Gemma-3-1B q
        (256, 1152): 3,  # k, v
        (1152, 1024): 2,  # o
        (6912, 1152): 1,  # gate, up: 108 tiles
        (1152, 6912): 6,  # down
        (3072, 1024): 2,  # Qwen3-0.6B up
        (1024, 3072): 6,  # down
        (8192, 3072): 1,  # Llama-3.2-3B up
        (3072, 8192): 2,  # down
    }
    for (N, K), split in want.items():
        block_n, block_k, got, _, _ = rows._auto_config(N, K, 64)
        assert got == split, (N, K, got)
        assert K % (block_k * got) == 0 and K // (block_k * got) >= 3
