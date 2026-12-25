# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""RTX 50: block FP8 training runs our kernel with one fixed tile, so nothing times 48 variants per weight shape."""

import contextlib

import pytest
import torch

from unsloth.kernels import fp8 as F8

CUDA = torch.device("cuda", 0)


@pytest.fixture
def card(monkeypatch):
    """Pretend that every device is a card with this capability."""

    def use(capability, keep_torchao = False):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: capability)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(F8, "_is_rocm_torch", lambda _: False)
        monkeypatch.setattr(F8, "_FP8_TORCHAO_GEMM", keep_torchao)
        for name in ("_fp8_fixed_tile_at", "_fp8_tma_gemm_arch_at"):
            getattr(F8, name).cache_clear()

    yield use
    for name in ("_fp8_fixed_tile_at", "_fp8_tma_gemm_arch_at"):
        getattr(F8, name).cache_clear()


@pytest.mark.parametrize("rows", [65, 512, 2048, 8192])
def test_rtx_50_takes_our_kernel_for_training_rows(card, rows):
    card((12, 0))
    assert F8._prefer_triton_block_matmul_at(CUDA, rows)
    assert F8._prefer_triton_block_matmul_at(torch.device("cuda"), rows)


def test_decode_rows_kill_switch_and_other_cards_keep_their_route(card):
    card((12, 0))
    assert not F8._prefer_triton_block_matmul_at(CUDA, 1)
    assert not F8._prefer_triton_block_matmul_at(CUDA, 64)
    card((12, 0), keep_torchao = True)
    assert not F8._prefer_triton_block_matmul_at(CUDA, 2048)
    card((9, 0))
    assert not F8._prefer_triton_block_matmul_at(CUDA, 2048)
    card((8, 9))
    assert F8._prefer_triton_block_matmul_at(CUDA, 1)


@pytest.mark.parametrize("rows, searched", [(2048, False), (64, True)])
def test_torchao_is_not_called_for_training_rows(card, monkeypatch, rows, searched):
    card((12, 0))
    calls = []

    class OnCard(torch.Tensor):
        device = CUDA

    def torchao(a, a_s, w, w_s, block_size):
        calls.append("torchao")
        return torch.zeros(a.shape[0], w.shape[0])

    def ours(a, w, a_s, w_s, block_size, output_dtype):
        calls.append("ours")
        return torch.zeros(a.shape[0], w.shape[0], dtype = output_dtype)

    monkeypatch.setattr(F8, "torchao_blockwise_gemm", torchao)
    monkeypatch.setattr(F8, "w8a8_block_fp8_matmul_triton", ours)
    monkeypatch.setattr(F8, "_fp8_triton_device_context", lambda *a: contextlib.nullcontext())
    a = torch.zeros(rows, 256, dtype = torch.float8_e4m3fn).as_subclass(OnCard)
    w = torch.zeros(128, 256, dtype = torch.float8_e4m3fn)
    F8.torchao_block_matmul(
        a, w, torch.ones(rows, 2), torch.ones(1, 2), [128, 128], output_dtype = torch.bfloat16
    )
    assert calls == (["torchao"] if searched else ["ours"])


@pytest.mark.parametrize(
    "capability, rows, block, expected",
    [
        ((12, 0), 2048, 32, (128, {"num_stages": 4})),
        ((12, 0), 2048, 128, (128, {"num_stages": 3})),
        ((12, 0), 64, 32, (32, {})),
        ((8, 9), 2048, 32, (32, {})),
        ((8, 9), 2048, 128, (128, {})),
        ((10, 0), 2048, 128, (128, {})),
    ],
)
def test_tile(card, capability, rows, block, expected):
    card(capability)
    assert F8._fp8_block_tile(CUDA, rows, block, block) == expected


def test_tile_never_splits_an_odd_block(card):
    card((12, 0))
    assert F8._fp8_block_tile(CUDA, 2048, 48, 48)[0] == 48
    assert F8._fp8_block_tile(CUDA, 2048, 256, 256)[0] == 256


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() < (8, 9),
    reason = "needs an NVIDIA card with FP8",
)
@pytest.mark.parametrize("block", [32, 64, 128])
@pytest.mark.parametrize("rows, n, k", [(2048, 512, 640), (300, 672, 1280), (65, 128, 128)])
def test_wide_tile_matches_one_block_per_tile(monkeypatch, block, rows, n, k):
    if n % block:
        n = n // block * block
    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(rows, k, device = "cuda", generator = g, dtype = torch.bfloat16)
    w = (torch.randn(n, k, device = "cuda", generator = g) * 20).to(torch.float8_e4m3fn)
    w_s = torch.rand(n // block, k // block, device = "cuda", generator = g) * 1e-3 + 1e-4
    a, a_s = F8.act_quant(x, block)

    def run(tile):
        monkeypatch.setattr(F8, "_fp8_block_tile", lambda *_: tile)
        return F8.w8a8_block_fp8_matmul_triton(
            a, w, a_s, w_s, [block, block], output_dtype = torch.float32
        )

    want = (a.float() * a_s.repeat_interleave(block, 1)) @ (
        w.float() * w_s.repeat_interleave(block, 0).repeat_interleave(block, 1)
    ).t()
    one, wide = run((block, {})), run((128, {"num_stages": 4}))
    assert torch.equal(one, wide)
    torch.testing.assert_close(wide, want, rtol = 1e-4, atol = 1e-4 * float(want.abs().max()))
