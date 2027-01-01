# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""RTX 50 and the RTX / DGX Spark: block FP8 runs our kernel with a tile known in advance, so nothing times 48 variants per weight shape."""

import contextlib
import sys

import pytest
import torch
from real_accelerator import has_real_cuda

if sys.platform == "darwin":
    pytest.skip("these kernels are not built on macOS", allow_module_level = True)
from unsloth.kernels import fp8 as F8  # noqa: E402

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


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
@pytest.mark.parametrize("rows", [1, 16, 64, 65, 512, 8192])
def test_blackwell_takes_our_kernel_at_every_row_count(card, capability, rows):
    card(capability)
    assert F8._prefer_triton_block_matmul_at(CUDA, rows)
    assert F8._prefer_triton_block_matmul_at(torch.device("cuda"), rows)


def test_kill_switch_and_other_cards_keep_their_route(card):
    card((12, 0), keep_torchao = True)
    assert not F8._prefer_triton_block_matmul_at(CUDA, 1)
    assert not F8._prefer_triton_block_matmul_at(CUDA, 2048)
    card((12, 1), keep_torchao = True)
    assert not F8._prefer_triton_block_matmul_at(CUDA, 1)
    card((9, 0))
    assert not F8._prefer_triton_block_matmul_at(CUDA, 2048)
    card((8, 9))
    assert F8._prefer_triton_block_matmul_at(CUDA, 1)


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_blackwell_keeps_the_order_of_its_decode_kernels(card, monkeypatch, capability):
    # The one-row kernels look at which function is bound here (can_use_fp8_block_small_m).
    monkeypatch.setattr(F8, "torchao_blockwise_gemm", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    card(capability)
    assert F8._select_fp8_block_matmul() is F8.torchao_block_matmul
    card((8, 9))
    assert F8._select_fp8_block_matmul() is F8.w8a8_block_fp8_matmul_triton


@pytest.mark.parametrize("rows, searched", [(2048, False), (64, False), (1, False), (2048, True)])
def test_torchao_is_not_called(card, monkeypatch, rows, searched):
    card((12, 0), keep_torchao = searched)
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
        ((12, 0), 2048, 32, (64, 128, {"num_warps": 8, "num_stages": 3})),
        ((12, 0), 65, 64, (64, 128, {"num_warps": 8, "num_stages": 3})),
        ((12, 0), 65, 128, (64, 64, {"num_warps": 8, "num_stages": 3})),
        ((12, 1), 2048, 32, (64, 128, {"num_warps": 8, "num_stages": 3})),
        ((8, 9), 2048, 32, (128, 32, {"num_warps": 8})),
        ((8, 9), 40, 128, (64, 128, {"num_warps": 4})),
        ((10, 0), 1, 128, (16, 128, {"num_warps": 4})),
    ],
)
def test_tile(card, capability, rows, block, expected):
    card(capability)
    assert F8._fp8_block_tile(CUDA, rows, 4096, 4096, block, block) == expected


@pytest.mark.parametrize("sms, columns", [(36, 32), (170, 16)])
def test_short_prompts_give_every_part_of_the_card_work(card, monkeypatch, sms, columns):
    card((12, 0))
    monkeypatch.setattr(F8, "_sm_count", lambda device: sms)
    for rows, tile_rows in ((1, 16), (17, 32), (64, 64)):
        tile = F8._fp8_block_tile(CUDA, rows, 4096, 4096, 64, 64)
        assert tile[:2] == (tile_rows, columns)


@pytest.mark.parametrize("sms", [36, 170])
@pytest.mark.parametrize(
    "rows, tile_rows, columns", [(1, 16, 16), (16, 16, 16), (17, 32, 64), (64, 64, 64)]
)
def test_blocks_of_32_get_narrow_tiles_for_few_rows(
    card, monkeypatch, sms, rows, tile_rows, columns
):
    card((12, 0))
    monkeypatch.setattr(F8, "_sm_count", lambda device: sms)
    for shape in ((32768, 1280), (32768, 2560), (8192, 4096), (2304, 5120)):
        assert F8._fp8_block_tile(CUDA, rows, *shape, 32, 32) == (
            tile_rows,
            columns,
            {"num_warps": 4, "num_stages": 3},
        )
    assert F8._fp8_block_tile(CUDA, 512, 32768, 1280, 32, 32)[:2] == (64, 128)


def test_tile_never_splits_an_odd_block(card):
    card((12, 0))
    assert F8._fp8_block_tile(CUDA, 2048, 4096, 4096, 48, 48)[1] == 48
    assert F8._fp8_block_tile(CUDA, 2048, 4096, 4096, 96, 128)[1] == 96
    assert F8._fp8_block_tile(CUDA, 2048, 4096, 4096, 256, 256)[1] == 64  # a part of one block


@pytest.mark.parametrize("sms", [20, 36, 48, 170])
@pytest.mark.parametrize("block", [32, 64, 128, 256, 512])
def test_every_tile_fits_in_99_kb_of_shared_memory(card, monkeypatch, block, sms):
    card((12, 1))
    monkeypatch.setattr(F8, "_sm_count", lambda device: sms)
    shapes = [(rows, n) for rows in (1, 17, 64, 65, 3000) for n in (1024, 6143, 12288, 151936)]
    tiles = [F8._fp8_block_tile(CUDA, rows, n, 4096, block, block) for rows, n in shapes]
    for tile_rows, columns, options in tiles:
        assert (options["num_stages"] - 1) * (tile_rows + columns) * block <= 96 * 1024
    if block <= 128:
        monkeypatch.setattr(F8, "_fp8_stages_that_fit", lambda stages, *_: stages)
        assert tiles == [
            F8._fp8_block_tile(CUDA, rows, n, 4096, block, block) for rows, n in shapes
        ]


@pytest.mark.parametrize(
    "capability, keep_torchao, routed, tile",
    [
        ((12, 0), False, True, (64, 3)),
        ((12, 1), False, True, (64, 3)),
        ((12, 0), True, False, (128, 4)),
        ((10, 0), False, True, (128, 4)),
        ((9, 0), False, False, (128, 4)),
    ],
)
def test_the_descriptor_kernel_and_its_tile(
    card, monkeypatch, capability, keep_torchao, routed, tile
):
    card(capability, keep_torchao = keep_torchao)
    assert F8._fp8_tma_gemm_arch_at(0) is routed
    assert F8._fp8_tma_tile(CUDA) == tile


@pytest.mark.skipif(
    getattr(F8.triton, "__name__", "").startswith("unsloth_zoo.stubs"),
    reason = "needs the installed Triton (a stub stands in for it here)",
)
def test_a_launch_covers_every_row_with_the_smaller_tile(card, monkeypatch):
    card((12, 0))
    seen = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: seen.append((grid, args, kwargs))

    monkeypatch.setattr(F8, "_w8a8_block_fp8_matmul_tma", Kernel())
    monkeypatch.setattr(F8, "_fp8_tma_tile", lambda device: (64, 3))
    a = torch.zeros(200, 512, dtype = torch.float8_e4m3fn)
    w = torch.zeros(384, 512, dtype = torch.float8_e4m3fn)
    out = torch.empty(200, 384, dtype = torch.bfloat16)
    F8._launch_fp8_tma_gemm(
        a, w, out, torch.ones(200, 4), torch.ones(3, 4), 200, 384, 512, 128, 128
    )
    ((grid, args, kwargs),) = seen
    assert grid == (4 * 3,)
    assert (kwargs["BLOCK_SIZE_M"], kwargs["NUM_STAGES"]) == (64, 3)
    assert [list(d.block_shape) for d in args[:3]] == [[64, 128], [128, 128], [64, 128]]


@pytest.mark.skipif(
    getattr(F8.triton, "__name__", "").startswith("unsloth_zoo.stubs"),
    reason = "needs the installed Triton (a stub stands in for it here)",
)
@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
@pytest.mark.parametrize(
    "rows, kernel", [(1, "pointer"), (60, "pointer"), (120, "tma"), (3000, "tma")]
)
def test_every_layer_of_a_chain_takes_our_kernel(card, monkeypatch, capability, rows, kernel):
    card(capability)
    seen = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *args, **kwargs: seen.append(self.name)

    class OnCard(torch.Tensor):
        device = CUDA

    def fp8(*shape):
        return torch.zeros(shape, dtype = torch.float8_e4m3fn).as_subclass(OnCard)

    monkeypatch.setattr(F8, "torchao_blockwise_gemm", lambda *a, **k: seen.append("torchao"))
    monkeypatch.setattr(F8, "_w8a8_block_fp8_matmul", Kernel("pointer"))
    monkeypatch.setattr(F8, "_w8a8_block_fp8_matmul_tma", Kernel("tma"))
    monkeypatch.setattr(F8, "_FP8_TMA_GEMM", True)
    monkeypatch.setattr(F8, "_FP8_TMA_SELF_CHECKED", {0: True})
    monkeypatch.setattr(F8, "_fp8_triton_device_context", lambda *a, **k: contextlib.nullcontext())
    layers = [(2048, 1024), (1024, 1024), (1024, 2048), (3072, 1024), (1024, 3072)] * 4
    for n, k in layers:
        a_s, w_s = torch.ones(rows, k // 128), torch.ones(n // 128, k // 128)
        F8.torchao_block_matmul(
            fp8(rows, k), fp8(n, k), a_s, w_s, [128, 128], output_dtype = torch.bfloat16
        )
    assert seen == [kernel if F8._TensorDescriptor is not None else "pointer"] * len(layers)


@pytest.mark.skipif(
    not has_real_cuda()
    or not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() < (8, 9),
    reason = "needs an NVIDIA card with FP8",
)
@pytest.mark.parametrize("block", [32, 64, 128])
@pytest.mark.parametrize(
    "rows, n, k", [(2048, 512, 640), (300, 672, 1280), (64, 512, 640), (1, 128, 128)]
)
def test_other_tiles_match_one_block_per_tile(monkeypatch, block, rows, n, k):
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
    rows_per_tile = 128 if rows >= 128 else 64
    one = run((rows_per_tile, block, {"num_warps": 8}))
    # The FP8 sums of an RTX 4080 are up to 3.6e-4 of the largest output off. Rounding the activations to FP8 is off by
    # 5e-3 on average and 2e-2 at most, and a bf16 output by 2e-3.
    off = 5e-4 if torch.cuda.get_device_capability() == (8, 9) else 1e-4
    torch.testing.assert_close(one, want, rtol = 1e-4, atol = off * float(want.abs().max()))
    for columns in (16, 128):
        assert torch.equal(one, run((rows_per_tile, columns, {"num_warps": 8, "num_stages": 4})))
