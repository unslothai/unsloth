# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""4-bit base + LoRA in one launch on NVIDIA (unsloth/kernels/nf4_lora_rows_cuda.py): the kernel builds for every card
generation (needs only NVRTC), what it computes against float32 (needs a card), which PEFT layers take it."""

import copy
import pickle
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from real_accelerator import has_real_cuda

from unsloth.kernels import (
    cuda_runtime as C,
    nf4_generic_decode as D,
    nf4_lora_rows_cuda as L,
    utils as U,
)

GPU = has_real_cuda() and torch.version.cuda is not None
needs_gpu = pytest.mark.skipif(not GPU, reason = "needs an NVIDIA GPU")


def _nvrtc():
    try:
        return C.library("nvrtc")
    except OSError:
        return None


@pytest.mark.parametrize("capability, bf16", [(75, 0), (80, 1), (86, 1), (89, 0), (120, 1)])
@pytest.mark.parametrize("rank_tiles", [0, 1, 4])
@pytest.mark.parametrize("row_tiles", [1, 2, 4])
@pytest.mark.parametrize("N, K", [(1536, 1536), (4096, 14336)])
def test_the_kernel_builds(capability, bf16, rank_tiles, row_tiles, N, K):
    if torch.version.cuda is None or _nvrtc() is None:
        pytest.skip("this torch brings no NVRTC")
    config, _ = L._layout(8 * row_tiles, N, K, rank_tiles, capability, 40)
    config = (*config[:4], row_tiles)
    defines = L._defines(bf16, config, rank_tiles)
    assert len(C._compile(C.MATRIX_OPS + L._BODY, C.options_for(capability, defines))) > 1000


def _weight(N, K, nested, dtype):
    from bitsandbytes.nn import Params4bit

    g = torch.Generator().manual_seed(N + K)
    w = Params4bit(
        torch.randn(N, K, generator = g) * 0.02,
        requires_grad = False,
        quant_type = "nf4",
        compress_statistics = nested,
    ).cuda()
    w.quant_state.dtype = dtype
    return w


def _float32(w):
    q, packed = w.quant_state, w.data.reshape(-1)
    codes = torch.stack((packed >> 4, packed & 15), 1).reshape(-1).long()
    scale = q.absmax.reshape(-1)
    if q.nested:
        scale = q.state2.code[scale.long()] * q.state2.absmax.repeat_interleave(256)[: len(scale)]
        scale = scale + q.offset
    return (q.code[codes].reshape(-1, 64) * scale.reshape(-1, 1)).reshape(q.shape)


def _dtypes():
    if not GPU:
        return [torch.float16]
    return [torch.float16] + [torch.bfloat16] * (C.arch(0) >= 80)


@pytest.fixture
def everywhere(monkeypatch):
    monkeypatch.setattr(L, "_ENV", "all")
    monkeypatch.setattr(L, "_TAKES", {})
    before = dict(L.STATS)
    yield lambda: {k: L.STATS[k] - before[k] for k in before}


@needs_gpu
@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("N, K", [(2048, 1536), (250, 1536), (1536, 6144), (96, 128)])
@pytest.mark.parametrize("rows", [1, 2, 5, 8, 9, 16, 32])
def test_the_result_is_float32_rounded_once(everywhere, dtype, nested, N, K, rows):
    w = _weight(N, K, nested, dtype)
    g = torch.Generator("cuda").manual_seed(0)
    X, A = (torch.randn(n, K, generator = g, device = "cuda").to(dtype) for n in (rows, 20))
    B, bias = (torch.randn(*s, generator = g, device = "cuda").to(dtype) for s in ((N, 20), (N,)))
    base = X.float() @ _float32(w).t()
    for size in (1.0, 2e-4):  # a small LoRA must not be lost in the rounding of the base
        lora = (X.float() @ A.float().t()) @ B.float().t()
        scale = size * (base.norm() / lora.norm()).item()
        out = L.nf4_lora_linear(X[:, None], w, w.quant_state, A, B, scale)
        assert out.shape == (rows, 1, N) and out.dtype is dtype
        exact = base + scale * lora
        once = (exact.to(dtype).float() - exact).norm()
        assert (out[:, 0].float() - exact).norm() < 1.25 * once
        kept = ((out[:, 0].float() - base) * lora).sum() / (scale * lora.square().sum())
        # What one rounding alone adds to that share: wide for a few bf16 values, 3% at 32 rows of 2,048.
        noise = once / (scale * lora.norm() * lora.numel() ** 0.5)
        assert abs(kept.item() - 1) < 0.05 + 4 * noise.item()
    with_bias = L.nf4_lora_linear(X[:, None], w, w.quant_state, A, B, scale, bias)[:, 0].float()
    exact = exact + bias.float()
    assert (with_bias - exact).norm() < 1.25 * (exact.to(dtype).float() - exact).norm()
    assert everywhere() == {"calls": 3, "refused": 0}


def _share_of_a_small_lora(
    product,
    w,
    rows,
    dtype,
    values = 2**19,
):
    """What is left of a LoRA of 0.02% of the base output, over that many output values: one rounding keeps 1 +- 0.012
    of it in bf16, rounding the base first keeps about 0.1 (0.7 in fp16)."""
    N, K = w.shape
    g = torch.Generator(w.device).manual_seed(rows)
    kept = whole = 0.0
    for _ in range(values // (rows * N)):
        X, A = (torch.randn(n, K, generator = g, device = w.device).to(dtype) for n in (rows, 20))
        B = torch.randn(N, 20, generator = g, device = w.device).to(dtype)
        base = X.float() @ w.t()
        lora = (X.float() @ A.float().t()) @ B.float().t()
        scale = 2e-4 * (base.norm() / lora.norm()).item()
        kept += ((product(X, A, B, scale).float() - base) * lora).sum().item()
        whole += scale * lora.square().sum().item()
    return kept / whole


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_the_share_tells_one_rounding_from_two(dtype):
    w = torch.randn(2048, 64, generator = torch.Generator().manual_seed(0)) * 0.02

    def once(X, A, B, scale):
        return (X.float() @ w.t() + scale * (X.float() @ A.float().t()) @ B.float().t()).to(dtype)

    def twice(X, A, B, scale):
        lora = scale * (X.float() @ A.float().t()) @ B.float().t()
        return (X.float() @ w.t()).to(dtype) + lora.to(dtype)

    assert abs(_share_of_a_small_lora(once, w, 32, dtype, 2**17) - 1) < 0.1
    assert _share_of_a_small_lora(twice, w, 32, dtype, 2**17) < 0.8


@needs_gpu
@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("rows", [1, 8, 32])
def test_a_small_lora_is_not_lost(everywhere, dtype, rows):
    w = _weight(2048, 1536, True, dtype)

    def kernel(X, A, B, scale):
        return L.nf4_lora_linear(X[:, None], w, w.quant_state, A, B, scale)[:, 0]

    assert abs(_share_of_a_small_lora(kernel, _float32(w), rows, dtype) - 1) < 0.05
    assert everywhere()["refused"] == 0


@needs_gpu
@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("N, K", [(250, 1536), (1536, 8192)])
@pytest.mark.parametrize("rows", [1, 3, 24, 33, 40, 100, 256])
def test_the_base_alone_and_many_rows(everywhere, dtype, N, K, rows):
    w = _weight(N, K, True, dtype)
    g = torch.Generator("cuda").manual_seed(0)
    X, A = (torch.randn(n, K, generator = g, device = "cuda").to(dtype) for n in (rows, 20))
    B, bias = (torch.randn(*s, generator = g, device = "cuda").to(dtype) for s in ((N, 20), (N,)))
    base = X.float() @ _float32(w).t()
    for adapters, exact in (
        ((None, None, 0.0), base),
        ((A, B, 0.01), base + 0.01 * (X.float() @ A.float().t()) @ B.float().t()),
    ):
        exact = exact + bias.float()
        once = (exact.to(dtype).float() - exact).norm()
        wide = torch.full((rows, N + 7), 7.0, device = "cuda", dtype = dtype)
        out = L.nf4_lora_linear(X, w.t(), w.quant_state, *adapters, bias, wide[:, :N])
        assert (out.float() - exact).norm() < 1.25 * once and (wide[:, N:] == 7).all()
        assert torch.equal(L.nf4_lora_linear(X, w, w.quant_state, *adapters, bias), out)
    copy.deepcopy(w.quant_state)
    assert everywhere() == {"calls": 4, "refused": 0}


def test_blocks_of_rows_cover_every_row():
    for M in range(1, L.MAX_ROWS + 1):
        config, blocks = L._layout(M, 2048, 2048, 1, 89, 34)
        assert 1 <= config[4] <= 4 and 8 * config[4] * (blocks - 1) < M <= 8 * config[4] * blocks


def test_tiles_that_were_fastest():
    """Of 25 tiles in CUDA graph replays, or at most 5% behind: (processors, rows, N, K, LoRA): tiles."""
    for (processors, M, N, K, lora), tiles in {
        (34, 1, 1536, 6144, 1): (4, 8, 0, 0, 1),
        (34, 1, 3072, 3072, 0): (2, 8, 0, 0, 1),
        (34, 1, 4096, 4096, 0): (2, 8, 0, 0, 1),
        (34, 24, 2560, 10240, 1): (2, 8, 0, 1, 3),
        (128, 1, 2048, 2048, 0): (1, 8, 1, 0, 1),
        (128, 8, 14336, 4096, 0): (2, 8, 0, 0, 1),
        (128, 32, 3072, 3072, 0): (2, 8, 0, 0, 2),
    }.items():
        assert L._layout(M, N, K, lora, 89, processors)[0] == tiles, (processors, M, N, K, lora)


def test_the_base_alone_takes_no_scale(monkeypatch):
    seen = []
    monkeypatch.setattr(L, "takes", lambda rows, index, lora: not lora)
    monkeypatch.setattr(L.C, "arch", lambda index: 89)
    monkeypatch.setattr(L.C, "processors", lambda index: 34)
    monkeypatch.setattr(L, "_checked", lambda *args: seen.append(args[-2]))
    state = SimpleNamespace(quant_type = "nf4", shape = (64, 128), nested = False, absmax = None, code = None)
    x = SimpleNamespace(
        device = SimpleNamespace(type = "cuda", index = 0),
        dim = lambda: 3,
        shape = (2, 1, 128),
        dtype = torch.float16,
    )
    w = torch.zeros(4096, dtype = torch.uint8)
    assert L.nf4_lora_linear(x, w, state, None, None, None) is None and seen == [0.0]


def test_the_kept_launch_is_not_copied():
    kept = L._Kept({(1, True): L._Arguments.__new__(L._Arguments)})
    assert copy.deepcopy(kept) == {} == pickle.loads(pickle.dumps(kept))


@needs_gpu
def test_a_part_of_a_fused_weight_with_plain_scales(everywhere):
    """vLLM: q, k and v are parts of one buffer, their scales are unpacked, the weight comes transposed."""
    dtype = _dtypes()[-1]
    a, b = _weight(64, 128, False, dtype), _weight(192, 128, False, dtype)
    fused = torch.cat([a.data.reshape(-1), b.data.reshape(-1)])
    state = copy.copy(b.quant_state)
    state.absmax = torch.cat([a.quant_state.absmax, b.quant_state.absmax])[128:]
    X = torch.randn(12, 128, device = "cuda", dtype = dtype)
    part = fused[64 * 64 :].reshape(192, 64).t()
    got = L.nf4_lora_linear(X, part, state, None, None, 0.0)
    assert torch.equal(got, L.nf4_lora_linear(X, b, b.quant_state, None, None, None))
    state.absmax = state.absmax.half()  # not the scales the kernel reads
    assert L.nf4_lora_linear(X, part, state, None, None, 0.0) is None
    assert everywhere() == {"calls": 2, "refused": 1}


@needs_gpu
def test_rows_that_lie_apart_and_an_output_buffer(everywhere):
    w = _weight(256, 128, True, torch.float16)
    wide = torch.randn(4, 1, 300, device = "cuda", dtype = torch.float16)
    A, B = (torch.randn(*s, device = "cuda", dtype = torch.float16) for s in ((16, 128), (256, 16)))
    want = L.nf4_lora_linear(wide[..., :128].contiguous(), w, w.quant_state, A, B, 0.5)
    buffer = torch.full((4, 1, 400), 7.0, device = "cuda", dtype = torch.float16)
    out = buffer[..., :256]
    assert L.nf4_lora_linear(wide[..., :128], w, w.quant_state, A, B, 0.5, None, out) is out
    assert torch.equal(out, want) and (buffer[..., 256:] == 7).all()
    off = wide[..., 3:131]  # neither the start nor the row stride is aligned
    assert torch.equal(
        L.nf4_lora_linear(off, w, w.quant_state, A, B, 0.5),
        L.nf4_lora_linear(off.contiguous(), w, w.quant_state, A, B, 0.5),
    )
    A.mul_(2)  # an optimizer step in place reaches the kept launch
    assert not torch.equal(L.nf4_lora_linear(wide[..., :128], w, w.quant_state, A, B, 0.5), want)
    assert everywhere()["refused"] == 0
    assert L.nf4_lora_linear(wide[..., :128], w, w.quant_state, A, B, 0) is None
    assert everywhere()["refused"] == 1


@needs_gpu
def test_a_peft_layer_takes_it_for_one_token_steps(everywhere, monkeypatch):
    import bitsandbytes as bnb, peft

    dtype = _dtypes()[-1]
    base = bnb.nn.Linear4bit(128, 256, bias = False, compute_dtype = dtype, quant_type = "nf4")
    model = torch.nn.Sequential(base).cuda()
    model.is_loaded_in_4bit = True
    model = peft.get_peft_model(model, peft.LoraConfig(r = 8, target_modules = ["0"]))
    layer = model.base_model.model[0]
    torch.nn.init.normal_(layer.lora_B["default"].weight)
    monkeypatch.setattr(type(layer), "forward", type(layer).forward)
    x = torch.randn(4, 1, 128, device = "cuda", dtype = dtype)
    with torch.no_grad():
        want = layer(x)
        assert D.install_lora_decode() and D.install_lora_decode()
        got = layer(x)
        assert everywhere() == {"calls": 1, "refused": 0}
        assert torch.allclose(got.float(), want.float(), rtol = 0.02, atol = 0.02)
        layer(x.expand(4, 3, 128))  # a prompt
        with model.disable_adapter():
            layer(x)
    layer(x)  # needs gradients for LoRA
    assert everywhere() == {"calls": 1, "refused": 0}


def test_which_rows_take_it_on_which_card(monkeypatch):
    monkeypatch.setattr(L.C, "arch", lambda index: (75, 80, 120, 89)[index])
    monkeypatch.setattr(L.torch.version, "cuda", "13.0")
    monkeypatch.setattr(L, "is_rocm_torch", lambda torch: False)

    def rows(
        index,
        lora = True,
        env = "1",
    ):
        monkeypatch.setattr(L, "_ENV", env)
        monkeypatch.setattr(L, "_TAKES", {})
        L._least_rows.cache_clear()
        return [n for n in range(1, 300) if L.takes(n, index, lora)]

    try:
        assert rows(3) == list(range(1, 33)) and rows(3, lora = False) == rows(3, env = "0") == []
        assert rows(0) == rows(1) == rows(2) == []
        assert rows(1, env = "16") == rows(1, False, "16") == list(range(1, 17))
        # One row on an RTX 50: base and LoRA one by one are 1% faster.
        assert rows(2, env = "16") == list(range(2, 17))
        assert rows(2, env = "all") == list(range(1, L.MAX_ROWS + 1))
    finally:
        L._least_rows.cache_clear()


def test_an_x_on_the_cpu_is_left_alone():
    state = SimpleNamespace(quant_type = "nf4", shape = (64, 64))
    assert L.nf4_lora_linear(torch.zeros(1, 1, 64), None, state, None, None, 1.0) is None


def test_one_and_two_rows_on_a_t4():
    """Timed on a T4 (GPU time in a CUDA graph over today's path): the one launch kernel where it wins, two steps else."""
    for M, N, K, one in (
        (1, 2048, 1536, True),  # 0.69
        (1, 10240, 2560, True),  # 0.56
        (1, 1536, 6144, False),  # 1.23
        (1, 4096, 4096, False),  # 1.34
        (2, 1536, 6144, True),  # 0.95
        (2, 2560, 10240, True),  # 0.81
        (2, 4096, 4096, False),  # 1.00
        (2, 3072, 8192, False),  # 1.04
        (2, 4096, 14336, False),  # 1.10
        (4, 4096, 14336, True),  # 0.76
        (8, 14336, 4096, True),  # 0.48
    ):
        assert L._pays(M, N, K, 75) is one, (M, N, K)
