# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import copy
import ctypes
import os
import pickle
import subprocess
import sys
import threading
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
    L._least_rows.cache_clear()  # another test file may have asked before
    before = dict(L.STATS)
    yield lambda: {k: L.STATS[k] - before[k] for k in before}
    L._least_rows.cache_clear()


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
    """One rounding keeps about all of a tiny LoRA; rounding the base first loses most of it."""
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
@pytest.mark.parametrize("rows", [1, 4, 8, 32])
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


@needs_gpu
@pytest.mark.parametrize("dtype", _dtypes())
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("N, K", [(1024, 2048), (3072, 3072), (3072, 8192), (250, 1536)])
@pytest.mark.parametrize("rows", [1, 2, 3, 8, 9, 32])
def test_the_base_for_vllm(dtype, nested, N, K, rows):
    w = _weight(N, K, nested, dtype)
    X = torch.randn(rows, K, generator = torch.Generator("cuda").manual_seed(0), device = "cuda")
    X = X.to(dtype)
    wide = torch.full((rows, N + 64), 7.0, dtype = dtype, device = "cuda")
    launches = L.STATS["calls"]
    assert L.nf4_base_linear(X, w, w.quant_state, wide[:, 32 : 32 + N]) is not None
    assert L.STATS["calls"] == launches + 1 and not L._FAILED
    exact = X.float() @ _float32(w).t()
    once = (exact.to(dtype).float() - exact).norm()
    assert (wide[:, 32 : 32 + N].float() - exact).norm() < 1.25 * once
    assert (wide[:, :32] == 7).all() and (wide[:, 32 + N :] == 7).all()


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
    """vLLM passes q, k, v as parts of one buffer, with unpacked scales and a transposed weight."""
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


_RECORD = """
import sys
import torch
from bitsandbytes.nn import Params4bit
from unsloth.kernels import nf4_lora_rows_cuda as L

L._ENV = "all"
L._layout = lambda *shape: ((1, 2, 0, 1, 1), 1)  # X @ A in a launch of its own
dtype = torch.float16 if sys.argv[1] == "16" else torch.bfloat16
torch.manual_seed(0)
w = Params4bit(torch.randn(512, 2048), requires_grad = False, quant_type = "nf4").cuda()
w.quant_state.dtype = dtype
X, A, B = (torch.randn(*n, device = "cuda", dtype = dtype) for n in ((4, 2048), (16, 2048), (512, 16)))
run = lambda: L.nf4_lora_linear(X, w, w.quant_state, A, B, 0.75)
run()
side, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream = side):
    recorded = run()
X.copy_(X.flip(0))
torch.cuda.synchronize()
with torch.cuda.stream(side):
    graph.replay()
torch.cuda.synchronize()
assert torch.equal(recorded, run()) and not L._FAILED
assert L.STATS["calls"] == 3, L.STATS
print("recorded")
"""


@needs_gpu
@pytest.mark.parametrize("dtype", _dtypes())
def test_the_first_recording_of_a_process_after_a_plain_launch(dtype):
    bits = "16" if dtype == torch.float16 else "b16"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH = os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run(
        [sys.executable, "-c", _RECORD, bits], capture_output = True, text = True, env = env
    )
    assert "recorded" in done.stdout, done.stderr[-2000:]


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
        layer(x.expand(4, 3, 128))
        with model.disable_adapter():
            layer(x)
    layer(x)  # needs gradients for LoRA
    assert everywhere() == {"calls": 1, "refused": 0}


def test_which_rows_take_it_on_which_card(monkeypatch):
    monkeypatch.setattr(L.C, "arch", lambda index: (75, 80, 120, 89, 86, 90)[index])
    monkeypatch.setattr(L.torch.version, "cuda", "13.0")
    monkeypatch.setattr(L, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(L, "_stand_in", lambda: False)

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
        assert rows(3) == list(range(1, 33)) and rows(3, env = "0") == rows(3, False, "0") == []
        # The base alone against bitsandbytes' own product: two rows are 4% slower on an RTX 40.
        assert rows(3, lora = False) == list(range(3, 65))
        assert rows(2, lora = False) == list(range(2, 65)) and rows(4, lora = False) == list(
            range(1, 65)
        )
        assert rows(0) == list(range(2, 33)) and rows(0, lora = False) == list(range(2, 65))
        assert rows(1) == rows(1, lora = False) == list(range(2, 33))
        assert rows(1, env = "0") == rows(1, False, "0") == []
        assert rows(5) == rows(5, lora = False) == []
        assert rows(2) == list(range(2, 33)) and rows(4) == list(range(1, 33))
        assert rows(1, env = "16") == rows(1, False, "16") == list(range(2, 17))
        # One row on an RTX 50: base and LoRA one by one are 1% faster. On a T4 it is no faster.
        assert rows(2, env = "16") == list(range(2, 17))
        assert rows(2, env = "all") == list(range(1, L.MAX_ROWS + 1))
        beside = [rows(n, lora) for n in range(6) for lora in (True, False)]
        monkeypatch.setattr(L, "_stand_in", lambda: True)
        without = [rows(n, lora) for n in range(6) for lora in (True, False)]
        # The A100 with the base alone is the only one the package decides.
        assert [i for i in range(12) if beside[i] != without[i]] == [3] and without[3] == []
        assert rows(1, False, "16") == list(range(2, 17))
    finally:
        L._least_rows.cache_clear()


def test_an_x_on_the_cpu_is_left_alone():
    state = SimpleNamespace(quant_type = "nf4", shape = (64, 64))
    assert L.nf4_lora_linear(torch.zeros(1, 1, 64), None, state, None, None, 1.0) is None


def test_one_and_two_rows_on_a_t4():
    for M, N, K, one in (
        (1, 2048, 1536, True),
        (1, 10240, 2560, True),
        (1, 1536, 6144, False),
        (1, 4096, 4096, False),
        (2, 1536, 6144, True),
        (2, 2560, 10240, True),
        (2, 4096, 4096, False),
        (2, 3072, 8192, False),
        (2, 4096, 14336, False),
        (4, 4096, 14336, True),
        (8, 14336, 4096, True),
    ):
        assert L._pays(M, N, K, 75) is one, (M, N, K)


class _OnCard(torch.Tensor):
    device = property(lambda self: torch.device("cuda", 0))
    is_cuda = property(lambda self: True)


def _on_card(*shape, dtype = torch.float16):
    room = torch.randn(int(torch.tensor(shape).prod()) + 16)
    room = room.to(dtype) if dtype.is_floating_point else torch.zeros_like(room, dtype = dtype)
    start = (-room.data_ptr() & 15) // room.element_size()
    return room[start : start + room.numel() - 16].view(shape).as_subclass(_OnCard)


@pytest.fixture
def card(monkeypatch):
    launched = []

    class Launch:
        def __call__(self, function, bx, by, bz, tx, ty, tz, shared, stream, pointers, extra):
            kinds = [ctypes.c_void_p] * (12 if function == "nf4_lora_rows" else 3)
            if function == "nf4_lora_rows":
                kinds += [ctypes.c_float]
            kinds += [ctypes.c_int] * (len(pointers) - len(kinds))
            slots = [ctypes.cast(p, ctypes.POINTER(k))[0] for p, k in zip(pointers, kinds)]
            launched.append((function, [getattr(v, "value", v) for v in slots]))
            return 0

    driver = SimpleNamespace(cuLaunchKernel = Launch())
    empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, device = None, **k: empty(*a, **k).as_subclass(_OnCard)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream = 7))
    monkeypatch.setattr(L, "_CURRENT_DEVICE", lambda: 0)
    monkeypatch.setattr(
        L, "_CURRENT_STREAM", lambda index: (torch.cuda.current_stream().cuda_stream, index, 1)
    )
    monkeypatch.setattr(L, "_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(L, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(L.C, "library", lambda kind: driver)
    monkeypatch.setattr(L.C, "arch", lambda index: 89)
    monkeypatch.setattr(L.C, "processors", lambda index: 34)
    monkeypatch.setattr(L.C, "function", lambda kernels, key, *rest: key[0])
    monkeypatch.setattr(L, "_ENV", "1")
    monkeypatch.setattr(L, "_TAKES", {})
    monkeypatch.setattr(L, "_FAILED", [])
    L._least_rows.cache_clear()
    yield launched
    L._least_rows.cache_clear()


def _layer(N, K):
    state = SimpleNamespace(
        quant_type = "nf4",
        shape = (N, K),
        nested = False,
        blocksize = 64,
        absmax = _on_card(N * K // 64, dtype = torch.float32),
        code = _on_card(16, dtype = torch.float32),
    )
    return _on_card(N * K // 2, dtype = torch.uint8), state


def _adapters(
    N,
    K,
    R = 8,
):
    return _on_card(R, K), _on_card(N, R)


@pytest.fixture(params = [0, 1])
def before(request, monkeypatch):
    monkeypatch.setattr(L, "_balanced", lambda *shape: (2, 8, 0, request.param, 1))
    L._layout.cache_clear()
    yield request.param
    L._layout.cache_clear()


def test_every_layer_of_a_chain_takes_the_kernel(card, before):
    layers = [(*_layer(128, 128), *_adapters(128, 128)) for _ in range(12)]
    calls, refused = L.STATS["calls"], L.STATS["refused"]
    for _ in range(3):
        x = _on_card(8, 1, 128)
        for w, state, A, B in layers:
            y = L.nf4_lora_linear(x, w, state, A, B, 0.5)
            main = card[-1][1]
            assert (main[0], main[8], main[9], main[10]) == (
                x.data_ptr(), y.data_ptr(), A.data_ptr(), B.data_ptr()
            )  # fmt: skip
            x = y
    assert L.STATS["calls"] - calls == 36 and L.STATS["refused"] == refused and not L._FAILED
    assert len(card) == 36 * (1 + before)


@pytest.mark.parametrize("capability", [75, 120])
@pytest.mark.parametrize("rows", [1, 2, 32])
def test_every_base_of_a_chain_takes_the_kernel_for_vllm(card, monkeypatch, capability, rows):
    monkeypatch.setattr(L.C, "arch", lambda index: capability)
    shapes = [(1024, 2048), (3072, 3072), (3072, 8192), (8192, 3072)] * 3
    calls, refused = L.STATS["calls"], L.STATS["refused"]
    assert L.nf4_base_linear(_on_card(0, 2048), *_layer(1024, 2048)) is None
    for N, K in shapes:
        x, out = _on_card(rows, K), _on_card(rows, N + 64)[:, 32 : 32 + N]
        assert L.nf4_base_linear(x, *_layer(N, K), out) is out
        main = card[-1][1]
        assert (main[0], main[8], main[9], main[13]) == (x.data_ptr(), out.data_ptr(), None, rows)
    assert L.STATS["calls"] - calls == len(card) == len(shapes)
    assert L.STATS["refused"] == refused and not L._FAILED


def test_other_adapters_write_to_the_same_scratch(card, before):
    """A CUDA graph captured with the first adapter still writes there when that adapter is back."""
    w, state = _layer(128, 128)
    x, first, second = _on_card(8, 1, 128), _adapters(128, 128), _adapters(128, 128, 5)
    for A, B in (first, second, first):
        L.nf4_lora_linear(x, w, state, A, B, 0.5)
    main = [values for name, values in card if name == "nf4_lora_rows"]
    assert [v[9] for v in main] == [t[0].data_ptr() for t in (first, second, first)]
    assert len({v[11] for v in main}) == 1 and bool(main[0][11]) == bool(before)
    assert [v[2] for name, v in card if name == "nf4_lora_low"] == [main[0][11]] * 3 * before


def test_another_stream_waits_for_the_scratch(card, before, monkeypatch):
    w, state = _layer(128, 128)
    A, B = _adapters(128, 128)
    waits = []

    class Stream:
        def __init__(self, cuda_stream):
            self.cuda_stream = cuda_stream

        def wait_stream(self, other):
            waits.append((self.cuda_stream, other.cuda_stream, len(card)))

    for number, adapters in (
        (7, (A, B)),
        (7, (A, B)),
        (8, _adapters(128, 128)),
        (8, (A, B)),
        (7, (A, B)),
    ):
        stream = Stream(number)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
        L.nf4_lora_linear(_on_card(8, 1, 128), w, state, *adapters, 0.5)
    assert waits == ([(8, 7, 4), (7, 8, 8)] if before else [])

    # Nothing waits inside a recording; the launch after it waits for the stream that recorded.
    waits.clear()
    for number, recording in ((8, True), (7, False)):
        stream = Stream(number)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: recording)
        L.nf4_lora_linear(_on_card(8, 1, 128), w, state, A, B, 0.5)
    assert [w[:2] for w in waits] == ([(7, 8)] if before else [])


def test_the_base_alone_follows_the_current_stream(card, monkeypatch):
    w, state = _layer(128, 128)
    streams = []
    monkeypatch.setattr(L._Arguments, "__call__", lambda self, stream: streams.append(stream))
    for number in (7, 8, 7, 8):
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream = number)
        )
        L.nf4_base_linear(_on_card(8, 1, 128), w, state)
    assert streams == [7, 8, 7, 8]


def test_two_threads_do_not_mix_their_launches(card, before):
    w, state = _layer(128, 128)
    A, B = _adapters(128, 128)
    L.nf4_lora_linear(_on_card(8, 1, 128), w, state, A, B, 0.5)
    launch = next(plan[2] for plan in state._unsloth_lora_rows.values() if type(plan) is tuple)
    card.clear()

    def run(me):
        for _ in range(4000):
            launch(me, me, me, me, me, me)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target = run, args = (n,)) for n in (1, 2, 3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    finally:
        sys.setswitchinterval(interval)
    assert len(card) == 12000 * (1 + before)
    for name, v in card:
        mine = (v[0], v[8], v[13], v[18], v[19]) if name == "nf4_lora_rows" else (v[0], v[3], v[6])
        assert len(set(mine)) == 1, (name, mine)
    if before:
        assert all(low[1][0] == main[1][0] for low, main in zip(card[::2], card[1::2]))


def test_a_thread_without_a_cuda_context_makes_one_and_launches_again(monkeypatch):
    from unsloth.kernels import cuda_runtime as C

    made, calls = [], []
    stream = SimpleNamespace(query = lambda: made.append(1))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: stream)

    def launch(*arguments):
        calls.append(arguments)
        return 0 if made else 201

    C.launch_failed(launch(1, 2), launch, (1, 2))
    assert calls == [(1, 2), (1, 2)] and made == [1]
    with pytest.raises(RuntimeError, match = "CUDA error 700"):
        C.launch_failed(700, launch, (1, 2))
    assert len(calls) == 2


def test_a_thread_without_a_cuda_context_makes_one_and_loads_the_kernel_again(monkeypatch):
    made, loads = [], []
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a: SimpleNamespace(query = lambda: made.append(1))
    )

    def load(module, data):
        loads.append(data.value)
        return 0 if made else 201

    driver = SimpleNamespace(cuModuleLoadData = load, cuModuleGetFunction = lambda *a: 0)
    monkeypatch.setattr(C, "library", lambda kind: driver)
    monkeypatch.setattr(C, "arch", lambda index: 75)
    monkeypatch.setattr(C, "_build", lambda *a: b"cubin")
    kernels = {}
    assert C.function(kernels, "k", 0, "k", "", {}) is kernels["k"]
    assert loads == [b"cubin", b"cubin"] and made == [1]


@needs_gpu
def test_a_new_thread_loads_a_kernel_as_its_first_cuda_call():
    code = """
import sys, threading
import torch
from unsloth.kernels import cuda_runtime as C, nf4_lora_rows_cuda as L

config, _ = L._layout(1, 256, 256, 0, C.arch(0), C.processors(0))
torch.zeros(1, device = "cuda")
found = []
work = lambda: found.append(L._function("nf4_lora_rows", 0, 0, config, 0))
thread = threading.Thread(target = work)
thread.start()
thread.join()
sys.exit(not (found and found[0].value))
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True)
    assert run.returncode == 0, run.stderr[-3000:]


@pytest.mark.parametrize("trainable", [None, "base bias", "lora_B"])
def test_a_trainable_bias_or_lora_leaves_the_peft_layer_to_autograd(card, monkeypatch, trainable):
    monkeypatch.setattr(
        D, "torch", SimpleNamespace(Tensor = _OnCard, nn = torch.nn, is_grad_enabled = torch.is_grad_enabled)
    )  # fmt: skip
    monkeypatch.setattr(D, "_PLAIN_EAGER", [lambda x: True])
    monkeypatch.setattr(D, "_own_from", lambda device: (1, 0))
    monkeypatch.setattr(D.K, "_nf4_lora_linear", L.nf4_lora_linear)
    monkeypatch.setattr(D.K, "_nf4_lora_takes", L.takes)
    w, state = _layer(128, 128)
    w.quant_state = state
    A, B, bias = *_adapters(128, 128), _on_card(128)
    base = SimpleNamespace(_parameters = {"weight": w}, bias = bias, compute_dtype = torch.float16)
    layer = SimpleNamespace(
        active_adapters = ["a"], disable_adapters = False, merged = False, base_layer = base,
        lora_A = {"a": SimpleNamespace(weight = A, bias = None)},
        lora_B = {"a": SimpleNamespace(weight = B, bias = None)},
        lora_variant = {}, lora_dropout = {"a": torch.nn.Identity()}, scaling = {"a": 0.5},
    )  # fmt: skip
    if trainable is not None:
        (bias if trainable == "base bias" else B).requires_grad_()
    x = _on_card(8, 1, 128)
    assert (D._with_lora(layer, x) is None) == (trainable is not None)
    with torch.no_grad():
        assert D._with_lora(layer, x) is not None


@pytest.mark.parametrize("trainable", [False, True])
def test_a_trainable_bias_keeps_fast_linear_forward_off_the_kernel(monkeypatch, trainable):
    class Taken(Exception):
        pass

    def kernel(*args):
        raise Taken

    w, state = _layer(128, 128)
    A, B, bias = *_adapters(128, 128), _on_card(128).requires_grad_(trainable)
    monkeypatch.setattr(U, "_nf4_lora_linear", kernel)
    monkeypatch.setattr(U, "_nf4_lora_takes", lambda *args: True)
    monkeypatch.setattr(U._dequant_cache, "_is_bnb_nf4", lambda state: True)
    monkeypatch.setattr(U, "get_lora_parameters_bias", lambda proj: (w, state, A, B, 0.5, bias))
    monkeypatch.setattr(U, "_lora_first_decode", lambda device, rows: False)

    def call():
        try:
            U.fast_linear_forward(torch.nn.Linear(1, 1), _on_card(8, 1, 128))
        except Taken:
            return True
        except Exception:
            return False

    assert bool(call()) == (not trainable)
    with torch.no_grad():
        assert call()


@pytest.fixture
def stand_in(card, monkeypatch):
    monkeypatch.setattr(U, "_SHIM_ROWS", True)
    monkeypatch.setattr(U, "_USE_NF4_KERNELS", True)
    monkeypatch.setattr(U, "_SHIM_MOST_ROWS", {})
    monkeypatch.setattr(U, "_SHIM_T4", set())
    monkeypatch.setattr(U, "torch_Tensor", _OnCard)
    monkeypatch.setattr(U, "SHIM_ROWS_STATS", {"mma": 0, "gemv": 0, "one": 0})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    with torch.no_grad():
        yield card


def _nested_layer(N, K):
    w, state = _layer(N, K)
    state.nested, state.offset = True, _on_card(1, dtype = torch.float32)
    state.absmax = _on_card(N * K // 64, dtype = torch.uint8)
    state.state2 = SimpleNamespace(
        blocksize = 256,
        absmax = _on_card(-(N * K // 64 // -256), dtype = torch.float32),
        code = _on_card(256, dtype = torch.float32),
    )
    return w, state


def test_a_state2_that_is_a_list_is_left_alone(stand_in):
    w, state = _nested_layer(128, 128)
    state.state2 = [state.state2.absmax, state.state2.code, 256]
    assert L.nf4_lora_linear(_on_card(8, 1, 128), w, state, None, None, 0.0, base_only = True) is None
    assert not L._FAILED and not stand_in


def _addresses(x, w, state, bias, y):
    scales = (state.absmax, state.state2.code, state.state2.absmax, state.offset, state.code)
    return [None if t is None else t.data_ptr() for t in (x, w, *scales, bias, None, None, None)][
        :8
    ] + [y.data_ptr()]


@pytest.mark.parametrize("biased", [False, True])
def test_every_layer_of_a_chain_takes_the_short_way(stand_in, biased):
    layers = [(*_nested_layer(128, 128), _on_card(128) if biased else None) for _ in range(12)]
    for token in range(4):
        for rows in (8, 40):
            x = _on_card(rows, 1, 128)
            for w, state, bias in layers:
                y = U.shim_one_launch_again(x, w, state, bias)
                assert (y is None) == (token == 0)
                if y is None:
                    y = U._shim_one_launch(x.view(rows, 128), w, state, bias)
                slots = stand_in[-1][1]
                assert slots[:9] == _addresses(x, w, state, bias, y)
                assert (
                    slots[13] == rows and slots[14:16] == [128, 128] and y.shape == (rows, 1, 128)
                )
                x = y
    assert U.SHIM_ROWS_STATS == {"mma": 0, "gemv": 0, "one": 96} and len(stand_in) == 96


@pytest.fixture
def matmul(stand_in, monkeypatch):
    import bitsandbytes

    if getattr(bitsandbytes, "__unsloth_shim__", False):
        from bitsandbytes.autograd import _functions as F
    else:
        from unsloth.bnb_shim.bitsandbytes.autograd import _functions as F
    monkeypatch.setattr(F, "_KERNELS", [U])
    monkeypatch.setattr(F, "_is_rocm_torch", lambda torch: False)
    return F


_BEFORE = (torch.float32, torch.bfloat16, torch.float16)


@pytest.mark.parametrize("bias_dtype", [None, torch.float16, torch.float32])
def test_a_chain_takes_the_one_launch_whatever_dtype_its_weights_had(matmul, stand_in, bias_dtype):
    layers = []
    for n in range(12):
        w, state = _nested_layer(128, 128)
        state.dtype = _BEFORE[n % 3]
        layers.append((w, state, None if bias_dtype is None else _on_card(128, dtype = bias_dtype)))
    for rows in (1, 8, 40) * 2:
        x = _on_card(rows, 1, 128)
        for w, state, bias in layers:
            x = matmul.matmul_4bit(x, w, state, bias = bias)
            assert x.dtype is torch.float16 and x.shape == (rows, 1, 128)
    assert U.SHIM_ROWS_STATS["one"] == len(stand_in) == 72


@pytest.mark.parametrize("dtype", _BEFORE)
@pytest.mark.parametrize("rows", [1, 8])
def test_the_older_kernels_take_only_a_weight_of_the_same_dtype(matmul, monkeypatch, dtype, rows):
    took = []
    for name in ("fast_gemv", "_shim_rows_linear"):
        monkeypatch.setattr(U, name, lambda X, *args, name = name: took.append(name) or X)
    monkeypatch.setattr(U, "_TRITON_GEMV_EAGER", True)
    x, (w, state) = _on_card(rows, 1, 128), _nested_layer(128, 128)
    state.dtype = dtype
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (9, 0))
    same = dtype is x.dtype
    assert (matmul._decode_rows(x, w, state, None) is not None) == same
    assert took == (["fast_gemv" if rows == 1 else "_shim_rows_linear"] if same else [])


def test_an_autocast_to_another_dtype_unpacks_the_weight(matmul, stand_in, monkeypatch):
    w, state = _nested_layer(128, 128)
    state.dtype = torch.float32
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: True)
    for dtype in (torch.bfloat16, torch.float16):
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type: dtype)
        out = matmul._decode_rows(_on_card(8, 1, 128), w, state, None)
        assert (out is not None) == (dtype is torch.float16) == bool(stand_in)


def test_the_short_way_stops_when_anything_it_kept_has_changed(stand_in, monkeypatch):
    x, bias = _on_card(8, 1, 128), _on_card(128)

    def kept():
        w, state = _nested_layer(128, 128)
        U._shim_one_launch(x.view(8, 128), w, state, bias)
        assert U.shim_one_launch_again(x, w, state, bias) is not None
        return w, state

    again = U.shim_one_launch_again
    for holder, name in (
        (None, "absmax"),
        (None, "code"),
        (None, "offset"),
        ("state2", "absmax"),
        ("state2", "code"),
    ):  # as after a move to the CPU and back
        w, state = kept()
        holder = getattr(state, holder) if holder else state
        setattr(holder, name, getattr(holder, name).clone())
        assert again(x, w, state, bias) is None, name
    w, state = kept()
    moved = _on_card(128 * 64, dtype = torch.uint8)  # a merged or an offloaded weight
    assert again(x, moved, state, bias) is None and again(x, w, state, None) is None
    assert again(x, w, state, _on_card(128)) is None
    assert again(x, w, state, bias.view(torch.int16)) is None  # another dtype at the same address
    assert again(_on_card(4, 1, 128), w, state, bias) is None
    assert again(_on_card(16, 1, 64), w, state, bias) is None
    assert again(x.view(torch.bfloat16), w, state, bias) is None
    assert (
        again(x, w, SimpleNamespace(**{**vars(state), U._AGAIN: L._Kept()}), bias) is None
    )  # a copy
    with torch.enable_grad():
        assert again(x, w, state, bias) is None
    with monkeypatch.context() as autocast:
        autocast.setattr(torch, "is_autocast_enabled", lambda device_type: True)
        autocast.setattr(torch, "get_autocast_dtype", lambda device_type: torch.bfloat16)
        assert again(x, w, state, bias) is None
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert again(x, w, state, bias) is None
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert again(x, w, state, bias) is not None
    L._FAILED.append(RuntimeError("off"))
    assert again(x, w, state, bias) is None


def test_a_chain_is_unpacked_only_by_the_thread_about_to_record(stand_in, monkeypatch):
    layers = [_nested_layer(128, 128) for _ in range(12)]
    monkeypatch.setattr(
        U, "get_lora_parameters_bias", lambda layer: (*layer, None, None, 0.0, None)
    )
    for name in ("_has_non_lora_adapter", "_has_multiple_active_adapters", "_has_active_dora_adapter",
                 "_has_active_lora_bias", "_has_packed_qweight", "_has_qat_linear"):  # fmt: skip
        monkeypatch.setattr(U, name, lambda layer: False)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", False)
    dense = lambda *args, **kwargs: _on_card(128, 128)
    monkeypatch.setattr(U, "fast_dequantize", dense)
    monkeypatch.setattr(U, "_host_matmul_4bit", lambda X, *_: _on_card(*X.shape[:-1], 128))

    def launches():
        x, n = _on_card(32, 1, 128), U.SHIM_ROWS_STATS["one"]
        for layer in layers:
            x = U.fast_linear_forward(layer, x)
        return U.SHIM_ROWS_STATS["one"] - n

    def elsewhere(call):
        found = []

        def run():
            with torch.no_grad():
                found.append(call())

        thread = threading.Thread(target = run)
        thread.start()
        thread.join()
        return found[0]

    assert launches() == 12
    with U.small_layers_unpacked():
        assert launches() == 0 and elsewhere(launches) == 12
    assert launches() == 12
    with pytest.raises(ZeroDivisionError), U.small_layers_unpacked():
        1 / 0
    assert launches() == 12
    mine, other = U.small_layers_unpacked(), U.small_layers_unpacked()
    mine.__enter__()
    elsewhere(other.__enter__)
    mine.__exit__(None, None, None)
    elsewhere(lambda: other.__exit__(None, None, None))
    assert launches() == 12 and elsewhere(launches) == 12


def test_the_short_way_never_keeps_the_launch_of_another_thread(stand_in):
    """One thread's prompt leaves the bias out while another's answer adds it: same weight, same rows."""
    x, bias = _on_card(8, 1, 128), _on_card(128)
    w, state = _nested_layer(128, 128)
    with torch.enable_grad():  # nothing is kept
        U._shim_one_launch(x.view(8, 128), w, state, bias)
    U._shim_remember(x.view(8, 128), w, state, None)
    assert U.shim_one_launch_again(x, w, state, None) is None
    U._shim_remember(x.view(8, 128), w, state, bias)
    assert U.shim_one_launch_again(x, w, state, bias) is not None


def test_other_cards_the_package_and_the_switch_keep_their_way(stand_in, monkeypatch):
    x = _on_card(8, 128)
    w, state = _nested_layer(128, 128)
    for card, rows in (((8, 9), 256), ((9, 0), 16), ((10, 0), 16), ((7, 0), 16)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: card)
        U._SHIM_MOST_ROWS.clear()
        assert U.shim_most_rows(x) == rows
        assert (U._shim_one_launch(x, w, state) is None) == (rows == 16)
    U._SHIM_MOST_ROWS.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(U, "_SHIM_ROWS", False)  # with bitsandbytes, or UNSLOTH_SHIM_ROWS=0
    assert U.shim_most_rows(x) == 16 and U._shim_one_launch(x, w, state) is None
    assert U.SHIM_ROWS_STATS["one"] == len(stand_in) == 1


@pytest.mark.parametrize("path", ["fast_linear_forward", "generic"])
def test_beside_bitsandbytes_the_next_token_takes_the_short_way(stand_in, monkeypatch, path):
    monkeypatch.setattr(U, "_SHIM_ROWS", False)
    monkeypatch.setattr(L.C, "arch", lambda index: 86)
    monkeypatch.setattr(L, "_TAKES", {})
    monkeypatch.setattr(U, "_nf4_lora_takes", L.takes)
    long_way = []
    linear = L.nf4_lora_linear
    monkeypatch.setattr(
        U, "_nf4_lora_linear", lambda *args: long_way.append(args[0].shape[0]) or linear(*args)
    )
    w, state = _nested_layer(128, 128)
    state.dtype, bias = torch.float16, _on_card(128)
    if path == "generic":
        zoo = pytest.importorskip("unsloth_zoo.temporary_patches.bitsandbytes")
        monkeypatch.setattr(zoo, "_bnb_4bit_direct", lambda *args: "bitsandbytes")
        monkeypatch.setattr(D.K, "_is_rocm_torch", lambda torch: False)
        monkeypatch.setattr(D.K, "_TRITON_GEMV_EAGER", True)
        monkeypatch.setattr(zoo, "_plain_eager", lambda x: True)
        monkeypatch.setattr(zoo, "_on_current_cuda", lambda x: True)
        monkeypatch.setattr(D, "_own_from", lambda device: D._NEVER)
        monkeypatch.setattr(D.K, "_gemv_rows_cap", lambda device: 1)
        assert D.install_generic_nf4_decode()
        layer = SimpleNamespace(weight = w, bias = bias, compute_dtype = torch.float16)

        def step(x):
            return zoo._bnb_4bit_direct(layer, x, state)

    else:
        monkeypatch.setattr(U._dequant_cache, "_is_bnb_nf4", lambda state: True)
        monkeypatch.setattr(
            U, "get_lora_parameters_bias", lambda proj: (w, state, None, None, None, bias)
        )

        def step(x):
            return U.fast_linear_forward(torch.nn.Linear(1, 1), x)

    L._least_rows.cache_clear()
    try:
        with torch.no_grad():
            monkeypatch.setattr(U, "_LARGE_LAYER", 0)
            for rows in (8, 48, 1, 8, 48):
                assert step(_on_card(rows, 1, 128)).shape == (rows, 1, 128)
            if path == "fast_linear_forward":
                fast_gemv = []
                monkeypatch.setattr(
                    U, "fast_gemv", lambda X, *args, **kwargs: fast_gemv.append(1) or X.squeeze(1)
                )
                assert step(_on_card(1, 1, 128)).shape[-1] == 128
                assert fast_gemv and len(stand_in) == 5
                monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            assert step(_on_card(1, 1, 128)).shape == (1, 1, 128)
            if path == "generic":
                assert step(_on_card(1, 8, 128)) == "bitsandbytes"
        assert long_way == [8, 48, 1] and len(stand_in) == 6
        with torch.enable_grad():
            step(_on_card(8, 1, 128))
        assert long_way == [8, 48, 1, 8]
    finally:
        L._least_rows.cache_clear()


@pytest.mark.parametrize("package", [True, False])
@pytest.mark.parametrize("path", ["fast_linear_forward", "generic"])
def test_every_layer_of_a_chain_on_an_a100(stand_in, monkeypatch, path, package):
    """With the package 2 to 32 rows take the one launch. The stand-in under UNSLOTH_SHIM_ROWS=0 never does."""
    monkeypatch.setattr(U, "_SHIM_ROWS", False)
    monkeypatch.setattr(U, "_nf4_lora_linear", L.nf4_lora_linear)
    monkeypatch.setattr(U, "_nf4_lora_takes", L.takes)
    monkeypatch.setattr(U, "_LARGE_LAYER", 0)
    monkeypatch.setattr(L, "_ENV", "1")
    monkeypatch.setattr(L, "_TAKES", {})
    monkeypatch.setattr(L, "_stand_in", lambda: not package)
    monkeypatch.setattr(L.C, "arch", lambda index: 80)
    other = []

    def bitsandbytes(x):
        other.append(x.shape[0])
        return _on_card(x.shape[0], 1, 128)

    layers = [_nested_layer(128, 128) for _ in range(12)]
    for _, state in layers:
        state.dtype = torch.float16
    if path == "generic":
        zoo = pytest.importorskip("unsloth_zoo.temporary_patches.bitsandbytes")
        monkeypatch.setattr(zoo, "_bnb_4bit_direct", lambda layer, x, state: bitsandbytes(x))
        monkeypatch.setattr(U, "_is_rocm_torch", lambda torch: False)
        monkeypatch.setattr(U, "_TRITON_GEMV_EAGER", True)
        monkeypatch.setattr(zoo, "_plain_eager", lambda x: True)
        monkeypatch.setattr(zoo, "_on_current_cuda", lambda x: True)
        monkeypatch.setattr(D, "_own_from", lambda device: D._NEVER)
        monkeypatch.setattr(U, "_gemv_rows_cap", lambda device: 1)
        assert D.install_generic_nf4_decode()

        def step(x, w, state):
            layer = SimpleNamespace(weight = w, bias = None, compute_dtype = torch.float16)
            return zoo._bnb_4bit_direct(layer, x, state)

    else:
        monkeypatch.setattr(U, "_GEMV_MAX_ROWS", 1)
        monkeypatch.setattr(U, "_BNB_GEMM_4BIT", True)
        monkeypatch.setattr(U, "_bnb_gemm_4bit_ok", lambda *args: True)
        monkeypatch.setattr(U._dequant_cache, "_is_bnb_nf4", lambda state: True)
        monkeypatch.setattr(U, "get_lora_parameters_bias", lambda proj: (*proj.kept, *[None] * 4))
        monkeypatch.setattr(U, "fast_gemv", lambda X, *args, **kwargs: bitsandbytes(X))
        product = SimpleNamespace(matmul_4bit = lambda X, *args, **kwargs: bitsandbytes(X))
        monkeypatch.setattr(U, "bnb", product)

        def step(x, w, state):
            layer = torch.nn.Linear(1, 1)
            layer.kept = w, state
            return U.fast_linear_forward(layer, x)

    L._least_rows.cache_clear()
    try:
        for rows in (1, 2, 8, 32, 33):
            launched, ours = len(stand_in), package and 2 <= rows <= 32
            other.clear()
            for _ in range(3):
                x = _on_card(rows, 1, 128)
                for layer in layers:
                    x = step(x, *layer)
                    assert x.shape == (rows, 1, 128)
            assert len(stand_in) - launched == (36 if ours else 0)
            assert other == ([] if ours else [rows] * 36)
    finally:
        L._least_rows.cache_clear()


@pytest.fixture
def beside_bitsandbytes(monkeypatch):
    zoo = pytest.importorskip("unsloth_zoo.temporary_patches.bitsandbytes")
    monkeypatch.setattr(zoo, "_bnb_4bit_direct", lambda layer, x, state: x @ layer.dense)
    monkeypatch.setattr(D.K, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(U, "_USE_NF4_KERNELS", True)
    monkeypatch.setattr(U, "_SHIM_ROWS", False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    assert D.install_generic_nf4_decode()
    return zoo


def _answered_before(rows, launches):
    w, state = _nested_layer(128, 128)
    plain = lambda t: t.as_subclass(torch.Tensor)
    w, state.absmax, state.code, state.offset = map(
        plain, (w, state.absmax, state.code, state.offset)
    )
    state.state2.code, state.state2.absmax = plain(state.state2.code), plain(state.state2.absmax)
    of = (w.data_ptr(), None, torch.float32, torch.device("cpu"), state.absmax, state.state2.code,
          state.state2.absmax, state.offset, state.code, 128, 128, [], torch.Tensor)  # fmt: skip
    state.__dict__[U._AGAIN] = L._Kept(
        {"of": of, rows * 128: (lambda *a: launches.append(a), rows, 1)}
    )
    layer = SimpleNamespace(weight = w, bias = None, compute_dtype = torch.float32, dense = torch.eye(128))
    return layer, state


# The fixture's current_device() is None, and with a card torch.compile takes it as a list index.
@pytest.mark.skipif(
    has_real_cuda(), reason = "torch.compile needs the real current_device() with a card"
)
def test_a_compiled_forward_never_meets_the_kept_launch(beside_bitsandbytes):
    launches, x = [], torch.randn(8, 1, 128)
    layer, state = _answered_before(8, launches)

    def step(x):
        return beside_bitsandbytes._bnb_4bit_direct(layer, x, state)

    with torch.no_grad():
        out = torch.compile(step, backend = "eager", fullgraph = True)(x)
        assert torch.equal(out, x) and not launches
        step(x)
    assert len(launches) == 1


def test_every_layer_of_a_generic_chain_takes_the_kept_launch(beside_bitsandbytes):
    launches = []
    layers = [_answered_before(8, launches) for _ in range(12)]
    with torch.no_grad():
        for _ in range(4):
            x = torch.randn(8, 1, 128)
            for layer, state in layers:
                x = beside_bitsandbytes._bnb_4bit_direct(layer, x, state)
    assert len(launches) == 48


@pytest.fixture
def without_the_package(monkeypatch):
    monkeypatch.setattr(L, "_stand_in", lambda: True)
    L._layout.cache_clear()
    yield
    L._layout.cache_clear()


def test_beside_bitsandbytes_a_t4_keeps_its_blocks_of_32_rows(monkeypatch):
    package = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "bitsandbytes", package)
    assert not L._stand_in()
    L._layout.cache_clear()
    beside = [L._layout(M, 4096, 4096, 0, 75, 40)[0][4] for M in (33, 48, 64)]
    L._layout.cache_clear()
    assert beside == [3, 3, 4]
    package.__unsloth_shim__ = True
    assert L._stand_in()


def test_t4_shares_an_unpacked_weight_between_up_to_64_rows(without_the_package):
    for M in range(33, 129):
        for N, K in ((320, 2048), (1024, 4096), (4096, 14336), (14336, 4096)):
            (tiles, split, _, before, tall), blocks = L._layout(M, N, K, 0, 75, 40)
            assert 8 * tall * blocks >= M > 8 * tall * (blocks - 1)
            assert tall in (5, 6, 8) and before == 0
            assert tiles * split * tall * 512 <= 44 << 10
    # Up to 32 and above 128 rows, with a LoRA, for small layers and on newer cards nothing changes.
    assert (
        L._layout(100, 960, 960, 0, 75, 40)[0][4]
        == L._layout(129, 2048, 2048, 0, 75, 40)[0][4]
        == 4
    )
    assert L._layout(32, 4096, 4096, 0, 75, 40)[0][4] == 4
    assert L._layout(33, 4096, 4096, 1, 75, 40)[0][4] == 3
    assert L._layout(100, 4096, 4096, 0, 89, 108)[0][4] <= 4


def test_an_a100_takes_blocks_of_32_rows_above_64():
    for M in range(65, L.MAX_ROWS + 1):
        for N, K in ((320, 960), (1024, 4096), (4096, 14336), (14336, 4096)):
            (tiles, split, _, before, tall), blocks = L._layout(M, N, K, 0, 80, 108)
            assert 8 * tall * blocks >= M and tall <= 4 and before == 0
            assert tiles * split * tall * 512 <= 44 << 10
    assert L._layout(64, 4096, 4096, 0, 80, 108) == L._layout(64, 4096, 4096, 0, 89, 108)
    assert L._layout(256, 4096, 4096, 0, 80, 108) == ((2, 8, 0, 0, 4), 8)
    for M in (65, 128, 256):  # with a LoRA nothing changes
        assert L._layout(M, 1024, 4096, 1, 80, 108) == L._layout(M, 1024, 4096, 1, 89, 108)


def test_an_a100_takes_many_rows_with_its_own_limits(stand_in, monkeypatch):
    for card, marked in (((8, 0), True), ((8, 6), False), ((8, 9), False)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: card)
        monkeypatch.setattr(U, "_SHIM_A100", set())
        monkeypatch.setattr(U, "_SHIM_MOST_ROWS", {})
        assert U.shim_most_rows(_on_card(8, 128)) == 256
        assert bool(U._SHIM_A100) == marked
        layers = [_nested_layer(4096, 4096) for _ in range(3)]
        most = 128 if marked else 64
        assert U._shim_one_launch(_on_card(most + 1, 4096), *layers[0]) is None
        x, before = _on_card(most, 4096), len(stand_in)
        for layer in layers:
            x = U._shim_one_launch(x, *layer).squeeze(1)
        assert len(stand_in) == before + len(layers)


def test_most_rows_per_card_and_layer_size(monkeypatch):
    monkeypatch.setattr(U, "_SHIM_T4", {0})
    monkeypatch.setattr(U, "_SHIM_A100", {1})
    sizes = ((960, 2560), (1024, 4096), (3072, 3072), (4096, 4096), (8192, 3072), (14336, 4096))
    most = [[U._one_launch_rows(N, K, card) for N, K in sizes] for card in range(3)]
    assert most == [
        [256, 160, 96, 96, 128, 128],
        [256, 256, 200, 128, 96, 96],
        [256, 256, 64, 64, 200, 200],
    ]


@needs_gpu
@pytest.mark.parametrize(
    "nested, case",
    [
        (False, "strided_code"),
        (False, "fp16_code"),
        (False, "short_code"),
        (False, "short_absmax"),
        (True, "strided_code2"),
        (True, "fp16_code2"),
        (True, "short_code2"),
        (True, "strided_absmax2"),
        (True, "fp16_absmax2"),
        (True, "short_absmax2"),
        (True, "fp16_offset"),
        (True, "empty_offset"),
        (True, "nested_float_absmax"),
    ],
)
def test_malformed_quant_state_is_refused(everywhere, nested, case):
    w = _weight(250, 1536, nested, torch.float16)
    g = torch.Generator("cuda").manual_seed(0)
    X = torch.randn(4, 1536, generator = g, device = "cuda", dtype = torch.float16)
    A = torch.randn(16, 1536, generator = g, device = "cuda", dtype = torch.float16)
    B = torch.randn(250, 16, generator = g, device = "cuda", dtype = torch.float16)
    assert L.nf4_lora_linear(X[:, None], w, w.quant_state, A, B, 0.01) is not None
    qs = w.quant_state
    if case == "strided_code":
        qs.code = torch.stack((qs.code, qs.code), 1)[:, 0]
    elif case == "fp16_code":
        qs.code = qs.code.to(torch.float16)
    elif case == "short_code":
        qs.code = qs.code[:15].contiguous()
    elif case == "short_absmax":
        qs.absmax = qs.absmax[:-1].contiguous()
    elif case == "strided_code2":
        qs.state2.code = torch.stack((qs.state2.code, qs.state2.code), 1)[:, 0]
    elif case == "fp16_code2":
        qs.state2.code = qs.state2.code.to(torch.float16)
    elif case == "short_code2":
        qs.state2.code = qs.state2.code[:255].contiguous()
    elif case == "strided_absmax2":
        qs.state2.absmax = torch.stack((qs.state2.absmax, qs.state2.absmax), 1)[:, 0]
    elif case == "fp16_absmax2":
        qs.state2.absmax = qs.state2.absmax.to(torch.float16)
    elif case == "short_absmax2":
        qs.state2.absmax = qs.state2.absmax[:-1].contiguous()
    elif case == "fp16_offset":
        qs.offset = qs.offset.to(torch.float16)
    elif case == "empty_offset":
        qs.offset = qs.offset.reshape(1)[:0]
    elif case == "nested_float_absmax":
        qs.absmax = qs.absmax.float()
    assert L.nf4_lora_linear(X[:, None], w, qs, A, B, 0.01) is None
