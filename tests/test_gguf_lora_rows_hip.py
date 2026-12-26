# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.kernels import gguf_lora_rows_hip as L
from unsloth.kernels import hip_runtime as H
from unsloth.kernels import nf4_lora_rows_hip as NF4

formats = pytest.importorskip("unsloth_zoo.gguf_kernels.formats")
NAMES = {t: formats.GGML_TYPE_NAMES[t] for t in L.TYPES}


def _tensors(
    N,
    K,
    R,
    rows,
    dtype = torch.bfloat16,
    device = "cpu",
):
    g = torch.Generator().manual_seed(N + K + R + rows)
    make = lambda *shape: torch.randn(*shape, generator = g).to(device, dtype)
    return make(rows, 1, K), make(R, K) * 0.1, make(N, R) * 0.1


def _packed(ggml_type, N, K):
    from unsloth_zoo.gguf_kernels.testing import random_packed
    return random_packed(ggml_type, N, K, seed = ggml_type, special = False)


def _state(ggml_type, N, K):
    return types.SimpleNamespace(
        packed = _packed(ggml_type, N, K), ggml_type = ggml_type, shape = (N, K), input_permutation = None
    )


def test_block_sizes():
    assert {t: formats.GGML_BLOCK[t] for t in L.TYPES} == L.TYPES


@pytest.fixture
def taken(monkeypatch):
    """CPU tensors stand for a Radeon's: records what would be launched."""
    calls = []
    monkeypatch.setattr(L, "runs_on", lambda index: 0 not in L._FAILED)
    monkeypatch.setattr(L, "_FAILED", {})
    monkeypatch.setattr(L, "STATS", {"calls": 0, "refused": 0})

    def launch(
        X,
        W,
        ggml_type,
        N,
        A,
        B,
        scale,
        bias,
        out,
        weight_scale = None,
    ):
        calls.append((tuple(X.shape), ggml_type, None if A is None else A.shape[0], scale))
        return torch.zeros(X.shape[0], N, dtype = X.dtype) if out is None else out.fill_(1)

    monkeypatch.setattr(L, "gguf_lora_rows", launch)
    return calls


class _Card(torch.Tensor):
    device = property(lambda self: torch.device("cuda", 0))


def _on_card(t):
    return None if t is None else t.as_subclass(_Card)


def _call(
    state,
    X,
    A = None,
    B = None,
    scale = 2.0,
    bias = None,
    out = None,
):
    card = types.SimpleNamespace(**{**vars(state), "packed": _on_card(state.packed)})
    return L.gguf_lora_linear(
        _on_card(X), card, _on_card(A), _on_card(B), scale, _on_card(bias), _on_card(out)
    )


def test_which_calls_it_takes(taken):
    state = _state(12, 64, 256)
    X, A, B = _tensors(64, 256, 16, 4)
    assert _call(state, X, A, B).shape == (4, 1, 64)
    assert _call(state, X, scale = None).shape == (4, 1, 64)  # no LoRA
    assert taken == [((4, 256), 12, 16, 2.0), ((4, 256), 12, None, 0.0)]
    no = lambda **kw: _call(**{**dict(state = state, X = X, A = A, B = B), **kw}) is None
    assert no(scale = 0)  # BLAS never reads the adapters then
    assert no(scale = torch.tensor(2.0))
    assert no(A = A.float())
    assert no(A = A.t().contiguous().t())  # rows are not side by side
    assert no(B = B[:, :8])
    assert no(X = X.float())
    assert no(X = _tensors(64, 256, 16, 129)[0])
    assert no(bias = torch.zeros(64))
    assert no(out = torch.zeros(4, 1, 64))  # fp32
    assert no(out = X[:, :, :64])  # read while written
    assert no(
        state = types.SimpleNamespace(**{**vars(state), "input_permutation": torch.arange(256)})
    )
    assert no(state = types.SimpleNamespace(**{**vars(state), "ggml_type": 16}))
    assert len(taken) == 2 and L.STATS["refused"] == 11  # too many rows are not counted


def test_a_failure_turns_it_off(monkeypatch, taken, capsys):
    def broken(*args):
        raise RuntimeError("HIP error 98")

    monkeypatch.setattr(L, "gguf_lora_rows", broken)
    for _ in range(2):
        assert _call(_state(12, 64, 256), *_tensors(64, 256, 16, 4)) is None
    assert capsys.readouterr().out.count("is off") == 1


def test_the_decode_route_calls_it(monkeypatch):
    from unsloth.kernels import utils as U
    from unsloth.models import gguf_packed as P

    layer = P.UnslothGGUFLinear.from_packed(_packed(12, 64, 256), 12, 256, 64)
    X, A, B = _tensors(64, 256, 16, 2)
    seen = []

    def kernel(X, state, A, B, scale, bias, out):
        seen.append((state.packed is layer.weight_packed, A is not None))
        return torch.zeros(X.shape[0], 1, 64, dtype = X.dtype)

    now = {}
    monkeypatch.setattr(U, "_gguf_lora_linear", kernel)
    monkeypatch.setattr(U, "get_lora_parameters_bias", lambda proj: now["p"])
    monkeypatch.setattr(U, "_has_active_dora_adapter", lambda proj: False)
    state = layer.mxfp4_quant_state()
    with torch.no_grad():
        for a, b in ((A, B), (None, None)):
            now["p"] = (layer.weight_packed, state, a, b, None if a is None else 1.0, None)
            assert (U.fast_linear_forward(layer, X) == 0).all()
    assert seen == [(True, True), (True, False)]
    now["p"] = (layer.weight_packed, state, A.clone().requires_grad_(), B, 1.0, None)
    U.fast_linear_forward(layer, X)
    assert len(seen) == 2
    assert P.GgufPackedState._unsloth_gguf_blocks and not P.GgufInt8PackedState._unsloth_gguf_blocks


@pytest.mark.parametrize("head", [False, True])
def test_a_layer_without_lora_and_the_output_head_take_it(monkeypatch, head):
    from unsloth.kernels import utils as U
    from unsloth.models import gguf_packed as P, gguf_packed_head as H_

    kind = H_.UnslothGGUFOutputHead if head else P.UnslothGGUFLinear
    layer = kind.from_packed(_packed(8, 64, 256), 8, 256, 64).eval()
    seen = []

    def kernel(X, state, A, B, scale, bias):
        seen.append((tuple(X.shape), state.packed is layer.weight_packed, A, B, bias))
        return torch.zeros(X.shape[0], 1, 64, dtype = X.dtype)

    monkeypatch.setattr(P, "_ON_ROCM", True)
    monkeypatch.setattr(U, "_gguf_lora_linear", kernel)
    monkeypatch.setattr(H_, "_chunked_logits", lambda head, x: None)
    monkeypatch.setattr(P, "_cached_matmul", lambda *args: None)
    X = _on_card(torch.randn(3, 1, 256, dtype = torch.bfloat16))
    with torch.no_grad():
        assert (layer(X) == 0).all()
        assert seen == [((3, 1, 256), True, None, None, None)]
        assert layer(_on_card(X.view(1, 3, 256))) is None  # a prompt
        assert layer(_on_card(X[:1].expand(129, 1, 256))) is None
        layer.train()
        assert layer(X) is None
        layer.eval()
    assert layer(X.requires_grad_()) is None if not head else True  # a gradient is asked for
    X.requires_grad_(False)
    with torch.no_grad():
        monkeypatch.setattr(P, "_ON_ROCM", False)  # NVIDIA: not even asked
        assert layer(X) is None
        monkeypatch.setattr(P, "_ON_ROCM", True)
        monkeypatch.setattr(U, "_gguf_lora_linear", None)  # the kernel does not build
        assert layer(X) is None
    assert len(seen) == 1


def test_a_short_prompt_takes_it_too(monkeypatch, taken):
    """matmul_lora, a prompt's route in generation: not in training, under grad, for a backward or for many rows."""
    from unsloth.kernels import utils as U
    from unsloth.models import gguf_packed as P

    layer = P.UnslothGGUFLinear.from_packed(_packed(12, 64, 256), 12, 256, 64).eval()
    X, A, B = _tensors(64, 256, 16, 24)
    X, W, state, seen = X.view(2, 12, 256), layer.weight_packed, layer.mxfp4_quant_state(), []

    def kernel(X, state, A, B, scale, out):
        ok = 1 < X.shape[0] <= L.MAX_ROWS and not state.module.training
        seen.append((tuple(X.shape), A is not None, ok))
        return torch.zeros(X.shape[0], 64, dtype = X.dtype) if ok else None

    monkeypatch.setattr(U, "_gguf_lora_prompt", kernel)
    with torch.no_grad():
        for a, b in ((A, B), (None, None)):
            out = U.matmul_lora(X, W, state, a, b, 1.0, fused = False)
            assert out.shape == (2, 12, 64) and (out == 0).all()
        assert seen == [((24, 256), True, True), ((24, 256), False, True)]
        U.matmul_lora(torch.randn(3, 64, dtype = X.dtype), W.t(), state, None, None, None)  # dX
        assert len(seen) == 2
        layer.train()
        assert not (U.matmul_lora(X, W, state, A, B, 1.0) == 0).all() and not seen[-1][2]
    count = len(seen)
    U.matmul_lora(X, W, state, A, B, 1.0)
    assert len(seen) == count


def test_every_layer_of_a_prompt_takes_it_but_not_transforms(monkeypatch, taken):
    import torch.autograd.forward_ad as fwAD

    from unsloth.kernels import utils as U
    from unsloth.models import gguf_packed as P

    layers = [
        P.UnslothGGUFLinear.from_packed(_packed(t, 256, 256), t, 256, 256).eval()
        for t in (12, 14) * 4
    ]
    X, A, B = _tensors(256, 256, 16, 24)
    X, A, B = X.view(1, 24, 256), A.float(), B.float()  # adapters are fp32: cast once per layer
    monkeypatch.setattr(U, "_gguf_lora_prompt", L.gguf_lora_prompt)
    with torch.no_grad():
        h = X
        for layer in layers:
            state = P.GgufPackedState(layer)
            state.packed = _on_card(state.packed)
            h = U.matmul_lora(
                _on_card(h), layer.weight_packed, state, _on_card(A), _on_card(B), 1.0
            )
            assert h.shape == (1, 24, 256)
        assert len(taken) == len(layers) and L.STATS["refused"] == 0

        monkeypatch.setattr(U, "_gguf_lora_prompt", lambda *a: pytest.fail("no transform"))
        layer = layers[0]
        with fwAD.dual_level():
            dual = fwAD.make_dual(X, torch.ones_like(X))
            out = U.matmul_lora(dual, layer.weight_packed, layer.mxfp4_quant_state(), A, B, 1.0)
            assert fwAD.unpack_dual(out).tangent.any()
        run = lambda x: U.matmul_lora(
            x, layer.weight_packed, layer.mxfp4_quant_state(), A, B, 1.0, fused = False
        )
        assert torch.equal(torch.func.vmap(run)(X.view(2, 12, 256)).view(24, 256), out[0].detach())


def test_decode_graphs_know_these_models(monkeypatch):
    import unsloth.models._decode_graphs as G
    from unsloth.models import gguf_packed as P

    def model(*ggml_types):
        layers = torch.nn.ModuleDict()
        for i, t in enumerate(ggml_types):
            layer = P.UnslothGGUFLinear.from_packed(_packed(t, 8, 256), t, 256, 8)
            layers[str(i)] = torch.nn.ModuleDict({"q_proj": layer})
        return layers

    assert G._projection_kind(model(12, 14)) == "gguf"
    assert G._projection_kind(model(12, 16)) == "other"  # IQ2_XXS has no such kernel
    mixed = model(12)
    mixed["1"] = torch.nn.ModuleDict({"o_proj": torch.nn.Linear(8, 8).to(torch.bfloat16)})
    assert G._projection_kind(mixed) == "other"


def test_graphs_are_the_default_without_packed_experts(monkeypatch):
    import unsloth.models._decode_graphs as G
    from unsloth.models import gguf_packed as P

    class Experts(torch.Tensor):
        packed_format = "gguf"

    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS", raising = False)
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising = False)
    monkeypatch.setattr(G, "_card", lambda proj: 0)

    def model(experts):
        m = torch.nn.Module()
        m.q_proj = P.UnslothGGUFLinear.from_packed(_packed(12, 8, 256), 12, 256, 8)
        if experts:
            blocks = torch.zeros(2, 4, 144, dtype = torch.uint8).as_subclass(Experts)
            m.experts = torch.nn.Parameter(blocks, requires_grad = False)
        return m

    for runs in (True, False):
        monkeypatch.setattr(G, "_rocm_gguf_ok", lambda index, on = runs: on)
        assert G.default_covers(model(experts = False)) is runs
        assert G.default_covers(model(experts = True)) is False


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_every_layer_of_a_chain_takes_it(monkeypatch, taken, rows):
    """As in a decode step: each result lies in a wider buffer and is the next input."""
    from unsloth.kernels import utils as U
    from unsloth.models import gguf_packed as P

    def on_card(X, state, A, B, scale, bias, out):
        card = types.SimpleNamespace(
            packed = _on_card(state.packed), ggml_type = state.ggml_type, shape = state.shape,
            input_permutation = state.input_permutation,
        )  # fmt: skip
        return L.gguf_lora_linear(
            _on_card(X), card, _on_card(A), _on_card(B), scale, bias, _on_card(out)
        )

    monkeypatch.setattr(U, "_gguf_lora_linear", on_card)
    monkeypatch.setattr(U, "_has_active_dora_adapter", lambda proj: False)
    real = U.get_lora_parameters_bias  # gives the layers without LoRA no scale either
    monkeypatch.setattr(
        U, "get_lora_parameters_bias", lambda proj: getattr(proj, "parts", None) or real(proj)
    )
    order = (12, 14, 13, 12, 8, 14)
    X, A, B = _tensors(256, 256, 16, rows)
    with torch.no_grad():
        for i, ggml_type in enumerate(order):
            layer = P.UnslothGGUFLinear.from_packed(
                _packed(ggml_type, 256, 256), ggml_type, 256, 256
            )
            if i % 3:
                layer.parts = (layer.weight_packed, layer.mxfp4_quant_state(), A, B, 1.0, None)
            out = torch.zeros(rows, 1, 512 if i % 2 else 300, dtype = X.dtype)[:, :, :256]
            X = U.fast_linear_forward(layer, X, out = out).as_subclass(torch.Tensor)
            assert X.data_ptr() == out.data_ptr()
    assert [call[1] for call in taken] == list(order) and L.STATS["refused"] == 0
    assert [call[2] for call in taken] == [None, 16, 16] * 2 and not L._FAILED


def _fp8(
    N,
    K,
    kind,
    dtype = torch.bfloat16,
):
    g = torch.Generator().manual_seed(N + K)
    codes = torch.randint(0, 254, (N, K), dtype = torch.uint8, generator = g)
    codes += (codes >= 127).to(torch.uint8)  # 0x7f and 0xff are NaN
    shape = {"block": (-(N // -128), -(K // -128)), "row": (N, 1), "tensor": (1,)}[kind]
    return codes.view(torch.float8_e4m3fn), (torch.rand(shape, generator = g) * 1e-4 + 1e-5).to(dtype)


def _full_scale(S, N, K):
    if S.numel() == 1:
        return S.double().expand(N, K)
    if S.shape[0] == N:
        return S.double().view(N, 1).expand(N, K)
    return S.double().repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)[:, :K]


def test_fp8_scales(taken):
    for kind, layout in (("block", (128, 3)), ("row", (1, 1)), ("tensor", (300, 1))):
        W, S = _fp8(300, 320, kind)
        assert L._fp8_scales(W, S)[1:] == layout
        X, A, B = _tensors(300, 320, 16, 4)
        W, S, X, A, B = map(_on_card, (W, S, X, A, B))
        assert L.fp8_lora_linear(X, W, S, A, B, 2.0).shape == (4, 1, 300)
        assert L.fp8_lora_linear(X, W, S, None, None, None).shape == (4, 1, 300)
    assert taken == [((4, 320), L.FP8, r, a) for _ in range(3) for r, a in ((16, 2.0), (None, 0.0))]
    W, S = _fp8(300, 320, "block")
    S.block_size = [64, 128]
    assert L._fp8_scales(W, S) is None  # a grid of other blocks can have the same shape
    del S.block_size
    assert L._fp8_scales(W, S[:, :2].contiguous()) is None
    assert L._fp8_scales(W, S.to(torch.float16)) is None
    assert L._fp8_scales(W.t(), S) is None
    assert L._fp8_scales(W[:, :300].contiguous(), S) is None  # K is no multiple of 64


def test_the_decode_route_calls_it_for_fp8(monkeypatch):
    from unsloth.kernels import utils as U

    seen, now = [], {}

    def kernel(X, W, weight_scale, A, B, scale, bias, out):
        seen.append((W.dtype, weight_scale.shape, A is not None))
        return torch.zeros(X.shape[0], 1, W.shape[0], dtype = X.dtype)

    monkeypatch.setattr(U, "_gguf_lora_linear", lambda *a: pytest.fail("no GGUF weight"))
    monkeypatch.setattr(U, "_fp8_lora_linear", kernel)
    monkeypatch.setattr(U, "_has_active_dora_adapter", lambda proj: False)
    monkeypatch.setattr(U, "get_lora_parameters_bias", lambda proj: now["p"])
    W, S = _fp8(64, 256, "row")
    X, A, B = _tensors(64, 256, 16, 4)
    with torch.no_grad():
        for a, b in ((A, B), (None, None)):
            now["p"] = (W, torch.nn.Parameter(S), a, b, None if a is None else 1.0, None)
            assert (U.fast_linear_forward(torch.nn.Linear(256, 64), X) == 0).all()
    assert seen == [(W.dtype, (64, 1), True), (W.dtype, (64, 1), False)]
    monkeypatch.setattr(U, "torch_matmul", lambda X, W, out = None: X.new_zeros(*X.shape[:-1], 64))
    monkeypatch.setattr(U, "fp8_linear", lambda X, W, S: X.new_zeros(*X.shape[:-1], 64))
    U.fast_linear_forward(torch.nn.Linear(256, 64), _tensors(64, 256, 16, 17)[0])
    assert len(seen) == 2  # more than 16 answers keep their route


def _radeon():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    return H.arch(0).startswith(NF4._FAMILIES)


gpu = pytest.mark.skipif(not _radeon(), reason = "needs a Radeon of the RDNA 3 family or newer")


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("R", [0, 1, 16, 20, 64])
@pytest.mark.parametrize("N, K", [(32, 256), (1000, 768), (3072, 1024), (1024, 3072)])
@pytest.mark.parametrize("ggml_type", NAMES, ids = NAMES.values())
def test_products_match_float64(monkeypatch, ggml_type, N, K, R, dtype):
    from unsloth_zoo.gguf_kernels.reference import dequantize_reference

    monkeypatch.setattr(L, "_ENV", "all")
    packed = _packed(ggml_type, N, K)
    W = dequantize_reference(packed, ggml_type, (N, K)).double().cuda()
    # Random block scales vary widely: bring the products to about 1.
    size = 1 / (W.norm(dim = 1).median() + 1e-30)
    packed, g = packed.cuda(), torch.Generator().manual_seed(N + K)
    for rows in (1, 4, 8, 9, 16, 37, 128):
        X, A, B = _tensors(N, K, max(R, 1), rows, dtype, "cuda")
        X = X[:, 0]
        if dtype is torch.float16:
            X = (X * min(size.item(), 1.0)).to(dtype)
        A, B = (None, None) if R == 0 else (A, B)
        for bias in (None, torch.randn(N, generator = g).to(dtype).cuda()):
            want = X.double() @ W.t()
            if R:
                want = want + 0.5 * (X.double() @ A.double().t()) @ B.double().t()
            want = want if bias is None else want + bias.double()
            got = L.gguf_lora_rows(X, packed, ggml_type, N, A, B, 0.5, bias)
            # One rounding, of the result: as close as the exact product rounded to 16 bits.
            norm = want.norm(dim = 1)
            error, best = ((t.double() - want).norm(dim = 1) / norm for t in (got, want.to(dtype)))
            assert (error <= 1.01 * best + 1e-5).all(), (rows, error.max(), best.max())
            wide = torch.full((rows, N + 24), 7.0, dtype = dtype, device = "cuda")
            L.gguf_lora_rows(X, packed, ggml_type, N, A, B, 0.5, bias, wide[:, :N])
            assert torch.equal(wide[:, :N], got) and (wide[:, N:] == 7).all()
            apart = torch.full((rows, K + 64), 7.0, dtype = dtype, device = "cuda")
            apart[:, :K] = X
            again = L.gguf_lora_rows(apart[:, :K], packed, ggml_type, N, A, B, 0.5, bias)
            assert torch.equal(again, got)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("R", [0, 16, 20])
@pytest.mark.parametrize("kind", ["block", "row", "tensor"])
@pytest.mark.parametrize("N, K", [(32, 64), (1000, 832), (3072, 1024), (1024, 3072)])
def test_fp8_products_match_float64(monkeypatch, N, K, kind, R, scale_dtype, dtype):
    monkeypatch.setattr(L, "_ENV", "all")
    codes, S = _fp8(N, K, kind, scale_dtype)
    W = codes.float().double() * _full_scale(S, N, K)
    scales, codes, W = (L._fp8_scales(codes, S)), codes.cuda(), W.cuda()
    scales = (scales[0].cuda(), *scales[1:])
    for rows in (1, 4, 9, 16):
        X, A, B = _tensors(N, K, max(R, 1), rows, dtype, "cuda")
        X = X[:, 0]
        A, B = (None, None) if R == 0 else (A, B)
        want = X.double() @ W.t()
        if R:
            want = want + 0.5 * (X.double() @ A.double().t()) @ B.double().t()
        got = L.gguf_lora_rows(X, codes, L.FP8, N, A, B, 0.5, weight_scale = scales)
        norm = want.norm(dim = 1)
        error, best = ((t.double() - want).norm(dim = 1) / norm for t in (got, want.to(dtype)))
        assert (error <= 1.01 * best + 1e-5).all(), (rows, error.max(), best.max())


@gpu
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("ggml_type", [12, 14], ids = ["Q4_K", "Q6_K"])
def test_a_small_lora_keeps_its_effect(monkeypatch, ggml_type, rows):
    from unsloth_zoo.gguf_kernels.reference import dequantize_reference

    monkeypatch.setattr(L, "_ENV", "all")
    packed = _packed(ggml_type, 512, 1024)
    W = dequantize_reference(packed, ggml_type, (512, 1024)).double()
    size, W, packed = W.square().mean().sqrt().item(), W.cuda(), packed.cuda()
    got = exact = want = 0.0
    for seed in range(24):
        g = torch.Generator().manual_seed(seed)
        X = torch.randn(rows, 1024, generator = g).to(torch.bfloat16).cuda()
        A = torch.randn(16, 1024, generator = g).to(torch.bfloat16).cuda()
        B = (torch.randn(512, 16, generator = g) * 2e-4 * size / 4).to(torch.bfloat16).cuda()
        lora, base = (X.double() @ A.double().t()) @ B.double().t(), X.double() @ W.t()
        call = lambda b: L.gguf_lora_rows(X, packed, ggml_type, 512, A, b, 1.0).double()
        once = lambda t: t.to(torch.bfloat16).double()
        got += ((call(B) - call(B * 0)) * lora).sum().item()
        exact += ((once(base + lora) - once(base)) * lora).sum().item()
        want += lora.square().sum().item()
    assert got / want == pytest.approx(exact / want, abs = 0.02) and got / want > 0.85


@gpu
@pytest.mark.parametrize("lora", [True, False])
def test_a_layer_is_closer_to_float32_than_the_old_route(monkeypatch, lora):
    from unsloth.kernels import utils as U
    from unsloth.models import gguf_packed as P

    layer = P.UnslothGGUFLinear.from_packed(_packed(14, 1024, 1024).cuda(), 14, 1024, 1024)
    X, A, B = _tensors(1024, 1024, 16, 4, device = "cuda")
    A, B = (A, B) if lora else (None, None)
    monkeypatch.setattr(L, "_ENV", "all")
    scale = 1.0 if lora else None
    params = (layer.weight_packed, layer.mxfp4_quant_state(), A, B, scale, None)
    monkeypatch.setattr(U, "get_lora_parameters_bias", lambda proj: params)
    monkeypatch.setattr(U, "_has_active_dora_adapter", lambda proj: False)
    want = X.double() @ layer.dequantize_weight(torch.float32).double().t()
    if lora:
        want = want + (X.double() @ A.double().t()) @ B.double().t()
    errors = []
    with torch.no_grad():
        for kernel in (U._gguf_lora_linear, None):
            monkeypatch.setattr(U, "_gguf_lora_linear", kernel)
            before = L.STATS["calls"]
            out = U.fast_linear_forward(layer, X)
            assert L.STATS["calls"] - before == (kernel is not None)
            errors.append(((out.double() - want).norm() / want.norm()).item())
    assert errors[0] <= 1.1 * errors[1], errors


@gpu
def test_the_output_head_rounds_once(monkeypatch):
    from unsloth.models.gguf_packed_head import UnslothGGUFOutputHead, _chunked_logits

    monkeypatch.setattr(L, "_ENV", "all")
    head = UnslothGGUFOutputHead.from_packed(_packed(8, 4096, 512), 8, 512, 4096).cuda().eval()
    W, X = head.dequantize_weight(torch.float32).double(), _tensors(8, 512, 1, 4, device = "cuda")[0]
    want, calls = X.double() @ W.t(), L.STATS["calls"]
    with torch.no_grad():
        got, old = head(X), _chunked_logits(head, X)
    assert L.STATS["calls"] == calls + 1
    error, before = ((t.double() - want).norm() / want.norm() for t in (got, old))
    assert (
        error <= 1.01 * (want.bfloat16().double() - want).norm() / want.norm()
        and error <= 1.01 * before
    )


@gpu
@pytest.mark.parametrize("rows", [2, 24, 128, 129])
def test_a_prompt_is_as_close_to_float32_as_one_rounding(monkeypatch, rows):
    from unsloth.kernels import utils as U
    from unsloth.models import gguf_packed as P

    monkeypatch.setattr(L, "_ENV", "all")
    layer = P.UnslothGGUFLinear.from_packed(_packed(12, 512, 1024).cuda(), 12, 1024, 512).eval()
    X, A, B = _tensors(512, 1024, 16, rows, device = "cuda")
    X = X.view(1, rows, 1024)
    want = X.double() @ layer.dequantize_weight(torch.float32).double().t()
    want = want + (X.double() @ A.double().t()) @ B.double().t()
    before = L.STATS["calls"]
    with torch.no_grad():
        got = U.matmul_lora(
            X, layer.weight_packed, layer.mxfp4_quant_state(), A.float(), B.float(), 1.0
        )
    assert L.STATS["calls"] - before == (rows <= L.MAX_ROWS)
    if rows <= L.MAX_ROWS:
        once = (want.to(torch.bfloat16).double() - want).norm()
        assert (got.double() - want).norm() <= 1.01 * once
