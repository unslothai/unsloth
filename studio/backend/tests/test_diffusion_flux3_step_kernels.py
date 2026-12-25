# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from core.inference import diffusion_flux3_step_kernels as step  # noqa: E402

D, M, TXT = 1024, 20, 6
CARD = (8, 9)


def _g(seed = 0):
    return torch.Generator().manual_seed(seed)


def _weights(n, k, seed):
    w = torch.randn(n, k, generator = _g(seed))
    scale = w.abs().amax(1) / 127
    q = (w / scale[:, None]).round().to(torch.int8)
    return q, scale / 30


def _rows(
    m = M,
    d = D,
    seed = 1,
):
    return torch.randn(m, d, generator = _g(seed)).to(torch.bfloat16)


def _rel(a, b):
    return float((a.double() - b.double()).pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt())


def _mod(seed):
    return (torch.randn(3 * D, generator = _g(seed)) * 0.3).to(torch.bfloat16)


def test_pre_is_norm_modulation_rotation():
    ctx, x, cmod, mod = _rows(TXT, seed = 2), _rows(M - TXT), _mod(3), _mod(4)
    codes, xs = step.pre_reference(ctx, x, cmod, mod)
    want = []
    for h, m in ((ctx, cmod), (x, mod)):
        shift, scale, _ = m.double().chunk(3)
        want.append((1 + scale) * F.layer_norm(h.double(), (D,), eps = 1e-6) + shift)
    assert codes.shape == (M, D) and xs.shape == (M,)
    assert _rel(codes.double() * xs[:, None], step._rotate(torch.cat(want))) < 0.02
    alone = step.pre_reference(None, x, None, mod)
    assert torch.equal(alone[0], codes[TXT:]) and torch.equal(alone[1], xs[TXT:])


def test_qkv_is_three_gemms_then_norm_and_rope():
    codes, xs = step.pre_reference(None, _rows(), None, _mod(4))
    w, ws = _weights(3 * D, D, 5)
    nq, nk = torch.rand(128, generator = _g(6)) + 1, torch.rand(128, generator = _g(7)) + 1
    ang = torch.rand(M, 64, generator = _g(8)).repeat_interleave(2, 1) * 6
    y = step.qkv_reference(codes, xs, w, ws, nq, nk, ang.cos(), ang.sin()).double()
    plain = (codes.double() * xs[:, None].double()) @ (w.double() * ws[:, None].double()).T
    assert _rel(y[:, 2 * D :], plain[:, 2 * D :]) < 5e-3
    for i, n in enumerate((nq, nk)):
        z = plain[:, i * D : (i + 1) * D].reshape(M, -1, 128)
        z = z * (z.pow(2).mean(-1, keepdim = True) + 1e-6).rsqrt() * n.double()
        pair = torch.view_as_complex(z.reshape(M, -1, 64, 2).contiguous())
        want = torch.view_as_real(
            pair * torch.polar(torch.ones(M, 1, 64).double(), ang[:, None, ::2].double())
        )
        assert _rel(y[:, i * D : (i + 1) * D], want.flatten(1)) < 5e-3


def test_gate_is_the_swiglu_of_the_mlp_gemm():
    codes, xs = step.pre_reference(None, _rows(), None, _mod(4))
    w, ws = _weights(2 * D, D, 9)
    y = (codes.double() * xs[:, None].double()) @ (w.double() * ws[:, None].double()).T
    want = F.silu(y[:, :D]) * y[:, D:]
    assert _rel(step.gate_reference(codes, xs, w, ws), want) < 1e-2


@pytest.fixture()
def card(monkeypatch):
    monkeypatch.setattr(step, "ARCH", {CARD: step.LEVERS})
    monkeypatch.setattr(step, "_capability", lambda index: CARD if index == 0 else (9, 0))
    monkeypatch.setattr(step, "_FAILED", set())
    monkeypatch.setattr(step, "_native", lambda: dict.fromkeys(step._EXPORT))
    for name in (step.ENV, *(f"{step.ENV}_{v.upper()}" for v in step.LEVERS)):
        monkeypatch.delenv(name, raising = False)
    return monkeypatch


def test_levers_need_a_measured_card_and_each_has_a_switch(card):
    assert step.levers(0) == step.LEVERS and step.levers(1) == ()
    for v in step.LEVERS:
        card.setenv(f"{step.ENV}_{v.upper()}", "0")
        assert step.levers(0) == tuple(u for u in step.LEVERS if u != v)
        card.delenv(f"{step.ENV}_{v.upper()}")
    card.setenv(step.ENV, "0")
    assert step.levers(0) == ()


class _Library:
    def __init__(self, *names):
        self.calls = []
        for name in names:
            setattr(self, name, self._export(name))

    def _export(self, name):
        def call(*args):
            self.calls.append((name, args))
            return 0

        return call


def test_an_older_wheel_keeps_todays_path(monkeypatch):
    from core.inference import diffusion_int8_cutlass as cut

    monkeypatch.setattr(step, "_capability", lambda index: CARD)
    monkeypatch.setattr(step, "_FAILED", set())
    for lib, want in (
        (None, ()),
        (_Library("ui8_gemm"), ()),
        (_Library("ui8_gemm", *step._EXPORT.values()), step.LEVERS),
    ):
        monkeypatch.setattr(cut, "library", lambda lib = lib: lib)
        step._native.cache_clear()
        assert step.levers(0) == want
    step._native.cache_clear()


def test_the_exports_match_what_the_wheel_build_declares():
    import re

    source = _BACKEND.parent / "native_kernels" / "int8_gemm" / "build.py"
    if not source.is_file():
        pytest.skip("no kernel sources in this install")
    text = source.read_text(encoding = "utf-8")
    for lever, name in step._EXPORT.items():
        args = re.search(rf"UI8_API int {name}\((.*?)\)", text, re.S).group(1).split(",")
        kinds = ["*" if "*" in a else a.split()[0] for a in args]
        eps = ["float"] if lever == "qkv" else []
        pointers = 8 if lever == "qkv" else 5
        assert kinds == ["int", *["*"] * pointers, *["int64_t"] * 3, *eps, "*"]


def test_a_failed_launch_falls_back_and_stays_off_but_oom_is_raised(card):
    like = types.SimpleNamespace(is_cuda = True, device = types.SimpleNamespace(index = 0))

    def oom():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        step._guarded(like, "gate", oom, lambda: "reference")
    assert "gate" in step.levers(0)

    def broken():
        raise RuntimeError("cuLaunchKernel failed")

    assert step._guarded(like, "gate", broken, lambda: "reference") == "reference"
    assert step.levers(0) == ("pre", "qkv")
    assert step._guarded(like, "gate", lambda: "kernel", lambda: "reference") == "reference"


class _Proc:
    _unsloth_int8_sinks = 0

    def __init__(self, int8 = True):
        self.int8 = int8

    def _unsloth_route(
        self,
        tokens,
        attention_mask = None,
        device = None,
    ):
        return (False, self.int8)


def _gemm(
    codes,
    w,
    xs,
    ws,
    bias = None,
):
    return step._bf(step._sums(codes, w) * xs[:, None] * ws[None]).to(torch.bfloat16)


class _Out:
    bias = None
    payload = None

    def __call__(self, h):
        codes, xs = step._row_quant(step._bf(step._rotate(h[0].float())))
        return _gemm(codes, self.payload[0], xs, self.payload[1])[None]


def _block(monkeypatch, active):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_attention as i8
    from core.inference import diffusion_int8_gemm as gemm

    lin = lambda: types.SimpleNamespace(bias = None)  # noqa: E731
    attn = types.SimpleNamespace(
        to_q = lin(),
        to_k = lin(),
        to_v = lin(),
        to_out = [_Out()],
        heads = D // 128,
        processor = _Proc(),
        norm_q = types.SimpleNamespace(weight = torch.ones(128)),
        norm_k = types.SimpleNamespace(weight = torch.ones(128)),
    )
    block = types.SimpleNamespace(
        attn = attn, ff = types.SimpleNamespace(linear_in = lin(), linear_out = lin())
    )
    payload = {
        id(m): _weights(2 * D if i == 3 else D, D, 20 + i)
        for i, m in enumerate(step._layers(block))
    }
    attn.to_out[0].payload = payload[id(attn.to_out[0])]
    monkeypatch.setattr(gemm, "_OP_HANDLE", _gemm)
    step.bind_ops()
    block.__dict__[step.REC] = active
    block.__dict__[step.REC + "_qkv"] = tuple(
        torch.cat([payload[id(m)][i] for m in (attn.to_q, attn.to_k, attn.to_v)]) for i in (0, 1)
    )
    monkeypatch.setattr(gemm, "_swapped_rec", lambda m: ("v2", 256, True, m, True))
    monkeypatch.setattr(gemm, "_payload", lambda kind, weight: payload[id(weight)])
    monkeypatch.setattr(step, "_card", lambda x: True)
    monkeypatch.setattr(
        cq,
        "convrot_act_quant",
        lambda x, group, v2: step._row_quant(step._bf(step._rotate(x.float()))),
    )
    monkeypatch.setattr(
        i8,
        "int8_attention_call",
        lambda q, k, v: i8.reference_attention(q, k, v).to(v.dtype).contiguous(),
    )
    return block, payload


def _inputs():
    ang = torch.rand(M, 64, generator = _g(8)).repeat_interleave(2, 1) * 6
    return (
        _rows(TXT, seed = 2)[None],
        _rows(M - TXT)[None],
        _mod(3)[None, None],
        _mod(4)[None, None],
        (ang.cos(), ang.sin()),
    )


def test_a_block_matches_the_unfused_float_math(monkeypatch):
    block, payload = _block(monkeypatch, step.LEVERS)
    ctx, x, cmod, mod, rope = _inputs()
    before = step.call_counts()
    first, image = step.run(block, ctx, x, cmod, mod, rope)
    assert {k: v - before[k] for k, v in step.call_counts().items()} == dict.fromkeys(before, 1)
    dq = [
        (payload[id(m)][0].double() * payload[id(m)][1][:, None].double())
        for m in step._layers(block)
    ]
    h = torch.cat([ctx, x], 1)[0].double()
    sel = lambda i: torch.cat(
        [m[0, 0].double().chunk(3)[i].expand(n, -1) for m, n in ((cmod, TXT), (mod, M - TXT))]
    )  # noqa: E731
    a = step._rotate((1 + sel(1)) * F.layer_norm(h, (D,), eps = 1e-6) + sel(0))
    q, k, v = ((a @ w.T).reshape(1, M, -1, 128) for w in dq[:3])
    ang = torch.view_as_complex(torch.stack([rope[0][:, ::2], rope[1][:, ::2]], -1).double())[
        None, :, None
    ]
    turn = lambda z: torch.view_as_real(  # noqa: E731
        torch.view_as_complex(
            (z * (z.pow(2).mean(-1, keepdim = True) + 1e-6).rsqrt()).reshape(1, M, -1, 64, 2)
        )
        * ang
    ).flatten(3)
    att = (
        F.scaled_dot_product_attention(*(z.transpose(1, 2) for z in (turn(q), turn(k), v)))
        .transpose(1, 2)
        .reshape(M, D)
    )
    up = a @ dq[3].T
    y = step._rotate(att) @ dq[5].T + step._rotate(F.silu(up[:, :D]) * up[:, D:]) @ dq[4].T
    want = sel(2) * y
    got = torch.cat([first, image], 1)[0].double() - h
    assert _rel(got, want) < 0.03
    none, alone = step.run(block, None, x, None, mod, (rope[0][TXT:], rope[1][TXT:]))
    assert none is None and alone.shape == x.shape


def test_the_block_traces_in_one_graph(monkeypatch):
    block, _ = _block(monkeypatch, step.LEVERS)
    step.bind_ops()
    args = _inputs()

    def forward(ctx, x, cmod, mod, cos, sin):
        return step.run(block, ctx, x, cmod, mod, (cos, sin))

    want = forward(*args[:4], *args[4])
    got = torch.compile(forward, backend = "eager", fullgraph = True)(*args[:4], *args[4])
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_a_streamed_block_gives_the_picture_of_a_resident_one(monkeypatch):
    """Without repointed rows Q / K / V are joined per call: same kernels, same bits, still one graph."""
    block, _ = _block(monkeypatch, step.LEVERS)
    args = _inputs()
    want = step.run(block, *args)
    del block.__dict__[step.REC_QKV]
    before = step.call_counts()
    got = step.run(block, *args)
    assert {k: v - before[k] for k, v in step.call_counts().items()} == dict.fromkeys(before, 1)
    assert all(torch.equal(a, b) for a, b in zip(got, want))

    def forward(ctx, x, cmod, mod, cos, sin):
        return step.run(block, ctx, x, cmod, mod, (cos, sin))

    traced = torch.compile(forward, backend = "eager", fullgraph = True)(*args[:4], *args[4])
    assert all(torch.equal(a, b) for a, b in zip(traced, want))


@pytest.mark.parametrize(
    "case",
    [
        "unmarked",
        "batch",
        "token_mod",
        "text_token_mod",
        "dtype",
        "hooked",
        "bias",
        "bf16_scale",
        "no_int8",
        "grad",
        "attn_hook",
        "ff_hook",
        "other_card",
        "merged_on_other_card",
    ],
)
def test_anything_else_keeps_todays_path(monkeypatch, case):
    from core.inference import diffusion_int8_gemm as gemm

    block, _ = _block(monkeypatch, step.LEVERS)
    ctx, x, cmod, mod, rope = _inputs()
    if case == "unmarked":
        del block.__dict__[step.REC]
    elif case == "batch":
        ctx, x = ctx.expand(2, -1, -1), x.expand(2, -1, -1)
    elif case == "token_mod":
        mod = mod.expand(-1, x.shape[1], -1)
    elif case == "text_token_mod":
        cmod = cmod.expand(-1, TXT, -1)
    elif case == "dtype":
        x = x.float()
    elif case == "hooked":
        monkeypatch.setattr(gemm, "_swapped_rec", lambda m: None)
    elif case == "bias":
        block.ff.linear_out.bias = torch.zeros(1)
    elif case == "bf16_scale":
        monkeypatch.setattr(gemm, "_swapped_rec", lambda m: ("v1", 256, True, m, True))
    elif case == "no_int8":
        block.attn.processor = _Proc(int8 = False)
    elif case == "grad":
        x = x.clone().requires_grad_()
    elif case == "attn_hook":
        block.attn._forward_hooks = {0: print}
    elif case == "ff_hook":
        block.ff._forward_pre_hooks = {0: print}
    elif case == "other_card":
        real = gemm._payload
        monkeypatch.setattr(gemm, "_payload", lambda k, w: tuple(t.to("meta") for t in real(k, w)))
    elif case == "merged_on_other_card":
        block.__dict__[step.REC_QKV] = tuple(t.to("meta") for t in block.__dict__[step.REC_QKV])
    assert step.run(block, ctx, x, cmod, mod, rope) is None


def test_flux3_forwards_ask_the_step_kernels_first(monkeypatch):
    from core.inference import diffusion_flux_convrot_fused as fused

    stock = lambda *a, **k: None  # noqa: E731
    seen = []

    def run(block, ctx, x, cmod, mod, rope):
        seen.append((ctx, x, cmod, mod, rope))
        return ctx, x

    monkeypatch.setattr(step, "run", run)
    owner = types.SimpleNamespace(**{step.REC: step.LEVERS})
    assert fused._make_f3_mode_forward(stock, None)(owner, "x", "mod", "rope") == "x"
    assert fused._make_f3_single_forward(stock, None)(owner, "x", "ctx", "mod", "cmod", "rope") == (
        "ctx",
        "x",
    )
    assert seen == [(None, "x", None, "mod", "rope"), ("ctx", "x", "cmod", "mod", "rope")]


class Flux3SingleTransformerBlock(torch.nn.Module):
    def __init__(
        self,
        heads = 24,
        eps = 1e-6,
    ):
        super().__init__()
        dim = heads * 128
        lin = lambda i, o: torch.nn.Linear(i, o, bias = False, device = "meta")  # noqa: E731
        self.norm = torch.nn.LayerNorm(dim, elementwise_affine = False, eps = eps)
        self.attn, self.ff = torch.nn.Module(), torch.nn.Module()
        self.attn.to_q, self.attn.to_k, self.attn.to_v = (lin(dim, dim) for _ in range(3))
        self.attn.to_out = torch.nn.ModuleList([lin(dim, dim)])
        self.attn.norm_q, self.attn.norm_k = (torch.nn.RMSNorm(128, eps = eps) for _ in range(2))
        self.attn.heads = heads
        self.ff.linear_in, self.ff.linear_out = lin(dim, 6 * dim), lin(3 * dim, dim)


class Flux3Transformer2DModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Flux3SingleTransformerBlock(**kwargs)])


@pytest.fixture()
def installable(card):
    from core.inference import diffusion_int8_fused as int8_fused
    from core.inference import diffusion_int8_gemm as gemm

    card.setattr(int8_fused, "resident_cuda_cards", lambda module: (0,))
    card.setattr(step, "_check", lambda *args: True)
    card.setattr(gemm, "_swapped_rec", lambda m: ("v2", 256, True, m.weight, True))
    card.setattr(gemm, "_payload", lambda kind, w: (w, w.new_empty(w.shape[0])))
    card.setattr(
        gemm,
        "merge_payloads",
        lambda linears, logger = None: (torch.zeros(1), torch.zeros(1), 3, True),
    )
    return card


def test_only_blocks_of_the_width_the_kernels_are_built_for_are_marked(installable):
    klein = Flux3Transformer2DModel()
    assert step.install(klein) == 1
    assert klein.blocks[0].__dict__[step.REC] == step.LEVERS
    for other in ({"heads": 48}, {"heads": 8}, {"eps": 1e-5}):
        model = Flux3Transformer2DModel(**other)
        assert step.install(model) == 0 and not step.installed(model)


def test_a_replica_builds_its_own_records(installable):
    from core.inference import diffusion_flux_convrot_fused as fused
    from core.inference.diffusion_multigpu import _copy_module

    source = Flux3Transformer2DModel()
    step.install(source)
    kept = source.blocks[0].__dict__[step.REC_QKV]
    replica = _copy_module(source, torch.device("meta"))
    assert step.installed(replica)
    assert replica.blocks[0].__dict__[step.REC_QKV][0] is not kept[0]
    assert source.blocks[0].__dict__[step.REC_QKV] is kept

    installable.setattr(step, "ARCH", {})
    replica = _copy_module(source, torch.device("meta"))
    assert not step.installed(replica)
    assert step.REC_QKV not in replica.blocks[0].__dict__
    assert fused.rebuild_replica(Flux3Transformer2DModel(), replica) == 0


def _stream(model, monkeypatch, device):
    """The hooks an 8 GB card gets: one offload group per block, weights on the host until the block runs."""
    pytest.importorskip("diffusers.hooks.group_offloading")
    from core.inference import diffusion_int8_fused as int8_fused
    from core.inference import rocm_bf16
    from diffusers.hooks import apply_group_offloading

    model.to_empty(device = "cpu")
    apply_group_offloading(
        model,
        onload_device = torch.device(device),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    monkeypatch.setattr(
        int8_fused, "resident_cuda_cards", lambda module: ()
    )  # a weight is on the host
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return model


def test_a_block_streamed_klein_gets_the_fused_kernels(installable):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_flux_convrot_fused as fused
    from core.inference import diffusion_int8_gemm as gemm
    from core.inference import rocm_bf16

    armed, repointed = [], []
    installable.setattr(cq, "_arm_producer", lambda index: armed.append(index) or True)
    installable.setattr(gemm, "merge_payloads", lambda *a, **k: repointed.append(a))
    model = _stream(Flux3Transformer2DModel(), installable, "cuda:0")
    assert fused._arm_cards(model) == [0] and armed == [0]
    record = model.blocks[0].__dict__
    assert record.get(step.REC) == step.LEVERS
    # the hooks move each weight on its own: nothing is repointed, no second copy stays on the card
    assert step.REC_QKV not in record and not repointed

    installable.setenv(step.ENV, "0")
    fused._arm_cards(model)
    assert not step.installed(model)
    installable.delenv(step.ENV)

    installable.setattr(rocm_bf16, "is_rocm_torch", lambda t: True)
    assert fused._arm_cards(model) == [] and not step.installed(model)


def test_a_denoiser_that_streams_to_no_nvidia_card_keeps_todays_path(installable):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_flux_convrot_fused as fused

    installable.setattr(cq, "_arm_producer", lambda index: pytest.fail("armed"))
    model = _stream(Flux3Transformer2DModel(), installable, "cpu")
    assert fused._arm_cards(model) == [] and not step.installed(model)


def test_a_streamed_flux2_keeps_todays_path(installable):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_flux_convrot_fused as fused

    installable.setattr(cq, "_arm_producer", lambda index: pytest.fail("armed"))
    flux2 = type("Flux2Transformer2DModel", (Flux3Transformer2DModel,), {})
    assert fused._arm_cards(_stream(flux2(), installable, "cuda:0")) == []


def test_a_producer_probe_without_room_is_no_verdict(monkeypatch):
    from core.inference import diffusion_convrot_quant as cq

    results = [torch.cuda.OutOfMemoryError("CUDA out of memory"), None]

    def layout(*args):
        error = results.pop(0)
        if error is not None:
            raise error
        return False

    monkeypatch.setattr(cq, "_PRODUCER_DEVICE", {})
    monkeypatch.setattr(cq, "_PRODUCER_VERDICT_OFF", set())
    monkeypatch.setattr(cq, "_H16_DEVICE", {7: True})
    monkeypatch.setattr(cq, "_producer_op", lambda: "op")
    monkeypatch.setattr(cq, "_producer_probe_inputs", lambda *args: (None, None, None))
    monkeypatch.setattr(cq, "producer_layout_ok", layout)
    assert cq._arm_producer(7) is False and 7 not in cq._PRODUCER_DEVICE  # asked again next time
    assert cq._arm_producer(7) is False and cq._PRODUCER_DEVICE[7] is False
