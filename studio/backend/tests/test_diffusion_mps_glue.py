# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for diffusion_mps_glue on CPU: install gates, stock fallbacks, and the engaged path via a kernel emulation."""

from __future__ import annotations

import re

import pytest

torch = pytest.importorskip("torch")

# torch 2.16 dropped the public torch.jit.trace.
_jit_trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
F = torch.nn.functional
f2 = pytest.importorskip("diffusers.models.transformers.transformer_flux2")
q21 = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")
try:
    from diffusers.models.transformers import transformer_flux3 as f3
except ImportError:
    f3 = None
needs_f3 = pytest.mark.skipif(f3 is None, reason = "diffusers without FLUX.3")
try:
    from diffusers.models.transformers import transformer_z_image as zi
except ImportError:
    zi = None

from core.inference import diffusion_mps_glue as G  # noqa: E402
from core.inference.diffusion_autoopt import patches as ap  # noqa: E402

_STOCK = {
    "rope": f2.apply_rotary_emb,
    "double": f2.Flux2TransformerBlock.__dict__["forward"],
    "single": f2.Flux2SingleTransformerBlock.__dict__["forward"],
    "prepare": q21._qwenimage21_prepare_qkv,
    "q21_block": q21.QwenImage21TransformerBlock.__dict__["forward"],
}
if f3 is not None:
    _STOCK.update(
        f3_proc = f3.Flux3AttnProcessor.__dict__["__call__"],
        f3_mode = f3.Flux3ModeTransformerBlock.__dict__["forward"],
        f3_single = f3.Flux3SingleTransformerBlock.__dict__["forward"],
        f3_rope = f3.apply_rotary_emb,
    )


def _assert_stock() -> None:
    assert f2.apply_rotary_emb is _STOCK["rope"]
    assert f2.Flux2TransformerBlock.__dict__["forward"] is _STOCK["double"]
    assert f2.Flux2SingleTransformerBlock.__dict__["forward"] is _STOCK["single"]
    assert q21._qwenimage21_prepare_qkv is _STOCK["prepare"]
    assert q21.QwenImage21TransformerBlock.__dict__["forward"] is _STOCK["q21_block"]
    if f3 is not None:
        assert f3.Flux3AttnProcessor.__dict__["__call__"] is _STOCK["f3_proc"]
        assert f3.Flux3ModeTransformerBlock.__dict__["forward"] is _STOCK["f3_mode"]
        assert f3.Flux3SingleTransformerBlock.__dict__["forward"] is _STOCK["f3_single"]
        assert f3.apply_rotary_emb is _STOCK["f3_rope"]


def _undo_reference_patch() -> None:
    """A FLUX.3 load in another test file of this process leaves its joint block forward on the class."""
    from core.inference import diffusion_cond_blocks as cb
    if f3 is not None and f3.Flux3SingleTransformerBlock in cb._PATCHED_SINGLE:
        cls = f3.Flux3SingleTransformerBlock
        cls.forward = cb._PATCHED_SINGLE.pop(cls)


def _view(t, size, stride):
    return torch.as_strided(t, size, stride, t.storage_offset())


class _EmulatedLib:
    """Stands in for ``compile_shader``: each kernel reads its buffers as the Metal code does (offset, strides)."""

    def __init__(self):
        self.calls = []
        for name in ("bf16", "f16", "f32"):
            setattr(self, "ln_mod_" + name, self._ln_mod)
            setattr(self, "rope_" + name, self._rope)

    def _ln_mod(self, x, scale, shift, out, p, epsp, *, threads, group_size):
        C, rows, N, xb, xn, sb, sn, hb, hn, has_shift = p.tolist()
        self.calls.append(("ln_mod", threads, group_size))
        assert threads == rows * group_size
        B = rows // N
        xv = _view(x, (B, N, C), (xb, xn, 1)).float()
        sv = _view(scale, (B, N, C), (sb, sn, 1)).float()
        y = (1 + sv) * F.layer_norm(xv, (C,), eps = float(epsp[0]))
        if has_shift:
            y = y + _view(shift, (B, N, C), (hb, hn, 1)).float()
        out.view(rows, C).copy_(y.reshape(rows, C).to(out.dtype))

    def _rope(self, x, ta, tb, w, out, p, epsp, *, threads, group_size):
        D, H, S, rows, xb, xs, xh, tas, tbs, mode, norm = p.tolist()
        self.calls.append(("rope", mode, norm))
        assert threads >= rows * 32 and group_size % 32 == 0
        B = rows // (S * H)
        xv = _view(x, (B, S, H, D), (xb, xs, xh, 1)).float()
        if norm:
            xv = xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim = True) + float(epsp[0]))
            if norm == 2:
                xv = xv * w.float()
        a, b = xv[..., 0::2], xv[..., 1::2]
        if mode == 0:
            cos = _view(ta, (S, D), (tas, 1))[None, :, None, :]
            sin = _view(tb, (S, D), (tbs, 1))[None, :, None, :]
            re = a * cos[..., 0::2] - b * sin[..., 0::2]
            im = b * cos[..., 1::2] + a * sin[..., 1::2]
        else:
            cs = _view(ta, (S, D // 2, 2), (tas, 2, 1))[None, :, None]
            c, s = cs[..., 0], cs[..., 1]
            re = a * c - b * s
            im = a * s + b * c
        out.copy_(torch.stack([re, im], -1).flatten(3).to(out.dtype))


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.MPS_GLUE_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PATCH_MPS_GLUE", raising = False)
    monkeypatch.delenv(G.MPS_GLUE_Q21_ENV, raising = False)
    monkeypatch.delenv(G.MPS_GLUE_FLUX3_ENV, raising = False)
    G.uninstall()
    _undo_reference_patch()
    G.reset_stats()
    saved_lib, saved_failed = list(G._LIB), list(G._FAILED)
    G._PARAMS.clear()
    G._AUDITED.clear()
    yield
    G.uninstall()
    G._LIB[:] = saved_lib
    G._FAILED[:] = saved_failed
    G._PARAMS.clear()
    G._AUDITED.clear()
    G.reset_stats()
    _assert_stock()


@pytest.fixture
def fake_metal(monkeypatch):
    monkeypatch.setattr(G, "metal_available", lambda: True)
    G._LIB[:] = [_EmulatedLib(), None, True]
    G._FAILED[0] = False
    return G._LIB[0]


@pytest.fixture
def engaged(fake_metal, monkeypatch):
    monkeypatch.setattr(G, "_is_mps", lambda t: True)
    return fake_metal


class _Pipe:
    def __init__(self, transformer):
        self.transformer = transformer


def _flux2_pipe():
    return _Pipe(type(G._FLUX2_CLASS, (), {"__module__": G._FLUX2_MODULE})())


def _q21_pipe():
    return _Pipe(type(G._Q21_CLASS, (), {"__module__": G._Q21_MODULE})())


def _flux2_blocks(dtype):
    torch.manual_seed(0)
    double = (
        f2.Flux2TransformerBlock(dim = 64, num_attention_heads = 2, attention_head_dim = 32)
        .to(dtype)
        .eval()
    )
    single = (
        f2.Flux2SingleTransformerBlock(dim = 64, num_attention_heads = 2, attention_head_dim = 32)
        .to(dtype)
        .eval()
    )
    return double, single


def _flux2_inputs(
    dtype,
    batch = 1,
    txt = 3,
    img = 5,
):
    g = torch.Generator().manual_seed(1)
    hs = torch.randn(batch, img, 64, generator = g).to(dtype)
    ehs = torch.randn(batch, txt, 64, generator = g).to(dtype)
    temb_img = (torch.randn(batch, 6 * 64, generator = g) * 0.3).to(dtype)
    temb_txt = (torch.randn(batch, 6 * 64, generator = g) * 0.3).to(dtype)
    temb_single = (torch.randn(batch, 3 * 64, generator = g) * 0.3).to(dtype)
    ids = torch.stack(
        [
            torch.zeros(txt + img),
            torch.zeros(txt + img),
            torch.arange(txt + img).float(),
            torch.zeros(txt + img),
        ],
        -1,
    )
    rope = f2.Flux2PosEmbed(theta = 2000, axes_dim = [8, 8, 8, 8])(ids)
    return hs, ehs, temb_img, temb_txt, temb_single, rope


def _run_flux2(double, single, inputs):
    hs, ehs, temb_img, temb_txt, temb_single, rope = inputs
    with torch.inference_mode():
        e, h = double(
            hidden_states = hs,
            encoder_hidden_states = ehs,
            temb_mod_img = temb_img,
            temb_mod_txt = temb_txt,
            image_rotary_emb = rope,
        )
        out = single(
            hidden_states = h,
            encoder_hidden_states = e,
            temb_mod = temb_single,
            image_rotary_emb = rope,
        )
    return e, h, out


def _q21_block(dtype):
    torch.manual_seed(0)
    return (
        q21.QwenImage21TransformerBlock(dim = 64, num_attention_heads = 2, attention_head_dim = 32)
        .to(dtype)
        .eval()
    )


def _q21_inputs(
    dtype,
    seq = 6,
    batch = 1,
):
    g = torch.Generator().manual_seed(2)
    hs = torch.randn(batch, seq, 64, generator = g).to(dtype)
    modulation = (torch.randn(batch, 4 * 64, generator = g) * 0.3).to(dtype)
    ang = torch.rand(seq, 16, generator = g) * 6.2831853
    freqs = torch.polar(torch.ones_like(ang), ang)
    return hs, modulation, freqs


def _run_q21(block, inputs, **kw):
    hs, modulation, freqs = inputs
    with torch.inference_mode():
        return block(hs, modulation, rotary_emb = freqs, **kw)


def test_metal_source_instantiates_every_kernel_the_host_calls():
    for kernel in ("ln_mod", "rope"):
        for suffix in ("bf16", "f16", "f32"):
            assert f'host_name("{kernel}_" #N)' in G.METAL_SRC
            assert re.search(rf"UNSLOTH_INST\(\w+, {suffix}\)", G.METAL_SRC)
    assert {G._suffix(d) for d in (torch.bfloat16, torch.float16, torch.float32)} == {
        "bf16",
        "f16",
        "f32",
    }
    assert G._suffix(torch.float64) is None


def test_audited_sources_match_the_installed_diffusers():
    for key in G._FINGERPRINTS:
        family, _, name = key.partition(".")
        obj = {"flux2": f2, "q21": q21, "flux3": f3, "zimage": zi}[family]
        if obj is None:
            continue
        for part in name.split("."):
            obj = obj.__dict__[part] if isinstance(obj, type) else getattr(obj, part)
        assert G.source_digest(obj) in G._FINGERPRINTS[key], key


@pytest.mark.parametrize(
    "pipe, parts",
    [
        (_flux2_pipe, {"rope": True, "adaln": True}),
        (_q21_pipe, {"adaln": True, "qk_norm_rope": True}),
    ],
)
def test_installs_on_mps_auto_and_restores(fake_metal, pipe, parts):
    got = G.install_for_pipe(
        pipe(), "mps", "off", None, explicit_off = False
    )  # Auto: speed "off" without explicit_off
    assert got == parts
    assert G.is_installed()
    assert G.install_for_pipe(pipe(), "mps", "off", None, explicit_off = False) == parts
    G.uninstall()
    _assert_stock()


@pytest.mark.parametrize("speed", ["eager", "default", "max"])
def test_installs_on_every_speed_tier(fake_metal, speed):
    assert G.install_for_pipe(_flux2_pipe(), "mps", speed, None)["rope"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "device": "mps",
            "speed_mode": "off",
            "explicit_off": True,
        },
        {
            "device": "mps",
            "speed_mode": "off",
        },  # explicit_off unset: speed off still counts as explicit
        {"device": "cuda", "speed_mode": "default", "explicit_off": False},
        {"device": "cpu", "speed_mode": "default", "explicit_off": False},
        {"device": None, "speed_mode": "default", "explicit_off": False},
    ],
)
def test_declines_off_and_non_mps(fake_metal, kwargs):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    assert G.is_installed()
    assert G.install_for_pipe(_flux2_pipe(), logger = None, **kwargs) == {}
    _assert_stock()


def test_declines_other_families(fake_metal):
    pipe = _Pipe(
        type(
            "FluxTransformer2DModel",
            (),
            {"__module__": "diffusers.models.transformers.transformer_flux"},
        )()
    )
    assert G.install_for_pipe(pipe, "mps", "default", None) == {}
    pipe = _Pipe(type(G._FLUX2_CLASS, (), {"__module__": "somewhere.else"})())
    assert G.install_for_pipe(pipe, "mps", "default", None) == {}
    _assert_stock()


def test_switching_family_restores_the_other(fake_metal):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    assert f2.apply_rotary_emb is _STOCK["rope"]
    assert f2.Flux2TransformerBlock.__dict__["forward"] is _STOCK["double"]
    assert q21._qwenimage21_prepare_qkv is not _STOCK["prepare"]


@pytest.mark.parametrize("value", [None, "", "1"])
def test_q21_is_on_by_default(fake_metal, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(G.MPS_GLUE_Q21_ENV, raising = False)
    else:
        monkeypatch.setenv(G.MPS_GLUE_Q21_ENV, value)
    assert G.install_for_pipe(_q21_pipe(), "mps", "default", None) == {
        "adaln": True,
        "qk_norm_rope": True,
    }


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_q21_kill_switch_keeps_flux2(fake_metal, monkeypatch, value):
    monkeypatch.setenv(G.MPS_GLUE_Q21_ENV, value)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    assert G.install_for_pipe(_q21_pipe(), "mps", "default", None) == {}
    _assert_stock()
    assert G.install_for_pipe(_flux2_pipe(), "mps", "default", None) == {
        "rope": True,
        "adaln": True,
    }


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_kill_switch(fake_metal, monkeypatch, value):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    monkeypatch.setenv(G.MPS_GLUE_ENV, value)
    assert G.install_for_pipe(_flux2_pipe(), "mps", "default", None) == {}
    _assert_stock()


def test_no_compile_shader_declines(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.delattr(torch.mps, "compile_shader", raising = False)
    assert not G.metal_available()
    assert G.install_for_pipe(_flux2_pipe(), "mps", "default", None) == {}
    _assert_stock()


def test_compile_failure_declines_and_is_reported(monkeypatch):
    monkeypatch.setattr(G, "metal_available", lambda: True)
    G._LIB[:] = [None, None, False]

    def boom(src):
        raise RuntimeError("no bfloat on this GPU")

    monkeypatch.setattr(torch.mps, "compile_shader", boom, raising = False)
    assert G.install_for_pipe(_flux2_pipe(), "mps", "default", None) == {}
    assert G.status()["kernels"] is False
    assert "no bfloat" in G.status()["reason"]
    _assert_stock()


def test_self_check_mismatch_declines(monkeypatch):
    monkeypatch.setattr(G, "metal_available", lambda: True)
    G._LIB[:] = [None, None, False]
    monkeypatch.setattr(torch.mps, "compile_shader", lambda src: _EmulatedLib(), raising = False)
    monkeypatch.setattr(G, "_self_check", lambda: "rope self-check mismatch")
    assert G.install_for_pipe(_q21_pipe(), "mps", "default", None) == {}
    assert G.status()["reason"] == "rope self-check mismatch"


def test_self_check_passes_on_the_emulation(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "to", _cpu_to(torch.Tensor.to))
    G._LIB[:] = [_EmulatedLib(), None, False]
    assert G._self_check() is None


def _cpu_to(orig):
    def to(self, *args, **kwargs):
        args = tuple("cpu" if a == "mps" else a for a in args)
        if kwargs.get("device") == "mps":
            kwargs["device"] = "cpu"
        return orig(self, *args, **kwargs)

    return to


def test_drifted_source_is_kept(fake_metal, monkeypatch):
    monkeypatch.setitem(G._FINGERPRINTS, "flux2.apply_rotary_emb", frozenset({"0" * 16}))
    monkeypatch.setitem(G._FINGERPRINTS, "flux2.Flux2SingleTransformerBlock.forward", frozenset())
    got = G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    assert got == {"rope": False, "adaln": True}
    assert f2.apply_rotary_emb is _STOCK["rope"]
    assert f2.Flux2SingleTransformerBlock.__dict__["forward"] is _STOCK["single"]
    assert f2.Flux2TransformerBlock.__dict__["forward"] is not _STOCK["double"]


def test_restore_leaves_a_later_layers_patch(fake_metal):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)

    def theirs(*a, **k):
        return None

    f2.apply_rotary_emb = theirs
    try:
        G.uninstall()
        assert f2.apply_rotary_emb is theirs
    finally:
        f2.apply_rotary_emb = _STOCK["rope"]


def test_registry_spec_gates_on_explicit_off(fake_metal):
    spec = {s.name: s for s in ap.specs()}["mps_glue"]
    assert spec.stage == ap.STAGE_LOAD and spec.group == ap.GROUP_FUSED_DIT and not spec.speed_only
    assert spec.env == G.MPS_GLUE_ENV

    def run(**kw):
        ctx = ap.PatchContext(pipe = _flux2_pipe(), device = "mps", **kw)
        return ap.install_stage(ap.STAGE_LOAD, ctx).get("mps_glue")

    assert run(speed_mode = "off", explicit_off = True) == {}
    _assert_stock()
    assert run(speed_mode = "off", explicit_off = False)["rope"]
    assert run(speed_mode = "default", explicit_off = False)["adaln"]
    ap.uninstall_group(ap.GROUP_FUSED_DIT)
    _assert_stock()


def test_registry_kill_switch(fake_metal, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PATCH_MPS_GLUE", "0")
    ctx = ap.PatchContext(
        pipe = _flux2_pipe(), device = "mps", speed_mode = "default", explicit_off = False
    )
    assert "mps_glue" not in ap.install_stage(ap.STAGE_LOAD, ctx)
    _assert_stock()


def test_status_field(fake_metal):
    from core.inference import diffusion

    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    st = diffusion._mps_glue_status()
    assert st["installed"] == ["q21.block", "q21.prepare"]
    assert set(st["counts"]) == {"adaln", "rope", "qk_norm_rope", "fallback"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flux2_cpu_tensors_bit_identical_when_installed(fake_metal, dtype):
    double, single = _flux2_blocks(dtype)
    inputs = _flux2_inputs(dtype)
    want = _run_flux2(double, single, inputs)
    assert G.install_for_pipe(_flux2_pipe(), "mps", "default", None) == {
        "rope": True,
        "adaln": True,
    }
    got = _run_flux2(double, single, inputs)
    for a, b in zip(want, got):
        assert torch.equal(a, b)
    assert G.STATS == {"adaln": 0, "rope": 0, "qk_norm_rope": 0, "fallback": 0}
    assert fake_metal.calls == []


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_q21_cpu_tensors_bit_identical_when_installed(fake_metal, dtype):
    block = _q21_block(dtype)
    inputs = _q21_inputs(dtype)
    want = _run_q21(block, inputs)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    assert torch.equal(_run_q21(block, inputs), want)
    assert sum(G.STATS.values()) == 0 and fake_metal.calls == []


@pytest.mark.parametrize("batch", [1, 2])
def test_flux2_engaged_matches_stock_in_fp32(engaged, batch):
    double, single = _flux2_blocks(torch.float32)
    inputs = _flux2_inputs(torch.float32, batch = batch)
    want = _run_flux2(double, single, inputs)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    got = _run_flux2(double, single, inputs)
    for a, b in zip(want, got):
        torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
    # 4 LN + modulate sites in the double block, 1 in the single; q and k RoPE in each attention
    assert G.STATS["adaln"] == 5 and G.STATS["rope"] == 4 and G.STATS["fallback"] == 0
    assert [c[0] for c in engaged.calls].count("ln_mod") == 5


def test_flux2_engaged_bf16_close_to_stock(engaged):
    double, single = _flux2_blocks(torch.bfloat16)
    inputs = _flux2_inputs(torch.bfloat16)
    want = _run_flux2(double, single, inputs)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    got = _run_flux2(double, single, inputs)
    for a, b in zip(want, got):
        assert b.dtype == torch.bfloat16 and b.shape == a.shape and b.is_contiguous()
        torch.testing.assert_close(b.float(), a.float(), rtol = 0.1, atol = 0.1)


def test_flux2_strided_query_is_read_in_place(engaged):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    g = torch.Generator().manual_seed(3)
    fused = torch.randn(2, 5, 3 * 64, generator = g)
    q = fused[..., 64:128].unflatten(-1, (2, 32))
    assert not q.is_contiguous() and q.storage_offset() == 64
    ids = torch.stack([torch.zeros(5), torch.zeros(5), torch.arange(5).float(), torch.zeros(5)], -1)
    rope = f2.Flux2PosEmbed(theta = 2000, axes_dim = [8, 8, 8, 8])(ids)
    with torch.inference_mode():
        got = f2.apply_rotary_emb(q, rope, sequence_dim = 1)
    want = _STOCK["rope"](q, rope, sequence_dim = 1)
    torch.testing.assert_close(got, want, rtol = 1e-6, atol = 1e-6)
    assert G.STATS["rope"] == 1


@pytest.mark.parametrize(
    "call",
    [
        lambda q, rope: f2.apply_rotary_emb(q, rope, sequence_dim = 2),
        lambda q, rope: f2.apply_rotary_emb(q, rope, use_real_unbind_dim = -2, sequence_dim = 1),
        lambda q, rope: f2.apply_rotary_emb(q, tuple(t.double() for t in rope), sequence_dim = 1),
        lambda q, rope: f2.apply_rotary_emb(q, tuple(t[:-1] for t in rope), sequence_dim = 1),
    ],
)
def test_flux2_rope_unsupported_layouts_run_stock(engaged, call):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    g = torch.Generator().manual_seed(4)
    q = torch.randn(1, 5, 2, 32, generator = g)
    ids = torch.stack([torch.zeros(5), torch.zeros(5), torch.arange(5).float(), torch.zeros(5)], -1)
    rope = f2.Flux2PosEmbed(theta = 2000, axes_dim = [8, 8, 8, 8])(ids)
    try:
        call(q, rope)
    except Exception:  # noqa: BLE001 - stock may reject the table itself
        pass
    assert G.STATS["rope"] == 0
    assert engaged.calls == []


@pytest.mark.parametrize("with_mask", [False, True])
def test_q21_engaged_matches_stock_in_fp32(engaged, with_mask):
    block = _q21_block(torch.float32)
    inputs = _q21_inputs(torch.float32, batch = 2 if not with_mask else 1)
    kw = {}
    if with_mask:
        # batch + 1 modulation rows: text tokens take the trailing row (per-token scale)
        hs, modulation, freqs = inputs
        inputs = (hs, torch.cat([modulation, modulation.flip(-1)], 0), freqs)
        kw["target_token_mask"] = torch.tensor([False, False, True, True, True, True])
    want = _run_q21(block, inputs, **kw)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    got = _run_q21(block, inputs, **kw)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)
    assert G.STATS["adaln"] == 2 and G.STATS["qk_norm_rope"] == 2 and G.STATS["fallback"] == 0
    assert ("rope", 1, 2) in engaged.calls


def test_q21_engaged_bf16_close_to_stock(engaged):
    block = _q21_block(torch.bfloat16)
    inputs = _q21_inputs(torch.bfloat16)
    want = _run_q21(block, inputs)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    got = _run_q21(block, inputs)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), want.float(), rtol = 0.1, atol = 0.1)


def test_q21_per_row_tables_run_stock(engaged):
    block = _q21_block(torch.float32)
    hs, modulation, freqs = _q21_inputs(torch.float32)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    with torch.inference_mode():
        with pytest.raises(Exception):  # noqa: B017 - stock rejects 3-D tables
            block(hs, modulation, rotary_emb = freqs[None])
    assert G.STATS["qk_norm_rope"] == 0 and G.STATS["fallback"] == 1


def test_q21_weight_cast_is_cached(engaged):
    block = _q21_block(torch.bfloat16)
    inputs = _q21_inputs(torch.bfloat16)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    _run_q21(block, inputs)
    first = block.attn.norm_q.__dict__["_unsloth_mps_glue_w32"][1]
    assert first.dtype == torch.float32
    _run_q21(block, inputs)
    assert block.attn.norm_q.__dict__["_unsloth_mps_glue_w32"][1] is first
    with torch.no_grad():
        block.attn.norm_q.weight.add_(1)  # in-place change bumps _version: re-cast
    _run_q21(block, inputs)
    assert block.attn.norm_q.__dict__["_unsloth_mps_glue_w32"][1] is not first


def test_q21_weight_cast_misses_a_recycled_address(engaged):
    import gc
    import weakref

    block = _q21_block(torch.bfloat16)
    inputs = _q21_inputs(torch.bfloat16)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    norm = block.attn.norm_q
    slot = bytearray(norm.weight.numel() * 2)

    def view():
        return torch.frombuffer(slot, dtype = torch.bfloat16)

    norm.weight.data = view()
    with torch.no_grad():
        norm.weight.fill_(1)
    _run_q21(block, inputs)
    ptr, version = norm.weight.data_ptr(), norm.weight._version
    previous = weakref.ref(norm.weight.untyped_storage())
    norm.weight.data = torch.zeros_like(norm.weight)
    gc.collect()
    assert previous() is None
    norm.weight.data = view()  # new storage at the old address, same version
    norm.weight.data.fill_(5)
    assert (norm.weight.data_ptr(), norm.weight._version) == (ptr, version)
    got = _run_q21(block, inputs)
    norm.__dict__.pop("_unsloth_mps_glue_w32")
    fresh = _run_q21(block, inputs)
    assert G.STATS["qk_norm_rope"] == 6
    for a, b in zip(got, fresh):
        assert torch.equal(a, b)


def _trace_inputs():
    block = _q21_block(torch.bfloat16)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    return block, _q21_inputs(torch.bfloat16)


def test_q21_declines_under_jit_trace(engaged):
    block, (hs, modulation, freqs) = _trace_inputs()
    block.requires_grad_(False)
    with torch.no_grad():
        block(hs, modulation, rotary_emb = freqs)
        assert G.STATS["qk_norm_rope"] == 2
        G.reset_stats()
        # a raw shader write is invisible to the tracer: the traced graph must hold the stock ops
        _jit_trace(lambda h, m: block(h, m, rotary_emb = freqs), (hs, modulation), check_trace = False)
    assert G.STATS["qk_norm_rope"] == 0 and G.STATS["adaln"] == 0


@pytest.mark.parametrize("how", ["fake", "function_mode", "dispatch_mode"])
def test_active_declines_fake_tensors_and_modes(engaged, how):
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode

    _trace_inputs()
    hs = torch.randn(2, 4, 64).to(torch.bfloat16)
    with torch.no_grad():
        assert G._active(hs) is True

        class _F(TorchFunctionMode):
            def __torch_function__(
                self,
                func,
                types,
                args = (),
                kwargs = None,
            ):
                return func(*args, **(kwargs or {}))

        class _D(TorchDispatchMode):
            def __torch_dispatch__(
                self,
                func,
                types,
                args = (),
                kwargs = None,
            ):
                return func(*args, **(kwargs or {}))

        if how == "fake":
            from torch._subclasses.fake_tensor import FakeTensorMode

            mode = FakeTensorMode()
            fake = mode.from_tensor(hs)
            assert G._active(fake) is False
            with mode:
                assert G._active(fake) is False
        elif how == "function_mode":
            with _F():
                assert G._active(hs) is False
        else:
            with _D():
                assert G._active(hs) is False
        assert G._active(hs) is True


def test_launch_failure_latches_to_stock(engaged):
    def boom(*a, **k):
        raise RuntimeError("command buffer error")

    engaged.ln_mod_f32 = engaged.rope_f32 = boom
    double, single = _flux2_blocks(torch.float32)
    inputs = _flux2_inputs(torch.float32)
    want = _run_flux2(double, single, inputs)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    got = _run_flux2(double, single, inputs)
    for a, b in zip(want, got):
        assert torch.equal(a, b)
    assert G._FAILED[0] and G.status()["reason"] == "launch failed"
    assert G.STATS["adaln"] == 0 and G.STATS["rope"] == 0


def test_grad_and_unsupported_dtype_run_stock(engaged):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    double, single = _flux2_blocks(torch.float64)
    _run_flux2(double, single, _flux2_inputs(torch.float64))
    assert engaged.calls == []
    double, single = _flux2_blocks(torch.float32)
    hs, ehs, ti, tt, ts, rope = _flux2_inputs(torch.float32)
    hs.requires_grad_(True)
    double(hs, ehs, ti, tt, image_rotary_emb = rope)
    assert engaged.calls == []


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_addcmul_arch_form_is_kept(fake_metal, monkeypatch, dtype):
    from core.inference import diffusion_arch_patches as arch

    double, single = _flux2_blocks(dtype)
    inputs = _flux2_inputs(dtype)
    f2.Flux2TransformerBlock.forward = arch._flux2_double_forward
    f2.Flux2SingleTransformerBlock.forward = arch._flux2_single_forward
    try:
        want = _run_flux2(double, single, inputs)
        G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
        fwd = f2.Flux2TransformerBlock.__dict__["forward"]
        assert fwd.__unsloth_mps_glue__ and fwd.__wrapped_original__ is arch._flux2_double_forward
        for a, b in zip(want, _run_flux2(double, single, inputs)):
            assert torch.equal(a, b)
        monkeypatch.setattr(G, "_is_mps", lambda t: True)
        got = _run_flux2(double, single, inputs)
        assert G.STATS["adaln"] == 5
        if dtype == torch.float32:
            for a, b in zip(want, got):
                torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
        G.uninstall()
        assert f2.Flux2TransformerBlock.__dict__["forward"] is arch._flux2_double_forward
        assert f2.Flux2SingleTransformerBlock.__dict__["forward"] is arch._flux2_single_forward
    finally:
        G.uninstall()
        f2.Flux2TransformerBlock.forward = _STOCK["double"]
        f2.Flux2SingleTransformerBlock.forward = _STOCK["single"]


def test_hot_path_audits_each_function_once(engaged, monkeypatch):
    block = _q21_block(torch.bfloat16)
    inputs = _q21_inputs(torch.bfloat16)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    calls = []
    real = G.source_digest
    monkeypatch.setattr(G, "source_digest", lambda fn: calls.append(fn) or real(fn))
    _run_q21(block, inputs)
    first = len(calls)
    assert first <= 2
    for _ in range(2):
        _run_q21(block, inputs)
    assert G.STATS["qk_norm_rope"] == 6
    assert len(calls) == first


def test_q21_bounded_math_processor_reaches_the_glue(engaged):
    from core.inference import diffusion_qwenimage21_math as qmath

    block = _q21_block(torch.float32)
    block.attn.set_processor(qmath._processor_class()())
    inputs = _q21_inputs(torch.float32)
    want = _run_q21(block, inputs)
    assert G.STATS["qk_norm_rope"] == 0
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    got = _run_q21(block, inputs)
    assert G.STATS["qk_norm_rope"] == 2
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)
    G.uninstall()
    G.reset_stats()
    assert torch.equal(_run_q21(block, inputs), want)
    assert G.STATS["qk_norm_rope"] == 0


def test_grad_enabled_never_engages(engaged):
    double, single = _flux2_blocks(torch.float32)
    hs, ehs, ti, tt, ts, rope = _flux2_inputs(torch.float32)
    ti.requires_grad_(True)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    e, h = double(hs, ehs, ti, tt, image_rotary_emb = rope)
    assert engaged.calls == [] and G.STATS["adaln"] == 0
    h.sum().backward()
    assert ti.grad is not None and ti.grad.abs().sum() > 0


def test_wrappers_inert_after_uninstall(engaged):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    kept = f2.apply_rotary_emb
    G.uninstall()
    hs, ehs, ti, tt, ts, rope = _flux2_inputs(torch.float32)
    q = torch.randn(1, 8, 2, 32)
    with torch.inference_mode():
        torch.testing.assert_close(
            kept(q, rope, sequence_dim = 1), _STOCK["rope"](q, rope, sequence_dim = 1)
        )
    assert engaged.calls == []


def test_q21_installs_over_the_eager_tier_rmsnorm(fake_metal, monkeypatch):
    from core.inference import diffusion_eager_patches as eager
    monkeypatch.setattr(q21.RMSNorm, "forward", eager._rmsnorm_forward)
    try:
        assert G.install_for_pipe(_q21_pipe(), "mps", "default", None)["qk_norm_rope"]
    finally:
        G.uninstall()


def test_unsupported_second_stream_dtype_falls_back_once(engaged):
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    ln = torch.nn.LayerNorm(8, elementwise_affine = False)
    assert (
        G._fused_ln_mod(
            ln,
            torch.randn(1, 3, 8, dtype = torch.float64),
            torch.zeros(1, 1, 8, dtype = torch.float64),
            None,
        )
        is None
    )
    assert not G._FAILED[0]


needs_mps = pytest.mark.skipif(
    not G.metal_available(), reason = "needs MPS with torch.mps.compile_shader"
)


def _real_metal():
    G._LIB[:] = [None, None, False]
    G._FAILED[0] = False
    lib = G._library()
    assert lib is not None, G._LIB[1]
    return lib


def _errors(want_fp32, stock, fused):
    w = want_fp32.float()
    return float((stock.float().cpu() - w).abs().max()), float(
        (fused.float().cpu() - w).abs().max()
    )


@needs_mps
def test_mps_kernels_compile_and_self_check():
    _real_metal()
    assert G._self_check() is None


@needs_mps
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mps_flux2_blocks_track_fp32(dtype):
    _real_metal()
    double, single = _flux2_blocks(torch.float32)
    inputs = _flux2_inputs(torch.float32, batch = 2)
    ref = _run_flux2(double, single, inputs)
    double, single = double.to("mps", dtype), single.to("mps", dtype)
    mps_inputs = tuple(
        tuple(t.to("mps") for t in x) if isinstance(x, tuple) else x.to("mps", dtype)
        for x in inputs
    )
    stock = _run_flux2(double, single, mps_inputs)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    fused = _run_flux2(double, single, mps_inputs)
    assert G.STATS["adaln"] == 5 and G.STATS["rope"] == 4 and G.STATS["fallback"] == 0
    for r, s, f in zip(ref, stock, fused):
        assert f.dtype == dtype and f.device.type == "mps"
        e_stock, e_fused = _errors(r, s, f)
        assert e_fused <= max(1.5 * e_stock, 1e-4), (dtype, e_stock, e_fused)


@needs_mps
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mps_q21_block_tracks_fp32(dtype):
    _real_metal()
    block = _q21_block(torch.float32)
    hs, modulation, freqs = _q21_inputs(torch.float32, batch = 2)
    with torch.inference_mode():
        ref = block(hs, modulation, rotary_emb = freqs)
    block = block.to("mps", dtype)
    args = (hs.to("mps", dtype), modulation.to("mps", dtype))
    with torch.inference_mode():
        stock = block(*args, rotary_emb = freqs.to("mps"))
        G.install_for_pipe(_q21_pipe(), "mps", "default", None)
        fused = block(*args, rotary_emb = freqs.to("mps"))
    assert G.STATS["adaln"] == 2 and G.STATS["qk_norm_rope"] == 2 and G.STATS["fallback"] == 0
    e_stock, e_fused = _errors(ref, stock, fused)
    assert e_fused <= max(1.5 * e_stock, 1e-4), (dtype, e_stock, e_fused)


@needs_mps
def test_mps_strided_rope_matches_stock():
    _real_metal()
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    g = torch.Generator().manual_seed(5)
    fused_proj = torch.randn(2, 7, 3 * 128, generator = g).to("mps", torch.bfloat16)
    q = fused_proj[..., 128:256].unflatten(-1, (4, 32))
    ids = torch.stack([torch.zeros(7), torch.zeros(7), torch.arange(7).float(), torch.zeros(7)], -1)
    rope = tuple(t.to("mps") for t in f2.Flux2PosEmbed(theta = 2000, axes_dim = [8, 8, 8, 8])(ids))
    with torch.inference_mode():
        got = f2.apply_rotary_emb(q, rope, sequence_dim = 1)
        want = _STOCK["rope"](q, rope, sequence_dim = 1)
    assert G.STATS["rope"] == 1
    # one rounding of the same fp32 math: at most one bf16 ulp apart
    torch.testing.assert_close(got.float().cpu(), want.float().cpu(), rtol = 8e-3, atol = 8e-3)


def test_installers_import_the_modules_the_pipe_check_names():
    """_install_flux2 / _install_q21 import by written-out name (risky-loader lint); keep them on the constants' modules."""
    import ast
    import inspect

    for fn, module in (
        (G._install_flux2, G._FLUX2_MODULE),
        (G._install_q21, G._Q21_MODULE),
        (G._install_flux3, G._FLUX3_MODULE),
    ):
        imports = [
            f"{node.module}.{alias.name}"
            for node in ast.walk(ast.parse(inspect.getsource(fn)))
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        ]
        assert module in imports, (fn.__name__, imports)


def test_q21_hooked_norm_runs_stock(engaged):
    block = _q21_block(torch.float32)
    inputs = _q21_inputs(torch.float32)
    seen = []
    block.attn.norm_q.register_forward_hook(
        lambda m, a, out: seen.append(1) or torch.zeros_like(out)
    )
    want = _run_q21(block, inputs)
    seen.clear()
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    got = _run_q21(block, inputs)
    assert seen and torch.equal(got, want)
    assert G.STATS["qk_norm_rope"] == 0 and G.STATS["fallback"] == 1


def test_q21_k_only_hook_launches_nothing(engaged):
    block = _q21_block(torch.float32)
    inputs = _q21_inputs(torch.float32)
    block.attn.norm_k.register_forward_hook(lambda m, a, out: torch.zeros_like(out))
    want = _run_q21(block, inputs)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    assert torch.equal(_run_q21(block, inputs), want)
    assert G.STATS["qk_norm_rope"] == 0 and G.STATS["fallback"] == 1


def test_flux2_hooked_layer_norm_runs_stock(engaged):
    double, single = _flux2_blocks(torch.float32)
    inputs = _flux2_inputs(torch.float32)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    _run_flux2(double, single, inputs)
    unhooked = G.STATS["adaln"]
    G.reset_stats()
    calls = []
    double.norm1.register_forward_pre_hook(lambda m, a: calls.append(1))
    _run_flux2(double, single, inputs)
    assert calls == [1] and G.STATS["adaln"] == unhooked - 1


def test_q21_conjugated_table_matches_stock(engaged):
    block = _q21_block(torch.float32)
    hs, modulation, freqs = _q21_inputs(torch.float32)
    inputs = (hs, modulation, freqs.conj())
    want = _run_q21(block, inputs)
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    got = _run_q21(block, inputs)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)
    assert G.STATS["qk_norm_rope"] == 2


def test_autocast_runs_stock(engaged, monkeypatch):
    G.install_for_pipe(_q21_pipe(), "mps", "default", None)
    real = torch.is_autocast_enabled
    monkeypatch.setattr(
        torch, "is_autocast_enabled", lambda *a: True if a == ("mps",) else real(*a)
    )
    _run_q21(_q21_block(torch.float32), _q21_inputs(torch.float32))
    assert engaged.calls == [] and G.STATS["qk_norm_rope"] == 0


def _flux3_pipe():
    return _Pipe(type(G._FLUX3_CLASS, (), {"__module__": G._FLUX3_MODULE})())


def _flux3_blocks(dtype):
    torch.manual_seed(0)
    blocks = []
    for cls in (f3.Flux3ModeTransformerBlock, f3.Flux3SingleTransformerBlock):
        block = cls(dim = 64, num_attention_heads = 2, attention_head_dim = 32).to(dtype).eval()
        for norm in (block.attn.norm_q, block.attn.norm_k):
            norm.float()
            with torch.no_grad():
                norm.weight.copy_(1 + 0.2 * torch.randn(32))
        blocks.append(block)
    return tuple(blocks)


def _flux3_inputs(
    dtype,
    batch = 1,
    txt = 3,
    img = 5,
    compact = False,
):
    g = torch.Generator().manual_seed(1)
    hs = torch.randn(batch, img, 64, generator = g).to(dtype)
    ehs = torch.randn(batch, txt, 64, generator = g).to(dtype)
    rows_img, rows_txt = (1, 1) if compact else (img, txt)
    mod_img = (torch.randn(batch, rows_img, 3 * 64, generator = g) * 0.3).to(dtype)
    mod_txt = (torch.randn(batch, rows_txt, 3 * 64, generator = g) * 0.3).to(dtype)
    ids = torch.stack(
        [
            torch.zeros(txt + img),
            torch.arange(txt + img).float() % 3,
            torch.arange(txt + img).float(),
            torch.zeros(txt + img),
        ],
        -1,
    )
    pos = f3.Flux3PosEmbed(theta = 2000, axes_dim = [8, 8, 8, 8])
    return hs, ehs, mod_img, mod_txt, pos(ids[txt:]), pos(ids)


def _run_flux3(mode, single, inputs):
    hs, ehs, mod_img, mod_txt, img_rope, joint_rope = inputs
    with torch.inference_mode():
        h = mode(hs, mod_img, img_rope)
        e, h = single(
            hidden_states = h,
            encoder_hidden_states = ehs,
            temb_mod = mod_img,
            temb_mod_context = mod_txt,
            image_rotary_emb = joint_rope,
        )
    return h, e


@needs_f3
def test_flux3_installs_on_mps_auto_and_restores(fake_metal):
    parts = {"adaln": True, "qk_norm_rope": True}
    assert G.install_for_pipe(_flux3_pipe(), "mps", "off", None, explicit_off = False) == parts
    assert sorted(G.status()["installed"]) == ["flux3.mode", "flux3.processor", "flux3.single"]
    kept = f3.Flux3SingleTransformerBlock.__dict__["forward"]
    assert G.install_for_pipe(_flux3_pipe(), "mps", "default", None) == parts
    assert f3.Flux3SingleTransformerBlock.__dict__["forward"] is kept
    assert kept.__wrapped_original__ is _STOCK["f3_single"]
    G.uninstall()
    _assert_stock()
    G.uninstall()
    _assert_stock()


@needs_f3
@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "mps", "speed_mode": "off", "explicit_off": True},
        {"device": "cuda", "speed_mode": "default", "explicit_off": False},
        {"device": "cpu", "speed_mode": "default", "explicit_off": False},
        {"device": None, "speed_mode": "default", "explicit_off": False},
    ],
)
def test_flux3_declines_off_and_non_mps(fake_metal, kwargs):
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    assert G.is_installed()
    assert G.install_for_pipe(_flux3_pipe(), logger = None, **kwargs) == {}
    _assert_stock()


@needs_f3
@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_flux3_kill_switch_keeps_flux2(fake_metal, monkeypatch, value):
    monkeypatch.setenv(G.MPS_GLUE_FLUX3_ENV, value)
    assert G.install_for_pipe(_flux3_pipe(), "mps", "default", None) == {}
    _assert_stock()
    assert G.install_for_pipe(_flux2_pipe(), "mps", "default", None)["adaln"]


@needs_f3
def test_flux3_switching_family_restores_it(fake_metal):
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    assert f3.Flux3AttnProcessor.__dict__["__call__"] is _STOCK["f3_proc"]
    assert f3.Flux3SingleTransformerBlock.__dict__["forward"] is _STOCK["f3_single"]
    assert f2.apply_rotary_emb is not _STOCK["rope"]


@needs_f3
def test_flux3_drifted_source_is_kept(fake_metal, monkeypatch):
    for key in [k for k in G._FINGERPRINTS if k.startswith("flux3.")]:
        monkeypatch.setitem(G._FINGERPRINTS, key, frozenset({"0000000000000000"}))
    assert G.install_for_pipe(_flux3_pipe(), "mps", "default", None) == {
        "adaln": False,
        "qk_norm_rope": False,
    }
    _assert_stock()


@needs_f3
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flux3_cpu_tensors_bit_identical_when_installed(fake_metal, dtype):
    mode, single = _flux3_blocks(dtype)
    inputs = _flux3_inputs(dtype)
    want = _run_flux3(mode, single, inputs)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    got = _run_flux3(mode, single, inputs)
    for a, b in zip(want, got):
        assert torch.equal(a, b)
    assert sum(G.STATS.values()) == 0 and fake_metal.calls == []


@needs_f3
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("compact", [False, True])
def test_flux3_engaged_matches_stock_in_fp32(engaged, batch, compact):
    mode, single = _flux3_blocks(torch.float32)
    inputs = _flux3_inputs(torch.float32, batch = batch, compact = compact)
    want = _run_flux3(mode, single, inputs)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    got = _run_flux3(mode, single, inputs)
    for a, b in zip(want, got):
        torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
    assert G.STATS == {"adaln": 3, "rope": 0, "qk_norm_rope": 4, "fallback": 0}
    assert [c for c in engaged.calls if c[0] == "rope"] == [("rope", 0, 2)] * 4


@needs_f3
@pytest.mark.parametrize("kernel", ["ln_mod_f32", "rope_f32"])
@pytest.mark.parametrize(
    "exc",
    [
        torch.OutOfMemoryError("MPS backend out of memory"),
        RuntimeError("MPS backend out of memory (MPS allocated: 30 GB)"),
    ],
    ids = ["torch_oom", "mps_oom_text"],
)
def test_flux3_launch_oom_propagates_without_latching(engaged, kernel, exc):
    def oom(*a, **k):
        raise exc

    setattr(engaged, kernel, oom)
    mode, single = _flux3_blocks(torch.float32)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    with pytest.raises(type(exc)):
        _run_flux3(mode, single, _flux3_inputs(torch.float32))
    assert not G._FAILED[0] and G.STATS["fallback"] == 0


def test_flux2_launch_oom_still_runs_stock_for_that_call(engaged):
    def oom(*a, **k):
        raise torch.OutOfMemoryError("MPS backend out of memory")

    engaged.ln_mod_f32 = engaged.rope_f32 = oom
    double, single = _flux2_blocks(torch.float32)
    inputs = _flux2_inputs(torch.float32)
    want = _run_flux2(double, single, inputs)
    G.install_for_pipe(_flux2_pipe(), "mps", "default", None)
    got = _run_flux2(double, single, inputs)
    for x, y in zip(want, got):
        assert torch.equal(x, y)
    assert not G._FAILED[0] and G.STATS["fallback"] > 0


@needs_f3
def test_flux3_key_launch_failure_frees_the_fused_query(engaged, monkeypatch):
    import weakref

    real = engaged.rope_f32
    seen = {"n": 0, "q": None}

    def q_then_fail(x, ta, tb, w, out, *a, **k):
        seen["n"] += 1
        if seen["n"] == 2:
            raise RuntimeError("command buffer error")
        real(x, ta, tb, w, out, *a, **k)
        seen["q"] = weakref.ref(out)

    engaged.rope_f32 = q_then_fail
    stock_dispatch = f3.dispatch_attention_fn
    live = []

    def dispatch(*a, **k):
        live.append(seen["q"] is not None and seen["q"]() is not None)
        return stock_dispatch(*a, **k)

    monkeypatch.setattr(f3, "dispatch_attention_fn", dispatch)
    mode, single = _flux3_blocks(torch.float32)
    inputs = _flux3_inputs(torch.float32)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    _run_flux3(mode, single, inputs)
    assert seen["n"] == 2 and G._FAILED[0]
    assert live and live[0] is False


def _ref_glue_bf16(mode, single, inputs):
    import copy

    m32, s32 = (copy.deepcopy(b).float() for b in (mode, single))
    hs, ehs, mod_img, mod_txt, img_rope, joint_rope = inputs
    return _run_flux3(
        m32,
        s32,
        (hs.float(), ehs.float(), mod_img.float(), mod_txt.float(), img_rope, joint_rope),
    )


@needs_f3
@pytest.mark.parametrize("compact", [False, True])
def test_flux3_engaged_bf16_tracks_fp32_no_worse_than_stock(engaged, compact):
    mode, single = _flux3_blocks(torch.bfloat16)
    inputs = _flux3_inputs(torch.bfloat16, batch = 2, txt = 4, img = 9, compact = compact)
    ref = _ref_glue_bf16(mode, single, inputs)
    stock = _run_flux3(mode, single, inputs)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    fused = _run_flux3(mode, single, inputs)
    assert G.STATS["fallback"] == 0 and G.STATS["qk_norm_rope"] == 4
    for r, s, f in zip(ref, stock, fused):
        assert f.dtype == torch.bfloat16 and f.shape == r.shape
        e_stock = float((s.float() - r).abs().mean())
        e_fused = float((f.float() - r).abs().mean())
        assert e_fused <= 1.1 * e_stock + 1e-4, (e_stock, e_fused)


@needs_f3
def test_flux3_qk_prologue_is_one_rounding_of_the_fp32_chain(engaged):
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    torch.manual_seed(4)
    attn = f3.Flux3Attention(query_dim = 64, heads = 2, dim_head = 32).to(torch.bfloat16).eval()
    for norm in (attn.norm_q, attn.norm_k):
        norm.float()
    ids = torch.stack([torch.zeros(6), torch.zeros(6), torch.arange(6).float(), torch.zeros(6)], -1)
    rope = f3.Flux3PosEmbed(theta = 2000, axes_dim = [8, 8, 8, 8])(ids)
    x = torch.randn(2, 6, 64).to(torch.bfloat16)
    seen = {}

    def grab(q, k, v, **kw):
        seen.setdefault("qk", []).append((q, k))
        return v

    import unittest.mock as mock

    with mock.patch.object(f3, "dispatch_attention_fn", grab), torch.inference_mode():
        G.uninstall()
        attn(x, image_rotary_emb = rope)
        G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
        attn(x, image_rotary_emb = rope)
    (qs, ks), (qf, kf) = seen["qk"]
    for s, f in ((qs, qf), (ks, kf)):
        assert f.dtype == s.dtype == torch.bfloat16
        ulp = torch.finfo(torch.bfloat16).eps * s.float().abs().clamp_min(2.0**-6)
        assert bool(((f.float() - s.float()).abs() <= ulp * 1.01).all())
    assert G.STATS["qk_norm_rope"] == 2


@needs_f3
def test_flux3_strided_fused_qkv_is_read_in_place(engaged):
    mode, single = _flux3_blocks(torch.float32)
    attn = mode.attn
    with torch.no_grad():
        w = torch.cat([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight])
    inputs = _flux3_inputs(torch.float32)
    want = _run_flux3(mode, single, inputs)
    attn.to_qkv = torch.nn.Linear(64, 192, bias = False)
    with torch.no_grad():
        attn.to_qkv.weight.copy_(w)
    attn.fused_projections = True
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    got = _run_flux3(mode, single, inputs)
    for a, b in zip(want, got):
        torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
    assert G.STATS["qk_norm_rope"] == 4 and G.STATS["fallback"] == 0


@needs_f3
def test_flux3_replaced_rope_or_hooked_norm_runs_stock(engaged, monkeypatch):
    mode, single = _flux3_blocks(torch.float32)
    inputs = _flux3_inputs(torch.float32)
    want = _run_flux3(mode, single, inputs)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    calls = []

    def other_rope(*a, **kw):
        calls.append(1)
        return _STOCK["f3_rope"](*a, **kw)

    monkeypatch.setattr(f3, "apply_rotary_emb", other_rope)
    got = _run_flux3(mode, single, inputs)
    assert calls and G.STATS["qk_norm_rope"] == 0 and G.STATS["fallback"] == 2
    for a, b in zip(want, got):
        torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
    monkeypatch.setattr(f3, "apply_rotary_emb", _STOCK["f3_rope"])
    G.reset_stats()
    mode.attn.norm_k.register_forward_hook(lambda m, a, out: out)
    _run_flux3(mode, single, inputs)
    assert G.STATS["fallback"] == 1 and G.STATS["qk_norm_rope"] == 3


@needs_f3
def test_flux3_grad_enabled_runs_stock(engaged):
    mode, single = _flux3_blocks(torch.float32)
    hs, ehs, mod_img, mod_txt, img_rope, joint_rope = _flux3_inputs(torch.float32)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    with torch.enable_grad():
        mode(hs, mod_img, img_rope)
    assert sum(G.STATS.values()) == 0 and engaged.calls == []


@needs_f3
def test_flux3_installs_over_the_span_forward(engaged):
    from core.inference import diffusion_cond_blocks as cb

    cls = f3.Flux3SingleTransformerBlock
    saved = dict(cb._PATCHED_SINGLE)
    try:
        assert cb.patch_single_class(cls) is None
        span_forward = cls.__dict__["forward"]
        assert span_forward is cb._flux3_span_single_forward
        mode, single = _flux3_blocks(torch.float32)
        inputs = _flux3_inputs(torch.float32, compact = True)
        want = _run_flux3(mode, single, inputs)
        hs, ehs, mod_img, mod_txt, _, joint_rope = inputs
        n_cond = 2
        cond_mod = torch.randn(1, 1, 192) * 0.3
        span_len = hs.new_empty((n_cond, 0))
        with torch.inference_mode():
            want_span = single(
                hs,
                ehs,
                mod_img,
                mod_txt,
                joint_rope,
                unsloth_cond_mod = cond_mod,
                unsloth_cond_span = span_len,
            )
        assert G.install_for_pipe(_flux3_pipe(), "mps", "default", None)["adaln"]
        assert cls.__dict__["forward"].__wrapped_original__ is span_forward
        got = _run_flux3(mode, single, inputs)
        for a, b in zip(want, got):
            torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
        assert G.STATS["adaln"] == 3
        G.reset_stats()
        with torch.inference_mode():
            got_span = single(
                hs,
                ehs,
                mod_img,
                mod_txt,
                joint_rope,
                unsloth_cond_mod = cond_mod,
                unsloth_cond_span = span_len,
            )
        for a, b in zip(want_span, got_span):
            torch.testing.assert_close(b, a, rtol = 1e-5, atol = 1e-5)
        assert G.STATS["adaln"] == 0
        G.uninstall()
        assert cls.__dict__["forward"] is span_forward
    finally:
        G.uninstall()
        cb._PATCHED_SINGLE.clear()
        cb._PATCHED_SINGLE.update(saved)
        cls.forward = _STOCK["f3_single"]


@needs_mps
@needs_f3
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("compact", [False, True])
def test_mps_flux3_blocks_track_fp32(dtype, compact):
    _real_metal()
    mode, single = _flux3_blocks(torch.float32)
    inputs = _flux3_inputs(torch.float32, batch = 2, txt = 7, img = 33, compact = compact)
    ref = _run_flux3(mode, single, inputs)
    mode, single = _flux3_blocks(dtype)
    mode, single = mode.to("mps"), single.to("mps")
    mps_inputs = tuple(
        tuple(t.to("mps") for t in x) if isinstance(x, tuple) else x.to("mps", dtype)
        for x in inputs
    )
    stock = _run_flux3(mode, single, mps_inputs)
    G.install_for_pipe(_flux3_pipe(), "mps", "default", None)
    fused = _run_flux3(mode, single, mps_inputs)
    assert G.STATS == {"adaln": 3, "rope": 0, "qk_norm_rope": 4, "fallback": 0}
    for r, s, f in zip(ref, stock, fused):
        assert f.dtype == dtype and f.device.type == "mps"
        e_stock, e_fused = _errors(r, s, f)
        assert e_fused <= max(1.5 * e_stock, 1e-4), (dtype, e_stock, e_fused)
