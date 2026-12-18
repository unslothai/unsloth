# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Z-Image on the MPS glue: the attention processor's q / k RMSNorm + complex RoPE run as one fused launch.

CPU only: the Metal kernel is replaced by an emulation that reads its buffers as the shader does."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
z = pytest.importorskip("diffusers.models.transformers.transformer_z_image")

from core.inference import diffusion_mps_glue as G  # noqa: E402

_STOCK_CALL = z.ZSingleStreamAttnProcessor.__dict__["__call__"]


def _view(t, size, stride):
    return torch.as_strided(t, size, stride, t.storage_offset())


class _EmulatedLib:
    """Stands in for ``compile_shader``: the rope kernel's indexing (row = (b * S + s) * H + h), fp32 math."""

    def __init__(self):
        self.calls = []
        for name in ("bf16", "f16", "f32"):
            setattr(self, "rope_" + name, self._rope)
            setattr(self, "ln_mod_" + name, self._unused)

    def _unused(self, *a, **k):
        raise AssertionError("Z-Image uses the rope kernel only")

    def _rope(self, x, ta, tb, w, out, p, epsp, *, threads, group_size):
        D, H, S, rows, xb, xs, xh, tas, tbs, mode, norm = p.tolist()
        self.calls.append(("rope", mode, norm, rows))
        assert mode == 1 and threads >= rows * 32 and group_size % 32 == 0
        B = rows // (S * H)
        xv = _view(x, (B, S, H, D), (xb, xs, xh, 1)).float()
        if norm:
            xv = xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim = True) + float(epsp[0]))
            if norm == 2:
                xv = xv * w.float()
        a, b = xv[..., 0::2], xv[..., 1::2]
        cs = _view(ta, (S, D // 2, 2), (tas, 2, 1))[None, :, None]
        c, s = cs[..., 0], cs[..., 1]
        out.copy_(torch.stack([a * c - b * s, a * s + b * c], -1).flatten(3).to(out.dtype))


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (G.MPS_GLUE_ENV, G.MPS_GLUE_ZIMAGE_ENV, "UNSLOTH_DIFFUSION_PATCH_MPS_GLUE"):
        monkeypatch.delenv(env, raising = False)
    G.uninstall()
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
    assert z.ZSingleStreamAttnProcessor.__dict__["__call__"] is _STOCK_CALL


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


def _zimage_pipe():
    return _Pipe(type("ZImageTransformer2DModel", (), {"__module__": z.__name__})())


def _block(dtype):
    torch.manual_seed(0)
    blk = z.ZImageTransformerBlock(0, 64, 2, 2, 1e-5, qk_norm = True, modulation = True)
    with torch.no_grad():  # non-trivial q / k norm weights, so a dropped weight is caught
        blk.attention.norm_q.weight.uniform_(0.5, 1.5)
        blk.attention.norm_k.weight.uniform_(0.5, 1.5)
    return blk.to(dtype).eval()


def _inputs(
    dtype,
    batch = 1,
    seq = 6,
    same_freqs = True,
):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(batch, seq, 64, generator = g).to(dtype)
    adaln = (torch.randn(batch, 64, generator = g) * 0.3).to(dtype)
    ang = torch.rand(1 if same_freqs else batch, seq, 16, generator = g) * 6.2831853
    freqs = torch.polar(torch.ones_like(ang), ang).expand(batch, -1, -1).contiguous()
    return x, adaln, freqs


def _run(block, inputs):
    x, adaln, freqs = inputs
    with torch.inference_mode():
        return block(x, None, freqs, adaln_input = adaln)


def test_installs_on_mps_and_restores(fake_metal):
    assert G.install_for_pipe(_zimage_pipe(), "mps", "default", None) == {"qk_norm_rope": True}
    assert G.status()["installed"] == ["zimage.processor"]
    assert getattr(z.ZSingleStreamAttnProcessor.__dict__["__call__"], "__unsloth_mps_glue__", False)
    G.uninstall()
    assert z.ZSingleStreamAttnProcessor.__dict__["__call__"] is _STOCK_CALL


def test_audited_source_matches_the_installed_diffusers():
    fn = z.ZSingleStreamAttnProcessor.__dict__["__call__"]
    assert G.source_digest(fn) in G._FINGERPRINTS["zimage.ZSingleStreamAttnProcessor.__call__"]


@pytest.mark.parametrize("env", [G.MPS_GLUE_ZIMAGE_ENV, G.MPS_GLUE_ENV])
def test_kill_switches(fake_metal, monkeypatch, env):
    monkeypatch.setenv(env, "0")
    assert G.install_for_pipe(_zimage_pipe(), "mps", "default", None) == {}
    assert z.ZSingleStreamAttnProcessor.__dict__["__call__"] is _STOCK_CALL


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "cpu", "speed_mode": "default"},
        {"device": "mps", "speed_mode": "off"},
    ],
)
def test_declines_off_and_non_mps(fake_metal, kwargs):
    assert G.install_for_pipe(_zimage_pipe(), kwargs["device"], kwargs["speed_mode"], None) == {}


def test_drifted_source_is_kept(fake_metal, monkeypatch):
    monkeypatch.setitem(
        G._FINGERPRINTS, "zimage.ZSingleStreamAttnProcessor.__call__", frozenset({"x"})
    )
    assert G.install_for_pipe(_zimage_pipe(), "mps", "default", None) == {"qk_norm_rope": False}
    assert z.ZSingleStreamAttnProcessor.__dict__["__call__"] is _STOCK_CALL


def test_cpu_tensors_bit_identical_when_installed(fake_metal):
    block = _block(torch.bfloat16)
    inputs = _inputs(torch.bfloat16)
    want = _run(block, inputs)
    G.install_for_pipe(_zimage_pipe(), "mps", "default", None)
    got = _run(block, inputs)
    assert torch.equal(got, want)
    assert fake_metal.calls == [] and sum(G.STATS.values()) == 0


@pytest.mark.parametrize("batch, same", [(1, True), (2, True), (2, False)])
def test_engaged_matches_stock_in_fp32(engaged, batch, same):
    block = _block(torch.float32)
    inputs = _inputs(torch.float32, batch = batch, same_freqs = same)
    want = _run(block, inputs)
    G.install_for_pipe(_zimage_pipe(), "mps", "default", None)
    got = _run(block, inputs)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)
    assert G.STATS["qk_norm_rope"] == 2 * batch and G.STATS["fallback"] == 0
    assert [c[:3] for c in engaged.calls] == [("rope", 1, 2)] * (2 * batch)


def test_engaged_bf16_close_to_stock(engaged):
    block = _block(torch.bfloat16)
    inputs = _inputs(torch.bfloat16)
    want = _run(block, inputs)
    G.install_for_pipe(_zimage_pipe(), "mps", "default", None)
    got = _run(block, inputs)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), want.float(), rtol = 0.05, atol = 0.05)
    assert G.STATS["qk_norm_rope"] == 2


def test_padding_mask_is_broadcast_like_stock(engaged):
    block = _block(torch.float32)
    x, adaln, freqs = _inputs(torch.float32, batch = 2)
    mask = torch.ones(2, 6, dtype = torch.bool)
    mask[1, 4:] = False
    with torch.inference_mode():
        want = block(x, mask, freqs, adaln_input = adaln)
        G.install_for_pipe(_zimage_pipe(), "mps", "default", None)
        got = block(x, mask, freqs, adaln_input = adaln)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)


def test_hooked_norm_runs_stock(engaged):
    block = _block(torch.float32)
    inputs = _inputs(torch.float32)
    want = _run(block, inputs)
    block.attention.norm_q.register_forward_hook(lambda m, a, o: o)
    G.install_for_pipe(_zimage_pipe(), "mps", "default", None)
    got = _run(block, inputs)
    torch.testing.assert_close(got, want, rtol = 0, atol = 0)
    assert engaged.calls == [] and G.STATS["qk_norm_rope"] == 0


def test_unsupported_table_falls_back_to_stock_math(engaged):
    block = _block(torch.float32)
    x, adaln, freqs = _inputs(torch.float32)
    freqs = freqs.to(torch.complex128).to(torch.complex64)[..., :16]
    strided = torch.zeros(1, 6, 32, dtype = torch.complex64)
    strided[..., ::2] = freqs  # stride 2 over D / 2: the kernel cannot read it
    freqs_bad = strided[..., ::2]
    with torch.inference_mode():
        want = block(x, None, freqs_bad.contiguous(), adaln_input = adaln)
        G.install_for_pipe(_zimage_pipe(), "mps", "default", None)
        got = block(x, None, freqs_bad, adaln_input = adaln)
    torch.testing.assert_close(got, want, rtol = 1e-6, atol = 1e-6)
    assert G.STATS["fallback"] == 1 and G.STATS["qk_norm_rope"] == 0


def test_dispatch_rerouted_after_install_is_used(engaged, monkeypatch):
    block = _block(torch.float32)
    G.install_for_pipe(_zimage_pipe(), "mps", "default", None)
    stock = z.dispatch_attention_fn
    seen = []

    def routed(*args, **kwargs):
        seen.append(1)
        return stock(*args, **kwargs)

    monkeypatch.setattr(z, "dispatch_attention_fn", routed)
    _run(block, _inputs(torch.float32))
    assert seen and G.STATS["qk_norm_rope"] == 2
