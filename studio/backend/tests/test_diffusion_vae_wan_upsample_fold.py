# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU tests for the Wan-lineage VAE upsample fold in diffusion_vae_fused._fast_wan_resample."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
from core.inference import diffusion_vae_fused as vf  # noqa: E402
from core.inference import diffusion_vae_strips as st  # noqa: E402


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(st.UPSAMPLE_FOLD_ENV, raising = False)
    st._FOLD_CACHE.clear()  # noqa: SLF001
    vf.ENGAGED.pop("upsample_fold", None)
    yield
    st._FOLD_CACHE.clear()  # noqa: SLF001


def _resample(
    kind: str,
    dim: int = 8,
    dtype = torch.float64,
):
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    if kind in ("qi21", "qi21_3d"):
        mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_qwenimage21")
        r = mod.QwenImage21Resample(dim, "upsample3d" if kind == "qi21_3d" else "upsample2d")
    elif kind == "qwen":
        mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_qwenimage")
        r = mod.QwenImageResample(dim, "upsample3d")
    else:
        mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_wan")
        r = mod.WanResample(dim, "upsample2d")
    del diffusers
    return r.to(dtype).eval()


def _no_triton(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the 2x Triton path ran")

    monkeypatch.setattr(vf, "up_nearest2x", boom)


@pytest.mark.parametrize("kind", ["qi21", "qi21_3d", "qwen", "wan"])
@pytest.mark.parametrize("frames", [1, 3])
def test_first_chunk_upsample_runs_the_fold(kind, frames, monkeypatch):
    r = _resample(kind)
    assert vf._wan_resample_ok(r)  # noqa: SLF001
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "1")
    _no_triton(monkeypatch)
    x = torch.randn(2, 8, frames, 5, 7, dtype = torch.float64)
    with torch.no_grad():
        want = r(x, feat_cache = [None], feat_idx = [0]) if kind != "wan" else r(x)
        cache = [None]
        got = (
            vf._fast_wan_resample(r)(x, feat_cache = cache, feat_idx = [0])
            if kind != "wan"
            # noqa: SLF001
            else (
                vf._fast_wan_resample(r)(x)  # noqa: SLF001
            )
        )
    assert got.shape == want.shape
    assert (got - want).abs().max().item() < 1e-6  # fp32-summed taps on fp64 data
    assert vf.ENGAGED.get("upsample_fold") == 1


def test_switch_off_keeps_the_2x_path(monkeypatch):
    r = _resample("qi21")
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "0")
    calls = []

    def fake_up(
        y,
        interleave,
        bias = None,
    ):
        calls.append(interleave)
        b, c, t, h, w = y.shape
        up = torch.nn.functional.interpolate(
            y.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), scale_factor = 2.0
        )
        return up, t

    monkeypatch.setattr(vf, "up_nearest2x", fake_up)
    x = torch.randn(1, 8, 1, 4, 4, dtype = torch.float64)
    with torch.no_grad():
        want = r(x)
        got = vf._fast_wan_resample(r)(x)  # noqa: SLF001
    assert calls == [False] and torch.allclose(got, want)
    assert "upsample_fold" not in vf.ENGAGED


def test_unmeasured_device_keeps_the_2x_path():
    """Unset switch: CPU is not a measured device, so the fold declines (returns None)."""
    r = _resample("qi21")
    x = torch.randn(1, 8, 1, 4, 4, dtype = torch.float64)
    with torch.no_grad():
        assert vf._wan_folded_upsample(r.resample[1], x) is None  # noqa: SLF001


def test_batched_frames_over_the_whole_map_limit_fold_frame_by_frame(monkeypatch):
    """Several frames above the whole-map limit fold one frame at a time (each strip folded) into one output."""
    r = _resample("qi21")
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "1")
    monkeypatch.setattr(st, "FOLD_FULL_MAX_ELEMS", 16)
    conv = r.resample[1]
    x = torch.randn(2, 8, 3, 4, 4, dtype = torch.float64)
    with torch.no_grad():
        got = vf._wan_folded_upsample(conv, x)  # noqa: SLF001
        frames = x.permute(0, 2, 1, 3, 4).reshape(6, 8, 4, 4)
        ref = conv(torch.nn.functional.interpolate(frames, scale_factor = 2.0))
    assert got.shape == ref.shape and got.is_contiguous(memory_format = torch.channels_last)
    assert (got - ref).abs().max().item() < 1e-6
    assert vf.ENGAGED.get("upsample_fold") == 1


def _torch_up_interleave(monkeypatch, calls = None):
    """CPU stand-in for the Triton ``up_nearest2x``: Wan's time_conv interleave, deferred bias rounded once, nearest 2x."""

    def up(
        y,
        interleave,
        bias = None,
    ):
        if calls is not None:
            calls.append(interleave)
        b, c2, t, h, w = y.shape
        if interleave:
            c = c2 // 2
            v = y.reshape(b, 2, c, t, h, w)
            if bias is not None:
                v = (v.float() + bias.float().view(1, 2, c, 1, 1, 1)).to(y.dtype)
            v = torch.stack((v[:, 0], v[:, 1]), 3).reshape(b, c, 2 * t, h, w)
        else:
            c, v = c2, y
        t_o = v.shape[2]
        frames = v.permute(0, 2, 1, 3, 4).reshape(b * t_o, c, h, w)
        return torch.nn.functional.interpolate(frames, scale_factor = 2.0), t_o

    monkeypatch.setattr(vf, "up_nearest2x", up)


def _tiny_wan_upsample3d(dtype = torch.float64):
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLWan(base_dim = 8, z_dim = 4, dim_mult = [1, 2, 2, 2], num_res_blocks = 1)
    rs = [m for m in vae.decoder.modules() if getattr(m, "mode", None) == "upsample3d"]
    assert rs
    with torch.no_grad():
        for r in (
            rs
        ):  # stock init zeroes most of time_conv; random weights exercise both interleaved halves
            r.time_conv.weight.normal_(0, 0.2)
            r.time_conv.bias.normal_()
    return [r.to(dtype).eval() for r in rs]


@pytest.mark.parametrize("bias_fold", ["0", "1"])
@pytest.mark.parametrize("frames", [1, 2])
def test_every_chunk_of_a_tiny_wan_vae_folds(bias_fold, frames, monkeypatch):
    """Chunk 0 and every later (time_conv interleaved) chunk run the fold; each matches stock and the 2x path."""
    monkeypatch.setenv(vf.BIAS_FOLD_ENV, bias_fold)
    for r in _tiny_wan_upsample3d():
        assert vf._wan_resample_ok(r)  # noqa: SLF001
        c = r.time_conv.in_channels
        chunks = [
            torch.randn(1, c, 1 if i == 0 else frames, 5, 7, dtype = torch.float64) for i in range(4)
        ]
        arms = {}
        for fold in ("0", "1"):
            monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, fold)
            calls = []
            _torch_up_interleave(monkeypatch, calls)
            fast = vf._fast_wan_resample(r)  # noqa: SLF001
            cache, outs, counts = [None], [], []
            with torch.no_grad():
                for x in chunks:
                    before = vf.ENGAGED.get("upsample_fold", 0)
                    outs.append(fast(x, feat_cache = cache, feat_idx = [0]))
                    counts.append(vf.ENGAGED.get("upsample_fold", 0) - before)
            arms[fold] = (outs, counts, calls)
        stock_cache, stock = [None], []
        with torch.no_grad():
            for x in chunks:
                stock.append(r(x, feat_cache = stock_cache, feat_idx = [0]))
        assert arms["0"][1] == [0, 0, 0, 0] and arms["0"][2] == [False, True, True, True]
        assert arms["1"][1] == [1, 1, 1, 1] and arms["1"][2] == []
        for got, two_x, want in zip(arms["1"][0], arms["0"][0], stock):
            assert got.shape == want.shape == two_x.shape
            assert (two_x - want).abs().max().item() < 1e-6
            assert (got - two_x).abs().max().item() < 1e-6  # the first chunk's fold tolerance


def test_interleaved_frames_match_the_2x_path_frames():
    """The low-resolution interleave (and its once-rounded bias) is exactly the 2x path's frame order and values."""
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        y = torch.randn(2, 6, 3, 4, 5).to(dtype).contiguous(memory_format = torch.channels_last_3d)
        bias = torch.randn(6).to(dtype)
        for b in (None, bias):
            got = vf._wan_interleave_frames(y, b)  # noqa: SLF001
            v = y.reshape(2, 2, 3, 3, 4, 5)
            if b is not None:
                v = (v.float() + b.float().view(1, 2, 3, 1, 1, 1)).to(dtype)
            want = torch.stack((v[:, 0], v[:, 1]), 3).reshape(2, 3, 6, 4, 5)
            want = want.permute(0, 2, 1, 3, 4).reshape(12, 3, 4, 5)
            assert torch.equal(got, want)
            assert got.is_contiguous(memory_format = torch.channels_last)


def test_qi21_upsample3d_later_chunk_stays_stock(monkeypatch):
    """Qwen-Image-2.1's one-frame time_conv refuses a feature cache: a later chunk runs (and raises) exactly as stock."""
    r = _resample("qi21_3d")
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "1")
    _no_triton(monkeypatch)
    x = torch.randn(1, 8, 1, 4, 4, dtype = torch.float64)
    fast = vf._fast_wan_resample(r)  # noqa: SLF001
    cache = [None]
    with torch.no_grad():
        fast(x, feat_cache = cache, feat_idx = [0])
        assert cache == ["Rep"]
        with pytest.raises(ValueError, match = "feature cache"):
            r(x, feat_cache = [torch.zeros(1, 8, 1, 4, 4, dtype = torch.float64)], feat_idx = [0])
        with pytest.raises(ValueError, match = "feature cache"):
            fast(x, feat_cache = [torch.zeros(1, 8, 1, 4, 4, dtype = torch.float64)], feat_idx = [0])


def _torch_up(monkeypatch):
    def up(
        y,
        interleave,
        bias = None,
    ):
        b, c, t, h, w = y.shape
        return torch.nn.functional.interpolate(
            y.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w), scale_factor = 2.0
        ), t

    monkeypatch.setattr(vf, "up_nearest2x", up)


def test_compiled_resample_does_not_guard_on_the_fold_cache(monkeypatch):
    """Under torch.compile the fold declines before its weak-key cache is read: one graph, not one per call."""
    from torch._dynamo.utils import counters

    r = _resample("qi21", dtype = torch.float32)
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "1")
    _torch_up(monkeypatch)
    for warm in (False, True):
        st._FOLD_CACHE.clear()  # noqa: SLF001
        torch._dynamo.reset()
        counters.clear()
        fast = vf._fast_wan_resample(r)  # noqa: SLF001
        with torch.no_grad():
            if warm:
                fast(torch.randn(1, 8, 1, 5, 7))
            fn = torch.compile(fast, backend = "eager", fullgraph = True, dynamic = True)
            for height in (5, 5, 7):
                fn(torch.randn(1, 8, 1, height, 7))
        assert counters["stats"]["unique_graphs"] == 1, warm
    torch._dynamo.reset()


def test_training_keeps_the_conv_weight_gradient(monkeypatch):
    r = _resample("qi21", dtype = torch.float32)
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "1")
    _torch_up(monkeypatch)
    x = torch.randn(1, 8, 1, 5, 7, requires_grad = True)
    r(x).square().mean().backward()
    want = r.resample[1].weight.grad.clone()
    r.zero_grad(set_to_none = True)
    vf._fast_wan_resample(r)(x).square().mean().backward()  # noqa: SLF001
    got = r.resample[1].weight.grad
    assert got is not None and torch.allclose(got, want, atol = 1e-5)
    assert "upsample_fold" not in vf.ENGAGED


def test_fp16_fold_overflow_keeps_the_2x_path(monkeypatch):
    """Four fp16 taps of 2e4 sum to 8e4 (inf in fp16) while the 2x conv stays finite: that conv is not folded."""
    r = _resample("qi21", dtype = torch.float16)
    monkeypatch.setenv(st.UPSAMPLE_FOLD_ENV, "1")
    _torch_up(monkeypatch)
    with torch.no_grad():
        r.resample[1].weight.fill_(20000)
        r.resample[1].bias.zero_()
        x = torch.full((1, 8, 1, 3, 3), 0.002, dtype = torch.float16)
        want = r(x)
        got = vf._fast_wan_resample(r)(x)  # noqa: SLF001
    assert bool(want.isfinite().all()) and bool(got.isfinite().all())
    assert torch.equal(got, want)
    assert "upsample_fold" not in vf.ENGAGED
    assert not st.fold_finite(r.resample[1])
