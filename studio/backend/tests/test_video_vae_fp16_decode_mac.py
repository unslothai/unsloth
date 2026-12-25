# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Macs decode Wan clips in fp16, as NVIDIA cards do; the decoder's attention stays in fp32 there."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn.functional as F

diffusers = pytest.importorskip("diffusers")
from core.inference import diffusion_speed as ds
from core.inference import video_vae_seamfree_tiles as seamfree
from core.inference.video_families import _FAMILIES

from .test_video_backend import VideoBackend, fake_runtime  # noqa: F401

F16, F32 = torch.float16, torch.float32
WAN_5B = next(f for f in _FAMILIES if f.name == "wan2.2-ti2v-5b")
LTX_25 = next(f for f in _FAMILIES if f.name == "ltx-2.5")


def _target(device = "mps"):
    return types.SimpleNamespace(
        device = device, backend = device, dtype = torch.bfloat16, ordinal = None,
        supports_default_torch_compile = False,
    )  # fmt: skip


def _pipe():
    with torch.random.fork_rng(devices = []):
        torch.manual_seed(0)
        vae = diffusers.AutoencoderKLWan(
            base_dim = 8, z_dim = 4, dim_mult = [1, 2], num_res_blocks = 1, temperal_downsample = [True]
        ).eval()  # fmt: skip
    return types.SimpleNamespace(vae = vae, transformer = types.SimpleNamespace())


def _speed(
    pipe,
    family = WAN_5B,
    mode = "default",
    target = None,
):
    return ds.apply_speed_optims(
        pipe, target or _target(), is_gguf = True, family = family, speed_mode = mode
    )["vae_fp16_decode"]


def _decode(pipe, size = 8):
    z = torch.randn(1, 4, 2, size, size, generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        return pipe.vae.decode(z.to(next(pipe.vae.parameters()).device), return_dict = False)[0]


def _attention(vae):
    return vae.decoder.mid_block.attentions[0]


def test_a_mac_decodes_wan_in_fp16_close_to_fp32():
    want = _decode(_pipe())
    pipe = _pipe()
    assert _speed(pipe) is True
    kept = {id(p) for p in _attention(pipe.vae).parameters()}
    assert kept and {p.dtype for p in pipe.vae.decoder.parameters() if id(p) not in kept} == {F16}
    assert {p.dtype for p in pipe.vae.encoder.parameters()} == {F32} and pipe.vae.dtype is F32
    got = _decode(pipe)
    assert got.dtype is F16
    torch.testing.assert_close(got.float(), want, rtol = 0, atol = 4e-3)


def test_the_attention_keeps_its_fp32_weights_and_scores(monkeypatch):
    pipe = _pipe()
    before = {k: v.clone() for k, v in _attention(pipe.vae).state_dict().items()}
    assert _speed(pipe) is True
    after = _attention(pipe.vae).state_dict()
    assert all(v.dtype is F32 and torch.equal(v, before[k]) for k, v in after.items())
    seen, sdpa = [], F.scaled_dot_product_attention
    monkeypatch.setattr(
        F,
        "scaled_dot_product_attention",
        lambda q, *a, **k: seen.append(q.dtype) or sdpa(q, *a, **k),
    )
    _decode(pipe)
    assert seen and set(seen) == {F32}


def test_a_decode_that_overflows_is_repeated_in_fp32(monkeypatch):
    freed = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: freed.append(True))
    want = _decode(_pipe())
    pipe = _pipe()
    assert _speed(pipe) is True
    pipe.vae.decoder.conv_in.register_forward_hook(
        lambda m, a, out: out * float("inf") if out.dtype is F16 else out
    )
    for _ in range(2):
        got = _decode(pipe)
        assert got.dtype is F32
        torch.testing.assert_close(got, want, rtol = 0, atol = 4e-3)
    assert freed == [True]  # once, before the repeat; the second clip starts in fp32


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason = "needs Metal")
def test_on_metal_through_a_move_and_the_repeat():
    want = _decode(_pipe(), 16)
    pipe = _pipe()
    pipe.vae.to("mps")
    assert _speed(pipe) is True
    first = _decode(pipe, 16)
    assert first.device.type == "mps" and first.dtype is F16
    torch.testing.assert_close(first.float().cpu(), want, rtol = 0, atol = 1e-2)
    pipe.vae.to("cpu")
    pipe.vae.to("mps")
    assert _speed(pipe) is True  # the second expert of a dual-DiT load
    assert {p.dtype for p in _attention(pipe.vae).parameters()} == {F32}
    torch.testing.assert_close(_decode(pipe, 16).float().cpu(), want, rtol = 0, atol = 1e-2)

    pipe.vae.decoder.conv_in.register_forward_hook(
        lambda m, a, out: out * float("inf") if out.dtype is F16 else out
    )
    for _ in range(2):
        got = _decode(pipe, 16)
        assert got.dtype is F32
        torch.testing.assert_close(got.cpu(), want, rtol = 0, atol = 1e-2)


@pytest.mark.parametrize("fp16", [True, False])
def test_the_untiled_decode_asks_for_half_the_memory(monkeypatch, fp16):
    """1280x704, 121 frames: a 96 GB Mac has about 51 GiB of its 72 GiB left beside the model."""
    if not fp16:
        monkeypatch.setenv(ds.VIDEO_VAE_HALF_ENV, "0")
    pipe = _pipe()
    vae = pipe.vae
    assert _speed(pipe) is fp16
    seamfree.install(vae)
    vae.enable_tiling(tile_sample_min_height = 8, tile_sample_min_width = 8)
    monkeypatch.setattr(seamfree, "_device_type", lambda z: "mps")
    monkeypatch.setattr(seamfree, "_ratio", lambda _vae: 16)
    monkeypatch.setattr(seamfree, "_mps_free_bytes", lambda: 51 * 2**30)
    monkeypatch.setattr(seamfree, "_mps_margin", lambda: seamfree._MPS_MARGIN_TORCH_214)
    fits, answer = seamfree._mps_untiled_fits, []

    def clip(vae, z):
        answer.append(fits(vae, z.new_empty(()).expand(1, 48, 31, 44, 80)))
        return True

    monkeypatch.setattr(seamfree, "_mps_untiled_fits", clip)
    _decode(pipe)
    assert answer == [fp16]


@pytest.mark.parametrize(
    "family, device, env",
    [(WAN_5B, "mps", "0"), (LTX_25, "mps", None), (WAN_5B, "cpu", None), (WAN_5B, "xpu", None)],
    ids = ["switched off", "LTX-2.5 is 16-bit already", "CPU", "Intel"],
)
def test_nothing_else_changes(monkeypatch, family, device, env):
    if env is not None:
        monkeypatch.setenv(ds.VIDEO_VAE_HALF_ENV, env)
    pipe = _pipe()
    assert _speed(pipe, family, target = _target(device)) is False
    assert {p.dtype for p in pipe.vae.parameters()} == {F32} and "decode" not in vars(pipe.vae)


@pytest.fixture
def real():
    return _pipe()  # built before ``fake_runtime`` swaps torch and diffusers


@pytest.mark.parametrize("speed_mode, on", [(None, True), ("off", False)])
def test_a_gguf_load_on_a_mac_reaches_it(real, fake_runtime, monkeypatch, tmp_path, speed_mode, on):  # noqa: F811
    from core.inference import video

    monkeypatch.setattr(video, "apply_memory_plan", lambda *a, **k: ("none", False))

    def on_a_mac(_fake_pipe, _cpu_target, **kwargs):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "torch", torch)
            patch.setitem(sys.modules, "diffusers", diffusers)
            return ds.apply_speed_optims(real, _target(), **kwargs)

    monkeypatch.setattr(video, "apply_speed_optims", on_a_mac)
    (tmp_path / "Wan2.2-TI2V-5B-Q4_K_M.gguf").write_bytes(b"weights")
    status = VideoBackend().load_pipeline(
        str(tmp_path),
        gguf_filename = "Wan2.2-TI2V-5B-Q4_K_M.gguf",
        base_repo = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        family_override = "wan2.2-ti2v-5b",
        speed_mode = speed_mode,
    )
    assert status["loaded"] is True
    assert ("vae_fp16_decode" in status["speed_optims"]) is on
    assert next(real.vae.decoder.conv_in.parameters()).dtype is (F16 if on else F32)
