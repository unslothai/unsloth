# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video VAE on ROCm gfx1151: the ViT decoder's 16-bit Linears take the denoiser's K + 64 row pitch at load,
before any decode (CPU tensors stand in for the card, no GPU)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_rocm_tunableop as tunableop  # noqa: E402
from core.inference import diffusion_rocm_weight_pitch as wp  # noqa: E402
from core.inference import video_minimax_h3_vae as H  # noqa: E402

# getattr: the same file runs (and fails on the strides, not on import) against a tree without the lever
PITCH_ENV = getattr(H, "H3_VAE_ROCM_PITCH_ENV", "UNSLOTH_H3_VAE_ROCM_PITCH")
LEVER = getattr(H, "LEVER_ROCM_WEIGHT_PITCH", "rocm_weight_pitch")


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(1024, 1024, dtype = torch.bfloat16)
        self.ff = torch.nn.Linear(4096, 1024, dtype = torch.bfloat16)
        self.small = torch.nn.Linear(64, 1024, dtype = torch.bfloat16)  # K under MIN_IN_FEATURES

    def forward(self, x):
        return self.to_q(x)


class _Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_Block(), _Block()])

    def forward(self, x):
        for block in self.transformer_blocks:
            x = block(x)
        return x


class AutoencoderKLMiniMaxH3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = _Decoder()


class AutoencoderKLMiniMaxH3Image(AutoencoderKLMiniMaxH3):
    pass


@pytest.fixture
def gfx1151(monkeypatch, tmp_path):
    for name in (PITCH_ENV, H.H3_VAE_FAST_ENV, wp.PITCH_ENV, tunableop.TUNABLEOP_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: True)
    monkeypatch.setattr(H, "cuda_fast_path_available", lambda vae = None: False)
    monkeypatch.setattr(wp, "_DEVICE_TYPES", ("cpu",))
    monkeypatch.setattr(wp, "_arch", lambda _d: "gfx1151")
    monkeypatch.setattr(tunableop, "is_active", lambda: False)
    monkeypatch.setattr(tunableop, "results_file", lambda arch: tmp_path / f"{arch}_none.csv")


def _padded(lin) -> bool:
    return lin.weight.stride() == (lin.weight.shape[1] + 64, 1)


def _linears(vae):
    return [m for b in vae.decoder.transformer_blocks for m in (b.to_q, b.ff, b.small)]


def _decode(vae):
    with torch.no_grad():
        return vae.decoder(torch.randn(1, 3, 1024, dtype = torch.bfloat16))


def test_load_pads_the_decoder_linears_on_gfx1151(gfx1151):
    torch.manual_seed(0)
    vae = AutoencoderKLMiniMaxH3()
    weights = [lin.weight.detach().clone() for lin in _linears(vae)]
    x = torch.randn(1, 3, 1024, dtype = torch.bfloat16)
    with torch.no_grad():
        ref = vae.decoder(x)  # before the lever: contiguous weights
    vae2 = AutoencoderKLMiniMaxH3()
    vae2.load_state_dict(vae.state_dict())
    got = H.apply_h3_vae_speedups(vae2, speed_mode = "default", consumer_gpu = True)
    # padded by the load itself: no decode has run, so no activation shares the allocator with the swap
    for block in vae2.decoder.transformer_blocks:
        assert _padded(block.to_q) and _padded(block.ff)
        assert not _padded(block.small)
    assert LEVER in got
    assert not vae2.decoder._forward_pre_hooks  # nothing left to run on the first decode
    for lin, w in zip(_linears(vae2), weights):
        assert torch.equal(lin.weight, w)
    with torch.no_grad():
        out = vae2.decoder(x)
    assert torch.equal(out, ref)


def test_decoder_off_the_card_stays_contiguous(gfx1151, monkeypatch):
    # offload rotation: the weights are on the CPU at load, and a later move would drop the pitch anyway
    monkeypatch.setattr(wp, "_DEVICE_TYPES", ("cuda",))
    vae = AutoencoderKLMiniMaxH3()
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


@pytest.mark.parametrize(
    "env",
    [(PITCH_ENV, "0"), (wp.PITCH_ENV, "0"), (H.H3_VAE_FAST_ENV, "0")],
)
def test_kill_switches_keep_the_decoder_contiguous(gfx1151, monkeypatch, env):
    monkeypatch.setenv(*env)
    vae = AutoencoderKLMiniMaxH3()
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_speed_off_keeps_the_decoder_contiguous(gfx1151):
    vae = AutoencoderKLMiniMaxH3()
    assert H.apply_h3_vae_speedups(vae, speed_mode = "off", consumer_gpu = True) == ()
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_not_on_cuda_or_on_other_archs(gfx1151, monkeypatch):
    monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: False)
    vae = AutoencoderKLMiniMaxH3()
    H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))

    monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: True)
    monkeypatch.setattr(wp, "_arch", lambda _d: "gfx1201")
    vae = AutoencoderKLMiniMaxH3()
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_image_vae_is_left_alone(gfx1151):
    vae = AutoencoderKLMiniMaxH3Image()
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_this_suite_imports_its_own_tree():
    from pathlib import Path
    backend = Path(__file__).resolve().parents[1]
    assert Path(H.__file__).resolve().is_relative_to(backend), H.__file__
