# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_rocm_tunableop as tunableop  # noqa: E402
from core.inference import diffusion_rocm_weight_pitch as wp  # noqa: E402
from core.inference import video_minimax_h3_vae as H  # noqa: E402

PITCH_ENV = getattr(H, "H3_VAE_ROCM_PITCH_ENV", "UNSLOTH_H3_VAE_ROCM_PITCH")
LEVER = getattr(H, "LEVER_ROCM_WEIGHT_PITCH", "rocm_weight_pitch")
_PLACE = getattr(H, "place_rocm_decoder_pitch", None)


def place(vae, speed_mode = "default"):
    n = _PLACE(vae, "cpu", speed_mode = speed_mode) if _PLACE is not None else 0
    vae.to("cpu")
    vae.to(torch.device("cpu"))
    return n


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
    monkeypatch.setattr(H.sys, "platform", "linux")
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


def test_load_places_the_decoder_linears_padded_on_gfx1151(gfx1151):
    torch.manual_seed(0)
    vae = AutoencoderKLMiniMaxH3()
    weights = [lin.weight.detach().clone() for lin in _linears(vae)]
    x = torch.randn(1, 3, 1024, dtype = torch.bfloat16)
    with torch.no_grad():
        ref = vae.decoder(x)
    vae2 = AutoencoderKLMiniMaxH3()
    vae2.load_state_dict(vae.state_dict())
    assert place(vae2) == 4
    for block in vae2.decoder.transformer_blocks:
        assert _padded(block.to_q) and _padded(block.ff)
        assert not _padded(block.small)
    assert not vae2.decoder._forward_pre_hooks
    got = H.apply_h3_vae_speedups(vae2, speed_mode = "default", consumer_gpu = True)
    assert LEVER in got
    for lin, w in zip(_linears(vae2), weights):
        assert torch.equal(lin.weight, w)
    with torch.no_grad():
        out = vae2.decoder(x)
    assert torch.equal(out, ref)


def test_decoder_already_on_the_card_is_not_re_stored(gfx1151):
    with torch.device("meta"):
        vae = AutoencoderKLMiniMaxH3()
    if _PLACE is not None:
        assert _PLACE(vae, "cpu", speed_mode = "default") == 0
    assert not any(_padded(lin) for lin in _linears(vae))
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)


@pytest.mark.parametrize(
    "env",
    [(PITCH_ENV, "0"), (wp.PITCH_ENV, "0"), (H.H3_VAE_FAST_ENV, "0")],
)
def test_kill_switches_keep_the_decoder_contiguous(gfx1151, monkeypatch, env):
    monkeypatch.setenv(*env)
    vae = AutoencoderKLMiniMaxH3()
    assert place(vae) == 0
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_speed_off_keeps_the_decoder_contiguous(gfx1151):
    vae = AutoencoderKLMiniMaxH3()
    assert place(vae, speed_mode = "off") == 0
    assert H.apply_h3_vae_speedups(vae, speed_mode = "off", consumer_gpu = True) == ()
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_not_on_cuda_or_on_other_archs(gfx1151, monkeypatch):
    monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: False)
    vae = AutoencoderKLMiniMaxH3()
    assert place(vae) == 0
    H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))

    monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: True)
    monkeypatch.setattr(wp, "_arch", lambda _d: "gfx1201")
    vae = AutoencoderKLMiniMaxH3()
    assert place(vae) == 0
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_windows_pads_the_decoder_too_and_the_switch_turns_it_off(gfx1151, monkeypatch):
    monkeypatch.setattr(H.sys, "platform", "win32")
    vae = AutoencoderKLMiniMaxH3()
    assert place(vae) == 4
    assert all(_padded(block.to_q) for block in vae.decoder.transformer_blocks)
    assert LEVER in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    assert vae.decoder._unsloth_padded_weights

    monkeypatch.setenv(PITCH_ENV, "0")
    vae = AutoencoderKLMiniMaxH3()
    assert place(vae) == 0
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    assert not any(_padded(lin) for lin in _linears(vae))


@pytest.mark.parametrize("platform, buffers", [("win32", 1), ("linux", 0)])
@pytest.mark.parametrize("can_pin", [True, False])
def test_windows_uploads_through_one_page_locked_buffer(
    gfx1151, monkeypatch, platform, buffers, can_pin
):
    monkeypatch.setattr(H.sys, "platform", platform)
    pinned, empty, to = [], torch.empty, torch.Tensor.to

    def fake_empty(
        *args,
        pin_memory = False,
        **kwargs,
    ):
        if pin_memory:
            pinned.append(args)
            if not can_pin:
                raise RuntimeError("Cannot access accelerator device")
        return empty(*args, **kwargs)

    vae = AutoencoderKLMiniMaxH3()
    block = vae.decoder.transformer_blocks[0]
    block.to_q, block.ff = block.ff, block.to_q  # the largest weight comes first
    want = [lin.weight.detach().clone() for lin in _linears(vae)]
    monkeypatch.setattr(torch, "empty", fake_empty)
    # an upload always copies; to("cpu") would hand the buffer itself out
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda x, *a, **k: x.clone() if a and str(a[0]) == "cpu" else to(x, *a, **k),
    )
    assert _PLACE(vae, "cpu", speed_mode = "default") == 4
    monkeypatch.undo()
    if can_pin:
        assert len(pinned) == buffers
    assert bool(pinned) == bool(buffers)
    assert all(torch.equal(lin.weight, w) for lin, w in zip(_linears(vae), want))


def test_image_vae_is_left_alone(gfx1151):
    vae = AutoencoderKLMiniMaxH3Image()
    assert place(vae) == 0
    assert LEVER not in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    _decode(vae)
    assert not any(_padded(lin) for lin in _linears(vae))


def test_this_suite_imports_its_own_tree():
    from pathlib import Path
    backend = Path(__file__).resolve().parents[1]
    assert Path(H.__file__).resolve().is_relative_to(backend), H.__file__


def _real_gfx1151() -> bool:
    try:
        return bool(
            torch.version.hip
            and torch.cuda.is_available()
            and wp.pitch(wp._arch(torch.device("cuda", 0))) > 0
        )
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _real_gfx1151(), reason = "needs a ROCm gfx11 device with the row pitch on")
def test_real_card_keeps_the_pitch_through_the_pipeline_move(monkeypatch, tmp_path):
    for name in (PITCH_ENV, H.H3_VAE_FAST_ENV, wp.PITCH_ENV, tunableop.TUNABLEOP_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(H, "cuda_fast_path_available", lambda vae = None: False)
    monkeypatch.setattr(tunableop, "is_active", lambda: False)
    monkeypatch.setattr(tunableop, "results_file", lambda arch: tmp_path / f"{arch}_none.csv")
    monkeypatch.setattr(H.sys, "platform", "linux")
    torch.manual_seed(0)
    ref_vae = AutoencoderKLMiniMaxH3().to("cuda")
    vae = AutoencoderKLMiniMaxH3()
    vae.load_state_dict(ref_vae.state_dict())
    assert H.place_rocm_decoder_pitch(vae, "cuda", speed_mode = "default") == 4
    vae.to("cuda")
    for block in vae.decoder.transformer_blocks:
        assert block.to_q.weight.is_cuda and _padded(block.to_q) and _padded(block.ff)
    assert LEVER in H.apply_h3_vae_speedups(vae, speed_mode = "default", consumer_gpu = True)
    x = torch.randn(1, 3, 1024, dtype = torch.bfloat16, device = "cuda")
    with torch.no_grad():
        torch.testing.assert_close(vae.decoder(x), ref_vae.decoder(x), rtol = 1e-2, atol = 1e-2)
