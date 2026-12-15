# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Released bf16 MiniMax-H3 beside a streamed conditioner: the VAE term is the built VAEs, not the hub figure."""

import inspect

import pytest


def _family():
    from core.inference.video_families import detect_video_family
    return detect_video_family("MiniMaxAI/MiniMax-H3")


class _T:
    """A weight that only reports its payload (no allocation)."""

    is_meta = False

    def __init__(self, gb):
        self.payload = int(gb * 1e9)


class _Module:
    def __init__(self, gb):
        self._t = _T(gb)

    def parameters(self):
        return iter([self._t])

    def buffers(self):
        return iter(())


class _Pipe:
    def __init__(self, vae_gb, audio_gb):
        self.vae = None if vae_gb is None else _Module(vae_gb)
        self.audio_vae = None if audio_gb is None else _Module(audio_gb)


def _payload(monkeypatch):
    from core.inference import diffusion_prequant
    monkeypatch.setattr(diffusion_prequant, "tensor_payload_bytes", lambda t: t.payload)


def test_built_vaes_are_measured(monkeypatch):
    from core.inference import video as vid

    _payload(monkeypatch)
    gb = vid._h3_vae_device_gb(_Pipe(5.2, 0.61))
    assert gb == pytest.approx(5.81, abs = 1e-3)
    assert vid._h3_vae_device_gb(_Pipe(None, 0.61)) is None
    assert vid._h3_vae_device_gb(_Pipe(5.2, None)) is None
    assert vid._h3_vae_device_gb(None) is None


def _others(
    monkeypatch,
    *,
    te_streamed,
    pipe,
    rotating = True,
):
    import torch

    from core.inference import video as vid

    _payload(monkeypatch)
    fam = _family()
    return vid._h3_others_bytes(
        fam,
        fam.bf16_components_gb,
        te_scheme = None,
        dtype = torch.bfloat16,
        rotating = rotating,
        te_streamed = te_streamed,
        pipe = pipe,
    )


def test_streamed_tier_sizes_the_built_vaes(monkeypatch):
    fam = _family()
    table = _others(monkeypatch, te_streamed = True, pipe = None)
    measured = _others(monkeypatch, te_streamed = True, pipe = _Pipe(5.2, 0.61))
    assert table - measured == pytest.approx((fam.bf16_components_gb[2] - 5.81) * 1e9, abs = 1e6)


def test_measured_vaes_never_raise_the_estimate(monkeypatch):
    table = _others(monkeypatch, te_streamed = True, pipe = None)
    assert _others(monkeypatch, te_streamed = True, pipe = _Pipe(20.0, 1.0)) == table


def test_other_tiers_keep_the_table_figure(monkeypatch):
    pipe = _Pipe(5.2, 0.61)
    for rotating in (True, False):
        assert _others(monkeypatch, te_streamed = False, pipe = pipe, rotating = rotating) == _others(
            monkeypatch, te_streamed = False, pipe = None, rotating = rotating
        )


def _plan(monkeypatch, free_gb, pipe):
    import torch

    from core.inference import video as vid

    _payload(monkeypatch)
    fam = _family()
    kw = dict(
        denoiser = _Module(66.3), te_scheme = None, dtype = torch.bfloat16, rotating = True, pipe = pipe
    )
    rotating = vid._h3_dense_denoiser_resident_bytes(fam, **kw)
    streamed = vid._h3_dense_denoiser_resident_bytes(fam, te_streamed = True, **kw)
    return vid._h3_dense_pin_plan(rotating, streamed, int(free_gb * 1e9))


def test_a100_80_keeps_the_denoiser_resident_beside_a_streamed_conditioner(monkeypatch):
    # Colab A100-80 reads 84.6 GB free at load; the built VAEs are 5.2 GB (bf16) + 0.61 GB (fp32 audio).
    assert _plan(monkeypatch, 84.6, _Pipe(5.2, 0.61)) == "pin_stream_te"
    # The hub figure (11.1 GB) is what kept it in the whole-model rotation.
    assert _plan(monkeypatch, 84.6, None) is None
    # G4 and 47 GB cards are unchanged.
    assert _plan(monkeypatch, 101.4, _Pipe(5.2, 0.61)) == "pin_stream_te"
    assert _plan(monkeypatch, 47.0, _Pipe(5.2, 0.61)) is None


def test_request_floor_takes_the_measured_vaes():
    from core.inference import video_minimax_h3 as M

    kw = dict(transformer_pinned = True, text_encoder_streamed = True)
    default = M.estimate_h3_diffusers_vram_gb(864, 480, 124, **kw)
    assert default == M.estimate_h3_diffusers_vram_gb(864, 480, 124, vae_gb = None, **kw)
    measured = M.estimate_h3_diffusers_vram_gb(864, 480, 124, vae_gb = 4.61, **kw)
    assert default - measured == pytest.approx(M.H3_VAE_RESIDENT_GB - 4.61)
    # Never above the shipped floor, and never below the streamed conditioner's footprint.
    assert M.estimate_h3_diffusers_vram_gb(864, 480, 124, vae_gb = 30.0, **kw) == default
    from core.inference.video_minimax_h3_te import H3_TE_STREAMED_GB

    tiny = M.estimate_h3_diffusers_vram_gb(864, 480, 124, vae_gb = 0.1, **kw)
    assert default - tiny == pytest.approx(M.H3_VAE_RESIDENT_GB - H3_TE_STREAMED_GB)


def test_request_guard_passes_the_measured_vaes_for_the_dense_streamed_tier_only():
    from core.inference import video as vid

    src = inspect.getsource(vid.VideoBackend)
    start = src.index("required_vram_gb = estimate_h3_diffusers_vram_gb(")
    call = src[start : src.index(")\n", src.index("text_encoder_streamed = ", start))]
    assert "vae_gb = _h3_request_vae_gb(state)" in call
    helper = inspect.getsource(vid._h3_request_vae_gb)
    for cond in ("denoiser_pinned", "te_streamed", "transformer_quant", "denoiser_streamed"):
        assert cond in helper


def test_request_vae_gb_gate(monkeypatch):
    import types

    from core.inference import video as vid

    _payload(monkeypatch)
    pipe = _Pipe(4.0, 0.61)
    base = dict(
        pipe = pipe,
        denoiser_pinned = True,
        te_streamed = True,
        transformer_quant = None,
        denoiser_streamed = False,
    )
    assert vid._h3_request_vae_gb(types.SimpleNamespace(**base)) == pytest.approx(4.61, abs = 1e-3)
    for k, v in (
        ("denoiser_pinned", False),
        ("te_streamed", False),
        ("transformer_quant", "int8"),
        ("denoiser_streamed", True),
    ):
        assert vid._h3_request_vae_gb(types.SimpleNamespace(**{**base, k: v})) is None


def test_tier_admitted_only_by_the_built_vaes(monkeypatch):
    import torch

    from core.inference import video as vid

    _payload(monkeypatch)
    fam = _family()
    kw = dict(denoiser = _Module(66.3), te_scheme = None, dtype = torch.bfloat16)
    # A100-80: the table figure refuses this tier, the built VAEs admit it.
    assert vid._h3_built_vae_admitted(fam, free_bytes = int(84.6e9), **kw) is True
    # 96 GB (G4): the table figure already fits, so the tier is not new here.
    assert vid._h3_built_vae_admitted(fam, free_bytes = int(101.4e9), **kw) is False
    assert vid._h3_built_vae_admitted(fam, free_bytes = None, **kw) is False


def test_compile_default_off_where_only_the_built_vaes_admit_the_tier(monkeypatch):
    from core.inference import video as vid

    monkeypatch.delenv(vid.H3_DENSE_COMPILE_ENV, raising = False)
    assert vid._h3_dense_compile_held(default_held = True) is True
    assert vid._h3_dense_compile_held(default_held = False) is False
    assert vid._h3_dense_compile_held() is False
    monkeypatch.setenv(vid.H3_DENSE_COMPILE_ENV, "1")
    assert vid._h3_dense_compile_held(default_held = True) is False
    monkeypatch.setenv(vid.H3_DENSE_COMPILE_ENV, "0")
    assert vid._h3_dense_compile_held(default_held = False) is True


def test_dense_branch_holds_the_compile_by_default_on_the_newly_admitted_tier():
    from core.inference import video as vid

    src = inspect.getsource(vid.VideoBackend)
    start = src.index("pin_plan = _h3_dense_pin_plan(")
    end = src.index("video.h3_denoiser_placement: %.1f GB free is under", start)
    block = src[start:end]
    assert 'built_vae_admitted = pin_plan == "pin_stream_te" and _h3_built_vae_admitted(' in block
    assert "dense_compile_held = bool(denoiser_pinned) and _h3_dense_compile_held(\n" in block
    assert "default_held = built_vae_admitted" in block
