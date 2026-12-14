# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Blackwell sm_121 (DGX Spark GB10) VAE strip decode, folded upsample, and H3 audio VAE no-search coverage."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_vae_strips as strips  # noqa: E402
import core.inference.video_minimax_h3_vae as h3_vae  # noqa: E402


def test_sm121_admitted_to_strip_carry_and_fold_caps_with_kill_switches(monkeypatch):
    for env in (
        strips.STRIPS_ENV,
        strips.STRIP_UPSAMPLE_ENV,
        strips.KL_STRIPS_ENV,
        strips.UPSAMPLE_FOLD_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    strips._card_cap.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (12, 1))

    fake_cuda = torch.device("cuda", 0)
    assert (12, 1) in strips.CARRY_CAPS
    assert (12, 1) in strips._FOLD_CAPS
    assert strips.always_on(fake_cuda) is True
    assert strips.kl_always_on(fake_cuda) is True

    fake_x = types.SimpleNamespace(is_cuda = True, device = fake_cuda)
    monkeypatch.setattr(strips, "is_rocm_torch", lambda _t: False)
    assert strips._fold_on(fake_x) is True

    # Kill switches revert cleanly
    monkeypatch.setenv(strips.UPSAMPLE_FOLD_ENV, "0")
    assert strips._fold_on(fake_x) is False
    monkeypatch.setenv(strips.KL_STRIPS_ENV, "0")
    assert strips.kl_always_on(fake_cuda) is False
    monkeypatch.setenv(strips.STRIPS_ENV, "0")
    assert strips.strips_disabled() is True


def test_sm121_admitted_to_h3_audio_vae_no_search_with_kill_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_H3_AUDIO_VAE_NO_SEARCH", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (12, 1))

    assert (12, 1) in h3_vae._AUDIO_VAE_NO_SEARCH_CAPABILITIES
    assert h3_vae._audio_vae_search_gains_nothing() is True

    class _AudioVae:
        def decode(self, x):
            return torch.backends.cudnn.benchmark

        def encode(self, x):
            return torch.backends.cudnn.benchmark

    audio = _AudioVae()
    assert h3_vae.install_audio_vae_without_cudnn_benchmark(audio) is True

    # Kill switch restores benchmark search on sm_121
    monkeypatch.setenv("UNSLOTH_H3_AUDIO_VAE_NO_SEARCH", "0")
    assert h3_vae._audio_vae_search_gains_nothing() is False
    audio2 = _AudioVae()
    assert h3_vae.install_audio_vae_without_cudnn_benchmark(audio2) is False
