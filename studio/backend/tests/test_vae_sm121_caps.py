# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Blackwell sm_121 (RTX Spark / GB10) VAE strip decode and folded upsample coverage."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_vae_strips as strips  # noqa: E402


@pytest.fixture(autouse = True)
def _fresh_card_cap():
    # _card_cap is a process-wide lru_cache keyed by ordinal: keep the mocked sm_121 out of later tests.
    strips._card_cap.cache_clear()
    yield
    strips._card_cap.cache_clear()


def test_sm121_admitted_to_strip_carry_and_fold_caps_with_kill_switches(monkeypatch):
    for env in (
        strips.STRIPS_ENV,
        strips.STRIP_UPSAMPLE_ENV,
        strips.KL_STRIPS_ENV,
        strips.UPSAMPLE_FOLD_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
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
