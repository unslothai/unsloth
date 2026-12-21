# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto's cached-spill MTP floor (0.3 resident share) was measured on CUDA (RTX 3060 12 GB). On ROCm, a Radeon AI
PRO R9700 held to 12 GB of free VRAM (share ~0.2, expert cache on) decoded Qwen4 UD-Q4_K_XL 12% / 26% / 10% faster
(d0 / chat / d16k) with MTP n_max 2 than with MTP off, so ROCm keeps the spilled MTP head down to a lower floor."""

import pytest

import core.inference.llama_cpp as lc


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (lc._ROCM_CACHED_SPILL_MTP_ENV, lc._QWEN4_CTX_POLICY_ENV):
        monkeypatch.delenv(name, raising = False)


def test_rocm_keeps_mtp_at_the_measured_share():
    assert not lc._spill_mtp_below_floor(0.2, cached = True, backend = "rocm")
    assert not lc._spill_mtp_below_floor(0.197, cached = True, backend = "rocm")


def test_cuda_and_vulkan_keep_their_floor():
    for backend in (None, "cuda", "vulkan", "unified"):
        assert lc._spill_mtp_below_floor(0.2, cached = True, backend = backend)
        assert not lc._spill_mtp_below_floor(0.316, cached = True, backend = backend)


def test_rocm_still_stands_down_below_its_floor():
    assert lc._QWEN4_ROCM_CACHED_SPILL_MTP_MIN_RESIDENT_SHARE == 0.15
    assert lc._spill_mtp_below_floor(0.1, cached = True, backend = "rocm")


def test_rocm_without_the_cache_is_unchanged():
    assert lc._spill_mtp_below_floor(
        0.15, cached = False, backend = "rocm"
    ) == lc._spill_mtp_below_floor(0.15, cached = False)


@pytest.mark.parametrize("value", ["off", "0", "false"])
def test_the_kill_switch_restores_the_cuda_floor(monkeypatch, value):
    monkeypatch.setenv(lc._ROCM_CACHED_SPILL_MTP_ENV, value)
    assert lc._spill_mtp_below_floor(0.2, cached = True, backend = "rocm")


def test_the_ctx_policy_switch_still_wins(monkeypatch):
    monkeypatch.setenv(lc._QWEN4_CTX_POLICY_ENV, "off")
    assert lc._spill_mtp_below_floor(0.2, cached = True, backend = "rocm") == lc._spill_mtp_below_floor(
        0.2, cached = True
    )
