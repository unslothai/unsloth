# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Radeon AI PRO R9700: Auto takes int8 for Krea-2 where bf16 would stream, and an int8 picked by hand for
FLUX.3 Klein reads the hosted file."""

from __future__ import annotations

import pytest

from core.inference import diffusion as D
from core.inference import diffusion_rocm_hosted_int8 as RH
from core.inference import diffusion_transformer_quant as tq

from .test_diffusion_rocm_small_gfx1201_klein import (
    ARGS,
    KLEIN,
    R9700_MIB,
    RX9070_MIB,
    _card,
    _fam,
    _target,
)

KREA = ("krea/Krea-2-Turbo", "krea-2")


def _auto_reason(
    monkeypatch,
    pair = KREA,
    arch = "gfx1201",
    total_mib = R9700_MIB,
    used_mib = 0,
):
    """What the load's own rule answers for an Auto pipeline load, through the real memory planner."""
    _card(monkeypatch, arch, total_mib)
    memory = D.DeviceMemory("rocm", "cuda", "discrete_vram", total_mib - 70 - used_mib, total_mib)
    for name in ("snapshot_device_memory", "settled_snapshot_device_memory"):
        monkeypatch.setattr(D, name, lambda target, *a, **k: memory)
    fam, target = _fam(pair), _target()
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    bf16 = backend._bf16_table_plan(
        target, fam, pair[0], None, False, kind = "pipeline", repo_id = pair[0], fetch_base = pair[0]
    )
    return backend._rocm_discrete_auto_int8(
        bf16,
        target,
        fam,
        pair[0],
        None,
        False,
        single_file_path = None,
        kind = "pipeline",
        repo_id = pair[0],
    )


def _built_as_w8a8(family, discrete_auto = None):
    return D._native_build_act_int8(
        _target(),
        tq.TQ_INT8,
        family,
        rdna_auto_w8a8 = tq.rdna_auto_w8a8_reason(_target(), family),
        rdna_explicit_int8 = tq.rdna_explicit_int8_reason(_target(), family),
        discrete_auto_int8 = discrete_auto,
    )


def test_krea_auto_takes_int8_on_the_r9700(monkeypatch):
    reason = _auto_reason(monkeypatch)
    assert "bf16 denoiser would stream" in (reason or "")
    assert _built_as_w8a8("krea-2", reason)
    assert tq.rdna_w8a8_host_quant_device(_target(), "krea-2", True) is None  # no card in this test
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert tq.rdna_w8a8_host_quant_device(_target(), "krea-2", True) is not None


@pytest.mark.parametrize(
    "arch, total_mib",
    [("gfx1201", RX9070_MIB), ("gfx1200", RX9070_MIB), ("gfx1100", 24_560), ("gfx1201", 65_000)],
)
def test_krea_auto_keeps_bf16_where_it_was_not_measured_or_fits(monkeypatch, arch, total_mib):
    assert _auto_reason(monkeypatch, arch = arch, total_mib = total_mib) is None
    assert tq.rdna_auto_w8a8_reason(_target(), "krea-2") is None


def test_the_switch_keeps_bf16(monkeypatch):
    _card(monkeypatch, "gfx1201", R9700_MIB)
    assert _auto_reason(monkeypatch) is not None
    from core.inference import diffusion_rocm_discrete as RD

    monkeypatch.setattr(RD, "rocm_discrete_enabled", lambda: False)
    assert _auto_reason(monkeypatch) is None


def test_a_picked_int8_reads_kleins_hosted_file_and_auto_keeps_bf16(monkeypatch):
    _card(monkeypatch, "gfx1201", R9700_MIB)
    assert D._rocm_hosted_int8_route_reason(_fam(), _target(), "int8", **ARGS) is not None
    assert RH.rocm_image_hosted_int8_reason(_fam(), "int8", _target()) is not None
    assert D._rocm_hosted_int8_route_reason(_fam(), _target(), None, **ARGS) is None
    assert tq.rdna_auto_w8a8_reason(_target(), KLEIN[1]) is None
    assert _auto_reason(monkeypatch, KLEIN) is None
    assert _built_as_w8a8(KLEIN[1])


def test_klein_auto_on_a_busy_card_keeps_its_weight_only_int8(monkeypatch):
    """Other programs hold 16 GB: AUTO already took int8 there, built from the dense shards without rotation."""
    reason = _auto_reason(monkeypatch, KLEIN, used_mib = 16_000)
    assert reason is not None
    assert not _built_as_w8a8(KLEIN[1], reason)
    assert _built_as_w8a8(KLEIN[1])


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1101"])
def test_other_cards_keep_their_picked_int8_build(monkeypatch, arch):
    _card(monkeypatch, arch, 24_560)
    assert D._rocm_hosted_int8_route_reason(_fam(), _target(), "int8", **ARGS) is None
    assert not _built_as_w8a8(KLEIN[1]) and not _built_as_w8a8("krea-2")
