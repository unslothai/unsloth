# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An explicit memory_mode=fast is never placed on a slower route than auto."""

from __future__ import annotations

import types
from dataclasses import replace

import pytest

import core.inference.diffusion_memory as dm
from core.inference.diffusion_memory import (
    FAST_FELL_BACK_TO_AUTO,
    MEMORY_MODE_AUTO,
    MEMORY_MODE_BALANCED,
    MEMORY_MODE_FAST,
    MEMORY_MODE_LOW_VRAM,
    OFFLOAD_GROUP,
    OFFLOAD_NONE,
    DeviceMemory,
    plan_diffusion_memory,
)

GIB = 1024
# FLUX.3 klein int8 planner inputs logged on an RTX 3060 12 GB (fast fell back with 21345 MiB needed, 9684 free).
KLEIN_INT8 = dict(model_dense_mib = 11_105, companion_dense_mib = 5_283, text_encoder_dense_mib = 5_092)
BIG = dict(model_dense_mib = 40_000, companion_dense_mib = 12_000, text_encoder_dense_mib = 11_000)
SMALL = dict(model_dense_mib = 4_000, companion_dense_mib = 1_500, text_encoder_dense_mib = 1_200)


def _target():
    return types.SimpleNamespace(device = "cuda", backend = "cuda", supports_model_cpu_offload = True)


def _plan(
    total_gib,
    sizes,
    mode,
    explicit = False,
    kind = "discrete_vram",
):
    total = int(total_gib * GIB)
    return plan_diffusion_memory(
        target = _target(),
        device_memory = DeviceMemory("cuda", "cuda", kind, total - 600, total),
        runtime_headroom_mib = 10_240,
        requested_mode = mode,
        explicit_offload = explicit,
        **sizes,
    )


def _rank(plan):
    if plan.offload_policy == OFFLOAD_NONE:
        return 4
    if plan.offload_policy == OFFLOAD_GROUP:
        if not plan.stream_transformer:
            return 3
        return 1 if plan.stream_text_encoders else 2
    return 0


@pytest.mark.parametrize("sizes", [KLEIN_INT8, BIG, SMALL])
@pytest.mark.parametrize("gib", [6, 8, 10, 12, 16, 24, 48, 80])
def test_fast_is_never_a_slower_tier_than_auto(gib, sizes):
    fast, auto = _plan(gib, sizes, MEMORY_MODE_FAST), _plan(gib, sizes, None)
    assert _rank(fast) >= _rank(auto)


@pytest.mark.parametrize("sizes", [KLEIN_INT8, BIG])
@pytest.mark.parametrize("gib", [6, 8, 12, 16])
def test_fast_that_does_not_fit_is_auto_plan(gib, sizes):
    fast, auto = _plan(gib, sizes, MEMORY_MODE_FAST), _plan(gib, sizes, None)
    assert fast.offload_policy != OFFLOAD_NONE
    # labelled auto so the post-load measured placement (whole groups resident) and the other auto steps apply
    assert fast.requested_mode == MEMORY_MODE_AUTO
    assert replace(fast, estimates = auto.estimates, reasons = auto.reasons) == auto
    assert fast.estimates == {**auto.estimates, FAST_FELL_BACK_TO_AUTO: 1}
    assert fast.reasons[0].startswith("fast requested but weights do not fit resident")
    assert fast.reasons[-len(auto.reasons) :] == auto.reasons


def test_rtx3060_klein_fast_reaches_the_measured_placement(monkeypatch):
    # the post-load measured placement (44 of 44 groups resident on the 3060) reads the loaded sizes only past its
    # auto-only gate: the old fast fallback returned before it, the new one gets there like auto
    reads = []
    monkeypatch.setattr(dm, "_loaded_component_mib", lambda pipe: reads.append(pipe) or {})
    # the int8 (torchao) transformer turns the whole-module pick into block streaming at load, as on the 3060
    fast = dm.torchao_streaming_plan(_plan(12, KLEIN_INT8, MEMORY_MODE_FAST))
    assert fast.offload_policy == dm.OFFLOAD_STREAMING
    assert (
        dm._refine_plan_from_loaded_weights("pipe", fast, family = "flux.3-klein", speed_mode = None)
        is fast
    )
    assert reads == ["pipe"]
    old_style = replace(fast, requested_mode = MEMORY_MODE_FAST)
    dm._refine_plan_from_loaded_weights("old", old_style, family = "flux.3-klein", speed_mode = None)
    assert reads == ["pipe"]


def test_fast_that_fits_stays_resident_and_fast():
    plan = _plan(24, SMALL, MEMORY_MODE_FAST)
    assert plan.offload_policy == OFFLOAD_NONE
    assert plan.requested_mode == MEMORY_MODE_FAST
    assert FAST_FELL_BACK_TO_AUTO not in plan.estimates


@pytest.mark.parametrize(
    "mode", [None, MEMORY_MODE_AUTO, MEMORY_MODE_BALANCED, MEMORY_MODE_LOW_VRAM]
)
@pytest.mark.parametrize("gib", [6, 12, 24])
def test_other_modes_are_unchanged(gib, mode):
    plan = _plan(gib, KLEIN_INT8, mode)
    one = dm._plan_diffusion_memory_one(
        target = _target(),
        device_memory = plan.device_memory,
        runtime_headroom_mib = 10_240,
        requested_mode = mode,
        **KLEIN_INT8,
    )
    assert plan == one
    assert FAST_FELL_BACK_TO_AUTO not in plan.estimates


def test_unified_memory_fast_is_unchanged():
    plan = _plan(16, BIG, MEMORY_MODE_FAST, kind = "unified_memory")
    assert plan.requested_mode == MEMORY_MODE_FAST and plan.offload_policy == OFFLOAD_NONE


def test_video_resolution_still_reports_the_fast_fallback():
    from core.inference.video import _memory_mode_resolved

    plan = _plan(12, KLEIN_INT8, MEMORY_MODE_FAST)
    resolved = _memory_mode_resolved("fast", plan, plan.offload_policy)
    assert resolved[1] == plan.offload_policy and len(resolved) == 4


def test_a_fast_fallback_is_still_reported_as_fast():
    # the load state's memory_mode (status, generate results) is the user's choice, not the plan's auto label
    fast = _plan(12, KLEIN_INT8, MEMORY_MODE_FAST)
    assert fast.requested_mode == MEMORY_MODE_AUTO
    assert dm.plan_memory_mode(fast) == MEMORY_MODE_FAST
    assert dm.plan_memory_mode(_plan(24, SMALL, MEMORY_MODE_FAST)) == MEMORY_MODE_FAST
    assert dm.plan_memory_mode(_plan(12, KLEIN_INT8, None)) == MEMORY_MODE_AUTO
    assert dm.plan_memory_mode(_plan(12, KLEIN_INT8, MEMORY_MODE_BALANCED)) == MEMORY_MODE_BALANCED


def test_load_states_record_the_user_mode():
    import inspect

    from core.inference import diffusion, video
    for mod in (diffusion, video):
        src = inspect.getsource(mod)
        assert "memory_mode = plan_memory_mode(plan)" in src
        assert "memory_mode = plan.requested_mode," not in src


def _fake_split(monkeypatch, modes):
    split = types.SimpleNamespace(
        primary_required_mib = 1,
        secondary_required_mib = 1,
        secondary_headroom_mib = 1,
        reason = "companions on cuda:1",
        secondary_ordinal = 1,
        components = ("text_encoder",),
    )
    monkeypatch.setattr(
        dm, "_multigpu_companion_split", lambda **kw: split if kw["mode"] in modes else None
    )


@pytest.mark.parametrize("modes", [("fast",), ("auto",), ("fast", "auto")])
def test_a_split_falls_back_to_auto_one_card_plan_marked_fast(monkeypatch, modes):
    # whichever pass placed the split, the one-card plan a rejected split falls back to is auto's, still marked fast
    _fake_split(monkeypatch, modes)
    plan = _plan(12, KLEIN_INT8, MEMORY_MODE_FAST)
    assert plan.offload_policy == OFFLOAD_NONE and plan.secondary_ordinal == 1
    assert dm.plan_memory_mode(plan) == MEMORY_MODE_FAST
    one = plan.fallback_plan
    assert one is not None and one.offload_policy != OFFLOAD_NONE
    assert one.requested_mode == MEMORY_MODE_AUTO and dm.plan_memory_mode(one) == MEMORY_MODE_FAST
    monkeypatch.setattr(dm, "_multigpu_companion_split", lambda **kw: None)
    auto = _plan(12, KLEIN_INT8, None)
    assert one.estimates == {**auto.estimates, FAST_FELL_BACK_TO_AUTO: 1}
    assert (one.offload_policy, one.stream_transformer, one.vae_tiling) == (
        auto.offload_policy,
        auto.stream_transformer,
        auto.vae_tiling,
    )


def test_tp2_auto_still_declines_an_explicit_fast():
    from core.inference.diffusion_tp2 import _streams_denoiser

    fast = dm.torchao_streaming_plan(_plan(12, KLEIN_INT8, MEMORY_MODE_FAST))
    auto = dm.torchao_streaming_plan(_plan(12, KLEIN_INT8, None))
    assert _streams_denoiser(auto) is True
    assert _streams_denoiser(fast) is False


def test_video_reports_a_resident_split_of_a_fast_load_as_fast():
    from core.inference.video import _memory_mode_resolved

    fast = _plan(12, KLEIN_INT8, MEMORY_MODE_FAST)
    # refine_plan_for_multigpu can turn the marked offloading plan into a resident split after load
    split = replace(fast, offload_policy = OFFLOAD_NONE, secondary_ordinal = 1)
    resolved = _memory_mode_resolved("fast", split, OFFLOAD_NONE)
    assert resolved[:2] == ("fast", MEMORY_MODE_FAST)
    auto = _plan(12, KLEIN_INT8, None)
    assert _memory_mode_resolved(None, auto, auto.offload_policy)[1] == MEMORY_MODE_AUTO


def test_public_plan_keeps_the_requested_fast():
    assert (
        _plan(12, KLEIN_INT8, MEMORY_MODE_FAST).as_public_dict()["requested_mode"]
        == MEMORY_MODE_FAST
    )
    assert _plan(12, KLEIN_INT8, None).as_public_dict()["requested_mode"] == MEMORY_MODE_AUTO


def test_fast_reason_names_the_flat_estimate_not_the_placement():
    fast = _plan(12, KLEIN_INT8, MEMORY_MODE_FAST)
    assert fast.reasons[0].startswith("fast requested but weights do not fit resident")
    assert "offloading" not in fast.reasons[0]


def test_ltx25_sidecar_split_check_uses_the_user_mode():
    import inspect

    from core.inference import video

    src = inspect.getsource(video)
    assert "secondary_resident_limit_mib(int(secondary), plan_memory_mode(plan))" in src
