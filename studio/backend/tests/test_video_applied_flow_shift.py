# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""scheduler_flow_shift reports the static shift a video scheduler samples at, or None, never a wrong value."""

from __future__ import annotations

import types

import pytest

from core.inference.diffusion_flow_shift import apply_comfy_flow_shift, scheduler_flow_shift


def _diffusers():
    return pytest.importorskip("diffusers")


def test_wan_unipc_reports_the_shift_set_at_load():
    d = _diffusers()
    pipe = types.SimpleNamespace(
        scheduler = d.UniPCMultistepScheduler(
            use_flow_sigmas = True, flow_shift = 5.0, prediction_type = "flow_prediction"
        )
    )
    assert scheduler_flow_shift(pipe.scheduler) == 5.0
    assert apply_comfy_flow_shift(pipe, 8.0)
    assert scheduler_flow_shift(pipe.scheduler) == 8.0


def test_unipc_without_flow_sigmas_or_on_a_karras_grid_is_none():
    d = _diffusers()
    assert scheduler_flow_shift(d.UniPCMultistepScheduler(flow_shift = 5.0)) is None
    karras = d.UniPCMultistepScheduler(
        use_flow_sigmas = True,
        use_karras_sigmas = True,
        flow_shift = 10.0,
        prediction_type = "flow_prediction",
    )
    assert scheduler_flow_shift(karras) is None


def test_static_flow_match_reports_its_live_shift():
    d = _diffusers()
    hv = d.FlowMatchEulerDiscreteScheduler(shift = 7.0, use_dynamic_shifting = False)
    assert scheduler_flow_shift(hv) == 7.0
    hv.set_shift(5.5)  # what set_timesteps reads, not the config
    assert scheduler_flow_shift(hv) == 5.5


def test_dynamic_or_terminal_flow_match_is_none():
    d = _diffusers()
    ltx = d.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting = True, shift_terminal = 0.1)
    assert scheduler_flow_shift(ltx) is None
    assert (
        scheduler_flow_shift(d.FlowMatchEulerDiscreteScheduler(shift = 3.0, shift_terminal = 0.02))
        is None
    )


def test_h3_scheduler_reports_the_request_shift():
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

    sched = MiniMaxH3Scheduler()
    assert scheduler_flow_shift(sched) == 12.0
    sched.set_shift(6.5)
    assert scheduler_flow_shift(sched) == 6.5


def test_unshifted_or_fixed_schedules_are_none():
    d = _diffusers()
    assert scheduler_flow_shift(d.EDMEulerScheduler()) is None  # Cosmos 1
    assert scheduler_flow_shift(d.DDIMScheduler()) is None
    assert scheduler_flow_shift(None) is None
    assert scheduler_flow_shift(types.SimpleNamespace()) is None
    dmd = types.SimpleNamespace(_unsloth_dmd = True, config = {"shift": 1.0})
    assert scheduler_flow_shift(dmd) is None
