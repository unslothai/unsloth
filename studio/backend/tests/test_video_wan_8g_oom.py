# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wan2.2-TI2V-5B on an 8 GB fp16 card (RTX 2070, Studio Auto, dense fp16 streamed DiT) ran out of memory in its
first denoise step at 1280x704x121. Covers: the request planner that prices the per-token denoise at the request's
shape, dtype and CFG mode (runs the branches one call each and/or prefetches one group ahead only where the priced
peak does not fit, nothing changes on a bigger card or a resident load); the per-render plain hold on the CFG router;
and the safety net that retries a render once with both levers after an OOM before its first step finished."""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import pytest
import torch

from core.inference import diffusion_cfg_batch as cb
from core.inference import video as V
from core.inference import video_stream_residency as vsr
from core.inference.diffusion_memory import (
    OFFLOAD_GROUP,
    OFFLOAD_MODEL,
    OFFLOAD_NONE,
    OFFLOAD_STREAMING,
)
from core.inference.diffusion_offload_prefetch import PREFETCHER_ATTR


class Flux2Transformer2DModel(torch.nn.Module):
    """Stateless per-sample forward in a diffusers call shape (what the CFG router batches / pairs)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(0.5, 1.5, 8))
        self.calls = []

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        return_dict = False,
    ):
        self.calls.append(int(hidden_states.shape[0]))
        return (
            hidden_states * self.w
            + encoder_hidden_states.mean(dim = 1, keepdim = True)
            + timestep.view(-1, 1, 1),
        )


Flux2Transformer2DModel.__module__ = "diffusers.models.fake"


def _offloaded(module):
    sub = torch.nn.Linear(1, 1)
    module.add_module("offloaded_group", sub)
    sub._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
    return module


class _Pipe:
    def __init__(self, transformer = None):
        self.transformer = transformer


def _loop(model, steps = 5):
    torch.manual_seed(0)
    latents = torch.randn(1, 4, 8)
    pos, neg = torch.randn(1, 5, 8), torch.randn(1, 5, 8)
    for i in range(steps):
        t = torch.full((1,), 1.0 - i / steps)
        x = latents.clone()
        cond = model(hidden_states = x, timestep = t, encoder_hidden_states = pos)[0]
        uncond = model(hidden_states = x, timestep = t, encoder_hidden_states = neg)[0]
        latents = latents - 0.1 * (uncond + 4.0 * (cond - uncond))
    return latents


def _armed(monkeypatch):
    monkeypatch.delenv(cb.CFG_BATCH_ENV, raising = False)
    model = _offloaded(Flux2Transformer2DModel())
    pipe = _Pipe(model)
    assert cb.install_cfg_batch(pipe, offload_policy = "group") is None
    return pipe, model, cb.router_for(pipe)


# ---------------------------------------------------------------------------------------------- CFG plain hold


def test_plain_hold_runs_every_step_one_branch_per_call_for_one_render(monkeypatch):
    ref = _loop(_offloaded(Flux2Transformer2DModel()))
    pipe, model, router = _armed(monkeypatch)
    assert cb.hold_plain_for_render(pipe, "priced above the card") is True
    assert cb.cfg_batch_status(pipe)["request_plain"] == "priced above the card"
    torch.testing.assert_close(_loop(model), ref)
    assert model.calls == [1] * 10 and router.stats["batched_steps"] == 0
    cb.end_cfg_batch_render(pipe)
    # the next render batches again (step 1 records, steps 2-5 doubled)
    model.calls.clear()
    torch.testing.assert_close(_loop(model), ref)
    assert model.calls == [1, 1] + [2] * 4
    assert cb.cfg_batch_status(pipe)["request_plain"] is None


def test_plain_hold_is_a_no_op_without_a_live_router(monkeypatch):
    assert cb.hold_plain_for_render(_Pipe(), "x") is False
    pipe, _, router = _armed(monkeypatch)
    router.disable("off for this load")
    assert cb.hold_plain_for_render(pipe, "x") is False
    pipe, _, router = _armed(monkeypatch)
    assert cb.hold_plain_for_render(pipe, "first") is True
    assert cb.hold_plain_for_render(pipe, "second") is False  # already held: nothing more to give
    assert router.request_plain == "first"


def test_an_unconsumed_plain_hold_is_released(monkeypatch):
    pipe, _, router = _armed(monkeypatch)
    cb.hold_plain_for_render(pipe, "refused after pricing")
    cb.release_plain_for_render(pipe)
    assert router.request_plain is None


# ---------------------------------------------------------------------------------------------- OOM safety net


class _Prefetcher:
    def __init__(
        self,
        depth = 2,
        group_mib = 468,
    ):
        self.depth = depth
        self.nbytes = {1: group_mib << 20, 2: group_mib << 20}
        self.window = depth * (group_mib << 20)
        self.groups = ()


def _streamed_pipe(
    monkeypatch,
    *,
    depth = 2,
    armed = True,
):
    if armed:
        pipe, model, router = _armed(monkeypatch)
    else:
        pipe, model, router = _Pipe(_offloaded(Flux2Transformer2DModel())), None, None
        model = pipe.transformer
    pf = _Prefetcher(depth)
    setattr(pipe.transformer, PREFETCHER_ATTR, pf)
    return pipe, router, pf


def test_oom_in_step_zero_retries_with_branches_one_call_each_and_one_group_ahead(monkeypatch):
    monkeypatch.delenv(vsr.VIDEO_OOM_LEAN_RETRY_ENV, raising = False)
    pipe, router, pf = _streamed_pipe(monkeypatch)
    before = vsr.counts()["lean_retries"]
    assert vsr.lean_retry_after_oom(pipe, steps_started = 0) is True
    assert router.request_plain is not None
    assert pf.depth == 1 and pf.window == 468 << 20
    assert vsr.counts()["lean_retries"] == before + 1
    # the retry renders plain; the render's end re-arms the router for the next request
    cb.end_cfg_batch_render(pipe)
    assert router.request_plain is None


def test_oom_retry_takes_whichever_lever_is_left(monkeypatch):
    monkeypatch.delenv(vsr.VIDEO_OOM_LEAN_RETRY_ENV, raising = False)
    # no CFG router (guidance 1, or a family without CFG): the window alone
    pipe, _, pf = _streamed_pipe(monkeypatch, armed = False)
    assert vsr.lean_retry_after_oom(pipe, steps_started = 0) is True and pf.depth == 1
    # one group ahead already: the CFG hold alone
    pipe, router, pf = _streamed_pipe(monkeypatch, depth = 1)
    assert vsr.lean_retry_after_oom(pipe, steps_started = 0) is True
    assert router.request_plain is not None and pf.depth == 1


def test_no_retry_when_nothing_is_left_to_give_or_a_step_finished(monkeypatch):
    monkeypatch.delenv(vsr.VIDEO_OOM_LEAN_RETRY_ENV, raising = False)
    # both levers already spent: the same render would fail the same way
    pipe, router, pf = _streamed_pipe(monkeypatch, depth = 1)
    cb.hold_plain_for_render(pipe, "priced")
    assert vsr.lean_retry_after_oom(pipe, steps_started = 0) is False
    # an OOM after the first step finished is not this net's
    pipe, router, pf = _streamed_pipe(monkeypatch)
    assert vsr.lean_retry_after_oom(pipe, steps_started = 1) is False
    assert router.request_plain is None and pf.depth == 2
    assert vsr.lean_retry_after_oom(None, steps_started = 0) is False


def test_lean_retry_covers_wan_only(monkeypatch):
    monkeypatch.delenv(vsr.VIDEO_OOM_LEAN_RETRY_ENV, raising = False)
    assert vsr.lean_retry_applies("wan2.2-ti2v-5b") and vsr.lean_retry_applies("wan2.1-t2v-1.3b")
    assert not vsr.lean_retry_applies("minimax-h3") and not vsr.lean_retry_applies("ltx-2.5")
    monkeypatch.setenv(vsr.VIDEO_OOM_LEAN_RETRY_ENV, "0")
    assert not vsr.lean_retry_applies("wan2.2-ti2v-5b")


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_oom_retry_kill_switch(monkeypatch, value):
    monkeypatch.setenv(vsr.VIDEO_OOM_LEAN_RETRY_ENV, value)
    pipe, router, pf = _streamed_pipe(monkeypatch)
    assert vsr.lean_retry_after_oom(pipe, steps_started = 0) is False
    assert router.request_plain is None and pf.depth == 2


def _render_retry_source() -> str:
    src = textwrap.dedent(inspect.getsource(V.VideoBackend.generate))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_render_streamed_after_oom":
            return ast.unparse(node)
    raise AssertionError("_render_streamed_after_oom not found in VideoBackend.generate")


def test_generate_wires_the_lean_retry_after_the_resident_one():
    """The render retry: a resident denoiser streams first (as before); a fully streamed one takes the lean retry
    with the steps the ticker saw submitted, decode-phase OOMs excluded, and the failed attempt's traceback is
    dropped before the retry frees and renders once more."""
    src = _render_retry_source()
    assert "may_stream_after_oom" in src and "stream_after_oom(state.pipe" in src
    assert "lean_retry_after_oom(state.pipe, steps_started=steps_started" in src
    assert "lean_retry_applies(fam.name)" in src
    assert "ticker.enqueued" in src and "ticker.boundary_marked" in src
    assert "raise failure" in src
    retry_at = src.index("lean_retry_after_oom(")
    assert src.index("failure = None", retry_at) < src.index("torch.cuda.empty_cache()", retry_at)
    assert src.rstrip().endswith("return render_call()")


def test_step_ticker_reports_submitted_steps():
    ticker = V._CompletedStepTicker(20)
    assert ticker.enqueued == 0
    ticker.record(1)
    assert ticker.enqueued == 1


# ---------------------------------------------------------------------------------------------- request planner

_C8 = {"width": 1280, "height": 704, "frames": 121}


class _WanPipe:
    vae_scale_factor_spatial = 16
    vae_scale_factor_temporal = 4

    def __init__(self, dtype = torch.float16):
        self.transformer = types.SimpleNamespace(
            dtype = dtype, config = types.SimpleNamespace(patch_size = (1, 2, 2))
        )


def _state(
    policy = OFFLOAD_STREAMING,
    dtype = torch.float16,
    device = "cuda",
):
    return types.SimpleNamespace(pipe = _WanPipe(dtype), offload_policy = policy, device = device)


def _with_router(
    monkeypatch,
    state,
    *,
    paired = True,
):
    router = types.SimpleNamespace(disabled = None, paired = object() if paired else None)
    monkeypatch.setattr(cb, "router_for", lambda pipe: router if pipe is state.pipe else None)
    return router


def _plan(
    state,
    *,
    floor,
    available,
    cfg = True,
    family = "wan2.2-ti2v-5b",
    **shape,
):
    return V._wan_ti2v_request_plan(
        state, family = family, cfg = cfg, floor_mib = floor, available_mib = available, **{**_C8, **shape}
    )


# Measured on a T4 with the C8 card simulated (7,782 MiB total, 154 MiB held elsewhere): the streamed placement's
# floor and the request guard's available figure at 1280x704x121; a whole 16 GB T4 reads 14,711 available.
_FLOOR, _AVAIL_8G, _AVAIL_16G = 3_792, 7_445, 14_711


def test_c8_shape_tokens():
    assert V.wan_ti2v_tokens(_WanPipe(), **_C8) == 31 * 22 * 40


def test_price_scales_with_branches_and_compute_width():
    t = 27_280
    plain = V.wan_ti2v_denoise_mib(tokens = t)
    paired = V.wan_ti2v_denoise_mib(tokens = t, branches = "paired")
    doubled = V.wan_ti2v_denoise_mib(tokens = t, branches = "doubled")
    assert plain < paired == doubled
    assert V.wan_ti2v_denoise_mib(tokens = t, compute_bytes = 4) > plain
    assert V.wan_ti2v_denoise_mib(tokens = 0) == V._WAN_TI2V_FIXED_MIB


def test_c8_8gb_fp16_runs_the_branches_one_call_each(monkeypatch):
    """The C8 render: the paired step (measured 5,456 MiB above the floor, OOM) is priced out; one branch per call
    (measured 2,859 MiB) is priced in, so the request runs plain and its depth is sized from the plain price."""
    state = _state()
    _with_router(monkeypatch, state)
    plan = _plan(state, floor = _FLOOR, available = _AVAIL_8G)
    assert plan["plain_cfg"] is True and plan["branches"] == "plain" and plan["guided"] == "paired"
    assert _FLOOR + plan["guided_mib"] > _AVAIL_8G
    assert _FLOOR + plan["plain_mib"] <= _AVAIL_8G
    assert plan["denoise_mib"] == plan["plain_mib"]
    # the measured peaks sit under the prices (margin), so the price never admits what OOMed
    assert plan["plain_mib"] >= 2_859 and plan["guided_mib"] >= 5_456


def test_c8_doubled_batch_is_priced_like_the_pair(monkeypatch):
    state = _state()
    _with_router(monkeypatch, state, paired = False)
    plan = _plan(state, floor = _FLOOR, available = _AVAIL_8G)
    assert plan["guided"] == "doubled" and plan["plain_cfg"] is True


def test_16gb_card_keeps_the_pair(monkeypatch):
    state = _state()
    _with_router(monkeypatch, state)
    plan = _plan(state, floor = _FLOOR, available = _AVAIL_16G)
    assert plan["plain_cfg"] is False and plan["branches"] == "paired"


def test_8gb_card_keeps_the_pair_where_it_fits(monkeypatch):
    """832x480x49 on the same 8 GB card paired in base and head alike (bit-identical clips)."""
    state = _state()
    _with_router(monkeypatch, state)
    plan = _plan(state, floor = _FLOOR, available = _AVAIL_8G, width = 832, height = 480, frames = 49)
    assert plan["plain_cfg"] is False and plan["branches"] == "paired"


@pytest.mark.parametrize("policy", [OFFLOAD_NONE, OFFLOAD_MODEL])
def test_resident_or_whole_module_loads_are_left_alone(monkeypatch, policy):
    """An int8 Turing load (3070 / 5070: resident) or any load whose DiT is not group-streamed is not priced."""
    state = _state(policy = policy)
    _with_router(monkeypatch, state)
    assert _plan(state, floor = _FLOOR, available = _AVAIL_8G) is None


@pytest.mark.parametrize("policy", [OFFLOAD_GROUP, OFFLOAD_STREAMING])
def test_group_and_streaming_are_priced(monkeypatch, policy):
    state = _state(policy = policy)
    _with_router(monkeypatch, state)
    assert _plan(state, floor = _FLOOR, available = _AVAIL_8G) is not None


def test_not_priced_off_cuda_for_other_families_or_with_the_kill_switch(monkeypatch):
    state = _state()
    _with_router(monkeypatch, state)
    assert _plan(_state(device = "mps"), floor = _FLOOR, available = _AVAIL_8G) is None
    assert _plan(state, floor = _FLOOR, available = _AVAIL_8G, family = "wan2.2-t2v-a14b") is None
    monkeypatch.setenv(V.VIDEO_WAN_TI2V_DENOISE_PRICE_ENV, "0")
    assert _plan(state, floor = _FLOOR, available = _AVAIL_8G) is None


def test_no_cfg_or_no_router_prices_one_branch(monkeypatch):
    state = _state()
    _with_router(monkeypatch, state)
    plan = _plan(state, floor = _FLOOR, available = _AVAIL_8G, cfg = False)
    assert plan["plain_cfg"] is False and plan["branches"] == "plain"
    monkeypatch.setattr(cb, "router_for", lambda pipe: None)
    plan = _plan(state, floor = _FLOOR, available = _AVAIL_8G)
    assert plan["plain_cfg"] is False and plan["branches"] == "plain"


def test_fp32_compute_doubles_the_price(monkeypatch):
    state = _state(dtype = torch.float32)
    _with_router(monkeypatch, state)
    plan = _plan(state, floor = _FLOOR, available = _AVAIL_16G)
    fp16 = V.wan_ti2v_denoise_mib(tokens = plan["tokens"], branches = "paired")
    assert plan["guided_mib"] > fp16


def test_request_guard_holds_the_branches_and_sizes_the_depth_from_the_plan():
    """Wiring in generate(): the plan is priced before the prefetch depth, its hold goes on the CFG router, a stale
    hold is released first, and the depth's price never drops under the base overhead (no change where it fit)."""
    src = inspect.getsource(V.VideoBackend.generate)
    at = src.index("_wan_ti2v_request_plan(")
    assert src.index("release_plain_for_render(state.pipe)") < at
    assert (
        at
        < src.index("hold_plain_for_render(", at)
        < src.index("apply_request_prefetch_depth(", at)
    )
    assert 'max(DEFAULT_BASE_OVERHEAD_MIB, wan_plan["denoise_mib"])' in src
