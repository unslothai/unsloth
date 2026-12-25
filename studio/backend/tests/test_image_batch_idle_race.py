# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio runs the batch race by itself: after a load's first image and an idle spell, once per load and shape, never
on a user's request (a request mid-race is served after one denoise step, and the race resumes later), and only where
batching could matter. Stub races and a fake clock; one test drives the real generation slot and run_race."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from core.inference import diffusion_batch_idle_race as idle_race
from core.inference import diffusion_batch_race as race
from core.inference import diffusion_gc_settle as gc_settle
from core.inference import diffusion_int8_cutlass_defer as int8_defer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_image_batch_infra import _engine, _Image  # noqa: E402
from test_diffusion_backend import _FakeImage, _FakePipe, _loaded_backend, fake_runtime  # noqa: E402,F401

IDLE = idle_race._IDLE_S


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture(autouse = True)
def _isolated(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(idle_race, "_clock", clock)
    monkeypatch.setattr(idle_race, "_AUTOSTART", [False])
    monkeypatch.delenv(idle_race.ENV, raising = False)
    monkeypatch.delenv(idle_race.IDLE_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX", raising = False)
    monkeypatch.setattr(gc_settle, "work_in_flight", lambda: 0)
    monkeypatch.setattr(int8_defer, "pending", lambda index = None: False)
    idle_race._reset_for_tests()
    yield clock
    idle_race._reset_for_tests()


class _Stub:
    """A backend with a fixed plan; its race returns ``report`` (or runs ``body(plan, abort)``)."""

    def __init__(
        self,
        plan = None,
        report = None,
        body = None,
    ) -> None:
        self._state = object()
        self._load_token = object()
        self.plan = plan or {
            "action": "run",
            "shape": {"width": 1024, "height": 1024, "steps": 4, "guidance": 1.0},
            "sizes": (2, 3, 4),
            "measured": (),
            "key": ("cuda:0", "load", "shape"),
        }
        self.report = report or {
            "sizes": {str(k): {"promoted": k == 4, "persisted": True} for k in (2, 3, 4)}
        }
        self.body = body
        self.runs: list = []

    def _gc_settle_busy(self) -> bool:
        return False

    def _bg_compile_running(self) -> bool:
        return False

    def idle_batch_race_plan(self) -> dict:
        return dict(self.plan)

    def idle_batch_race(
        self,
        plan,
        abort = None,
    ) -> dict:
        self.runs.append(plan)
        if self.body is not None:
            return self.body(plan, abort)
        return self.report


def _user_render(clock, at = None) -> None:
    if at is not None:
        clock.t = at
    idle_race.render_begin()
    idle_race.render_end()


def _step(clock, at = None):
    """One scheduler pass at ``at``: runs the race when it is due. Returns the poll decision."""
    if at is not None:
        clock.t = at
    with idle_race._COND:
        decision = idle_race.poll()
    if decision[0] == "release":  # the worker frees a stopped race's cache, then polls again
        idle_race._release(decision[1])
        with idle_race._COND:
            decision = idle_race.poll()
    if decision[0] == "run":
        idle_race.run_once(decision[1])
    return decision


def test_the_race_never_starts_before_the_first_render_and_the_idle_delay(_isolated):
    clock = _isolated
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    assert idle_race.status()["label"] == "batch race: pending idle"
    # A whole day without a render: nothing races (the first image is never delayed by the race).
    assert _step(clock, at = 100.0 + 86400)[0] == "wait" and backend.runs == []
    idle_race.render_begin()
    assert _step(clock)[0] == "wait" and backend.runs == []
    clock.t += 5.0
    idle_race.render_end()
    end = clock.t
    assert _step(clock, at = end + IDLE - 0.1) == ("wait", pytest.approx(0.1))
    assert backend.runs == []
    assert _step(clock, at = end + IDLE)[0] == "run"
    assert len(backend.runs) == 1
    assert idle_race.status()["label"] == "batch race: measured (2, 3, 4)"
    assert _step(clock, at = end + 10 * IDLE) == ("idle", None), "once per load and shape"


def test_a_request_in_flight_or_moving_restarts_the_idle_clock(_isolated, monkeypatch):
    clock = _isolated
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    in_flight = {"n": 0}
    monkeypatch.setattr(gc_settle, "work_in_flight", lambda: in_flight["n"])
    clock.t = 120.0
    in_flight["n"] = 1
    idle_race.work_changed(True)  # a chat completion, a load, an upload: any non-GET request
    assert _step(clock, at = 200.0) == ("wait", 1.0)
    in_flight["n"] = 0
    clock.t = 210.0
    idle_race.work_changed(False)
    assert _step(clock, at = 210.0 + IDLE - 1)[0] == "wait"
    assert _step(clock, at = 210.0 + IDLE)[0] == "run"


def test_deferred_cutlass_work_and_a_background_compile_go_first(_isolated, monkeypatch):
    clock = _isolated
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    monkeypatch.setattr(int8_defer, "pending", lambda index = None: True)
    assert _step(clock, at = 1000.0) == ("wait", 1.0)
    monkeypatch.setattr(int8_defer, "pending", lambda index = None: False)
    backend._bg_compile_running = lambda: True
    assert _step(clock, at = 1000.0) == ("wait", 1.0)
    backend._bg_compile_running = lambda: False
    assert _step(clock, at = 1000.0)[0] == "run"


def test_the_idle_delay_is_configurable(_isolated, monkeypatch):
    clock = _isolated
    monkeypatch.setenv(idle_race.IDLE_ENV, "5")
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    assert _step(clock, at = 104.9)[0] == "wait"
    assert _step(clock, at = 105.0)[0] == "run"


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_the_kill_switch_never_races(_isolated, monkeypatch, value):
    clock = _isolated
    monkeypatch.setenv(idle_race.ENV, value)
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    assert _step(clock, at = 1000.0) == ("idle", None) and backend.runs == []
    assert idle_race.status()["label"].startswith("batch race: skipped (turned off")


def test_a_skip_ends_the_job_with_its_reason(_isolated):
    clock = _isolated
    backend = _Stub(
        plan = {"action": "skip", "reason": "this family's pipeline renders one image per forward"}
    )
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert backend.runs == []
    assert idle_race.status()["label"] == (
        "batch race: skipped (this family's pipeline renders one image per forward)"
    )
    assert _step(clock, at = 10000.0) == ("idle", None)


def test_stored_verdicts_skip_the_race_and_report_measured(_isolated):
    clock = _isolated
    backend = _Stub(plan = {"action": "measured", "sizes": [2, 3, 4], "reason": "stored"})
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert backend.runs == []
    assert idle_race.status()["label"] == "batch race: measured (2, 3, 4)"


def test_a_passing_condition_waits_for_another_idle_spell(_isolated):
    clock = _isolated
    backend = _Stub(plan = {"action": "wait", "reason": "waiting for the deferred speed profile"})
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert idle_race.status()["state"] == "pending"
    assert idle_race.status()["reason"] == "waiting for the deferred speed profile"
    assert _step(clock, at = 100.0 + 2 * IDLE - 1)[0] == "wait"
    backend.plan = _Stub().plan
    assert _step(clock, at = 100.0 + 2 * IDLE)[0] == "run" and len(backend.runs) == 1


def test_free_vram_that_cannot_hold_batch_two_skips_and_stores_nothing(_isolated):
    clock = _isolated
    refused = {
        str(k): {"promoted": False, "memory_refused": True, "persisted": False} for k in (2, 3, 4)
    }
    backend = _Stub(report = {"sizes": refused})
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert idle_race.status()["label"] == (
        "batch race: skipped (free VRAM cannot hold batch 2 without moving the resident model)"
    )
    # The same load again in this process: the refusal is remembered, so no second race.
    again = _Stub(report = {"sizes": refused})
    idle_race.arm(again, again._state)
    _user_render(clock, at = 1000.0)
    _step(clock, at = 1000.0 + IDLE)
    assert again.runs == [] and idle_race.status()["state"] == "skipped"


def test_a_race_that_skipped_every_size_reports_skipped_not_measured(_isolated):
    clock = _isolated
    skipped = {
        str(k): {"skipped": "static compile has no graph for this batch size"} for k in (2, 3, 4)
    }
    backend = _Stub(report = {"sizes": skipped})
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert idle_race.status()["state"] == "skipped"
    assert idle_race.status()["label"] == (
        "batch race: skipped (static compile has no graph for this batch size)"
    )


def test_a_failed_race_is_skipped_not_retried_forever(_isolated):
    clock = _isolated

    def boom(plan, abort):
        raise RuntimeError("kernel exploded")

    backend = _Stub(body = boom)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert (
        idle_race.status()["state"] == "skipped"
        and "kernel exploded" in idle_race.status()["reason"]
    )
    assert _step(clock, at = 10000.0) == ("idle", None)


def test_an_unload_or_a_new_load_drops_the_job(_isolated):
    clock = _isolated
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    backend._state = object()  # another load committed without arming (or the slot was reloaded)
    assert _step(clock, at = 100.0 + IDLE) == ("idle", None) and backend.runs == []
    idle_race.arm(backend, backend._state)
    idle_race.disarm()
    assert idle_race.status()["label"] == "batch race: none"


def test_a_request_mid_race_aborts_it_and_it_resumes_in_a_later_idle_spell(_isolated):
    clock = _isolated
    cancels: list = []

    def body(plan, abort):
        cancel = threading.Event()
        idle_race.track(cancel)
        cancels.append(cancel)
        if len(cancels) == 1:
            # A non-GET request lands (on the server's thread) while the race's render is in flight.
            request = threading.Thread(
                target = lambda: (gc_settle._work_begin(), gc_settle._work_end())
            )
            request.start()
            request.join()
            assert cancel.is_set(), "the render in flight is cancelled at once"
            assert abort()
            return {"aborted": True, "sizes": {"4": {"aborted": "a request started waiting"}}}
        return {"sizes": {str(k): {"promoted": False, "persisted": True} for k in plan["sizes"]}}

    backend = _Stub(body = body)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    found = idle_race.status()
    assert found["state"] == "pending" and found["aborts"] == 1
    # The request ended at clock.t: the race waits for another full idle spell.
    stopped = clock.t
    assert _step(clock, at = stopped + IDLE - 1)[0] == "wait"
    assert _step(clock, at = stopped + IDLE)[0] == "run"
    assert len(backend.runs) == 2 and idle_race.status()["state"] == "measured"


def test_the_race_renders_never_preempt_themselves(_isolated):
    seen = {}

    def body(plan, abort):
        cancel = threading.Event()
        idle_race.track(cancel)
        assert idle_race.racing()
        idle_race.activity()  # its own generation-slot entries
        idle_race.render_begin()
        idle_race.render_end()
        seen["cancelled"] = cancel.is_set()
        seen["abort"] = abort()
        return {"sizes": {"2": {"persisted": True}}}

    clock = _isolated
    backend = _Stub(body = body)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert seen == {"cancelled": False, "abort": False}
    assert idle_race.status()["label"] == "batch race: measured (2)"


def test_a_request_between_poll_and_start_still_aborts(_isolated):
    """A request that arrived after the poll but before ``running`` set no preempt; the abort check still sees it."""
    clock = _isolated

    def body(plan, abort):
        return {"aborted": True, "sizes": {}} if abort() else {"sizes": {"2": {"persisted": True}}}

    backend = _Stub(body = body)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    clock.t = 100.0 + IDLE
    with idle_race._COND:
        kind, job = idle_race.poll()
    assert kind == "run"
    real_plan = backend.idle_batch_race_plan

    def plan_then_request():
        out = real_plan()
        clock.t += 0.5
        idle_race.activity()
        clock.t += 0.5
        return out

    backend.idle_batch_race_plan = plan_then_request
    idle_race.run_once(job)
    assert idle_race.status()["state"] == "pending" and idle_race.status()["aborts"] == 1


def test_a_memory_refusal_is_not_stored_and_smaller_sizes_still_race(monkeypatch):
    stored = {}
    monkeypatch.setattr(
        race, "record", lambda state, w, h, g, k, v, steps = None: stored.setdefault(k, v) is v
    )
    calls = []

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        rows = list(prompts) if prompts else [prompt]
        calls.append(len(rows))
        if len(rows) > 2:
            raise race.MemoryRefused(f"batch {len(rows)} would stream 900 MiB of resident weights")
        return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    t = {"t": 0.0}

    def clock():
        t["t"] += 1.0
        return t["t"]

    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (2, 4),
        repeats = 3,
        clock = clock,
    )
    four = report["sizes"]["4"]
    assert four["memory_refused"] and four["persisted"] is False and 4 not in stored
    assert "2" in report["sizes"] and 2 in stored
    assert calls.count(4) == 1, "refused before it ran; no retries at that size"


def test_a_render_cancelled_by_a_request_is_an_abort_not_an_error(monkeypatch):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    state = {"idle": True, "n": 0}

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        state["n"] += 1
        if state["n"] == 3:
            state["idle"] = False  # a request arrived and cancelled this render
            raise RuntimeError("Diffusion generation was cancelled.")
        rows = list(prompts) if prompts else [prompt]
        return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: state["idle"],
        width = 512,
        height = 512,
        sizes = (2,),
        repeats = 3,
        clock = time.perf_counter,
    )
    assert report["aborted"] and "aborted" in report["sizes"]["2"]


def _plan_engine(
    monkeypatch,
    found = None,
    **state,
):
    base = dict(
        device = "cuda", gpu_ordinal = 0, speed_deferred = False, cache_auto = False, transformer_cache = None
    )
    base.update(state)
    engine = _engine(**base)
    engine._idle_race_defaults = lambda state: (4, 1.0)
    monkeypatch.setattr(race, "_slot", lambda card: ("fp", "path", {}))
    monkeypatch.setattr(race, "load_key", lambda state: "load")
    monkeypatch.setattr(
        race,
        "lookup",
        lambda state, w, h, g, sizes, steps = None: {
            k: v for k, v in (found or {}).items() if k in sizes
        },
    )
    race._UNIDENTIFIED.clear()
    return engine


def test_the_plan_races_the_default_shape_at_the_admitted_sizes(monkeypatch):
    engine = _plan_engine(monkeypatch)
    plan = engine.idle_batch_race_plan()
    assert plan["action"] == "run" and plan["sizes"] == (2, 3, 4)
    assert plan["shape"] == {"width": 1024, "height": 1024, "steps": 4, "guidance": 1.0}
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX", "3")
    assert engine.idle_batch_race_plan()["sizes"] == (2, 3)


def test_the_plan_resumes_only_the_unmeasured_sizes_and_skips_a_measured_load(monkeypatch):
    engine = _plan_engine(monkeypatch, found = {4: {"promoted": True}})
    plan = engine.idle_batch_race_plan()
    assert plan["sizes"] == (2, 3) and plan["measured"] == (4,)
    engine = _plan_engine(monkeypatch, found = {k: {"promoted": False} for k in (2, 3, 4)})
    plan = engine.idle_batch_race_plan()
    assert plan["action"] == "measured" and plan["sizes"] == [2, 3, 4]


@pytest.mark.parametrize(
    "state, env, reason",
    [
        (dict(device = "cpu"), {}, "no card identity"),
        (dict(family = types.SimpleNamespace(name = "moss-image")), {}, "one image per forward"),
        ({}, {"UNSLOTH_STUDIO_IMAGE_BATCH_MAX": "1"}, "request batching is turned off"),
        ({}, {idle_race.ENV: "0"}, "turned off"),
        (dict(transformer_cache = "fbcache"), {}, "FBCache"),
    ],
)
def test_the_plan_skips_loads_where_batching_cannot_matter(monkeypatch, state, env, reason):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    engine = _plan_engine(monkeypatch, **state)
    plan = engine.idle_batch_race_plan()
    assert plan["action"] == "skip" and reason in plan["reason"]


@pytest.mark.parametrize("identity", [True, False], ids = ["identified Mac", "unreadable Mac"])
def test_an_mps_load_races_only_when_the_mac_can_key_its_verdict(monkeypatch, tmp_path, identity):
    """MPS keys verdicts by the Mac's own identity (chip, GPU cores, memory, macOS build): the plan runs the race
    exactly when that identity reads, through the real verdict store, and skips like an unidentified card otherwise."""
    import torch
    from core.inference import diffusion_probe_cache as pc

    real_slot = race._slot
    engine = _plan_engine(monkeypatch, device = "mps")
    monkeypatch.setattr(race, "_slot", real_slot)
    monkeypatch.setattr(race, "_STORE", [])
    monkeypatch.setattr(race, "_UNIDENTIFIED", {})
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    mac = {
        "chip": "Apple M5 Max",
        "gpu_cores": 40,
        "memory_bytes": 128 << 30,
        "macos": "26.1",
        "macos_build": "25B78",
    }
    monkeypatch.setattr(pc, "mps_identity", lambda: mac if identity else None)
    plan = engine.idle_batch_race_plan()
    if identity:
        assert plan["action"] == "run", plan
    else:
        assert plan["action"] == "skip" and "no card identity" in plan["reason"], plan


def test_the_plan_skips_a_structurally_serial_load(monkeypatch):
    from core.inference import diffusion as diffusion_module

    monkeypatch.setattr(
        diffusion_module,
        "_default_request_batching",
        lambda state: {"mode": "serial", "reason": "per-tensor dynamic activation scales"},
    )
    plan = _plan_engine(monkeypatch).idle_batch_race_plan()
    assert plan == {"action": "skip", "reason": "per-tensor dynamic activation scales"}


def test_the_plan_waits_out_a_deferred_speed_profile_and_active_adapters(monkeypatch):
    from core.inference import diffusion as diffusion_module

    assert _plan_engine(monkeypatch, speed_deferred = True).idle_batch_race_plan()["action"] == "wait"
    monkeypatch.setattr(diffusion_module, "_race_adapters_active", lambda pipe: True)
    assert _plan_engine(monkeypatch).idle_batch_race_plan()["action"] == "wait"


def test_a_request_mid_race_is_served_after_one_step_not_after_the_race(_isolated, monkeypatch):
    """The real generation slot, batch_race and run_race: a user request sent while the race renders waits for at most
    one denoise step of the race's render in flight, the race aborts storing nothing for that size, and it finishes in a
    later idle spell."""
    clock = _isolated
    stored = {}
    monkeypatch.setattr(
        race, "record", lambda state, w, h, g, k, v, steps = None: stored.setdefault(k, v) is v
    )
    engine = _plan_engine(monkeypatch)
    timing = {"race_step_s": 0.02, "race_steps": 50}  # a race render: 1 s
    race_renders = {"n": 0}
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        cancel = threading.Event()
        with engine._generation_slot(cancel), engine._int8_defer_render(cancel):
            racing = idle_race.racing()
            if racing:
                race_renders["n"] += 1
            for _ in range(timing["race_steps"] if racing else 1):
                if cancel.is_set():
                    raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                time.sleep(timing["race_step_s"] if racing else 0.0)
            rows = list(prompts) if prompts else [prompt]
            return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    engine.generate = generate
    idle_race.arm(engine, engine._state)
    first = generate(prompt = "the first image", seed = 1)
    assert first["images"] and race_renders["n"] == 0
    clock.t += IDLE
    with idle_race._COND:
        kind, job = idle_race.poll()
    assert kind == "run"
    worker = threading.Thread(target = idle_race.run_once, args = (job,), daemon = True)
    worker.start()
    deadline = time.monotonic() + 10
    while race_renders["n"] < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert race_renders["n"] >= 2, "the race is rendering"
    sent = time.monotonic()
    served = generate(prompt = "a user's request", seed = 7)
    waited = time.monotonic() - sent
    assert served["images"]
    # One race render is 1 s; the request waited for about one 20 ms step of it.
    assert waited < 0.5, f"the request waited {waited:.2f}s behind the race"
    worker.join(10)
    assert not worker.is_alive()
    found = idle_race.status()
    assert found["state"] == "pending" and found["aborts"] == 1
    assert stored == {}, "the size under way stores nothing"
    timing.update(race_step_s = 0.0, race_steps = 1)
    clock.t += IDLE
    assert _step(clock)[0] == "run"
    assert idle_race.status()["state"] == "measured" and set(stored) == {2, 3, 4}


class _Handle:
    """A step-graph handle (GraphedForward-like) holding batched graphs at ``sizes`` for ``canvas``."""

    def __init__(
        self,
        sizes = (),
        canvas = None,
    ) -> None:
        self._batched = {f"k{k}": k for k in sizes}
        self.cache = {f"k{k}": object() for k in sizes}
        self._batched_canvas = {f"k{k}": (canvas,) for k in sizes}
        self.bypassed = False

    def set_bypass(self, on):
        self.bypassed = bool(on)

    def drop_batched(self, size = None):
        return 0


def _recording_generate():
    """Each call's rows, whether it may record a graph, runs with graphs forced eager, and runs with dynamo off."""
    from core.inference import diffusion_cuda_graph as cg

    calls = []

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        rows = list(prompts) if prompts else [prompt]
        batch = cg.current_batch_rows()
        calls.append(
            {
                "rows": len(rows),
                "capture": bool(batch and batch[1]),
                "graphs_eager": cg.eager_forced(),
                "dynamo_off": race.dynamo_eager_requested(),
            }
        )
        return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    return generate, calls


def _race(
    state,
    generate,
    *,
    idle_safe,
    sizes = (2,),
):
    t = {"t": 0.0}

    def clock():
        t["t"] += 1.0
        return t["t"]

    return race.run_race(
        generate,
        state,
        idle = lambda: True,
        width = 1024,
        height = 1024,
        steps = 4,
        guidance = 1.0,
        sizes = sizes,
        repeats = 3,
        clock = clock,
        idle_safe = idle_safe,
    )


def test_the_idle_race_never_captures_or_compiles_a_new_size_on_a_graphed_compiled_load(
    monkeypatch,
):
    """The B200 klein default load: compiled + step graphs. The first batched call at a new size compiled (28 s) or
    recorded its graph (16 s) inside one uninterruptible step. The idle race runs that size eager with dynamo off."""
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    state = types.SimpleNamespace(cuda_graphs = (_Handle(),), speed_optims = ("compiled", "cuda_graph"))
    generate, calls = _recording_generate()
    report = _race(state, generate, idle_safe = True)
    batched = [c for c in calls if c["rows"] > 1]
    assert batched, "the size was raced"
    assert not any(c["capture"] for c in batched), "no batched graph may record"
    assert all(
        c["graphs_eager"] and c["dynamo_off"] for c in batched
    ), "every batched call eager, dynamo off"
    verdict = report["sizes"]["2"]
    assert verdict["arm"] == "batched_eager" and verdict["path"] == "eager"
    assert verdict["dynamo"] == "off" and verdict["unraced"] == "graph"
    assert set(verdict["arms"]) == {"batched_eager"}
    assert race.compiled_sizes(state) == set(), "a dynamo-off call compiles nothing"


def test_the_owner_race_is_unchanged(monkeypatch):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    state = types.SimpleNamespace(cuda_graphs = (_Handle(),), speed_optims = ("compiled", "cuda_graph"))
    generate, calls = _recording_generate()
    report = _race(state, generate, idle_safe = False)
    batched = [c for c in calls if c["rows"] > 1]
    assert any(
        c["capture"] and not c["graphs_eager"] for c in batched
    ), "the graph arm records as before"
    assert not any(c["dynamo_off"] for c in calls)
    verdict = report["sizes"]["2"]
    assert set(verdict["arms"]) == {"batched", "batched_eager"}
    assert "dynamo" not in verdict and "unraced" not in verdict
    canvas = race.canvas_token(1024, 1024, 1.0, 4, None)
    assert race.compiled_sizes(state, canvas) == {
        2
    }, "the owner race compiled size 2 at its canvas in this process"
    assert (
        race.compiled_sizes(state, race.canvas_token(1024, 1024, 7.0, 4, None)) == set()
    ), "not at another CFG"


def test_the_idle_race_runs_the_graph_arm_at_a_size_already_captured_and_compiled(monkeypatch):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    canvas = race.canvas_token(1024, 1024, 1.0, 4, None)
    state = types.SimpleNamespace(
        cuda_graphs = (_Handle(sizes = (2,), canvas = canvas),), speed_optims = ("compiled", "cuda_graph")
    )
    race._mark_compiled(state, 2, race.canvas_token(1024, 1024, 7.0, 4, None))
    generate, calls = _recording_generate()
    report = _race(state, generate, idle_safe = True)
    assert report["sizes"]["2"]["dynamo"] == "off", "compiled only at another guidance: still eager"
    race._mark_compiled(state, 2, canvas)
    generate, calls = _recording_generate()
    report = _race(state, generate, idle_safe = True)
    assert set(report["sizes"]["2"]["arms"]) == {"batched", "batched_eager"}
    assert not any(c["dynamo_off"] for c in calls)
    assert "unraced" not in report["sizes"]["2"]
    # Captured but never compiled at that size here: still eager, dynamo off.
    fresh = types.SimpleNamespace(
        cuda_graphs = (_Handle(sizes = (2,), canvas = canvas),), speed_optims = ("compiled", "cuda_graph")
    )
    generate, calls = _recording_generate()
    report = _race(fresh, generate, idle_safe = True)
    assert set(report["sizes"]["2"]["arms"]) == {"batched_eager"}
    assert report["sizes"]["2"]["dynamo"] == "off"


def test_an_uncompiled_ungraphed_load_races_as_before(monkeypatch):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    state = types.SimpleNamespace(cuda_graphs = (), speed_optims = ())
    generate, calls = _recording_generate()
    report = _race(state, generate, idle_safe = True)
    assert set(report["sizes"]["2"]["arms"]) == {"batched"}
    assert not any(c["dynamo_off"] for c in calls)
    assert "dynamo" not in report["sizes"]["2"] and "unraced" not in report["sizes"]["2"]


def test_a_compiled_load_without_set_stance_skips_the_size(monkeypatch):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    monkeypatch.setattr(race, "stance_supported", lambda: False)
    state = types.SimpleNamespace(cuda_graphs = (), speed_optims = ("compiled",))
    generate, calls = _recording_generate()
    report = _race(state, generate, idle_safe = True)
    assert "skipped" in report["sizes"]["2"] and not any(c["rows"] > 1 for c in calls)


def test_a_partial_verdict_races_again_once_the_size_is_captured_and_compiled():
    canvas = race.canvas_token(1024, 1024, 1.0, 4, None)
    partial = {"promoted": False, "unraced": "graph", "dynamo": "off"}
    state = types.SimpleNamespace(cuda_graphs = (_Handle(),), speed_optims = ("compiled", "cuda_graph"))
    assert race.ready_to_race(partial, 2, state) is False
    race._mark_compiled(state, 2)
    assert race.ready_to_race(partial, 2, state) is False, "no graph captured yet"
    state.cuda_graphs = (_Handle(sizes = (2,), canvas = canvas),)
    assert race.ready_to_race(partial, 2, state) is True
    assert (
        race.ready_to_race({"promoted": False}, 2, state) is False
    ), "a full verdict never re-races"


def test_the_plan_reraces_a_partial_size_only_when_ready(monkeypatch):
    found = {k: {"promoted": False, "unraced": "graph"} for k in (2, 3, 4)}
    engine = _plan_engine(monkeypatch, found = found)
    assert engine.idle_batch_race_plan()["action"] == "measured"
    monkeypatch.setattr(race, "ready_to_race", lambda v, k, state, canvas: k == 4)
    plan = engine.idle_batch_race_plan()
    assert plan["action"] == "run" and plan["sizes"] == (4,)


def test_a_dynamo_off_win_is_served_with_dynamo_off_and_nothing_else_is(monkeypatch):
    from core.inference import diffusion as diffusion_module

    engine = _engine(speed_optims = ("compiled", "cuda_graph"))
    engine._bg_compile_running = lambda: False
    table = {
        2: {"promoted": True, "dynamo": "off"},
        3: {"promoted": True},
        4: {"promoted": False, "dynamo": "off"},
    }
    monkeypatch.setattr(
        diffusion_module,
        "_measured_sizes",
        lambda state, w, h, g, steps = None, layout = None: dict(table),
    )
    assert engine._batched_dynamo_off(2, 1024, 1024, 1.0, 4) is True
    assert (
        engine._batched_dynamo_off(3, 1024, 1024, 1.0, 4) is False
    ), "a compiled win keeps compile"
    assert engine._batched_dynamo_off(4, 1024, 1024, 1.0, 4) is False, "a loss serves nothing"
    assert (
        engine._batched_dynamo_off(1, 1024, 1024, 1.0, 4) is False
    ), "a single request is never touched"
    engine._bg_compile_running = lambda: True
    assert (
        engine._batched_dynamo_off(2, 1024, 1024, 1.0, 4) is False
    ), "never under a background compile"
    engine._bg_compile_running = lambda: False
    monkeypatch.setattr(diffusion_module.bg_compile, "any_compiling", lambda: True)
    assert (
        engine._batched_dynamo_off(2, 1024, 1024, 1.0, 4) is False
    ), "never under another backend's (video) background compile"
    monkeypatch.setattr(diffusion_module.bg_compile, "any_compiling", lambda: False)
    plain = _engine(speed_optims = ())
    assert plain._batched_dynamo_off(2, 1024, 1024, 1.0, 4) is False


def test_the_slot_holder_alone_runs_under_the_stance(monkeypatch):
    seen = []

    import contextlib

    @contextlib.contextmanager
    def stance(force, no_compile = False):
        seen.append(("enter", force))
        yield
        seen.append(("exit", force))

    monkeypatch.setattr(race, "dynamo_stance", stance)
    engine = _engine()
    cancel = threading.Event()
    with engine._generation_slot(cancel, stance = lambda: True):
        assert seen == [("enter", True)] and engine._generate_lock.locked()
    assert seen[-1] == ("exit", True)
    with engine._generation_slot(threading.Event()):
        pass
    assert seen[-2:] == [("enter", False), ("exit", False)]


def test_a_compiled_size_is_remembered_on_the_frozen_load_state():
    """Plain setattr raised on the frozen load state, so no size was recorded and the idle race never ran a compiled
    or graphed batched arm."""
    import dataclasses

    from core.inference.diffusion import _LoadState

    assert dataclasses.is_dataclass(_LoadState) and _LoadState.__dataclass_params__.frozen

    @dataclasses.dataclass(frozen = True)
    class _Frozen:
        speed_optims: tuple = ("compiled", "cuda_graph")

    state = _Frozen()
    race._mark_compiled(state, 4)
    race._mark_compiled(state, 2)
    assert race.compiled_sizes(state) == {2, 4}
    assert race.ready_to_race({"unraced": "compiled"}, 4, state)


def _request_arrives() -> None:
    """A request on the server's thread (the race's own thread never preempts itself)."""
    request = threading.Thread(target = idle_race.activity)
    request.start()
    request.join()


_SMALL = 512 * 512  # a user's 512x512 render; the race renders 1024x1024 (4x the pixels)


def test_the_budget_scales_a_measured_step_to_the_race_shape(monkeypatch):
    plan = _Stub().plan
    assert idle_race.max_step_seconds() == 0.5
    # 0.1 s per 512 step -> 0.4 s per 1024 step: by default no batched size fits (batch 2 steps 0.8 s).
    assert idle_race.budget(plan, (2, 3, 4), step = (0.1, _SMALL))[0] == ()
    monkeypatch.setenv(idle_race.MAX_STEP_ENV, "2")
    # 0.1 s per 512 step -> 0.4 s per 1024 step: batch 4 steps 1.6 s, every size fits, about 4 min in total.
    fits, total, reason = idle_race.budget(plan, (2, 3, 4), step = (0.1, _SMALL))
    assert fits == (2, 3, 4) and reason is None
    assert total == pytest.approx(4 * 0.4 * sum(1 + 2 * k + 5 * 3 * k for k in (2, 3, 4)))
    # 0.8 s per 1024 step: only batch 2 stays under the 2 s step cap.
    assert idle_race.budget(plan, (2, 3, 4), step = (0.2, _SMALL))[0] == (2,)
    # A T4-like 1.4 s per 1024 step: no size fits.
    fits, _, reason = idle_race.budget(plan, (2, 3, 4), step = (0.35, _SMALL))
    assert fits == () and reason.startswith("not measured: a batch-2 step")
    assert idle_race.budget(plan, (2, 3, 4)) == ((2, 3, 4), None, None), "nothing measured yet"


def test_a_slow_card_is_not_measured_without_a_render_and_cools_down(_isolated):
    clock = _isolated
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    idle_race.note_step(0.35, 512, 512)
    _step(clock, at = 100.0 + IDLE)
    found = idle_race.status()
    assert found["state"] == "skipped" and found["reason"].startswith("not measured")
    assert backend.runs == [], "decided from the user's render: the race never rendered"
    # A reload on the same card skips at once, even once the step is unknown again.
    idle_race._STATE["step"] = None
    other = _Stub()
    idle_race.arm(other, other._state)
    _user_render(clock)
    _step(clock, at = clock.t + IDLE)
    assert other.runs == [] and idle_race.status()["reason"].startswith("not measured")
    # After the cooldown it tries again.
    idle_race.arm(other, other._state)
    _user_render(clock, at = clock.t + idle_race._COOLDOWN_S)
    _step(clock, at = clock.t + IDLE)
    assert len(other.runs) == 1 and idle_race.status()["state"] == "measured"


def test_the_races_own_first_step_stops_a_race_too_slow_for_its_budget(_isolated):
    clock = _isolated
    seen = {}

    def body(plan, abort):
        assert not abort()
        # Its first render (the solo warm-up) measured the step.
        idle_race.note_step(1.4, 1024, 1024)
        seen["abort"] = abort()
        return {"aborted": True, "sizes": {"4": {"aborted": "a request started waiting"}}}

    backend = _Stub(body = body)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    found = idle_race.status()
    assert seen["abort"] is True
    assert (
        found["state"] == "skipped"
        and found["reason"].startswith("not measured")
        and found["aborts"] == 0
    )


def test_a_measured_step_replans_the_sizes_that_fit(_isolated):
    clock = _isolated

    def body(plan, abort):
        if len(backend.runs) == 1:
            idle_race.note_step(0.2, 1024, 1024)
            assert abort(), "batch 3 and 4 no longer fit the step cap"
            return {"aborted": True, "sizes": {}}
        return {"sizes": {str(k): {"promoted": False, "persisted": True} for k in plan["sizes"]}}

    backend = _Stub(body = body)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert idle_race.status()["state"] == "pending" and idle_race.status()["aborts"] == 0
    _step(clock, at = clock.t + 1)
    assert [tuple(r["sizes"]) for r in backend.runs] == [(2, 3, 4), (2,)]
    assert idle_race.status()["state"] == "measured"


def test_a_race_past_its_time_cap_stops_across_idle_spells(_isolated, monkeypatch):
    clock = _isolated
    monkeypatch.setenv(idle_race.MAX_S_ENV, "100")

    def body(plan, abort):
        clock.t += (
            60.0  # each spell renders a minute, then a request (first) or the cap (second) stops it
        )
        if len(backend.runs) == 1:
            _request_arrives()
        return {"aborted": True, "sizes": {}} if abort() else {"sizes": {}}

    backend = _Stub(body = body)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert idle_race.status()["state"] == "pending" and idle_race.status()["aborts"] == 1
    _step(clock, at = clock.t + IDLE)
    found = idle_race.status()
    assert found["state"] == "skipped" and found["reason"].startswith(
        "not measured: still running after 2 min"
    )
    assert idle_race._COOLDOWN, "the card cools down"


def test_the_race_releases_its_cached_memory_between_idle_spells(_isolated):
    clock = _isolated
    released: list = []

    def body(plan, abort):
        if len(backend.runs) == 1:
            _request_arrives()  # a request preempts the first spell
            return {"aborted": True, "sizes": {}}
        return {"sizes": {str(k): {"promoted": False, "persisted": True} for k in plan["sizes"]}}

    backend = _Stub(body = body)
    backend.idle_batch_race_release = lambda: released.append(clock.t) or True
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert released == [], "never while the request that stopped it waits"
    idle_race.render_begin()  # that request renders on the race's cache
    with idle_race._COND:
        assert idle_race.poll()[0] == "wait"
    idle_race.render_end()
    ended = clock.t
    with idle_race._COND:
        assert idle_race.poll(ended + 0.5) == ("wait", pytest.approx(0.5))
        assert idle_race.poll(ended + 1.0)[0] == "release"
    _step(clock, at = ended + 1.0)
    assert released == [ended + 1.0]
    _step(clock, at = ended + IDLE)
    assert idle_race.status()["state"] == "measured"
    assert released == [ended + 1.0, ended + IDLE], "a finished race releases at once"


def test_a_deferred_release_stays_owed_and_retries_after_a_pause(_isolated):
    clock = _isolated
    outcomes = [False, RuntimeError("capture in progress"), True]
    calls: list = []

    def release():
        calls.append(clock.t)
        r = outcomes.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    backend = _Stub()
    backend.idle_batch_race_release = release
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    assert idle_race.status()["state"] == "measured"
    first = calls[-1]
    with idle_race._COND:
        assert idle_race._STATE["release_owed"], "a refused release stays owed"
        assert idle_race.poll(first + 0.5) == ("wait", pytest.approx(0.5))
        assert idle_race.poll(first + 1.0)[0] == "release"
    idle_race._release(idle_race._JOB[0])
    with idle_race._COND:
        assert idle_race._STATE["release_owed"], "a raising release stays owed"
    _step(clock, at = clock.t + 1.0)
    with idle_race._COND:
        assert not idle_race._STATE["release_owed"]
        assert idle_race.poll(clock.t + 100)[0] == "idle"
    assert len(calls) == 3


def _stepping_call(decoded: list, preempt_after: int):
    def __call__(
        self,
        *,
        prompt = None,
        callback_on_step_end = None,
        num_inference_steps = 4,
        **kwargs,
    ):
        # diffusers: an interrupt skips the remaining steps, then the VAE still decodes the latents.
        self._interrupt = False
        for i in range(int(num_inference_steps or 4)):
            if self._interrupt:
                continue
            if i == preempt_after:
                with idle_race._COND:
                    idle_race._STATE["running"] = True
                    idle_race._preempt_locked()
            if callback_on_step_end is not None:
                callback_on_step_end(self, i, 1000 - i, {})
        decoded.append(prompt)
        n = 1 if not isinstance(prompt, list) else len(prompt)
        return types.SimpleNamespace(images = [_FakeImage() for _ in range(n)])

    return __call__


@pytest.mark.parametrize("racing", [True, False])
def test_a_preempted_race_render_stops_before_its_decode(
    fake_runtime, tmp_path, monkeypatch, racing
):
    """A race render stopped by a request ends at the step boundary without decoding its batch (the request waits for
    no decode); a user's own cancelled render keeps today's interrupt."""
    decoded: list = []
    monkeypatch.setattr(_FakePipe, "__call__", _stepping_call(decoded, preempt_after = 1))
    backend = _loaded_backend(tmp_path)
    token = idle_race._RACING.set(racing)
    try:
        if racing:
            with pytest.raises(Exception) as stopped:
                backend.generate(prompt = "a race render", width = 512, height = 512, steps = 4, seed = 1)
            assert isinstance(stopped.value, idle_race.Preempted) or "Preempted" in repr(
                stopped.value
            )
            assert decoded == [], "no VAE decode after the preempt"
        else:
            # Only the race's renders are tracked: a user's render never sees the race's preempt.
            backend.generate(prompt = "a user render", width = 512, height = 512, steps = 4, seed = 1)
            assert decoded == ["a user render"]
    finally:
        idle_race._RACING.reset(token)
        with idle_race._COND:
            idle_race._STATE["running"] = False
            idle_race._PREEMPT.clear()
            idle_race._RENDERS.clear()


def test_a_finished_single_image_render_notes_its_step_time(fake_runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(_FakePipe, "__call__", _stepping_call([], preempt_after = -1))
    backend = _loaded_backend(tmp_path)
    backend.generate(prompt = "one", width = 512, height = 512, steps = 4, seed = 1)
    step = idle_race._STATE["step"]
    assert step is not None and step[1] == 512 * 512 and step[0] >= 0
    idle_race._STATE["step"] = None
    backend.generate(prompt = "two", width = 512, height = 512, steps = 4, seed = 1, batch_size = 2)
    assert idle_race._STATE["step"] is None, "a batched render does not size a solo step"


def test_the_idle_race_never_evicts_users_prompt_embeddings():
    """A byte-budgeted prompt cache full of users' entries: the race's renders read it but store nothing, so the next
    user request still hits (the owner's race and user renders store as before)."""
    pytest.importorskip("torch")
    import torch

    from core.inference.diffusion_prompt_cache import PromptCache

    entry = lambda: torch.zeros(1024, dtype = torch.float32)  # noqa: E731 - 4 KiB each
    cache = PromptCache(budget = 3 * 4096)
    for user in ("u0", "u1", "u2"):
        assert cache.put(user, entry())
    token = idle_race._RACING.set(True)
    try:
        for synthetic in ("race solo", "race batch of four"):
            assert cache.get(synthetic, "cpu") is None
            assert cache.put(synthetic, entry()) is False
    finally:
        idle_race._RACING.reset(token)
    assert all(cache.get(user, "cpu") is not None for user in ("u0", "u1", "u2"))
    assert cache.stats["evictions"] == 0 and cache.stats["bypassed"] == 2
    assert (
        cache.put("u3", entry()) and cache.stats["evictions"] == 1
    ), "outside the race it stores as before"


def test_a_new_load_forgets_the_previous_loads_step_and_canvases(_isolated):
    clock = _isolated
    backend = _Stub()
    idle_race.arm(backend, backend._state)
    idle_race.note_step(0.35, 1024, 1024)  # a slow previous model
    assert idle_race.served(1024, 1024)
    fast = _Stub()
    idle_race.arm(fast, fast._state)
    assert idle_race._STATE["step"] is None and not idle_race.served(1024, 1024)
    _user_render(clock, at = 100.0)  # its first render was batched: no step noted
    _step(clock, at = 100.0 + IDLE)
    assert len(fast.runs) == 1 and idle_race.status()["state"] == "measured"


def test_a_slow_load_cools_down_only_itself_on_that_card(_isolated):
    clock = _isolated
    slow = _Stub()
    idle_race.arm(slow, slow._state)
    _user_render(clock, at = 100.0)
    idle_race.note_step(0.35, 512, 512)
    _step(clock, at = 100.0 + IDLE)
    assert slow.runs == [] and idle_race.status()["reason"].startswith("not measured")
    other = _Stub()
    other.plan = dict(other.plan, key = ("cuda:0", "another load", "shape"))
    idle_race.arm(other, other._state)
    _user_render(clock)
    _step(clock, at = clock.t + IDLE)
    assert len(other.runs) == 1, "another model on the same card still races"


def test_a_race_render_marks_no_canvas_as_served(_isolated):
    token = idle_race._RACING.set(True)
    try:
        idle_race.note_step(0.1, 1024, 1024)
    finally:
        idle_race._RACING.reset(token)
    assert idle_race._STATE["step"] is not None and not idle_race.served(1024, 1024)


@pytest.mark.parametrize(
    "state",
    [{"speed_optims": ("compiled",)}, {"cuda_graphs": (object(),)}],
    ids = ["compiled", "graphed"],
)
def test_a_compiled_or_graphed_load_waits_until_a_user_served_the_race_canvas(monkeypatch, state):
    """Its serial warm-up at 1024x1024 would compile (or capture) that canvas and prompt layout inside the slot: the
    race waits until a user's render ran both (a long prompt warms another T5 bucket than the race prompts)."""
    from core.inference import diffusion as dmod

    monkeypatch.setattr(
        dmod,
        "coalesce_prompt_key",
        lambda family, pipe, prompt: ("t5", 256 if len(prompt) < 200 else 512),
    )
    engine = _plan_engine(monkeypatch, **state)
    sig = lambda prompt, guidance, negative = None: dmod._idle_race_signature(
        engine._state, prompt, negative, guidance
    )  # noqa: E731
    idle_race.arm(engine, engine._state)
    idle_race.note_step(0.1, 512, 512, sig("short", 1.0))
    plan = engine.idle_batch_race_plan()
    assert plan["action"] == "wait" and "1024x1024" in plan["reason"]
    idle_race.note_step(0.4, 1024, 1024, sig("long " * 60, 1.0))
    assert engine.idle_batch_race_plan()["action"] == "wait", "another prompt layout"
    idle_race.note_step(0.4, 1024, 1024, sig("short", 7.0))
    assert (
        engine.idle_batch_race_plan()["action"] == "wait"
    ), "another guidance (CFG doubles the batch)"
    idle_race.note_step(0.4, 1024, 1024, sig("short", 1.0, "long " * 60))
    assert engine.idle_batch_race_plan()["action"] == "wait", "another negative prompt layout"
    idle_race.note_step(0.4, 1024, 1024, sig("short", 1.0))
    assert engine.idle_batch_race_plan()["action"] == "run"
    idle_race.disarm()


def test_an_eager_load_races_without_waiting_for_the_canvas(monkeypatch):
    engine = _plan_engine(monkeypatch)
    idle_race.arm(engine, engine._state)
    assert engine.idle_batch_race_plan()["action"] == "run"
    idle_race.disarm()


def test_an_aborted_attempt_drops_only_the_graphs_it_recorded():
    """A batch-2 graph users already replay (another canvas) survives an attempt aborted after it recorded its own."""
    from core.inference import diffusion_cuda_graph as cg

    handle = types.SimpleNamespace(
        _batched = {"user": 2, "other": 3},
        cache = {"user": object(), "other": object()},
        _release = lambda: None,
    )
    handle.drop_batched = types.MethodType(cg.GraphedForward.drop_batched, handle)
    kept = race._batched_keys((handle,))
    handle._batched["race"] = 2  # the aborted attempt's warm-up recorded one
    handle.cache["race"] = object()
    assert race._drop_batched((handle,), 2, kept) == 1
    assert set(handle._batched) == {"user", "other"} and set(handle.cache) == {"user", "other"}
    assert (
        race._drop_batched((handle,), 2, race._batched_keys((handle,))) == 0
    ), "nothing new: nothing dropped"
    assert race._drop_batched((handle,), 2) == 1, "a losing size still drops all of its graphs"


def test_a_race_aborted_mid_size_keeps_a_graph_it_never_recorded(monkeypatch):
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    canvas = race.canvas_token(1024, 1024, 1.0, 4, None)
    handle = _Handle(sizes = (2,), canvas = canvas)
    dropped: list = []
    handle.drop_batched = lambda size = None, keys = None: dropped.append((size, keys)) or 0
    state = types.SimpleNamespace(cuda_graphs = (handle,), speed_optims = ("cuda_graph",))
    calls = {"n": 0}

    def idle():
        calls["n"] += 1
        return calls["n"] < 3  # a request arrives during the size's warm-ups

    race.run_race(
        lambda prompt = None, prompts = None, seeds = None, seed = None, **kw: {
            "images": [
                _Image(hash((p, s)))
                for p, s in zip(list(prompts or [prompt]), list(seeds or [seed]))
            ]
        },
        state,
        idle = idle,
        width = 1024,
        height = 1024,
        steps = 4,
        guidance = 1.0,
        sizes = (2,),
        repeats = 3,
        idle_safe = True,
    )
    assert dropped == [], "the users' batch-2 graph stays"


def test_a_slow_card_races_the_sizes_that_fit_its_time_budget(monkeypatch):
    plan = _Stub().plan
    monkeypatch.setenv(idle_race.MAX_STEP_ENV, "2")
    monkeypatch.setenv(idle_race.MAX_S_ENV, "150")
    # 0.4 s per 1024 step: batch 2 ~56 s, batch 3 ~83 s, batch 4 ~110 s.
    fits, total, reason = idle_race.budget(plan, (2, 3, 4), step = (0.1, _SMALL))
    assert fits == (2, 3) and reason is None and total == pytest.approx(1.6 * (35 + 52))
    monkeypatch.setenv(idle_race.MAX_S_ENV, "50")
    fits, _, reason = idle_race.budget(plan, (2, 3, 4), step = (0.1, _SMALL))
    assert fits == () and reason.startswith("not measured: racing batch 2 would take about 1 min")


def test_sizes_left_out_by_the_budget_are_reported_and_batch_two_still_measured(
    _isolated, monkeypatch
):
    clock = _isolated
    monkeypatch.setenv(idle_race.MAX_STEP_ENV, "2")
    monkeypatch.setenv(idle_race.MAX_S_ENV, "100")
    backend = _Stub(
        body = lambda plan, abort: {
            "sizes": {str(k): {"promoted": True, "persisted": True} for k in plan["sizes"]}
        }
    )
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    idle_race.note_step(0.1, 512, 512)
    _step(clock, at = 100.0 + IDLE)
    found = idle_race.status()
    assert [tuple(r["sizes"]) for r in backend.runs] == [(2,)]
    assert found["state"] == "measured" and found["sizes"] == [2]
    assert found["reason"] == "batch 3, 4 not measured: over this card's time budget"
    assert not idle_race._COOLDOWN, "a partial verdict is no cooldown"


def test_a_forced_eager_forward_never_marks_the_mixed_signature_warm(monkeypatch):
    """Qwen-Image-2.1: an eager (dynamo-off) race warm-up must not authorize a later compiled mixed-length call."""
    pytest.importorskip("torch")
    from core.inference import diffusion_qwenimage21 as q21

    monkeypatch.setattr(q21, "_blocks_compiled", lambda model: True)
    monkeypatch.setattr(race, "stance_supported", lambda: True)
    model = types.SimpleNamespace()
    import torch

    monkeypatch.setattr(
        torch.compiler, "set_stance", lambda *a, **k: contextlib.nullcontext(), raising = False
    )
    with race.dynamo_stance(True):
        assert race.stance_forced_eager()
        q21._note_mixed_forward(model, 4)
    assert q21.MIXED_WARM_ATTR not in model.__dict__
    assert not race.stance_forced_eager()
    q21._note_mixed_forward(model, 4)
    assert model.__dict__[q21.MIXED_WARM_ATTR] == {4}, "a compiled forward still marks it"


def test_only_a_plain_txt2img_render_counts_toward_the_race_readiness():
    """img2img / edit / controlnet denoise the source's size or extra inputs: they never prove the race's signature."""
    import inspect

    from core.inference.diffusion import DiffusionBackend

    src = inspect.getsource(DiffusionBackend.generate)
    block = src[src.index("note_rows = (") : src.index("note_layout = (")]
    assert 'workflow == "txt2img"' in block


def test_a_render_that_recorded_a_graph_or_compiled_leaves_its_canvas_unserved(_isolated):
    idle_race.note_step(0.4, 1024, 1024, ("t5", 256), warm = False)
    assert not idle_race.served(1024, 1024, {("t5", 256)})
    assert idle_race._STATE["step"] is not None, "its step time still sizes the budget"
    idle_race.note_step(0.4, 1024, 1024, ("t5", 256), warm = True)
    assert idle_race.served(1024, 1024, {("t5", 256)})


def test_generate_notes_a_render_warm_only_when_it_recorded_and_compiled_nothing():
    import inspect

    from core.inference.diffusion import DiffusionBackend

    src = inspect.getsource(DiffusionBackend.generate)
    block = src[src.index("note_warm_before = (") : src.index("gen.eta_seconds = _estimate_eta(")]
    assert "cuda_graph.capture_generation(note_index)" in block and "dynamo_graph_count()" in block
    assert "warm = note_warm_before is None" in block


def test_the_idle_race_never_warms_or_records_a_cuda_graph():
    import torch

    from core.inference import diffusion_cuda_graph as cg

    class _Step(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(
            self,
            x,
            return_dict = True,
        ):
            return (self.lin(x),)

    handle = cg.GraphedForward(_Step()).enable()
    recorded: list = []
    handle._capture = lambda args, kwargs, call, key: recorded.append(key)
    x = torch.randn(2, 4)
    token = idle_race._RACING.set(True)
    try:
        with pytest.raises(race.WouldRecord, match = "CUDA graph of _Step"):
            handle(x, return_dict = False)
    finally:
        idle_race._RACING.reset(token)
    assert recorded == [], "refused before anything ran"
    handle(x, return_dict = False)
    assert len(recorded) == 1, "a user's render still records"


@pytest.mark.parametrize("streamed", [False, True])
def test_the_pass_after_a_load_runs_its_steps_and_leaves_no_trace_on_the_cuda_graphs(
    monkeypatch, streamed
):
    """It neither records, nor ends in ``WouldRecord``, nor counts as a warm-up or as a timed step of an image."""
    import torch

    from core.inference import diffusion_cuda_graph as cg

    class _Step(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(
            self,
            x,
            return_dict = True,
        ):
            return (self.lin(x),)

    monkeypatch.delenv(cg.SPEED_CHECK_ENV, raising = False)
    handle = cg.GraphedForward(_Step()).enable()
    if streamed:
        handle.placement = types.SimpleNamespace(
            token = lambda: handle.valid_token, refusal = lambda _stats: None, skip = None
        )
    recorded, timed = [], []
    handle._capture = lambda args, kwargs, call, key: recorded.append(key)
    handle._timed_eager = lambda call, args, kwargs, key: timed.append(key) or call(*args, **kwargs)
    x = torch.randn(2, 4)
    want = handle.module.lin(x)
    before = {
        k: (dict(v) if isinstance(v, dict) else set(v)) for k, v in _graph_books(handle).items()
    }
    with idle_race.idle_render([5]) as stopped:
        assert stopped is not None
        for _ in range(4):
            assert torch.equal(handle(x, return_dict = False)[0], want)
    assert not recorded and not timed and _graph_books(handle) == before
    handle(x, return_dict = False)
    assert (
        bool(timed) is streamed and bool(recorded) is not streamed
    ), "an image's step counts again"


def test_a_first_step_that_stop_ended_is_no_timing_reference(monkeypatch):
    """Left as the warm-up, it made the next image's compiling step the eager reference, and a recording that is no
    faster was kept."""
    import torch

    from core.inference import diffusion_cuda_graph as cg

    class _Step(torch.nn.Module):
        stop = True

        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(
            self,
            x,
            return_dict = True,
        ):
            if self.stop:
                raise RuntimeError("stopped")
            return (self.lin(x),)

    monkeypatch.delenv(cg.SPEED_CHECK_ENV, raising = False)
    handle = cg.GraphedForward(_Step()).enable()
    handle.placement = types.SimpleNamespace(
        token = lambda: handle.valid_token, refusal = lambda _stats: None, skip = None
    )
    x = torch.randn(2, 4)
    with pytest.raises(RuntimeError, match = "stopped"):
        handle(x, return_dict = False)
    assert [state["seen"] for state in handle._judge.values()] == [1]
    cg.forget_first_step([handle, object()])
    assert not handle._judge and not handle._warmed
    handle.module.stop = False
    handle(x, return_dict = False)
    assert [(s["seen"], len(s["eager"])) for s in handle._judge.values()] == [(1, 0)]


def test_a_stop_in_a_warm_up_step_keeps_the_cuda_graphs(monkeypatch):
    """With the whole model on the card, it counted as a failed warm-up and the load rendered without graphs."""
    import torch

    from core.inference import diffusion_cuda_graph as cg
    from core.inference.stop_pacing import StopRequested

    class _Step(torch.nn.Module):
        stop = True

        def forward(
            self,
            x,
            return_dict = True,
        ):
            if self.stop:
                raise StopRequested("stopped")
            return (x,)

    handle = cg.GraphedForward(_Step()).enable()
    handle._render_steps = 4
    recorded = []

    def capture(*_a):
        recorded.append(1)
        raise cg.CaptureRefused("no card")

    handle._capture = capture
    x = torch.randn(2, 4)
    with pytest.raises(StopRequested):
        handle(x, return_dict = False)
    assert handle.stats["real_warmups"] == 1 and not handle.poisoned
    cg.forget_first_step([handle])
    handle.module.stop = False
    for _ in range(4):
        handle(x, return_dict = False)
    assert recorded, "the next image still records"


def _graph_books(handle) -> dict:
    return {
        k: getattr(handle, k)
        for k in ("_judge", "_warmed", "_real_warm", "_render_scopes", "_open_warmups", "cache")
    }


def test_a_size_whose_step_would_record_or_compile_is_skipped_and_smaller_sizes_race(monkeypatch):
    stored = {}
    monkeypatch.setattr(
        race, "record", lambda state, w, h, g, k, v, steps = None: stored.setdefault(k, v) is v
    )

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        rows = list(prompts) if prompts else [prompt]
        if len(rows) == 4:
            raise race.WouldRecord("its step would record a CUDA graph of Flux2Transformer2DModel")
        if len(rows) == 3:
            raise RuntimeError(
                "Detected recompile when torch.compile stance is 'fail_on_recompile'"
            )
        return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    t = {"t": 0.0}

    def clock():
        t["t"] += 1.0
        return t["t"]

    report = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (2, 3, 4),
        repeats = 3,
        clock = clock,
        idle_safe = True,
    )
    four, three = report["sizes"]["4"], report["sizes"]["3"]
    assert four["would_record"] and "record a CUDA graph" in four["skipped"] and 4 not in stored
    assert three["would_record"] and "compile" in three["skipped"] and 3 not in stored
    assert not four.get("memory_refused") and not report.get("aborted")
    assert 2 in stored


def test_an_idle_race_size_timed_under_another_renders_force_eager_is_not_stored(monkeypatch):
    """A video batch's force_eager outranks the race's fail_on_recompile: that size ran eager and raised nothing, so
    its verdict was persisted as if timed on the load's own compiled graphs."""
    import torch

    if not race.stance_supported():
        pytest.skip("torch has no compiler.set_stance")
    stored = {}
    monkeypatch.setattr(
        race, "record", lambda state, w, h, g, k, v, steps = None: stored.setdefault(k, v) is v
    )

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        rows = list(prompts) if prompts else [prompt]
        with race.dynamo_stance(False, no_compile = True):
            if len(rows) == 3:
                with race.process_stance("force_eager"):  # a video batch on its own backend lock
                    pass
            return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    t = {"t": 0.0}

    def clock():
        t["t"] += 1.0
        return t["t"]

    torch.compiler.set_stance("default")
    try:
        report = race.run_race(
            generate,
            types.SimpleNamespace(cuda_graphs = ()),
            idle = lambda: True,
            width = 512,
            height = 512,
            sizes = (2, 3),
            repeats = 3,
            clock = clock,
            idle_safe = True,
        )
    finally:
        torch.compiler.set_stance("default")
    three = report["sizes"]["3"]
    assert three["would_record"] and not three["persisted"] and 3 not in stored
    assert "stronger torch.compile stance" in three["skipped"]
    assert 2 in stored


def test_an_idle_race_render_that_keeps_dynamo_on_fails_on_recompile(monkeypatch):
    import torch

    seen: list = []

    class _Stance:
        def __init__(self, name) -> None:
            seen.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.compiler, "set_stance", _Stance, raising = False)
    with race.dynamo_stance(False, no_compile = True):
        pass
    with race.dynamo_stance(True, no_compile = True):
        pass
    with race.dynamo_stance(False):
        pass
    assert seen == ["fail_on_recompile", "force_eager"]


@pytest.mark.parametrize("racing", [False, True])
def test_the_idle_race_queues_no_cutlass_row_race(monkeypatch, racing):
    import torch

    from core.inference import diffusion_int8_gemm as gemm

    seen: list = []
    monkeypatch.setattr(gemm, "_defer_note_rows", lambda *a: seen.append("defer"))
    monkeypatch.setattr(gemm, "_live_race_later", lambda *a: seen.append("later"))
    monkeypatch.setattr(gemm, "_live_row_race", lambda *a: seen.append("live"))
    monkeypatch.setitem(gemm._CUT_DEFER_KEYS, None, {("k",)})
    monkeypatch.setitem(gemm._CUT_PLAN, None, {("k",): {4096: "tile"}})
    monkeypatch.setitem(gemm._CUT_LIVE_LATER, None, {"want": [], "hooked": False, "owner": 1})
    a = torch.zeros(1088, 8, dtype = torch.int8)
    token = idle_race._RACING.set(racing)
    try:
        try:
            gemm._run(a, torch.zeros(8, 8, dtype = torch.int8), None, None, None)
        except Exception:  # noqa: BLE001 - the GEMM needs CUDA; only the bookkeeping before it is tested
            pass
    finally:
        idle_race._RACING.reset(token)
    assert seen == ([] if racing else ["defer", "later"])


def test_every_race_render_blocks_the_engines_oom_retry(monkeypatch):
    """A one-image OOM in the serial arm must reach the capacity rule, not retry inside that arm's clock."""
    from core.inference.diffusion_batched import oom_split_blocked

    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    seen = []

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        rows = list(prompts) if prompts else [prompt]
        seen.append((len(rows), oom_split_blocked()))
        return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    t = {"t": 0.0}

    def clock():
        t["t"] += 1.0
        return t["t"]

    race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (2,),
        repeats = 2,
        clock = clock,
    )
    assert any(n == 1 for n, _ in seen) and any(n == 2 for n, _ in seen)
    assert all(blocked for _, blocked in seen), seen


def _spells(
    monkeypatch,
    *,
    stop_at,
    between = lambda state, finished: None,
    spells = 40,
):
    """Race batch 2 in idle spells of ``stop_at`` calls each: (calls spent, report of the last spell, finished)."""
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    state = types.SimpleNamespace(cuda_graphs = (), speed_optims = ())
    now, spell, total, finished = {"t": 0.0}, {"n": 0}, 0, {}

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        spell["n"] += 1
        if spell["n"] > stop_at:
            raise RuntimeError("Diffusion generation was cancelled.")
        rows = list(prompts) if prompts else [prompt]
        now["t"] += 1.0 if len(rows) == 1 else 1.5
        return {"images": [_Image(hash((p, s))) for p, s in zip(rows, list(seeds or [seed]))]}

    for _ in range(spells):
        spell["n"] = 0
        report = race.run_race(
            generate,
            state,
            idle = lambda: spell["n"] <= stop_at,
            width = 1024,
            height = 1024,
            steps = 4,
            guidance = 1.0,
            sizes = (2,),
            repeats = 5,
            clock = lambda: now["t"],
            idle_safe = True,
            finished = finished,
        )
        total += min(spell["n"], stop_at)
        if not report.get("aborted"):
            break
        between(state, finished)
    return total, report, finished


def test_an_aborted_size_goes_on_from_its_finished_repeats(monkeypatch):
    """Warm-ups (2 calls), five repeats (3 calls each) and the checks never fit a spell of 12 calls: each spell
    started the size from zero, so a user who came back often paid for the race and never got a verdict."""
    _, whole, _ = _spells(monkeypatch, stop_at = 1000)
    calls, report, finished = _spells(monkeypatch, stop_at = 12)
    assert not report.get("aborted") and calls <= 36
    assert report["sizes"]["2"]["promoted"] and report["sizes"]["2"]["repeats"] == 5
    drop = lambda verdict: {k: v for k, v in verdict.items() if k != "t"}  # noqa: E731
    assert drop(report["sizes"]["2"]) == drop(whole["sizes"]["2"]), "the verdict of one long spell"
    assert finished == {}


def _kernel_race_wins():
    """The deferred INT8 race's worker runs one winning unit; the next user render switches to the winner."""
    int8_defer.schedule(0, [lambda: 1], None, before = lambda: True, after = lambda: None)
    int8_defer.render_begin()
    int8_defer.render_end()
    deadline = time.monotonic() + 30
    while not int8_defer.refresh_pending() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert int8_defer.refresh_pending()
    assert int8_defer.render_begin()
    int8_defer.render_end()


@pytest.mark.parametrize("change", ["graphs", "load", "kernels"])
def test_finished_repeats_never_mix_with_a_load_that_runs_differently(monkeypatch, change):
    seen = []

    def between(state, finished):
        seen.append(len(finished[2][1]["batched"]))
        if change == "graphs":
            state.speed_optims = (*state.speed_optims, "fused")
        elif change == "load":
            state.transformer_quant = f"int8-{len(seen)}"
        else:
            _kernel_race_wins()

    int8_defer._reset_for_tests()
    monkeypatch.setenv(int8_defer.IDLE_ENV, "0")
    try:
        _spells(monkeypatch, stop_at = 12, between = between, spells = 3)
    finally:
        int8_defer._reset_for_tests()
    assert seen == [3, 3, 3], "every spell starts the size again"


def test_the_idle_race_hands_one_store_to_every_spell_of_a_load(_isolated):
    clock = _isolated

    def body(plan, abort):
        plan["finished"][2] = "kept"
        if len(backend.runs) == 1:
            _request_arrives()
            return {"aborted": True, "sizes": {}}
        return {"sizes": {str(k): {"promoted": False, "persisted": True} for k in plan["sizes"]}}

    backend = _Stub(body = body)
    idle_race.arm(backend, backend._state)
    _user_render(clock, at = 100.0)
    _step(clock, at = 100.0 + IDLE)
    _step(clock, at = clock.t + IDLE)
    first, second = (run["finished"] for run in backend.runs)
    assert first is second and second == {2: "kept"}
