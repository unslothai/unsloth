# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU only: timings, card and capability are faked; the measuring child runs inline unless a test spawns a real one."""

from __future__ import annotations

import os
import sys
import time
import types

import pytest

pytest.importorskip("torch")

import core.inference.diffusion_precision_race as r
import core.inference.diffusion_transformer_quant as tq
from core.inference.diffusion_transformer_quant import TQ_FP8, TQ_INT8, TQ_MXFP8, TQ_NVFP4

CARD = "cuda:0"


class _FakeNamespace:
    def __init__(self):
        self.table: dict = {}
        self.puts = 0

    def get(self, card, key):
        return self.table.get((card, key))

    def put(self, card, key, value):
        self.puts += 1
        self.table[(card, key)] = value
        return True


@pytest.fixture(autouse = True)
def _isolated(monkeypatch):
    monkeypatch.delenv(r.RACE_ENV, raising = False)
    monkeypatch.delenv(r.BUDGET_ENV, raising = False)
    ns = _FakeNamespace()
    monkeypatch.setattr(r, "_namespace", lambda: ns)
    monkeypatch.setattr(r, "_room_for_race", lambda target, groups, tokens: ("Fake GPU", None))
    monkeypatch.setattr(tq, "_smoke_cache_device_key", lambda device, ordinal = None: CARD)
    monkeypatch.setattr(r, "IDLE_S", 0.0)
    monkeypatch.setattr(r, "_POLL_S", 0.0)
    monkeypatch.setattr(r, "studio_busy", lambda: False)
    monkeypatch.setattr(r, "CHILD_POLL_S", 0.01, raising = False)
    monkeypatch.setattr(r, "_card_index", lambda target: 0, raising = False)
    monkeypatch.setattr(r, "_card_identity", lambda index: ("Fake GPU", ""), raising = False)
    monkeypatch.setattr(r, "_spawn_child", _inline_spawn, raising = False)
    monkeypatch.setattr(r, "_transformer_class", lambda name: _Cls, raising = False)
    r.clear_active()
    r.cancel_idle()
    yield ns
    r.clear_active()
    r.cancel_idle()


class _Killed(Exception):
    """An inline child's stand-in for SIGKILL."""


def _inline_steps(child):
    rows = []
    real = r._child_emitter(child["out"])

    def emit(**row):
        rows.append(row)
        real(**row)

    target = types.SimpleNamespace(**child["target"])
    child = r._child_shapes(child, emit)
    if child is None:
        return
    for fmt in child["formats"]:
        try:
            r._child_measure({**child, "formats": [fmt]}, target, emit)
        except _Killed:
            return
        except Exception as exc:  # noqa: BLE001
            emit(error = repr(exc))
            return
        if rows and rows[-1].get("timeout"):
            return
        yield


class _InlineProc:
    """A fake child: each ``is_alive`` poll runs one arm, as a real child finishes arms between the parent's polls."""

    pid = -1
    exitcode = 0

    def __init__(self, child):
        self.steps = _inline_steps(child)
        self.done = False

    def is_alive(self):
        if self.done:
            return False
        try:
            next(self.steps)
            return True
        except StopIteration:
            self.done = True
            return False

    def kill(self):
        self.done = True

    def join(self, timeout = None):
        pass


def _inline_spawn(child, on_start):
    on_start(_InlineProc(child))
    return True


_REAL_SPAWN_CHILD = getattr(r, "_spawn_child", None)
_REAL_STUDIO_BUSY = r.studio_busy


def _fake_child_entry(job):
    folder = os.environ["PRECISION_RACE_TEST_DIR"]
    open(os.path.join(folder, f"child_{os.getpid()}"), "w", encoding = "utf-8").close()
    r._transformer_class = lambda name: _Cls
    emit = r._child_emitter(job["out"])
    job = r._child_shapes(job, emit)
    times = {"bf16": 10.0, "int8": 13.0, "fp8": 12.0}
    for fmt in job["formats"]:
        hung = os.path.join(folder, "hung")
        if (
            fmt == "int8"
            and os.environ.get("PRECISION_RACE_TEST_HANG")
            and not os.path.exists(hung)
        ):
            open(hung, "w", encoding = "utf-8").close()
            time.sleep(300)
        emit(fmt = fmt, ms = times[fmt])


def _groups():
    return (
        r.GemmGroup("blocks.0.ff.w1", 3072, 12288, 20),
        r.GemmGroup("blocks.0.attn.to_q", 3072, 3072, 20),
        r.GemmGroup("blocks.0.attn.add_q_proj", 3072, 3072, 20, text = True),
    )


def _timer(per_format):
    calls = []

    def timer(fmt, groups, target, family, tokens, deadline):
        calls.append(fmt)
        value = per_format.get(fmt)
        return None if value is None else float(value) * r.MAX_GROUPS / max(len(groups), 1)

    timer.calls = calls
    return timer


def test_bf16_kept_only_when_every_quant_format_is_slower_by_the_margin():
    d = r.decide({"bf16": 10.0, "int8": 12.0, "fp8": 11.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
    assert d.keep_bf16 and d.first is None
    assert "bf16 kept" in d.reason and "int8" in d.reason and "fp8" in d.reason


def test_bf16_not_kept_when_one_format_is_inside_the_margin():
    d = r.decide({"bf16": 10.0, "int8": 12.0, "fp8": 10.3}, (TQ_INT8, TQ_FP8), fp8_gate = False)
    assert not d.keep_bf16 and d.first is None and d.reason is None


def test_int8_stays_first_on_a_consumer_card_unless_measured_slower():
    d = r.decide({"bf16": 20.0, "int8": 10.0, "fp8": 14.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
    assert d == r.PrecisionDecision()


def test_fp8_moves_first_only_when_faster_and_its_accuracy_gate_passed():
    times = {"bf16": 20.0, "int8": 14.0, "fp8": 10.0}
    d = r.decide(times, (TQ_INT8, TQ_FP8, TQ_MXFP8), fp8_gate = True)
    assert d.first == TQ_FP8 and not d.keep_bf16 and "fp8 picked" in d.reason
    assert r.decide(times, (TQ_INT8, TQ_FP8, TQ_MXFP8), fp8_gate = False).first is None


def test_fp8_does_not_jump_int8_inside_the_margin():
    d = r.decide({"bf16": 20.0, "int8": 10.2, "fp8": 10.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
    assert d.first is None


def test_ampere_rung_has_no_fp8_to_move():
    d = r.decide({"bf16": 20.0, "int8": 14.0, "fp8": 1.0}, (TQ_INT8,), fp8_gate = True)
    assert d.first is None and not d.keep_bf16


def test_an_unraced_head_is_never_overruled():
    times = {"bf16": 1.0, "int8": 14.0, "fp8": 10.0}
    assert r.decide(times, (TQ_NVFP4, TQ_INT8, TQ_FP8), fp8_gate = True) == r.PrecisionDecision()


def test_missing_bf16_or_head_timing_decides_nothing():
    assert r.decide({"int8": 1.0}, (TQ_INT8,), fp8_gate = True) == r.PrecisionDecision()
    assert (
        r.decide({"bf16": 1.0, "fp8": 9.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
        == r.PrecisionDecision()
    )


def test_run_race_respects_its_wall_clock_budget():
    def timer(fmt, groups, target, family, tokens, deadline):
        return 1.0

    v = r.run_race(object(), "flux.1", _groups(), (TQ_INT8,), budget = 1e-6, timer = timer)
    assert v.status == r.STATUS_BUDGET


def test_a_format_that_does_not_build_is_left_out():
    v = r.run_race(
        object(), "flux.1", _groups(), (TQ_INT8, TQ_FP8), timer = _timer({"bf16": 10.0, "int8": 8.0})
    )
    assert v.status == r.STATUS_MEASURED and set(v.times_ms) == {"bf16", "int8"}


def test_gemm_groups_skip_modulation_and_mark_text_rows():
    import torch

    model = torch.nn.Module()
    blocks = torch.nn.ModuleList()
    for _ in range(3):
        b = torch.nn.Module()
        b.norm1 = torch.nn.Module()
        b.norm1.linear = torch.nn.Linear(1024, 6144)
        b.to_q = torch.nn.Linear(1024, 1024)
        b.add_q_proj = torch.nn.Linear(1024, 1024)
        b.small = torch.nn.Linear(64, 1024)
        blocks.append(b)
    model.blocks = blocks
    groups = r.gemm_groups(model, 512)
    names = {g.fqn: g for g in groups}
    assert set(names) == {"blocks.0.to_q", "blocks.0.add_q_proj"}
    assert names["blocks.0.to_q"].count == 3 and not names["blocks.0.to_q"].text
    assert (
        names["blocks.0.add_q_proj"].text
        and names["blocks.0.add_q_proj"].rows(4096) == r.TEXT_TOKENS
    )
    assert groups[0].fqn == "blocks.0.to_q"


def _activate(family, times):
    r.set_active(
        CARD,
        family,
        r.PrecisionVerdict(status = r.STATUS_MEASURED, times_ms = times, card_name = "Fake GPU"),
    )


def _target():
    import torch
    return types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.bfloat16, ordinal = None)


@pytest.fixture
def _cuda_card(monkeypatch):
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda target: True)

    def at(cap):
        monkeypatch.setattr(tq, "_target_capability", lambda target: cap)

    return at


def test_auto_order_moves_fp8_first_on_a_measured_win_for_a_gated_family():
    family = "flux.1"
    assert tq.fp8_accuracy_gated(family)
    assert tq._auto_scheme_order(family, "cuda", (8, 9))[0] == TQ_INT8
    _activate(family, {"bf16": 20.0, "int8": 14.0, "fp8": 10.0})
    assert tq._auto_scheme_order(family, "cuda", (8, 9))[:2] == (TQ_FP8, TQ_INT8)
    assert tq._auto_scheme_order(family, "cuda", (8, 9), measured = False)[0] == TQ_INT8


def test_auto_order_keeps_int8_for_a_family_without_an_fp8_record():
    family = "hunyuanimage-2.1"
    assert not tq.fp8_accuracy_gated(family)
    _activate(family, {"bf16": 20.0, "int8": 14.0, "fp8": 10.0})
    assert tq._auto_scheme_order(family, "cuda", (8, 9))[0] == TQ_INT8


def test_auto_order_unchanged_when_the_verdict_matches_todays_pick():
    family = "flux.1"
    before = tq._auto_scheme_order(family, "cuda", (8, 9))
    _activate(family, {"bf16": 20.0, "int8": 10.0, "fp8": 14.0})
    assert tq._auto_scheme_order(family, "cuda", (8, 9)) == before


def test_auto_order_ignores_the_verdict_when_the_race_is_off(monkeypatch):
    family = "flux.1"
    _activate(family, {"bf16": 20.0, "int8": 14.0, "fp8": 10.0})
    monkeypatch.setenv(r.RACE_ENV, "0")
    assert tq._auto_scheme_order(family, "cuda", (8, 9))[0] == TQ_INT8


def test_explicit_requests_never_read_the_verdict(monkeypatch):
    family = "flux.1"
    _activate(family, {"bf16": 1.0, "int8": 14.0, "fp8": 10.0})
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda target: True)
    monkeypatch.setattr(tq, "_family_denied", lambda *a, **k: False)
    monkeypatch.setattr(tq, "_scheme_supported", lambda *a, **k: True)
    assert tq.select_transformer_quant_scheme(_target(), TQ_INT8, family = family) == TQ_INT8


def test_measured_keeps_bf16_reason_reads_the_card_verdict(_cuda_card):
    _cuda_card((10, 0))
    family = "flux.3-klein"
    assert tq.measured_keeps_bf16_reason(_target(), family) is None
    _activate(family, {"bf16": 10.0, "int8": 12.0, "fp8": 11.0})
    reason = tq.measured_keeps_bf16_reason(_target(), family)
    assert reason and "bf16 kept" in reason and "Fake GPU" in reason


def test_measured_keeps_bf16_reason_none_off_cuda_or_when_off(_cuda_card, monkeypatch):
    _cuda_card((10, 0))
    family = "flux.3-klein"
    _activate(family, {"bf16": 10.0, "int8": 12.0, "fp8": 11.0})
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda target: False)
    assert tq.measured_keeps_bf16_reason(_target(), family) is None
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda target: True)
    monkeypatch.setenv(r.RACE_ENV, "off")
    assert tq.measured_keeps_bf16_reason(_target(), family) is None


def _fam(name):
    from core.inference.diffusion_families import _FAMILIES
    return next(f for f in _FAMILIES if f.name == name)


def test_without_a_verdict_the_b200_rule_stays_todays_pick(_cuda_card, monkeypatch):
    from core.inference import diffusion as D

    monkeypatch.setattr(D, "family_compiles_regionally", lambda fam: True)
    fam = _fam("flux.3-klein")
    _cuda_card((10, 0))
    reason = D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target())
    assert reason and "sm_100" in reason
    _cuda_card((12, 0))
    assert D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target()) is None
    _cuda_card((10, 0))
    assert D._auto_keeps_bf16_reason(fam, "gguf", fam.base_repo, _target()) is None


def test_a_verdict_for_this_card_and_model_replaces_the_b200_rule(_cuda_card, monkeypatch):
    from core.inference import diffusion as D

    monkeypatch.setattr(D, "family_compiles_regionally", lambda fam: True)
    fam = _fam("flux.3-klein")
    _cuda_card((10, 0))
    _activate("flux.3-klein", {"bf16": 12.0, "int8": 9.0, "fp8": 10.0})
    assert D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target()) is None
    _activate("flux.3-klein", {"bf16": 10.0, "int8": 12.0, "fp8": 11.0})
    reason = D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target())
    assert reason and "measured faster" in reason and "sm_100)" not in reason
    _cuda_card((12, 0))
    assert "measured faster" in D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target())
    r.set_active(
        CARD,
        "flux.3-klein",
        r.PrecisionVerdict(
            status = r.STATUS_MEASURED, times_ms = {"bf16": 12.0, "int8": 9.0}, advisory = True
        ),
    )
    _cuda_card((10, 0))
    assert "sm_100" in D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target())


def test_measured_int8_win_keeps_the_ladder(_cuda_card, monkeypatch):
    from core.inference import diffusion as D

    _cuda_card((10, 0))
    monkeypatch.setattr(D, "family_compiles_regionally", lambda fam: True)
    fam = _fam("qwen-image-2.1")
    _activate("qwen-image-2.1", {"bf16": 58.0, "int8": 43.1, "fp8": 46.4})
    assert D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target()) is None


def test_turing_measured_fp16_win_drops_the_auto_int8(monkeypatch):
    import torch

    family = "z-image"
    t4 = types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.float16, ordinal = None)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: (7, 5))
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    base = tq.turing_auto_int8_reason(t4, family)
    assert base is not None
    fits = lambda: True  # noqa: E731
    _activate(family, {"bf16": 20.0, "int8": 12.0})
    assert tq.turing_auto_int8_reason(t4, family, dense_resident = fits) == base
    assert tq.turing_measured_fp16_reason(t4, family) is None
    _activate(family, {"bf16": 10.0, "int8": 12.0})
    assert tq.turing_auto_int8_reason(t4, family, dense_resident = fits) is None
    # Resident GEMM timings say nothing about a streamed fp16 build: unproven fit keeps int8.
    assert tq.turing_auto_int8_reason(t4, family) == base
    assert tq.turing_auto_int8_reason(t4, family, dense_resident = lambda: False) == base
    why = tq.turing_measured_fp16_reason(t4, family)
    assert why and why.startswith("fp16 kept")
    assert tq.turing_auto_int8_reason(t4, family, measured = False) == base


def test_annotate_only_states_the_verdict_that_was_engaged(_cuda_card, monkeypatch):
    from core.inference import diffusion as D

    _cuda_card((8, 9))
    _activate("flux.1", {"bf16": 20.0, "int8": 14.0, "fp8": 10.0})
    resolved = {
        "transformer_quant": {"value": "fp8", "source": "auto", "reason": "dense fast path"}
    }
    D._annotate_precision_race(resolved, _target(), _fam("flux.1"))
    entry = resolved["transformer_quant"]
    assert entry["measured"]["times_ms"]["fp8"] == 10.0
    assert entry["reason"].startswith("dense fast path; fp8 picked")
    resolved = {"transformer_quant": {"value": "int8", "source": "auto", "reason": "x"}}
    D._annotate_precision_race(resolved, _target(), _fam("flux.1"))
    assert (
        resolved["transformer_quant"]["reason"] == "x"
        and "measured" in resolved["transformer_quant"]
    )
    resolved = {"transformer_quant": {"value": "int8", "source": "explicit", "reason": "x"}}
    D._annotate_precision_race(resolved, _target(), _fam("flux.1"))
    assert "measured" not in resolved["transformer_quant"]


def test_fp8_needs_a_wide_lead_over_int8():
    assert (
        r.decide(
            {"bf16": 190.0, "int8": 123.0, "fp8": 115.0}, (TQ_INT8, TQ_FP8), fp8_gate = True
        ).first
        is None
    )
    assert (
        r.decide(
            {"bf16": 190.0, "int8": 123.0, "fp8": 100.0}, (TQ_INT8, TQ_FP8), fp8_gate = True
        ).first
        == TQ_FP8
    )


def test_eager_env_forces_eager_arms(monkeypatch):
    monkeypatch.setenv(r.EAGER_ENV, "1")
    assert r._compiled_arms(_target()) is False


class _Cls:
    calls: list = []

    @classmethod
    def load_config(cls, base, **kw):
        cls.calls.append(kw)
        return {"hidden": 1024}

    @staticmethod
    def from_config(config):
        import torch

        m = torch.nn.Module()
        m.blocks = torch.nn.ModuleList([torch.nn.Linear(1024, 4096) for _ in range(2)])
        m.out = torch.nn.Linear(4096, 1024)
        return m


def _arms(per_format, *, on_call = None):
    calls = []

    def arm(
        fmt,
        groups,
        target,
        family,
        tokens,
        deadline,
        abort = None,
        **_kw,
    ):
        calls.append(fmt)
        if on_call is not None:
            on_call(fmt, abort)
        value = per_format.get(fmt)
        return None if value is None else float(value)

    arm.calls = calls
    return arm


@pytest.fixture
def _card10(monkeypatch, _cuda_card):
    _cuda_card((10, 0))
    monkeypatch.setattr(tq, "_SMOKE_CACHE", {})
    monkeypatch.setattr(r, "_compiled_arms", lambda target: True)
    _Cls.calls = []


def _boom(*a, **k):
    raise AssertionError("the load path must never time or compile")


def test_the_load_path_never_measures(monkeypatch, _card10):
    from core.inference import diffusion as D

    import torch

    monkeypatch.setattr(r, "_arm_ms", _boom)
    monkeypatch.setattr(r, "run_race", _boom)
    monkeypatch.setattr(r, "run_idle_job", _boom)
    monkeypatch.setattr(r, "_meta_model", _boom)
    monkeypatch.setattr(r, "_spawn_child", _boom)
    monkeypatch.setattr(torch, "compile", _boom)
    assert r.prepare_for_load(_fam("flux.3-klein"), _target(), "x", _Cls) is None
    assert r.active_verdict(CARD, "flux.3-klein") is None
    assert _Cls.calls and all(kw.get("local_files_only") is True for kw in _Cls.calls)
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    backend._target_for_ordinal = lambda *a, **k: _target()
    monkeypatch.setattr(D, "_family_model_class", lambda diffusers, name: _Cls)
    fam = _fam("flux.3-klein")
    backend._settle_precision_race(fam, fam.base_repo, "pipeline", {})
    assert tq._auto_scheme_order("flux.3-klein", "cuda", (10, 0))[0] == TQ_INT8


def test_a_verdict_measured_while_idle_applies_from_the_next_load(_isolated, monkeypatch, _card10):
    family = "flux.3-klein"
    monkeypatch.setattr(r, "_arm_ms", _arms({"bf16": 10.0, "int8": 13.0, "fp8": 12.0}))
    job = r.queue_after_load(_fam(family), _target(), "x", _Cls, start = False)
    assert job is not None and r.resolved_entry(CARD, family)["state"] == "pending"
    r.run_idle_job(job)
    assert _isolated.puts == 1
    entry = r.resolved_entry(CARD, family)
    assert entry["state"] == "measured, applies next load" and entry["times_ms"]["bf16"] > 0
    assert r.active_verdict(CARD, family) is None
    assert tq.measured_keeps_bf16_reason(_target(), family) is None
    r.cancel_idle()
    v = r.prepare_for_load(_fam(family), _target(), "x", _Cls)
    assert v is not None and v.cached and not v.advisory
    assert "bf16 kept" in tq.measured_keeps_bf16_reason(_target(), family)
    assert r.resolved_entry(CARD, family)["state"] == "in use"
    assert r.queue_after_load(_fam(family), _target(), "x", _Cls, start = False) is None


def test_a_request_during_the_race_aborts_it_and_it_resumes_when_idle(
    _isolated, monkeypatch, _card10
):
    busy = {"on": False, "polls": 0}

    def studio_busy():
        if busy["on"]:
            busy["polls"] += 1
            if busy["polls"] >= 3:
                busy["on"] = False
            return True
        return False

    monkeypatch.setattr(r, "studio_busy", studio_busy)
    seen = {"int8": 0}

    def on_call(fmt, abort):
        if fmt == "int8":
            seen["int8"] += 1
            if seen["int8"] == 1:
                busy["on"] = True
                raise _Killed

    arm = _arms({"bf16": 10.0, "int8": 7.0, "fp8": 9.0}, on_call = on_call)
    monkeypatch.setattr(r, "_arm_ms", arm)
    job = r.queue_after_load(_fam("flux.3-klein"), _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert job.aborts == 1
    assert arm.calls == ["bf16", "int8", "int8", "fp8"]
    assert busy["polls"] >= 3
    assert r.resolved_entry(CARD, "flux.3-klein")["state"] == "measured, applies next load"


def test_an_arm_that_ends_after_a_request_is_void(_isolated, monkeypatch, _card10):
    busy = {"on": False}
    monkeypatch.setattr(r, "studio_busy", lambda: busy["on"])

    def on_call(fmt, abort):
        if fmt == "int8" and len(arm.calls) == 2:
            busy["on"] = True

    arm = _arms({"bf16": 10.0, "int8": 7.0, "fp8": 9.0}, on_call = on_call)
    monkeypatch.setattr(r, "_arm_ms", arm)
    job = r.queue_after_load(_fam("flux.3-klein"), _target(), "x", _Cls, start = False)
    real_wait = r._wait_idle

    def wait(j):
        busy["on"] = False
        return real_wait(j)

    monkeypatch.setattr(r, "_wait_idle", wait)
    r.run_idle_job(job)
    assert arm.calls == ["bf16", "int8", "int8", "fp8"] and job.aborts == 1


def test_cancel_on_unload_stops_the_idle_race(_isolated, monkeypatch, _card10):
    def on_call(fmt, abort):
        r.cancel_idle()
        raise _Killed

    monkeypatch.setattr(r, "_arm_ms", _arms({"bf16": 10.0}, on_call = on_call))
    job = r.queue_after_load(_fam("flux.3-klein"), _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert job.cancelled and _isolated.puts == 0
    assert r.resolved_entry(CARD, "flux.3-klein") is None


def test_kill_switch_and_force(_isolated, monkeypatch, _card10):
    monkeypatch.setattr(r, "_arm_ms", _arms({"bf16": 10.0, "int8": 9.0, "fp8": 9.5}))
    monkeypatch.setenv(r.RACE_ENV, "0")
    assert r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, start = False) is None
    assert r.prepare_for_load(_fam("flux.1"), _target(), "x", _Cls) is None
    monkeypatch.delenv(r.RACE_ENV)
    r.run_idle_job(r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, start = False))
    assert _isolated.puts == 1
    assert r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, start = False) is None
    monkeypatch.setenv(r.RACE_ENV, "force")
    assert r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, start = False) is not None
    assert r.prepare_for_load(_fam("flux.1"), _target(), "x", _Cls) is None


def test_budget_overrun_twice_or_no_room_saves_nothing(_isolated, monkeypatch, _card10):
    def over(fmt, *a, **k):
        raise TimeoutError

    monkeypatch.setattr(r, "_arm_ms", over)
    job = r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert job.overruns == 2 and job.status["state"] == "skipped" and _isolated.puts == 0
    monkeypatch.setattr(r, "_arm_ms", _arms({"bf16": 10.0, "int8": 9.0}))
    monkeypatch.setattr(
        r, "_room_for_race", lambda *a: ("Fake GPU", "not enough free VRAM for the race")
    )
    job = r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert job.status["state"] == "skipped" and _isolated.puts == 0


def test_cache_keys_keep_card_formats_arm_and_shapes_apart(monkeypatch, _card10):
    plan = r._plan_for_load(_fam("flux.1"), _target(), "x", _Cls)
    assert plan.key.startswith("flux.1|fp8+int8|compiled|")
    monkeypatch.setattr(r, "_compiled_arms", lambda target: False)
    assert r._plan_for_load(_fam("flux.1"), _target(), "x", _Cls).key != plan.key
    assert r.config_signature({"hidden": 1024}) != r.config_signature({"hidden": 2048})


def test_loads_the_race_never_decides_for(monkeypatch, _card10):
    from core.inference import diffusion as D

    # CI shards without diffusers: the class lookup is all this needs from it.
    monkeypatch.setitem(sys.modules, "diffusers", types.ModuleType("diffusers"))
    monkeypatch.setattr(D, "_family_model_class", lambda diffusers, name: _Cls)

    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    backend._target_for_ordinal = lambda *a, **k: _target()
    fam = _fam("flux.1")
    assert (
        backend._precision_race_target(
            fam, fam.base_repo, "pipeline", {"transformer_quant": "int8"}
        )
        is None
    )
    assert (
        backend._precision_race_target(fam, fam.base_repo, "pipeline", {"speed_mode": "off"})
        is None
    )
    assert backend._precision_race_target(fam, fam.base_repo, "gguf", {}) is None
    assert backend._precision_race_target(_fam("sdxl"), "x", "pipeline", {}) is None
    assert (
        backend._precision_race_target(
            fam, fam.base_repo, "pipeline", {"transformer_quant": "auto"}
        )
        is not None
    )
    assert r._plan_for_load(_fam("qwen-image-2.1"), _target(), "x", _Cls) is None


def test_a_load_the_race_skips_clears_the_verdict_on_every_card(monkeypatch):
    from core.inference import diffusion as D

    verdict = r.PrecisionVerdict(status = r.STATUS_MEASURED, times_ms = {"bf16": 1.0, "int8": 2.0})
    r.set_active("cuda:1", "flux.1", verdict)
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    backend._precision_race_target = lambda *a, **k: None
    backend._settle_precision_race(_fam("flux.1"), "x", "pipeline", {"transformer_quant": "int8"})
    assert r.active_verdict("cuda:1", "flux.1") is None


def test_a_fused_swiglu_class_is_skipped_while_idle(_isolated, monkeypatch, _card10):
    import torch

    class QwenImage21SwiGLUFeedForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1024, 4096)

    class _Fused(_Cls):
        @staticmethod
        def from_config(config):
            m = torch.nn.Module()
            m.ff = QwenImage21SwiGLUFeedForward()
            return m

    monkeypatch.setattr(r, "_arm_ms", _boom)
    job = r.queue_after_load(_fam("flux.1"), _target(), "x", _Fused, start = False)
    r.run_idle_job(job)
    assert job.status["state"] == "skipped" and _isolated.puts == 0


def test_a100_verdict_is_reported_but_never_applied(_isolated, monkeypatch, _cuda_card):
    _cuda_card((8, 0))
    monkeypatch.setattr(tq, "_SMOKE_CACHE", {})
    monkeypatch.setattr(r, "_arm_ms", _arms({"bf16": 10.0, "int8": 13.0}))
    r.run_idle_job(r.queue_after_load(_fam("flux.3-klein"), _target(), "x", _Cls, start = False))
    v = r.prepare_for_load(_fam("flux.3-klein"), _target(), "x", _Cls)
    assert v is not None and v.advisory
    assert tq.measured_keeps_bf16_reason(_target(), "flux.3-klein") is None
    entry = r.resolved_entry(CARD, "flux.3-klein")
    assert entry["advisory"] is True and entry["state"] == "advisory"


def test_cache_release_goes_through_the_capture_gate(monkeypatch):
    import torch

    from core.inference import diffusion_cuda_graph as cg

    released = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cg, "release_cached_outside_capture", lambda: released.append(1))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("ungated empty_cache"))
    r._empty_cache()
    assert released == [1]


def test_the_child_primes_cutlass_into_the_races_own_cache(monkeypatch, tmp_path):
    import json

    from core.inference import diffusion_int8_gemm as g

    shared = tmp_path / "diffusion_int8_cutlass_race.json"
    shared.write_text(json.dumps({"studio": {"s": 1}}))
    monkeypatch.setattr(g, "_cut_cache_path", lambda: shared)
    with r._race_cutlass_cache():
        assert g._cut_cache_read() == {"studio": {"s": 1}}
        g._cut_cache_write({**g._cut_cache_read(), "primed": {"p": 2}})
        assert g._cut_cache_read() == {"studio": {"s": 1}, "primed": {"p": 2}}
    assert json.loads(shared.read_text()) == {"studio": {"s": 1}}
    private = tmp_path / "diffusion_precision_race_diffusion_int8_cutlass_race.json"
    assert "primed" in json.loads(private.read_text())
    assert g._cut_cache_path() == shared


def test_the_int8_arm_installs_without_a_stored_plan_restriction():
    import inspect
    src = inspect.getsource(r._arm_ms)
    assert "install(module, None)" in src and "stored_plan_only" not in src


def _spawned(monkeypatch, tmp_path, *, hang):
    import torch

    monkeypatch.setenv("PRECISION_RACE_TEST_DIR", str(tmp_path))
    if hang:
        monkeypatch.setenv("PRECISION_RACE_TEST_HANG", "1")
    monkeypatch.setattr(r, "_CHILD_TARGET", (__name__, "_fake_child_entry"))
    monkeypatch.setattr(r, "_arm_ms", _boom)
    # init_empty_weights patches torch process-wide: no load may build its model meanwhile.
    monkeypatch.setattr(r, "_meta_model", _boom)
    monkeypatch.setattr(r, "run_race", _boom)
    monkeypatch.setattr(torch, "compile", _boom)
    procs = []

    def spawn(child, on_start):
        def started(proc):
            procs.append(proc)
            on_start(proc)

        return _REAL_SPAWN_CHILD(child, started)

    monkeypatch.setattr(r, "_spawn_child", spawn)
    return procs


def _gone_within(proc, seconds):
    deadline = time.perf_counter() + seconds
    while proc.is_alive() and time.perf_counter() < deadline:
        time.sleep(0.005)
    return not proc.is_alive()


def test_the_race_runs_in_a_child_process_and_the_parent_reads_its_verdict(
    _isolated, monkeypatch, _card10, tmp_path
):
    procs = _spawned(monkeypatch, tmp_path, hang = False)
    family = "flux.3-klein"
    job = r.queue_after_load(_fam(family), _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert len(procs) == 1 and procs[0].pid != os.getpid()
    assert (tmp_path / f"child_{procs[0].pid}").exists()
    assert job.status["state"] == "measured, applies next load", job.status
    r.cancel_idle()
    v = r.prepare_for_load(_fam(family), _target(), "x", _Cls)
    assert v is not None and v.cached and set(v.times_ms) == {"bf16", "int8", "fp8"}
    assert "bf16 kept" in tq.measured_keeps_bf16_reason(_target(), family)


def test_a_request_kills_the_child_at_once_and_the_race_retries_when_idle(
    _isolated, monkeypatch, _card10, tmp_path
):
    procs = _spawned(monkeypatch, tmp_path, hang = True)
    busy = {"on": False}
    monkeypatch.setattr(r, "studio_busy", lambda: busy["on"])
    job = r.queue_after_load(_fam("flux.3-klein"), _target(), "x", _Cls)
    deadline = time.perf_counter() + 120
    while not (tmp_path / "hung").exists() and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert (tmp_path / "hung").exists(), job.status
    busy["on"] = True
    t0 = time.perf_counter()
    assert r.yield_now()
    # Never waits on the hung child (300 s); headroom for a descheduled CI worker.
    assert time.perf_counter() - t0 < 2.0
    assert _gone_within(procs[0], 1.0) and procs[0].exitcode != 0
    deadline = time.perf_counter() + 5
    while job.status.get("state") != "pending" and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert job.status["state"] == "pending" and job.aborts == 1
    busy["on"] = False
    job.thread.join(120)
    assert len(procs) == 2 and job.status["state"] == "measured, applies next load", job.status
    assert set(job.status["times_ms"]) == {"bf16", "int8", "fp8"}


def test_unload_kills_the_child_and_a_request_seen_by_the_poll_kills_it_too(
    _isolated, monkeypatch, _card10, tmp_path
):
    procs = _spawned(monkeypatch, tmp_path, hang = True)
    busy = {"on": False}
    monkeypatch.setattr(r, "studio_busy", lambda: busy["on"])
    job = r.queue_after_load(_fam("flux.3-klein"), _target(), "x", _Cls)
    deadline = time.perf_counter() + 120
    while not (tmp_path / "hung").exists() and time.perf_counter() < deadline:
        time.sleep(0.01)
    busy["on"] = True
    assert _gone_within(procs[0], 1.0)
    (tmp_path / "hung").unlink()
    busy["on"] = False
    deadline = time.perf_counter() + 120
    while not (tmp_path / "hung").exists() and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert len(procs) == 2 and procs[1].is_alive()
    r.cancel_idle(timeout = 30)
    assert not job.thread.is_alive() and all(_gone_within(p, 5.0) for p in procs)
    assert job.cancelled and _isolated.puts == 0


def test_the_fp8_accumulation_mode_keys_the_verdict_and_reaches_the_arm(
    _isolated, monkeypatch, _card10
):
    fast = r._plan_for_load(_fam("flux.1"), _target(), "x", _Cls)
    precise = r._plan_for_load(_fam("flux.1"), _target(), "x", _Cls, fast_accum = False)
    assert fast.key != precise.key and precise.fast_accum is False
    seen = []

    def arm(
        fmt,
        *a,
        fast_accum = True,
        **k,
    ):
        seen.append(fast_accum)
        return 10.0

    monkeypatch.setattr(r, "_arm_ms", arm)
    r.run_idle_job(
        r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, fast_accum = False, start = False)
    )
    assert seen and not any(seen)


def test_the_config_is_read_from_the_mirror_the_load_fetched(monkeypatch, _card10):
    from core.inference import diffusion_families as F

    class _MirrorOnly(_Cls):
        @classmethod
        def load_config(cls, base, **kw):
            if base != "mirror/FLUX.1-dev":
                raise OSError("only the mirror is cached")
            return {"hidden": 1024}

    monkeypatch.setattr(F, "prefer_ungated_mirror", lambda base, *a, **k: "mirror/FLUX.1-dev")
    plan = r._plan_for_load(
        _fam("flux.3-klein"), _target(), "black-forest-labs/FLUX.1-dev", _MirrorOnly
    )
    assert plan is not None


def test_a_persisted_smoke_failure_keys_the_first_load_like_the_race(monkeypatch, _card10):
    monkeypatch.setattr(tq, "_persisted_probe_table", lambda card: {TQ_FP8: False, TQ_INT8: True})
    assert TQ_FP8 not in tq._ladder_order("flux.3-klein", "cuda", (10, 0))
    plan = r._plan_for_load(_fam("flux.3-klein"), _target(), "x", _Cls)
    assert plan is not None and plan.formats == (TQ_INT8,)


def test_the_config_is_read_from_the_live_models_folder(monkeypatch, _card10):
    from utils import hf_cache_settings

    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: "/live/hub")
    assert r._plan_for_load(_fam("flux.3-klein"), _target(), "x", _Cls) is not None
    assert _Cls.calls and all(kw.get("cache_dir") == "/live/hub" for kw in _Cls.calls)


def test_a_verdict_without_quantized_timings_keeps_the_capability_rule(
    _isolated, monkeypatch, _card10
):
    from core.inference import diffusion as D

    monkeypatch.setattr(D, "family_compiles_regionally", lambda fam: True)
    family = "flux.3-klein"
    fam = _fam(family)
    bf16_only = r.PrecisionVerdict(status = r.STATUS_MEASURED, times_ms = {"bf16": 10.0})
    r.set_active(CARD, family, bf16_only)
    assert not tq.measured_verdict_applies(_target(), family)
    reason = D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target())
    assert reason and "sm_100" in reason
    # Nor is such a verdict saved: no quantized arm built, so nothing was compared.
    monkeypatch.setattr(r, "_arm_ms", _arms({"bf16": 10.0}))
    job = r.queue_after_load(fam, _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert job.status["state"] == "skipped" and _isolated.puts == 0


def test_idle_races_never_time_the_card_together(monkeypatch):
    import core.inference.diffusion_vae_fold_race as fold

    monkeypatch.setattr(fold, "_JOB", [None])
    monkeypatch.setattr(r, "_JOB", [None])
    monkeypatch.setattr(r, "studio_busy", _REAL_STUDIO_BUSY)
    assert r.studio_busy() is False and fold.studio_busy() is False
    fold_job = types.SimpleNamespace(cancelled = False, left = [("k", 1, 1, 1, False)])
    fold._JOB[0] = fold_job
    assert r.studio_busy() is True
    fold_job.left = []
    assert r.studio_busy() is False
    r._JOB[0] = types.SimpleNamespace(proc = object())
    assert fold.studio_busy() is True
    r._JOB[0].proc = None
    assert fold.studio_busy() is False
    r._JOB[0] = fold._JOB[0] = None


def test_idle_race_waits_for_a_background_video_render(monkeypatch):
    monkeypatch.setattr(r, "studio_busy", _REAL_STUDIO_BUSY)
    rendering = {"on": True}
    video = types.SimpleNamespace(generation_in_flight = lambda: rendering["on"], _backend = None)
    monkeypatch.setitem(sys.modules, "core.inference.video", video)
    assert r.studio_busy() is True
    rendering["on"] = False
    assert r.studio_busy() is False


def test_an_explicit_eager_load_races_and_keys_eager_arms(_isolated, monkeypatch, _card10):
    compiled = r._plan_for_load(_fam("flux.1"), _target(), "x", _Cls, speed_mode = "default")
    eager = r._plan_for_load(_fam("flux.1"), _target(), "x", _Cls, speed_mode = "eager")
    assert compiled.compiled and not eager.compiled and eager.key != compiled.key
    assert r._plan_for_load(_fam("flux.1"), _target(), "x", _Cls).key == compiled.key
    job = r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, speed_mode = "eager", start = False)
    assert r._child_job(job, ["bf16"], (), 0, "out")["compiled"] is False
    r.cancel_idle()


def test_turing_fp16_resident_reads_the_dense_plan(monkeypatch):
    from core.inference import diffusion as D

    mem = types.SimpleNamespace(free_mib = 1000, total_mib = 15000)
    monkeypatch.setattr(D, "snapshot_device_memory", lambda target: mem)
    monkeypatch.setattr(D, "replace", lambda m, **kw: types.SimpleNamespace(**{**vars(m), **kw}))
    seen = {}

    def plan(self, target, fam, base, memory_mode, cpu_offload, **kw):
        seen["free"] = kw["device_memory_override"].free_mib
        return seen.get("plan")

    monkeypatch.setattr(D.DiffusionBackend, "_bf16_table_plan", plan)
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    assert backend._turing_fp16_resident(None, None, "x", None, False) is False
    assert seen["free"] == 15000
    seen["plan"] = types.SimpleNamespace(
        offload_policy = D.OFFLOAD_NONE,
        estimates = {"resident_budget_mib": 14000, "resident_required_mib": 16000},
    )
    assert backend._turing_fp16_resident(None, None, "x", None, False) is False
    seen["plan"].estimates["resident_required_mib"] = 12000
    assert backend._turing_fp16_resident(None, None, "x", None, False) is True
