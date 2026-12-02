# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU only: timings, card and capability are faked, the cache is in memory, and the idle worker runs inline."""

from __future__ import annotations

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
    r.clear_active()
    r.cancel_idle()
    yield ns
    r.clear_active()
    r.cancel_idle()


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
    # B200, no verdict yet: #20787's hard-coded row keeps bf16.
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
    _activate(family, {"bf16": 20.0, "int8": 12.0})
    assert tq.turing_auto_int8_reason(t4, family) == base
    assert tq.turing_measured_fp16_reason(t4, family) is None
    _activate(family, {"bf16": 10.0, "int8": 12.0})
    assert tq.turing_auto_int8_reason(t4, family) is None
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

    monkeypatch.setattr(r, "_arm_ms", _boom)
    monkeypatch.setattr(r, "run_race", _boom)
    monkeypatch.setattr(r, "run_idle_job", _boom)
    monkeypatch.setattr(r, "_meta_model", _boom)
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
                assert abort()
                raise r.RaceAborted

    arm = _arms({"bf16": 10.0, "int8": 7.0, "fp8": 9.0}, on_call = on_call)
    monkeypatch.setattr(r, "_arm_ms", arm)
    job = r.queue_after_load(_fam("flux.3-klein"), _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert job.aborts == 1
    assert arm.calls == ["bf16", "int8", "int8", "fp8"]
    assert busy["polls"] >= 3
    assert r.resolved_entry(CARD, "flux.3-klein")["state"] == "measured, applies next load"


def test_the_real_arm_stops_at_the_first_check_once_a_request_is_in():
    import torch
    cpu = types.SimpleNamespace(
        device = "cpu", backend = "cpu", dtype = torch.bfloat16, torch_device = "cpu"
    )
    with pytest.raises(r.RaceAborted):
        r._arm_ms("bf16", _groups()[:1], cpu, "flux.1", 16, float("inf"), abort = lambda: True)


def test_cancel_on_unload_stops_the_idle_race(_isolated, monkeypatch, _card10):
    def on_call(fmt, abort):
        r.cancel_idle()
        assert abort()
        raise r.RaceAborted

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


def test_a_card_under_capture_aborts_the_arm_and_cache_release_goes_through_the_gate(monkeypatch):
    import contextlib

    import torch

    from core.inference import diffusion_cuda_graph as cg

    @contextlib.contextmanager
    def recording(index):
        yield False

    monkeypatch.setattr(cg, "hold_device_off_capture", recording)
    with pytest.raises(r.RaceAborted):
        with r._card_held(0):
            pass
    released = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cg, "release_cached_outside_capture", lambda: released.append(1))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("ungated empty_cache"))
    r._empty_cache()
    assert released == [1]


def test_the_int8_install_never_races_cutlass_shapes_inline(monkeypatch):
    from core.inference import diffusion_int8_cutlass_defer as defer
    from core.inference import diffusion_int8_gemm as g

    planned, scheduled = [], []
    monkeypatch.setattr(g, "_cut_misses", lambda index, recs: ([recs[0]], [(None, recs[1], "k")]))
    monkeypatch.setattr(g, "_cutlass_plan", lambda index, recs, *a, **k: planned.append(recs) or {})
    monkeypatch.setattr(defer, "schedule", lambda *a, **k: scheduled.append(a))
    recs = [("m0", "r0"), ("m1", "r1")]
    with g.stored_plan_only() as unraced:
        g._plan_or_defer(0, recs, True, False)
    assert planned == [[("m0", "r0")]] and len(unraced) == 1 and not scheduled


def test_missing_cutlass_verdicts_skip_without_saving(_isolated, monkeypatch, _card10):
    def unraced(fmt, *a, **k):
        if fmt == "int8":
            raise r.KernelsUnraced(3)
        return 10.0

    monkeypatch.setattr(r, "_arm_ms", unraced)
    job = r.queue_after_load(_fam("flux.1"), _target(), "x", _Cls, start = False)
    r.run_idle_job(job)
    assert job.status["state"] == "skipped" and "3 shape" in job.status["detail"]
    assert _isolated.puts == 0


def test_the_scratch_int8_install_leaves_the_resident_cards_state_alone(monkeypatch):
    import torch

    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_cutlass as cut
    from core.inference import diffusion_int8_gemm as g

    calls = []
    monkeypatch.setattr(
        g,
        "_eligible",
        lambda m: ("v2", None, None, None) if isinstance(m, torch.nn.Linear) else None,
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 9))
    monkeypatch.setattr(g, "_prewarm_probes", lambda *a, **k: None)
    monkeypatch.setattr(g, "device_config", lambda index: None)
    monkeypatch.setattr(cq, "rotquant_device_config", lambda index: None)
    monkeypatch.setattr(g, "_card_dtypes_ok", lambda *a: True)
    monkeypatch.setattr(g, "_plan_or_defer", lambda *a, **k: {})
    monkeypatch.setattr(g, "_step_reset", lambda index: calls.append("step_reset"))
    monkeypatch.setattr(g, "_cut_forget_card", lambda index: calls.append("forget"))
    monkeypatch.setattr(cut, "set_paired_rows", lambda index, t: calls.append("paired") or True)
    linear = torch.nn.Sequential(torch.nn.Linear(4, 4))
    with g.stored_plan_only():
        g._swap_on(linear, None, 0)
    assert calls == []
    g._swap_on(linear, None, 0)
    assert "step_reset" in calls and "paired" in calls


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
