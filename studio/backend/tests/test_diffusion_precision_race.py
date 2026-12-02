# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Measured per-card denoiser precision for Auto (diffusion_precision_race). CPU only: timings are faked, the card
and its capability are mocked, the persisted cache is an in-memory stand-in."""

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
    r.clear_active()
    r._OVERRUNS.clear()
    yield ns
    r.clear_active()
    r._OVERRUNS.clear()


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


# --- decide: the pure rule ----------------------------------------------------------------------------------------


def test_bf16_kept_only_when_every_quant_format_is_slower_by_the_margin():
    d = r.decide({"bf16": 10.0, "int8": 12.0, "fp8": 11.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
    assert d.keep_bf16 and d.first is None
    assert "bf16 kept" in d.reason and "int8" in d.reason and "fp8" in d.reason


def test_bf16_not_kept_when_one_format_is_inside_the_margin():
    # fp8 is only 3% slower than bf16: inside the 5% margin, so the ladder stands.
    d = r.decide({"bf16": 10.0, "int8": 12.0, "fp8": 10.3}, (TQ_INT8, TQ_FP8), fp8_gate = False)
    assert not d.keep_bf16 and d.first is None and d.reason is None


def test_int8_stays_first_on_a_consumer_card_unless_measured_slower():
    # Consumer Ada: int8 full rate, fp8 slower, bf16 slowest: today's int8-first order stands.
    d = r.decide({"bf16": 20.0, "int8": 10.0, "fp8": 14.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
    assert d == r.PrecisionDecision()


def test_fp8_moves_first_only_when_faster_and_its_accuracy_gate_passed():
    times = {"bf16": 20.0, "int8": 14.0, "fp8": 10.0}
    d = r.decide(times, (TQ_INT8, TQ_FP8, TQ_MXFP8), fp8_gate = True)
    assert d.first == TQ_FP8 and not d.keep_bf16 and "fp8 picked" in d.reason
    # Same timings, family without an fp8 accuracy record: int8 stays.
    assert r.decide(times, (TQ_INT8, TQ_FP8, TQ_MXFP8), fp8_gate = False).first is None


def test_fp8_does_not_jump_int8_inside_the_margin():
    d = r.decide({"bf16": 20.0, "int8": 10.2, "fp8": 10.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
    assert d.first is None


def test_ampere_rung_has_no_fp8_to_move():
    d = r.decide({"bf16": 20.0, "int8": 14.0, "fp8": 1.0}, (TQ_INT8,), fp8_gate = True)
    assert d.first is None and not d.keep_bf16


def test_an_unraced_head_is_never_overruled():
    # A gated nvfp4 head was chosen on its own evidence; the race neither keeps bf16 nor moves fp8 over it.
    times = {"bf16": 1.0, "int8": 14.0, "fp8": 10.0}
    assert r.decide(times, (TQ_NVFP4, TQ_INT8, TQ_FP8), fp8_gate = True) == r.PrecisionDecision()


def test_missing_bf16_or_head_timing_decides_nothing():
    assert r.decide({"int8": 1.0}, (TQ_INT8,), fp8_gate = True) == r.PrecisionDecision()
    assert (
        r.decide({"bf16": 1.0, "fp8": 9.0}, (TQ_INT8, TQ_FP8), fp8_gate = True)
        == r.PrecisionDecision()
    )


# --- the race and its cache ----------------------------------------------------------------------------------------


def test_race_measures_scales_by_coverage_and_persists(_isolated):
    timer = _timer({"bf16": 10.0, "int8": 13.0, "fp8": 12.0})
    v = r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8, TQ_FP8), card = CARD, timer = timer)
    assert v is not None and v.status == r.STATUS_MEASURED and not v.cached
    assert timer.calls == ["bf16", "int8", "fp8"]
    assert set(v.times_ms) == {"bf16", "int8", "fp8"}
    assert _isolated.puts == 1
    # The active verdict is what Auto's readers see.
    assert r.active_verdict(CARD, "flux.1") is v
    # Second load: the persisted verdict, no timing at all.
    r.clear_active()
    again = _timer({"bf16": 99.0, "int8": 1.0, "fp8": 1.0})
    hit = r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8, TQ_FP8), card = CARD, timer = again)
    assert hit is not None and hit.cached and again.calls == []
    assert hit.times_ms == pytest.approx(v.times_ms, rel = 1e-3)


def test_a_new_shape_set_or_card_measures_again(_isolated):
    t1 = _timer({"bf16": 10.0, "int8": 9.0})
    r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8,), card = CARD, timer = t1)
    t2 = _timer({"bf16": 10.0, "int8": 9.0})
    bigger = _groups() + (r.GemmGroup("blocks.0.ff.w2", 12288, 3072, 20),)
    r.ensure_verdict(object(), "flux.1", bigger, (TQ_INT8,), card = CARD, timer = t2)
    assert t2.calls == ["bf16", "int8"]
    t3 = _timer({"bf16": 10.0, "int8": 9.0})
    r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8,), card = "cuda:1", timer = t3)
    assert t3.calls == ["bf16", "int8"]


def test_force_re_measures_and_kill_switch_never_times(_isolated, monkeypatch):
    t1 = _timer({"bf16": 10.0, "int8": 9.0})
    r.ensure_verdict(object(), "z-image", _groups(), (TQ_INT8,), card = CARD, timer = t1)
    monkeypatch.setenv(r.RACE_ENV, "force")
    t2 = _timer({"bf16": 10.0, "int8": 9.0})
    r.ensure_verdict(object(), "z-image", _groups(), (TQ_INT8,), card = CARD, timer = t2)
    assert t2.calls == ["bf16", "int8"]
    monkeypatch.setenv(r.RACE_ENV, "0")
    t3 = _timer({"bf16": 10.0, "int8": 9.0})
    assert r.ensure_verdict(object(), "z-image", _groups(), (TQ_INT8,), card = CARD, timer = t3) is None
    assert t3.calls == []
    # Off also hides any verdict set earlier from the readers.
    assert r.active_verdict(CARD, "z-image") is None


def test_budget_overrun_is_not_persisted_and_stops_after_two(_isolated):
    def slow(fmt, groups, target, family, tokens, deadline):
        slow.calls += 1
        raise TimeoutError

    slow.calls = 0
    for _ in range(3):
        assert (
            r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8,), card = CARD, timer = slow)
            is None
        )
    assert slow.calls == 2
    assert _isolated.puts == 0
    assert r.active_verdict(CARD, "flux.1") is None


def test_an_error_or_no_room_is_no_verdict(_isolated, monkeypatch):
    def broken(fmt, *a, **k):
        raise RuntimeError("boom")

    assert (
        r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8,), card = CARD, timer = broken) is None
    )
    monkeypatch.setattr(
        r, "_room_for_race", lambda *a: ("Fake GPU", "not enough free VRAM for the race")
    )
    t = _timer({"bf16": 10.0, "int8": 9.0})
    assert r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8,), card = CARD, timer = t) is None
    assert t.calls == [] and _isolated.puts == 0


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
    # Heaviest first: the image-stream projection outweighs the text one.
    assert groups[0].fqn == "blocks.0.to_q"


# --- Auto readers ----------------------------------------------------------------------------------------------------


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
    # The unmeasured order is still available to the decision itself.
    assert tq._auto_scheme_order(family, "cuda", (8, 9), measured = False)[0] == TQ_INT8


def test_auto_order_keeps_int8_for_a_family_without_an_fp8_record():
    family = "hunyuanimage-2.1"
    assert not tq.fp8_accuracy_gated(family)
    _activate(family, {"bf16": 20.0, "int8": 14.0, "fp8": 10.0})
    assert tq._auto_scheme_order(family, "cuda", (8, 9))[0] == TQ_INT8


def test_auto_order_unchanged_when_the_verdict_matches_todays_pick():
    # Measured int8 fastest (consumer Ada, L4): every rung stays exactly where the ladder put it.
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


def test_auto_keeps_bf16_reason_uses_the_measured_verdict(_cuda_card, monkeypatch):
    from core.inference import diffusion as D

    _cuda_card((10, 0))
    monkeypatch.setattr(D, "family_compiles_regionally", lambda fam: True)
    fam = _fam("flux.3-klein")
    assert D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target()) is None
    _activate("flux.3-klein", {"bf16": 10.0, "int8": 12.0, "fp8": 11.0})
    reason = D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target())
    assert reason and "flux.3-klein" in reason and "measured faster" in reason
    # Without the load's target (an old caller) nothing changes; a GGUF load never keeps bf16 by measurement.
    assert D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo) is None
    assert D._auto_keeps_bf16_reason(fam, "gguf", fam.base_repo, _target()) is None


def test_measured_int8_win_keeps_the_ladder(_cuda_card, monkeypatch):
    from core.inference import diffusion as D

    _cuda_card((10, 0))
    monkeypatch.setattr(D, "family_compiles_regionally", lambda fam: True)
    fam = _fam("qwen-image-2.1")
    _activate("qwen-image-2.1", {"bf16": 58.0, "int8": 43.1, "fp8": 46.4})
    assert D._auto_keeps_bf16_reason(fam, "pipeline", fam.base_repo, _target()) is None


def test_settle_skips_explicit_speed_off_and_lora_loads(monkeypatch):
    from core.inference import diffusion as D

    calls = []
    monkeypatch.setattr(r, "race_for_load", lambda *a, **k: calls.append(a) or None)
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    backend._target_for_ordinal = lambda *a, **k: _target()
    fam = _fam("flux.1")
    base = fam.base_repo
    backend._settle_precision_race(fam, base, "pipeline", {"transformer_quant": "int8"})
    backend._settle_precision_race(fam, base, "pipeline", {"speed_mode": "off"})
    backend._settle_precision_race(fam, base, "gguf", {})
    backend._settle_precision_race(
        _fam("sdxl"), "stabilityai/stable-diffusion-xl-base-1.0", "pipeline", {}
    )
    assert calls == []
    backend._settle_precision_race(fam, base, "pipeline", {"transformer_quant": "auto"})
    assert len(calls) == 1
    monkeypatch.setenv(r.RACE_ENV, "0")
    backend._settle_precision_race(fam, base, "pipeline", {})
    assert len(calls) == 1


def test_race_for_load_races_only_the_ladders_formats(monkeypatch, _cuda_card):
    import torch

    _cuda_card((8, 0))
    seen = {}

    class _Cls:
        @staticmethod
        def load_config(base, **kw):
            seen["config"] = (base, kw.get("subfolder"))
            return {}

        @staticmethod
        def from_config(config):
            m = torch.nn.Module()
            m.blocks = torch.nn.ModuleList([torch.nn.Linear(1024, 4096) for _ in range(2)])
            return m

    def fake_ensure(target, family, groups, formats, **kw):
        seen["formats"] = formats
        seen["groups"] = groups
        return None

    monkeypatch.setattr(r, "ensure_verdict", fake_ensure)
    monkeypatch.setattr(tq, "_SMOKE_CACHE", {})
    r.race_for_load(_fam("flux.1"), _target(), "black-forest-labs/FLUX.1-schnell", _Cls)
    assert seen["config"] == ("black-forest-labs/FLUX.1-schnell", "transformer")
    assert seen["formats"] == (TQ_INT8,)  # Ampere: the ladder offers int8 only
    assert seen["groups"][0].count == 2
    # A ROCm / non-CUDA target never races.
    seen.clear()
    rocm = types.SimpleNamespace(device = "cuda", backend = "rocm", dtype = torch.bfloat16, ordinal = None)
    assert r.race_for_load(_fam("flux.1"), rocm, "x", _Cls) is None and seen == {}


def test_a_family_fused_int8_path_is_never_raced(monkeypatch, _cuda_card):
    import torch

    _cuda_card((10, 0))
    called = []
    monkeypatch.setattr(r, "ensure_verdict", lambda *a, **k: called.append(a))
    monkeypatch.setattr(tq, "_SMOKE_CACHE", {})

    class QwenImage21SwiGLUFeedForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1024, 4096)

    class _Cls:
        @staticmethod
        def load_config(base, **kw):
            return {}

        @staticmethod
        def from_config(config):
            m = torch.nn.Module()
            m.ff = QwenImage21SwiGLUFeedForward()
            return m

    # By family (Qwen-Image-2.1's fused int8 MLP wins on B200 where the plain int8 GEMM loses) and by module class.
    assert r.race_for_load(_fam("qwen-image-2.1"), _target(), "Qwen/Qwen-Image-2.1", _Cls) is None
    assert (
        r.race_for_load(_fam("flux.1"), _target(), "black-forest-labs/FLUX.1-schnell", _Cls) is None
    )
    assert called == []


def test_turing_measured_fp16_win_drops_the_auto_int8(monkeypatch):
    import torch

    family = "z-image"
    t4 = types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.float16, ordinal = None)
    monkeypatch.setattr(tq, "_capability", lambda ordinal = None: (7, 5))
    monkeypatch.setattr(tq, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(tq, "is_stubbed", lambda name: False)
    base = tq.turing_auto_int8_reason(t4, family)
    assert base is not None  # today's measured Turing int8 family
    # int8 measured faster: unchanged.
    _activate(family, {"bf16": 20.0, "int8": 12.0})
    assert tq.turing_auto_int8_reason(t4, family) == base
    assert tq.turing_measured_fp16_reason(t4, family) is None
    # fp16 measured faster by more than the margin: Auto keeps fp16, and says so.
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
    # The same verdict with int8 engaged (fp8 failed its probe): numbers shown, no fp8 claim.
    resolved = {"transformer_quant": {"value": "int8", "source": "auto", "reason": "x"}}
    D._annotate_precision_race(resolved, _target(), _fam("flux.1"))
    assert (
        resolved["transformer_quant"]["reason"] == "x"
        and "measured" in resolved["transformer_quant"]
    )
    # Explicit picks are never annotated.
    resolved = {"transformer_quant": {"value": "int8", "source": "explicit", "reason": "x"}}
    D._annotate_precision_race(resolved, _target(), _fam("flux.1"))
    assert "measured" not in resolved["transformer_quant"]


def test_fp8_needs_a_wide_lead_over_int8():
    # A 7% per-GEMM fp8 lead (RTX PRO 6000 class) is not enough: int8's block-level fusions are not in the race.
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


def test_eager_and_compiled_verdicts_are_kept_apart(_isolated, monkeypatch):
    monkeypatch.setattr(r, "_compiled_arms", lambda target: True)
    t1 = _timer({"bf16": 10.0, "int8": 9.0})
    r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8,), card = CARD, timer = t1)
    monkeypatch.setattr(r, "_compiled_arms", lambda target: False)
    t2 = _timer({"bf16": 10.0, "int8": 9.0})
    r.ensure_verdict(object(), "flux.1", _groups(), (TQ_INT8,), card = CARD, timer = t2)
    assert t2.calls == ["bf16", "int8"]
    keys = sorted(k for _card, k in _isolated.table)
    assert any("|compiled|" in k for k in keys) and any("|eager|" in k for k in keys)


def test_eager_env_forces_eager_arms(monkeypatch):
    monkeypatch.setenv(r.EAGER_ENV, "1")
    assert r._compiled_arms(_target()) is False


def test_a100_verdict_is_reported_but_never_applied(monkeypatch, _cuda_card):
    import torch

    # No GPU run has validated the race on sm_80 yet: A100 keeps today's pick even when bf16 measured faster.
    _cuda_card((8, 0))
    monkeypatch.setattr(tq, "_SMOKE_CACHE", {})

    class _Cls:
        @staticmethod
        def load_config(base, **kw):
            return {}

        @staticmethod
        def from_config(config):
            m = torch.nn.Module()
            m.blocks = torch.nn.ModuleList([torch.nn.Linear(1024, 4096) for _ in range(2)])
            return m

    monkeypatch.setattr(r, "_arm_ms", _timer({"bf16": 10.0, "int8": 13.0}))
    v = r.race_for_load(_fam("flux.3-klein"), _target(), "x", _Cls)
    assert v is not None and v.advisory
    assert tq.measured_keeps_bf16_reason(_target(), "flux.3-klein") is None
    assert r.resolved_entry(CARD, "flux.3-klein")["advisory"] is True
    # The same timings on another card class do apply.
    r.clear_active()
    _cuda_card((10, 0))
    v = r.race_for_load(_fam("flux.3-klein"), _target(), "x", _Cls)
    assert v is not None and not v.advisory
    assert tq.measured_keeps_bf16_reason(_target(), "flux.3-klein") is not None
