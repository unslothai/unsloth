# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_flux3_qk_rope as F
from core.inference import diffusion_probe_cache as pc
from core.inference import video_minimax_h3_qknorm as Q
from core.inference import video_minimax_h3_rowmod as R

_ENVS = (
    "UNSLOTH_DIFFUSION_PROBE_CACHE",
    "UNSLOTH_H3_ROW_MOD",
    "UNSLOTH_H3_ROW_MOD_ROCM",
    "UNSLOTH_H3_QK_ROPE",
    "UNSLOTH_H3_QK_ROPE_MODE",
    "UNSLOTH_H3_QK_ROPE_BATCHED",
    "UNSLOTH_H3_QK_ROPE_ROCM",
    "UNSLOTH_H3_QK_ROPE_ROUNDING",
    "UNSLOTH_DIFFUSION_FLUX3_QK_NORM_ROPE",
    "UNSLOTH_DIFFUSION_PATCH_FLUX3_QK_ROPE",
)
_BF = torch.bfloat16


def _fresh() -> None:
    for mod in (R, Q, F):
        mod._VERDICTS.clear()
        mod._STORE.forget()


@pytest.fixture
def card(monkeypatch, tmp_path):
    for name in _ENVS:
        monkeypatch.delenv(name, raising = False)
    # the single race's storage rules; the timed-again loss of an exact kernel: test_h3_race_recheck.py
    monkeypatch.setenv(pc.RACE_RECHECK_ENV, "0")
    ident = {"driver": "nvrm580.1"}
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    monkeypatch.setattr(
        pc,
        "fingerprint",
        lambda c: {"card": c, "uuid": "GPU-t", "env": pc._env_switches(), **ident},
    )
    _fresh()
    yield {"dir": tmp_path, "ident": ident}
    _fresh()


def _scripted(
    monkeypatch,
    mod,
    results,
    error_on = (),
):
    calls = []

    def check(*a, **k):
        calls.append(a)
        n = len(calls) - 1
        if n in error_on:
            mod._CHECK_ERRORS[0] += 1
        return json.loads(json.dumps(results[min(n, len(results) - 1)]))

    monkeypatch.setattr(mod, "_check", check)
    return calls


def _rowmod(
    stock,
    fused,
    exact = True,
):
    ms = {"stock": stock, "fused": fused} if exact else {}
    return {"exact": exact, "use": bool(exact and fused < 0.98 * stock), "ms": ms}


def _qk(
    ms,
    fused = True,
    rope = True,
):
    passed = {"fused": fused, "rope": rope}
    return {**passed, "order": Q._pick_order(passed, ms), "ms": ms}


def _flux(
    stock,
    fused,
    exact = True,
):
    ms = {"stock": stock, "fused": fused} if exact else {}
    out = {"exact": exact, "faster": bool(exact and fused < 0.98 * stock), "ms": ms}
    if not exact:
        out["why"] = "mismatch"
    return out


def _run(mod):
    if mod is R:
        return R._persisted_check(0, "cuda:0", _BF, 5376)
    if mod is Q:
        return Q._persisted_check(0, "cuda:0", _BF, 128, 96, Q.ROUNDING_ONCE)
    return F._persisted_check(0, "cuda:0", _BF, torch.float32, 128, 1e-6)


_CLEAR = {
    R: _rowmod(1.0, 0.4),
    Q: _qk({"stock": 1.0, "fused": 0.2, "rope": 0.5}),
    F: _flux(1.4, 0.1),
}
_CLOSE = {
    R: _rowmod(1.0, 0.97),
    Q: _qk({"stock": 1.0, "fused": 0.97, "rope": 0.99}),
    F: _flux(1.0, 0.97),
}
_SLOWER_CLOSE = {
    R: _rowmod(1.0, 1.03),
    Q: _qk({"stock": 1.0, "fused": 1.02, "rope": 1.04}),
    F: _flux(1.0, 1.03),
}
_LOSS = {
    R: _rowmod(1.0, 1.5),
    Q: _qk({"stock": 1.0, "fused": 1.5, "rope": 2.0}),
    F: _flux(1.0, 1.5),
}
_MISMATCH = {
    R: _rowmod(0, 0, exact = False),
    Q: _qk({}, fused = False, rope = False),
    F: _flux(0, 0, exact = False),
}
_MODS = pytest.mark.parametrize("mod", [R, Q, F], ids = ["h3_rowmod", "h3_qknorm", "flux3_qk_rope"])


@_MODS
@pytest.mark.parametrize(
    "table", [_CLEAR, _LOSS, _MISMATCH], ids = ["clear_win", "clear_loss", "mismatch"]
)
def test_a_settled_verdict_is_reused_by_the_next_process(card, monkeypatch, mod, table):
    calls = _scripted(monkeypatch, mod, [table[mod]])
    first = _run(mod)
    _fresh()
    again = _run(mod)
    assert len(calls) == 1
    assert {k: again[k] for k in first if k != "why"} == {k: first[k] for k in first if k != "why"}
    path = card["dir"] / f"diffusion_{mod._STORE._args[0]}.json"
    assert path.is_file()


@_MODS
@pytest.mark.parametrize("table", [_CLOSE, _SLOWER_CLOSE], ids = ["close_win", "close_loss"])
def test_a_close_race_is_used_once_and_measured_again(card, monkeypatch, mod, table):
    calls = _scripted(monkeypatch, mod, [table[mod], _CLEAR[mod]])
    assert _run(mod) == table[mod]
    _fresh()
    assert _run(mod) == _CLEAR[mod]
    _fresh()
    _run(mod)
    assert len(calls) == 2


@_MODS
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 0.0, -1.0])
def test_a_broken_timer_is_never_stored(card, monkeypatch, mod, bad):
    result = json.loads(json.dumps(_CLEAR[mod]))
    result["ms"]["fused"] = bad
    if mod is Q:
        result["order"] = Q._pick_order(result, result["ms"])
    calls = _scripted(monkeypatch, mod, [result])
    _run(mod)
    _fresh()
    _run(mod)
    assert len(calls) == 2


@_MODS
def test_a_launch_failure_is_never_stored(card, monkeypatch, mod):
    calls = _scripted(monkeypatch, mod, [_MISMATCH[mod], _CLEAR[mod]], error_on = (0,))
    _run(mod)
    _fresh()
    assert _run(mod) == _CLEAR[mod]
    _fresh()
    _run(mod)
    assert len(calls) == 2


@_MODS
def test_a_driver_change_measures_again(card, monkeypatch, mod):
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    card["ident"]["driver"] = "nvrm590.2"
    _fresh()
    _run(mod)
    assert len(calls) == 2


@_MODS
def test_a_source_change_measures_again(card, monkeypatch, mod):
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    _fresh()
    monkeypatch.setattr(pc.Namespace, "_source_digest", lambda self: "edited")
    _run(mod)
    assert len(calls) == 2


_SWITCH = {
    R: ("UNSLOTH_H3_ROW_MOD", "1"),
    Q: ("UNSLOTH_H3_QK_ROPE_MODE", "rope"),
    F: ("UNSLOTH_DIFFUSION_PATCH_FLUX3_QK_ROPE", "1"),
}


@_MODS
def test_a_switch_change_measures_again(card, monkeypatch, mod):
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    _fresh()
    monkeypatch.setenv(*_SWITCH[mod])
    _run(mod)
    assert len(calls) == 2


@_MODS
def test_the_cache_switch_turns_persistence_off(card, monkeypatch, mod):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    _fresh()
    _run(mod)
    assert len(calls) == 2
    assert not list(Path(card["dir"]).glob("diffusion_*.json"))


@_MODS
def test_no_fingerprint_measures_every_time(card, monkeypatch, mod):
    monkeypatch.setattr(pc, "fingerprint", lambda c: None)
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    _fresh()
    _run(mod)
    assert len(calls) == 2


@_MODS
@pytest.mark.parametrize("junk", ["{", "[]", '{"x": 1}'])
def test_an_unreadable_store_measures_again(card, monkeypatch, mod, junk):
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    (card["dir"] / f"diffusion_{mod._STORE._args[0]}.json").write_text(junk)
    _fresh()
    _run(mod)
    assert len(calls) == 2


def _tamper(card, mod, edit):
    path = card["dir"] / f"diffusion_{mod._STORE._args[0]}.json"
    data = json.loads(path.read_text())
    for entry in data.values():
        for value in entry["decisions"].values():
            edit(value)
    path.write_text(json.dumps(data))


_TAMPER = {
    R: [
        lambda v: v.update(use = not v["use"]),
        lambda v: v.update(exact = "yes"),
        lambda v: v.pop("ms"),
    ],
    Q: [
        lambda v: v.update(order = ["rope", "fused"]),
        lambda v: v.update(order = ["fused", "fused"]),
        lambda v: v.update(fused = 1),
        lambda v: v["ms"].update(stock = "1.0"),
        lambda v: v.update(order = 1),
        lambda v: (v.update(rope = False), v["ms"].pop("rope")),
        lambda v: v["ms"].update(rope = "0.5"),
    ],
    F: [
        lambda v: v.update(faster = not v["faster"]),
        lambda v: v.update(exact = None),
        lambda v: v.pop("ms"),
    ],
}


@pytest.mark.parametrize(
    "mod, edit",
    [(m, e) for m in (R, Q, F) for e in _TAMPER[m]],
)
def test_a_stored_verdict_this_rule_would_not_pick_is_ignored(card, monkeypatch, mod, edit):
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    _tamper(card, mod, edit)
    _fresh()
    assert _run(mod) == _CLEAR[mod]
    assert len(calls) == 2


@pytest.mark.parametrize(
    "fused, rope, stored",
    [
        (0.2, 0.5, True),
        (0.6, 0.3, True),
        (0.52, 0.5, False),
        (0.55, 0.5, False),
        (0.5, 0.5, False),
    ],
)
def test_h3_qknorm_fused_over_rope_must_be_clear_too(card, monkeypatch, fused, rope, stored):
    table = _qk({"stock": 1.0, "fused": fused, "rope": rope})
    calls = _scripted(monkeypatch, Q, [table])
    _run(Q)
    _fresh()
    _run(Q)
    assert len(calls) == (1 if stored else 2)


def test_h3_qknorm_a_single_passed_form_is_stored(card, monkeypatch):
    table = _qk({"stock": 1.0, "rope": 0.5}, fused = False)
    calls = _scripted(monkeypatch, Q, [table])
    assert _run(Q)["order"] == ["rope"]
    _fresh()
    assert _run(Q) == table and len(calls) == 1


def test_h3_qknorm_the_rocm_oracle_verdict_round_trips(card, monkeypatch):
    table = _qk({"stock": 1.0, "fused": 0.4, "rope": 0.6})
    table.update(
        exact = {"fused": False, "rope": True}, oracle = {"fused": [1.0, 1.0], "rope": [0.0, 0.0]}
    )
    calls = _scripted(monkeypatch, Q, [table])
    _run(Q)
    _fresh()
    assert _run(Q) == table and len(calls) == 1


def test_h3_qknorm_keys_carry_the_rounding_and_dims(card, monkeypatch):
    calls = _scripted(monkeypatch, Q, [_CLEAR[Q]])
    Q._persisted_check(0, "cuda:0", _BF, 128, 96, Q.ROUNDING_ONCE)
    Q._persisted_check(0, "cuda:0", _BF, 128, 96, Q.ROUNDING_EAGER)
    Q._persisted_check(0, "cuda:0", _BF, 128, 64, Q.ROUNDING_ONCE)
    Q._persisted_check(0, "cuda:0", torch.float16, 128, 96, Q.ROUNDING_ONCE)
    Q._persisted_check(1, "cuda:1", _BF, 128, 96, Q.ROUNDING_ONCE)
    assert len(calls) == 5


def test_h3_rowmod_keys_carry_dtype_and_hidden(card, monkeypatch):
    calls = _scripted(monkeypatch, R, [_CLEAR[R]])
    R._persisted_check(0, "cuda:0", _BF, 5376)
    R._persisted_check(0, "cuda:0", torch.float16, 5376)
    R._persisted_check(0, "cuda:0", _BF, 3072)
    R._persisted_check(0, "cuda:0", _BF, 5376)
    assert len(calls) == 3


def test_flux3_keys_carry_weight_dtype_and_eps(card, monkeypatch):
    calls = _scripted(monkeypatch, F, [_CLEAR[F]])
    F._persisted_check(0, "cuda:0", _BF, torch.float32, 128, 1e-6)
    F._persisted_check(0, "cuda:0", _BF, _BF, 128, 1e-6)
    F._persisted_check(0, "cuda:0", _BF, torch.float32, 128, 1e-5)
    F._persisted_check(0, "cuda:0", _BF, torch.float32, 128, 1e-6)
    assert len(calls) == 3


def test_flux3_a_stored_verdict_still_checks_the_first_real_call(card, monkeypatch):
    _scripted(monkeypatch, F, [_CLEAR[F]])
    _run(F)
    _fresh()
    found = _run(F)
    assert "real_checked" not in found and found["exact"] and found["faster"]
    found["real_checked"] = True  # per-process: must never reach the store
    F._STORE.forget()
    assert "real_checked" not in _run(F)


def _verdict_env(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def test_the_verdict_entry_points_read_the_store(card, monkeypatch):
    _verdict_env(monkeypatch)
    calls = {m: _scripted(monkeypatch, m, [_CLEAR[m]]) for m in (R, Q, F)}
    x = torch.zeros(1, 4, 2, 128, dtype = _BF)
    w = torch.ones(128)
    for _ in range(2):
        R.verdict(torch.zeros(1, 4, 5376, dtype = _BF))
        Q.verdict(x, 96, Q.ROUNDING_ONCE)
        F.verdict(x, w, 1e-6)
        _fresh()
    assert {m.__name__: len(c) for m, c in calls.items()} == {
        R.__name__: 1,
        Q.__name__: 1,
        F.__name__: 1,
    }


def test_a_capture_reads_nothing_before_the_first_verdict(card, monkeypatch):
    _verdict_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    reads = []
    monkeypatch.setattr(pc, "fingerprint", lambda c: reads.append(c))
    x = torch.zeros(1, 4, 2, 128, dtype = _BF)
    assert R.verdict(torch.zeros(1, 4, 5376, dtype = _BF)) is None
    assert Q.verdict(x, 96) is None
    assert F.verdict(x, torch.ones(128), 1e-6) is None
    assert reads == []


@pytest.mark.parametrize("mod", [R, Q, F])
def test_every_persisted_source_exists(mod):
    here = Path(pc.__file__).resolve().parent
    assert mod.PERSIST_SOURCES[0] == Path(mod.__file__).name
    for name in mod.PERSIST_SOURCES:
        assert (here / name).is_file(), name


@pytest.mark.parametrize(
    "a, b, want",
    [
        (1.0, 0.95, True),
        (1.0, 0.96, False),
        (0.95, 1.0, True),
        (1.0, 1.0, False),
        (1, 2, True),
        (float("inf"), 1.0, False),
        (float("nan"), 1.0, False),
        (0.0, 1.0, False),
        (-1.0, 1.0, False),
        (None, 1.0, False),
        ("1.0", 0.5, False),
        (True, 0.5, False),
    ],
)
def test_race_clear(a, b, want):
    assert pc.race_clear(a, b) is want
    assert pc.RACE_STORE_MARGIN == 0.05 and not math.isnan(pc.RACE_STORE_MARGIN)


@_MODS
@pytest.mark.parametrize("name", pc.TRITON_KERNEL_ENVS)
def test_a_triton_switch_change_measures_again(card, monkeypatch, mod, name):
    calls = _scripted(monkeypatch, mod, [_CLEAR[mod]])
    _run(mod)
    _fresh()
    monkeypatch.setenv(name, "1")
    _run(mod)
    assert len(calls) == 2


def test_flux3_reset_rereads_the_key(card, monkeypatch):
    calls = _scripted(monkeypatch, F, [_CLEAR[F]])
    _run(F)
    F._VERDICTS.clear()
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PATCH_FLUX3_QK_ROPE", "0")
    F.reset()
    _run(F)
    assert len(calls) == 2
