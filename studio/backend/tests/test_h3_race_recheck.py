# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import json

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_probe_cache as pc
from core.inference import video_minimax_h3_qknorm as Q
from core.inference import video_minimax_h3_rowmod as R

_BF = torch.bfloat16
_ENV = "UNSLOTH_DIFFUSION_RACE_RECHECK"
_DELAYS = getattr(pc, "RACE_RECHECK_DELAYS", (1.0, 4.0, 15.0))


def _pending(mod) -> bool:
    return bool(getattr(mod, "_RECHECK", None))


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.delenv(_ENV, raising = False)
    for name in ("UNSLOTH_H3_ROW_MOD", "UNSLOTH_H3_QK_ROPE", "UNSLOTH_H3_QK_ROPE_MODE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    monkeypatch.setattr(
        pc,
        "fingerprint",
        lambda c: {"card": c, "uuid": "GPU-t", "env": pc._env_switches(), "driver": "d"},
    )
    clock = _Clock()
    monkeypatch.setattr(pc.time, "monotonic", clock)
    state = {"capturing": False}
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["capturing"])
    for mod in (R, Q):
        monkeypatch.setattr(mod, "_VERDICTS", {})
        if hasattr(pc, "RaceRecheck"):
            monkeypatch.setattr(mod, "_RECHECK", pc.RaceRecheck())
        mod._STORE.forget()
    monkeypatch.setattr(R, "_ERRORED", set())
    yield {"clock": clock, "state": state, "dir": tmp_path}
    for mod in (R, Q):
        mod._STORE.forget()


def _scripted(monkeypatch, mod, results):
    calls = []

    def check(*a, **k):
        calls.append(a)
        return json.loads(json.dumps(results[min(len(calls) - 1, len(results) - 1)]))

    monkeypatch.setattr(mod, "_check", check)
    return calls


def _row(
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


# #23452 GPU gate: a neighbour compiling Triton kernels makes fused lose to stock; when quiet it wins.
_CONTENDED = _row(0.050, 0.142)
_QUIET = _row(0.160, 0.129)
_STOCK_WINS = _row(0.100, 0.150)


def _x(dim = 5376):
    return torch.empty(1, 4, dim, dtype = _BF)


def _row_use(x = None) -> bool:
    v = R.verdict(_x() if x is None else x)
    return bool(v and v["use"])


def _stored_files(tmp_path):
    return sorted(p.name for p in tmp_path.glob("diffusion_h3_*.json"))


def test_a_contended_first_race_keeps_fused_and_a_later_win_settles_it(env, monkeypatch):
    calls = _scripted(monkeypatch, R, [_CONTENDED, _QUIET])
    assert _row_use()
    env["clock"].now += 0.5
    assert _row_use() and len(calls) == 1
    assert _stored_files(env["dir"]) == []
    env["clock"].now += 1.0
    assert _row_use() and len(calls) == 2
    env["clock"].now += 100.0
    assert _row_use() and len(calls) == 2
    assert not _pending(R)
    assert R._stored(0, f"{_BF}|5376") == _QUIET


def test_a_loss_in_every_race_settles_on_stock_and_only_then_is_stored(env, monkeypatch):
    calls = _scripted(monkeypatch, R, [_STOCK_WINS])
    seen = []
    for t in (0.0, 1.0, 4.0, 15.0, 60.0):
        env["clock"].now = 1000.0 + t
        seen.append(_row_use())
        if t < 15.0:
            assert R._stored(0, f"{_BF}|5376") is None
    assert seen == [True, True, True, False, False]
    assert len(calls) == 1 + len(_DELAYS)
    assert R._stored(0, f"{_BF}|5376") == _STOCK_WINS


def test_an_uncontended_win_is_one_race_as_before(env, monkeypatch):
    calls = _scripted(monkeypatch, R, [_QUIET])
    for t in (0.0, 2.0, 30.0):
        env["clock"].now = 1000.0 + t
        assert R.verdict(_x()) == _QUIET
    assert len(calls) == 1 and not _pending(R)


def test_a_mismatch_is_final_at_once(env, monkeypatch):
    calls = _scripted(monkeypatch, R, [_row(0, 0, exact = False)])
    for t in (0.0, 2.0, 30.0):
        env["clock"].now = 1000.0 + t
        assert not _row_use()
    assert len(calls) == 1 and not _pending(R)


def test_the_kill_switch_keeps_the_single_final_race(env, monkeypatch):
    monkeypatch.setenv(_ENV, "0")
    calls = _scripted(monkeypatch, R, [_CONTENDED, _QUIET])
    assert R.verdict(_x()) == _CONTENDED
    env["clock"].now += 60.0
    assert not _row_use() and len(calls) == 1
    assert R._stored(0, f"{_BF}|5376") == _CONTENDED


def test_no_race_runs_during_a_cuda_graph_capture(env, monkeypatch):
    calls = _scripted(monkeypatch, R, [_CONTENDED, _QUIET])
    assert _row_use()
    env["clock"].now += 2.0
    env["state"]["capturing"] = True
    assert _row_use() and len(calls) == 1
    env["state"]["capturing"] = False
    assert _row_use() and len(calls) == 2


def test_a_recheck_that_raises_falls_back_to_stock_like_a_cold_probe(env, monkeypatch):
    results = [_CONTENDED]

    def check(*a):
        if len(results) > 1:
            R._CHECK_ERRORS[0] += 1
            return {"exact": False, "use": False, "ms": {}}
        results.append(None)
        return dict(_CONTENDED, ms = dict(_CONTENDED["ms"]))

    monkeypatch.setattr(R, "_check", check)
    assert _row_use()
    env["clock"].now += 2.0
    assert not _row_use()
    assert (0, _BF, 5376) in R._ERRORED and not _pending(R)
    assert R._stored(0, f"{_BF}|5376") is None


def test_the_hot_path_reads_the_dict_while_nothing_is_pending(env, monkeypatch):
    _scripted(monkeypatch, R, [_QUIET])
    R.verdict(_x())
    monkeypatch.setattr(
        R, "_recheck", lambda *a: pytest.fail("recheck on a settled verdict"), raising = False
    )
    assert _row_use()


def _qk_verdict():
    return Q.verdict(torch.empty(1, 4, 24, 128, dtype = _BF), 96, Q.ROUNDING_ONCE)


_QK_CONTENDED = _qk({"stock": 0.05, "fused": 0.14, "rope": 0.15})
_QK_QUIET = _qk({"stock": 1.0, "fused": 0.2, "rope": 0.5})
_QK_SPLIT = _qk({"stock": 1.0, "fused": 1.2, "rope": 0.5})


def test_qk_a_contended_first_race_keeps_the_fused_form_until_a_later_win(env, monkeypatch):
    calls = _scripted(monkeypatch, Q, [_QK_CONTENDED, _QK_QUIET])
    first = _qk_verdict()
    assert first["order"] == ["fused", "rope"]
    assert _stored_files(env["dir"]) == []
    env["clock"].now += 1.0
    assert _qk_verdict() == _QK_QUIET and len(calls) == 2
    env["clock"].now += 100.0
    _qk_verdict()
    assert len(calls) == 2 and not _pending(Q)


def test_qk_a_loss_in_every_race_settles_on_the_race_order(env, monkeypatch):
    calls = _scripted(monkeypatch, Q, [_QK_SPLIT])
    orders = []
    for t in (0.0, 1.0, 4.0, 15.0, 60.0):
        env["clock"].now = 1000.0 + t
        orders.append(_qk_verdict()["order"])
    assert orders[:3] == [["rope", "fused"]] * 3
    assert orders[3:] == [["rope"], ["rope"]]
    assert len(calls) == 1 + len(_DELAYS)


def test_qk_an_uncontended_win_and_the_kill_switch(env, monkeypatch):
    calls = _scripted(monkeypatch, Q, [_QK_QUIET])
    assert _qk_verdict() == _QK_QUIET
    env["clock"].now += 30.0
    _qk_verdict()
    assert len(calls) == 1
    Q._VERDICTS.clear()
    Q._STORE.forget()
    (env["dir"] / "diffusion_h3_qknorm.json").unlink(missing_ok = True)
    monkeypatch.setenv(_ENV, "0")
    _scripted(monkeypatch, Q, [_QK_CONTENDED])
    assert _qk_verdict()["order"] == []


def test_qk_a_recheck_oom_keeps_the_render_and_settles_unstored(env, monkeypatch):
    calls = _scripted(monkeypatch, Q, [_QK_CONTENDED])
    assert _qk_verdict()["order"] == ["fused", "rope"]

    def oom(*a, **k):
        calls.append(a)
        raise torch.OutOfMemoryError("probe")

    monkeypatch.setattr(Q, "_check", oom)
    env["clock"].now += 2.0
    assert _qk_verdict()["order"] == _QK_CONTENDED["order"]
    env["clock"].now += 100.0
    _qk_verdict()
    assert len(calls) == 2 and not _pending(Q)
    assert _stored_files(env["dir"]) == []


def test_qk_the_kernel_in_use_is_logged_once_and_again_when_a_later_race_settles_it(
    env, monkeypatch
):
    from core.inference import video_minimax_h3_qknorm_log as QL

    lines = []

    class _Log:
        def info(self, msg, *args):
            lines.append(msg % args)

    monkeypatch.setattr(QL, "_LOGGED", {})
    _scripted(monkeypatch, Q, [_QK_CONTENDED, _QK_QUIET])
    for t in (0.0, 0.1, 2.0, 60.0):
        env["clock"].now = 1000.0 + t
        _qk_verdict()
        QL.log_choice(_Log())
    assert len(lines) == 2
    assert (
        "runs the fused kernel (fused 0.14 / rope 0.15 / stock 0.05 ms when timed; to be"
        in lines[0]
    )
    assert "runs the fused kernel (fused 0.2 / rope 0.5 / stock 1.0 ms when timed)" in lines[1]
    # a new process reads the stored race: logged with its times, not raced again
    calls = _scripted(monkeypatch, Q, [])
    Q._VERDICTS.clear()
    Q._STORE.forget()
    QL._LOGGED.clear()
    _qk_verdict()
    QL.log_choice(_Log())
    assert calls == [] and lines[2] == lines[1]
    assert "video_minimax_h3_qknorm_log.py" not in Q.PERSIST_SOURCES


# RTX 6000 Ada, 40 first races of one build: rope / fused 0.90 to 1.39. This is the one that put rope first.
_QK_NEAR_TIE = _qk({"stock": 0.14131, "fused": 0.05325, "rope": 0.04813})
_QK_USUAL = _qk({"stock": 0.18451, "fused": 0.0471, "rope": 0.05837})


def _next_process() -> dict:
    Q._VERDICTS.clear()
    Q._STORE.forget()
    return _qk_verdict()


def test_qk_a_near_tie_serves_fused_and_is_not_stored_until_a_later_race_settles_it(
    env, monkeypatch
):
    assert _QK_NEAR_TIE["order"] == ["rope", "fused"]
    calls = _scripted(monkeypatch, Q, [_QK_NEAR_TIE, _QK_USUAL])
    assert _qk_verdict()["order"] == ["fused", "rope"]
    assert _stored_files(env["dir"]) == [] and len(calls) == 1
    env["clock"].now += 0.5
    assert _qk_verdict()["order"] == ["fused", "rope"] and len(calls) == 1
    env["clock"].now += 1.0
    assert _qk_verdict() == _QK_USUAL and len(calls) == 2
    assert not _pending(Q)
    assert _next_process() == _QK_USUAL and len(calls) == 2


def test_qk_rope_ahead_in_every_race_is_stored(env, monkeypatch):
    calls = _scripted(monkeypatch, Q, [_QK_NEAR_TIE])
    orders = []
    for t in (0.0, *_DELAYS):
        assert _stored_files(env["dir"]) == []
        env["clock"].now = 1000.0 + t
        orders.append(_qk_verdict()["order"][0])
    assert orders == ["fused"] * len(_DELAYS) + ["rope"]
    assert len(calls) == 1 + len(_DELAYS) and not _pending(Q)
    assert _next_process()["order"] == ["rope", "fused"] and len(calls) == 1 + len(_DELAYS)


@pytest.mark.parametrize("fused, first", [(0.2, "fused"), (0.31, "fused"), (0.39, "rope")])
def test_qk_a_clear_race_is_still_one_race(env, monkeypatch, fused, first):
    table = _qk({"stock": 1.0, "fused": fused, "rope": 0.3})
    calls = _scripted(monkeypatch, Q, [table])
    for t in (0.0, 1.0, 4.0, 15.0):
        env["clock"].now = 1000.0 + t
        assert _qk_verdict()["order"][0] == first
    assert len(calls) == 1 and not _pending(Q)


def test_qk_the_kill_switch_keeps_the_first_race_of_a_near_tie(env, monkeypatch):
    monkeypatch.setenv(_ENV, "0")
    calls = _scripted(monkeypatch, Q, [_QK_NEAR_TIE])
    assert _qk_verdict() == _QK_NEAR_TIE
    env["clock"].now += 30.0
    assert _qk_verdict() == _QK_NEAR_TIE and len(calls) == 1
