# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_gemm as g8
from core.inference import diffusion_probe_cache as pc


class _Ctx:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def card(monkeypatch, tmp_path):
    for name in (
        g8.INT8_GEMM_ENV,
        g8.INT8_GEMM_TMA_ENV,
        g8.INT8_GEMM_UNLISTED_ENV,
        "UNSLOTH_DIFFUSION_INT8_GEMM_TILES",
        "UNSLOTH_DIFFUSION_INT8_GEMM_RACE",
        "UNSLOTH_DIFFUSION_PROBE_CACHE",
    ):
        monkeypatch.delenv(name, raising = False)
    state = {"probes": [], "latency": 0, "oom": set(), "error": set(), "cap": (12, 0)}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: state["cap"])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "device", _Ctx)
    monkeypatch.setattr(g8, "is_rocm_torch", lambda t: False)
    monkeypatch.setattr(g8, "_triton_version_ok", lambda version = None: True)
    monkeypatch.setattr(g8, "_kernels", lambda: object())
    monkeypatch.setattr(g8, "_op", lambda: object())
    monkeypatch.setattr(g8, "_tensor_descriptor", lambda: object())
    monkeypatch.setattr(g8, "_triton38_sm8x", lambda cap: False)
    monkeypatch.setattr(g8, "_race_cache_file", lambda: tmp_path / "race.json")
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    monkeypatch.setattr(
        pc, "fingerprint", lambda c: {"card": c, "uuid": "GPU-t", "env": pc._env_switches()}
    )
    monkeypatch.setattr(g8, "_cfg_extra", lambda index = None: {"libdevice": "x", "ptxas": "13.0"})
    monkeypatch.setattr(g8, "_PROBE_OOMS", [0])
    monkeypatch.setattr(g8, "_PROBE_ERRORS", [0])

    def probe(
        index,
        cfg,
        tma = False,
    ):
        kind = "tma" if tma else "ptr"
        state["probes"].append(kind)
        if kind in state["oom"]:
            g8._PROBE_OOMS[0] += 1  # as _probe's except counts an OOM
            return False
        if kind in state["error"]:
            g8._PROBE_ERRORS[0] += 1
            return False
        return True

    def latency(index, cfg):
        state["latency"] += 1
        return {"fused": 10.0, "stock": 12.0}

    monkeypatch.setattr(g8, "_probe", probe)
    monkeypatch.setattr(g8, "_unlisted_latency", latency)
    monkeypatch.setattr(g8, "_unlisted_race", lambda index, cfgs: {t: 1.0 for t in cfgs})
    return state


def _new_process(monkeypatch, state):
    for name in (
        "_DEVICE_CFG",
        "_DEVICE_TILES",
        "_DEVICE_TMA",
        "_UNLISTED_PROBE",
        "_UNLISTED_OK",
        "_UNLISTED_TIMING",
    ):
        monkeypatch.setattr(g8, name, {})
    monkeypatch.setattr(g8, "_UNLISTED_TILE", {})
    monkeypatch.setattr(g8, "_UNLISTED_RACE", {})
    monkeypatch.setattr(g8, "_UNLISTED_CARDS", set())
    state["probes"].clear()
    state["latency"] = 0


def _load(monkeypatch, state):
    _new_process(monkeypatch, state)
    cfg = g8.device_config(0)
    return cfg, dict(g8._DEVICE_TMA), list(state["probes"]), state["latency"]


def test_sm120_tma_verdict_is_read_back(monkeypatch, card):
    cfg, tma, probes, _ = _load(monkeypatch, card)
    assert cfg is not None and tma == {0: g8._TMA_CONFIG[(12, 0)]} and "tma" in probes
    cfg2, tma2, probes2, _ = _load(monkeypatch, card)
    assert probes2 == [] and (cfg2, tma2) == (cfg, tma)


def test_tma_switch_and_cache_switch_reprobe(monkeypatch, card):
    _load(monkeypatch, card)
    assert _load(monkeypatch, card)[2] == []
    monkeypatch.setenv(g8.INT8_GEMM_TMA_ENV, "1")
    assert "tma" in _load(monkeypatch, card)[2]
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")
    assert "tma" in _load(monkeypatch, card)[2]


def test_source_change_reprobes_tma(monkeypatch, card):
    digest = ["a"]
    monkeypatch.setattr(pc.Namespace, "_source_digest", lambda self: digest[0])
    _load(monkeypatch, card)
    assert _load(monkeypatch, card)[2] == []
    digest[0] = "b"
    assert "tma" in _load(monkeypatch, card)[2]


@pytest.mark.parametrize("fault", ["oom", "error"])
def test_faulted_tma_probe_is_not_stored(monkeypatch, card, fault):
    card[fault].add("tma")
    _, tma, probes, _ = _load(monkeypatch, card)
    assert tma == {} and "tma" in probes
    card[fault].clear()
    _, tma, probes, _ = _load(monkeypatch, card)
    assert probes == ["tma"] and tma == {0: g8._TMA_CONFIG[(12, 0)]}
    assert _load(monkeypatch, card)[2] == []


def test_unlisted_probe_and_latency_are_read_back(monkeypatch, card):
    card["cap"] = (12, 1)  # GB10: no listed tile
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_GEMM_RACE", "0")
    cfg, _, probes, timed = _load(monkeypatch, card)
    assert cfg == g8._FALLBACK_CONFIG and probes and timed == 1
    cfg2, _, probes2, timed2 = _load(monkeypatch, card)
    assert cfg2 == cfg and probes2 == [] and timed2 == 0
    assert g8._UNLISTED_TIMING[0]["fused"] == 10.0


def test_unlisted_out_of_memory_probe_is_not_stored(monkeypatch, card):
    card["cap"] = (12, 1)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_GEMM_RACE", "0")
    card["oom"].add("ptr")
    cfg, _, _, timed = _load(monkeypatch, card)
    assert cfg is None and timed == 0
    card["oom"].clear()
    cfg, _, probes, timed = _load(monkeypatch, card)
    assert cfg == g8._FALLBACK_CONFIG and probes == ["ptr"] and timed == 1


def test_unlisted_failed_latency_run_is_not_stored(monkeypatch, card):
    card["cap"] = (12, 1)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_GEMM_RACE", "0")

    def broken(index, cfg):
        card["latency"] += 1
        raise RuntimeError("graph capture failed")

    monkeypatch.setattr(g8, "_unlisted_latency", broken)
    assert _load(monkeypatch, card)[0] is None
    assert _load(monkeypatch, card)[3] == 1


# (Triton, cuBLAS) us of eleven starts of one RTX 3060
_ONE_CARD = (
    (5978, 6106),
    (6232, 6136),
    (6247, 6127),
    (6244, 6100),
    (6241, 6091),
    (6251, 6160),
    (6238, 6109),
    (6251, 6104),
    (6153, 6117),
    (6122, 6020),
    (6078, 6099),
)


@pytest.mark.parametrize("cap", [(8, 6), (12, 1)])
@pytest.mark.parametrize("first", range(len(_ONE_CARD)))
def test_a_near_tie_gives_every_start_the_same_side(monkeypatch, card, cap, first):
    card["cap"] = cap
    timings = iter(_ONE_CARD[first:] + _ONE_CARD[:first])

    def near_tie(index, cfg):
        card["latency"] += 1
        fused, stock = next(timings)
        return {"fused": float(fused), "stock": float(stock)}

    monkeypatch.setattr(g8, "_unlisted_latency", near_tie)
    starts = [_load(monkeypatch, card) for _ in range(10)]
    assert [cfg for cfg, *_ in starts] == [None] * 10
    assert [timed for *_, timed in starts] == [1] + [0] * 9


@pytest.mark.parametrize("fused, wins", [(11.0, True), (13.0, False)])
def test_the_first_measured_side_stays(monkeypatch, card, fused, wins):
    card["cap"] = (12, 1)
    now = [fused]
    monkeypatch.setattr(
        g8, "_unlisted_latency", lambda index, cfg: {"fused": now[0], "stock": 12.0}
    )
    first = _load(monkeypatch, card)[0]
    assert (first is not None) == wins
    now[0] = 24.0 - fused
    assert [_load(monkeypatch, card)[0] for _ in range(9)] == [first] * 9


# best and median us of an RTX 3090: beside another program, then alone
_SHARED = {"fused": 9280.0, "stock": 8010.0, "fused_mid": 9430.0, "stock_mid": 9950.0}
_ALONE = {"fused": 4410.0, "stock": 4940.0, "fused_mid": 4720.0, "stock_mid": 5250.0}


@pytest.mark.parametrize("cap", [(8, 6), (12, 1)])
def test_a_shared_card_is_timed_again_and_keeps_no_wrong_result(monkeypatch, card, cap):
    card["cap"] = cap
    now = [_SHARED]
    monkeypatch.setattr(
        g8,
        "_unlisted_latency",
        lambda index, cfg: card.update(latency = card["latency"] + 1) or now[-1],
    )
    for _ in range(2):
        cfg, _, _, timed = _load(monkeypatch, card)
        assert cfg is None and timed == g8._LATENCY_TRIES
    now.append(_ALONE)
    assert [_load(monkeypatch, card)[3] for _ in range(3)] == [1, 0, 0]
    assert _load(monkeypatch, card)[0] is not None


def test_a_card_that_is_free_again_settles_within_one_start(monkeypatch, card):
    card["cap"] = (8, 6)
    timings = iter((_SHARED, _ALONE))
    monkeypatch.setattr(g8, "_unlisted_latency", lambda index, cfg: next(timings))
    assert _load(monkeypatch, card)[0] is not None
    assert _load(monkeypatch, card)[0] is not None


def test_a_near_tie_on_both_estimates_is_kept(monkeypatch, card):
    card["cap"] = (8, 6)
    tie = {"fused": 96.5, "stock": 100.0, "fused_mid": 98.0, "stock_mid": 100.0}
    timings = iter((tie,))
    monkeypatch.setattr(g8, "_unlisted_latency", lambda index, cfg: next(timings))
    assert [_load(monkeypatch, card)[0] for _ in range(3)] == [None] * 3


@pytest.mark.parametrize("fused", [0.0, float("inf"), float("nan")])
def test_unlisted_degenerate_latency_is_not_stored(monkeypatch, card, fused):
    card["cap"] = (12, 1)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_GEMM_RACE", "0")

    def broken_timer(index, cfg):
        card["latency"] += 1
        return {"fused": fused, "stock": 0.0 if fused == 0.0 else 12.0}

    monkeypatch.setattr(g8, "_unlisted_latency", broken_timer)
    _load(monkeypatch, card)
    assert _load(monkeypatch, card)[3] == 1  # measured again
