# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The int8 GEMM probe warm-up covers what the load's serial probes compile, and starts with the load.

A fresh card compiles the probe kernels on a thread pool beside the weight reads (``start_early_probe_prewarm``); the
load thread joins it before any timed probe, then ``device_config`` / ``unlisted_config`` decide serially. Whatever the
warm-up leaves out compiles one kernel at a time on the load thread. These pin the warm-up's job list to the serial
path's probes, race and latency launches (and nothing it never probes), and the load's kick to its start. CPU only:
capability, probes, races and the verdict store are faked."""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_gemm as g8

_BACKEND = Path(__file__).resolve().parents[1]


def _reset():
    for d in (
        g8._DEVICE_CFG,
        g8._DEVICE_TILES,
        g8._DEVICE_TMA,
        g8._UNLISTED_PROBE,
        g8._UNLISTED_OK,
        g8._UNLISTED_TIMING,
        g8._UNLISTED_TILE,
        g8._UNLISTED_RACE,
    ):
        d.clear()
    g8._UNLISTED_CARDS.clear()


class _Store:
    """In-memory stand-in for the per-card verdict store (``_cfg_store``), shared across simulated processes."""

    def __init__(self):
        self.slots: dict = {}

    def get(self, card, slot):
        return self.slots.get((card, slot))

    def put(self, card, slot, value):
        self.slots[(card, slot)] = value
        return True


class _Card:
    """A faked card: records every serial probe, race and latency check, and every warm-up job's target."""

    def __init__(
        self,
        monkeypatch,
        tmp_path,
        cap,
        race_winner = None,
        tma = False,
    ):
        self.cap, self.race_winner = cap, race_winner
        self.probes: list = []
        self.timed: list = []
        self.store = _Store()
        for name in (
            g8.INT8_GEMM_ENV,
            g8.INT8_GEMM_UNLISTED_ENV,
            g8.INT8_GEMM_RACE_ENV,
            g8.INT8_GEMM_TILES_ENV,
            g8.INT8_GEMM_TMA_ENV,
        ):
            monkeypatch.delenv(name, raising = False)
        # an installed INT8 library would serve the faked RTX 30
        monkeypatch.setenv(cut.CUTLASS_ENV, "0")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda index = None: None)
        monkeypatch.setattr(g8, "is_rocm_torch", lambda t: False)
        monkeypatch.setattr(g8, "_triton_version_ok", lambda version = None: True)
        monkeypatch.setattr(g8, "_triton_at_least", lambda major, minor: False)
        monkeypatch.setattr(g8, "_kernels", lambda: object())
        monkeypatch.setattr(g8, "_op", lambda: "op")
        monkeypatch.setattr(g8, "_tensor_descriptor", lambda: object() if tma else None)
        monkeypatch.setattr(g8, "_cfg_store", lambda index: self.store)
        monkeypatch.setattr(g8, "_race_cache_file", lambda: tmp_path / g8._RACE_CACHE_NAME)
        monkeypatch.setattr(g8, "_race_key", lambda index: f"card{index}")
        monkeypatch.setattr(g8, "_probe", self._probe)
        monkeypatch.setattr(g8, "_unlisted_race", self._race)
        monkeypatch.setattr(g8, "_unlisted_latency", self._latency)
        _reset()

    def _probe(
        self,
        index,
        cfg,
        tma = False,
    ):
        self.probes.append((cfg, tma))
        return True

    def _race(self, index, cfgs):
        self.timed.extend(cfgs)
        return {cfg: (5.0 if cfg == self.race_winner else 10.0) for cfg in cfgs}

    def _latency(self, index, cfg):
        self.timed.append(cfg)
        return {"fused": 10.0, "stock": 20.0}

    @staticmethod
    def warm(jobs):
        """The probe targets of a warm-up job list (every job is a probe)."""
        assert all(j.func is g8._probe for j in jobs)
        probes = {(j.args[1], bool(j.keywords.get("tma", False))) for j in jobs}
        assert len(probes) == len(jobs), "a warm-up job compiles the same probe twice"
        return probes


@pytest.fixture(autouse = True)
def _clean():
    _reset()
    yield
    _reset()


@pytest.mark.parametrize("winner", [None, g8._UNLISTED_RACE_TILES[0]])
def test_an_unlisted_card_compiles_every_cold_probe_and_race_kernel_ahead(
    monkeypatch, tmp_path, winner
):
    # RTX 3090 (sm_86): the fallback probe, each race tile's probe, the race and the latency check all ran one compile
    # at a time on the load thread; the warm-up had no jobs for an unlisted arch.
    card = _Card(monkeypatch, tmp_path, (8, 6), race_winner = winner)
    probes = card.warm(g8._gemm_probe_jobs(0))
    assert g8.device_config(0) is not None
    assert set(card.probes) == probes
    # the race and the latency check launch the variant each tile's probe compiled
    assert set(card.timed) == {g8._FALLBACK_CONFIG, *g8._UNLISTED_RACE_TILES}
    assert {(t, False) for t in card.timed} <= probes


@pytest.mark.parametrize("winner", [None, g8._UNLISTED_RACE_TILES[0]])
def test_a_returning_unlisted_card_compiles_only_what_it_probes_again(
    monkeypatch, tmp_path, winner
):
    card = _Card(monkeypatch, tmp_path, (8, 6), race_winner = winner)
    g8.device_config(0)
    _reset()  # a new process: the verdicts and the race winner come back from disk
    card.probes.clear()
    card.timed.clear()
    probes = card.warm(g8._gemm_probe_jobs(0))
    assert g8.device_config(0) is not None
    assert (
        set(card.probes) == probes
    )  # a stored race winner is probed again each process; the fallback is not
    assert card.timed == []
    assert probes == (set() if winner is None else {(winner, False)})


def test_forced_and_skipped_unlisted_cards(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, (8, 6))
    monkeypatch.setenv(g8.INT8_GEMM_UNLISTED_ENV, "force")
    probes = card.warm(g8._gemm_probe_jobs(0))
    assert g8.device_config(0) == g8._FALLBACK_CONFIG
    assert set(card.probes) == probes == {(g8._FALLBACK_CONFIG, False)}
    assert card.timed == []
    monkeypatch.setenv(g8.INT8_GEMM_UNLISTED_ENV, "0")
    _reset()
    assert g8._gemm_probe_jobs(0) == []
    monkeypatch.delenv(g8.INT8_GEMM_UNLISTED_ENV)
    card = _Card(monkeypatch, tmp_path, (10, 0))  # measured slower than cuBLAS: never probed
    assert g8._gemm_probe_jobs(0) == []
    assert g8.device_config(0) is None and card.probes == []


@pytest.mark.parametrize("cap, tma", [((8, 9), False), ((8, 0), False), ((12, 0), True)])
def test_a_listed_card_compiles_what_device_config_probes_and_no_unused_fallback(
    monkeypatch, tmp_path, cap, tma
):
    # The fallback tile is probed only when the arch tile fails: compiling it up front cost every passing card a
    # kernel. sm_120's TMA probe ran serially after the warm-up.
    card = _Card(monkeypatch, tmp_path, cap, tma = tma)
    probes = card.warm(g8._gemm_probe_jobs(0))
    assert g8.device_config(0) == g8.arch_config(cap)
    assert set(card.probes) == probes
    assert any(t for _cfg, t in probes) is tma
    if g8.arch_config(cap) != g8._FALLBACK_CONFIG:
        assert (g8._FALLBACK_CONFIG, False) not in probes


def test_a_failing_arch_tile_still_probes_the_fallback_serially(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, (8, 9))
    want = g8.arch_config((8, 9))
    monkeypatch.setattr(
        g8, "_probe", lambda index, cfg, tma = False: card.probes.append((cfg, tma)) or cfg != want
    )
    assert g8.device_config(0) == g8._FALLBACK_CONFIG
    assert (g8._FALLBACK_CONFIG, False) in card.probes


def test_the_load_starts_the_warm_up_before_its_downloads():
    # The early kick sat at the denoiser read, after the downloads, the text-encoder read and the pipeline imports:
    # on a Colab L4 the load thread then waited about 10 s for the compiles to finish.
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    run_load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_run_load"
    )
    calls = [n for n in ast.walk(run_load) if isinstance(n, ast.Call)]
    kicks = [c.lineno for c in calls if ast.unparse(c.func) == "_kick_early_probe_prewarm"]
    loads = [c.lineno for c in calls if ast.unparse(c.func) == "_prefetch_and_load"]
    assert kicks and loads and max(kicks) < min(loads)
    kick_if = next(
        n
        for n in ast.walk(run_load)
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "_kick_early_probe_prewarm"
            for c in ast.walk(n)
        )
    )
    assert "== 'int8'" in _kick_guards(kick_if) and "kind == 'pipeline'" in ast.unparse(
        kick_if.test
    )
    # After every pre-download refusal (gated repo, incompatible pick, footprint): a refused load compiles nothing.
    refusals = [
        c.lineno
        for c in calls
        if ast.unparse(c.func)
        in (
            "_assert_base_repo_accessible",
            "assert_pick_is_not_speech",
            "self.declared_footprint_shortfall",
        )
    ]
    raises = [
        n.lineno
        for n in ast.walk(run_load)
        if isinstance(n, ast.Raise)
        and n.exc is not None
        and "UnifiedMemoryShortfallError" in ast.unparse(n.exc)
    ]
    assert refusals and raises and min(kicks) > max(refusals + raises)
    # Only for a live load: a load unload() cancelled during the Hub calls starts nothing afterwards.
    test = _kick_guards(kick_if)
    assert "self._load_token == token" in test and "cancel_event.is_set()" in test


def test_unload_stops_and_joins_the_early_warm_up():
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    unload = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name == "unload"
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "self._unload_locked"
            for c in ast.walk(n)
        )
    )
    calls = [n for n in ast.walk(unload) if isinstance(n, ast.Call)]
    teardown = [c.lineno for c in calls if ast.unparse(c.func) == "self._unload_locked"]
    joins = [c.lineno for c in calls if ast.unparse(c.func).endswith("stop_early_probe_prewarm")]
    assert teardown and joins and min(joins) > max(teardown)
    # Not in _unload_locked: load_pipeline calls it too, and a join there would end the overlap with the weight read.
    locked = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_unload_locked"
    )
    assert not any(
        isinstance(c, ast.Call) and ast.unparse(c.func).endswith("_early_probe_prewarm")
        for c in ast.walk(locked)
    )


def test_the_prefetch_restart_at_the_denoiser_read_keeps_the_warm_up_compiling():
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    blocks = [
        getattr(node, field)
        for node in ast.walk(tree)
        for field in ("body", "orelse", "finalbody")
        if isinstance(getattr(node, field, None), list)
    ]
    for body in blocks:
        for i, stmt in enumerate(body):
            if (
                isinstance(stmt, ast.If)
                and ast.unparse(stmt.test) == "pipeline_seed_scheme == 'int8'"
                and any(
                    isinstance(c, ast.Call) and ast.unparse(c.func) == "_kick_early_probe_prewarm"
                    for c in ast.walk(stmt)
                )
            ):
                stops = [
                    c
                    for s in body[:i]
                    for c in ast.walk(s)
                    if isinstance(c, ast.Call) and ast.unparse(c.func) == "self._stop_load_prefetch"
                ]
                assert (
                    stops
                    and ast.unparse(stops[-1]) == "self._stop_load_prefetch(join_probes=False)"
                )
                return
    raise AssertionError("load_pipeline's int8 kick not found")


def test_only_the_restart_skips_the_join(monkeypatch):
    import core.inference.diffusion as D

    joined = []
    monkeypatch.setattr(g8, "join_early_probe_prewarm", lambda index = None: joined.append(index))
    me = types.SimpleNamespace(_load_prefetch = None)
    D.DiffusionBackend._stop_load_prefetch(me, join_probes = False)
    assert joined == []
    D.DiffusionBackend._stop_load_prefetch(me)
    assert joined == [None]
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    skips = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "self._stop_load_prefetch"
        and n.keywords
    ]
    assert len(skips) == 1


def test_the_probe_compiles_the_variant_the_race_and_latency_check_time():
    # i8mm_dq does not specialize M; Triton specializes the other ints on ``% 16 == 0`` / ``== 1``, and EVEN_K is
    # K % BLOCK_K == 0. The race and the latency check launch the probe's first signature (no bias, bf16 scales), so
    # the warm-up's probe jobs already compile what they time.
    _m, n, k, bias, xs32 = g8._PROBE_SHAPES[0]
    assert not bias and not xs32

    def variant(n, k, cfg):
        dims = (n, k, k, k, n)  # N, K and the row strides of a, w, out
        return tuple((v % 16 == 0, v == 1) for v in dims) + (k % cfg[2] == 0,)

    for cfg in (g8._FALLBACK_CONFIG, *g8._UNLISTED_RACE_TILES):
        for _m2, n2, k2 in g8._UNLISTED_RACE_SHAPES + g8._UNLISTED_LATENCY_SHAPES:
            assert variant(n2, k2, cfg) == variant(n, k, cfg)
    src = (_BACKEND / "core" / "inference" / "diffusion_int8_gemm.py").read_text(encoding = "utf-8")
    assert '@triton.jit(do_not_specialize = ["M"])\n    def i8mm_dq(' in src


def test_a_refused_unlisted_fallback_compiles_nothing_ahead(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, (8, 6))
    card.store.put("cuda:0", f"unlisted|{g8._cfg_key(g8._FALLBACK_CONFIG)}", False)
    assert g8._gemm_probe_jobs(0) == []
    assert g8.device_config(0) is None and card.probes == [] and card.timed == []


def test_a_stored_tile_verdict_still_warms_a_missing_tma_probe(monkeypatch, tmp_path):
    card = _Card(monkeypatch, tmp_path, (12, 0), tma = True)
    g8.device_config(0)
    _reset()
    tma = g8.tma_config((12, 0))
    card.store.slots.pop(("cuda:0", f"tma|{g8._cfg_key(tma)}"))
    card.probes.clear()
    probes = card.warm(g8._gemm_probe_jobs(0))
    g8.device_config(0)
    assert set(card.probes) == probes == {(tma, True)}


def test_the_early_kick_waits_for_an_idle_engine_and_a_failed_load_joins_it():
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    run_load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_run_load"
    )
    kick_if = next(
        n
        for n in ast.walk(run_load)
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "_kick_early_probe_prewarm"
            for c in ast.walk(n)
        )
    )
    test = _kick_guards(kick_if)
    assert "self._state is None" in test and "self._active_generate_cancel is None" in test
    outer = next(
        t
        for t in ast.walk(run_load)
        if isinstance(t, ast.Try)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "logger.error"
            for h in t.handlers
            for c in ast.walk(h)
        )
    )
    handler = next(
        h
        for h in outer.handlers
        if any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "logger.error" for c in ast.walk(h)
        )
    )
    # The handler flags the failure and stamps the error without waiting on the compiles.
    assert ast.unparse(handler.body[0]) == "load_failed = True"
    assert not any(
        isinstance(c, ast.Call) and ast.unparse(c.func).endswith("join_early_probe_prewarm")
        for c in ast.walk(handler)
    )
    # The join runs afterwards in finally (also after a superseded load's early return), only for a failed load.
    joins = [
        n
        for n in outer.finalbody
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "load_failed"
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func).endswith("join_early_probe_prewarm")
            for c in ast.walk(n)
        )
    ]
    assert len(joins) == 1


def test_every_other_load_joins_a_leftover_warm_up_before_its_teardown():
    # A failed int8 load stamps its error first, so the next load may start while its warm-up still compiles.
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_pipeline"
    )
    gate = next(
        n
        for n in ast.walk(load)
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func).endswith("join_early_probe_prewarm")
            for c in ast.walk(n)
        )
    )
    assert (
        ast.unparse(gate.test)
        == "not (kind == 'pipeline' and _pipeline_prequant_planned == 'int8')"
    )
    teardown = min(
        c.lineno
        for c in ast.walk(load)
        if isinstance(c, ast.Call) and ast.unparse(c.func) == "self._unload_locked"
    )
    assert gate.lineno < teardown


def _kick_guards(kick_if) -> str:
    """Every condition between the load and the early kick (the cheap pre-check and the locked liveness re-check)."""
    return " and ".join(
        ast.unparse(n.test)
        for n in ast.walk(kick_if)
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "_kick_early_probe_prewarm"
            for c in ast.walk(n)
        )
    )


def test_the_kick_rechecks_the_load_under_the_cancel_lock():
    # unload() bumps the token under _load_cancel_lock, then joins: the kick must not slip in between.
    tree = ast.parse((_BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8"))
    run_load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_run_load"
    )
    locked = [
        w
        for w in ast.walk(run_load)
        if isinstance(w, ast.With)
        and any(ast.unparse(i.context_expr) == "self._load_cancel_lock" for i in w.items)
        and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "_kick_early_probe_prewarm"
            for c in ast.walk(w)
        )
    ]
    assert len(locked) == 1
    inner = next(n for n in locked[0].body if isinstance(n, ast.If))
    test = ast.unparse(inner.test)
    for cond in (
        "self._load_token == token",
        "cancel_event.is_set()",
        "self._unload_waiters",
        "self._state is None",
    ):
        assert cond in test


def test_join_with_nothing_started_touches_no_cuda(monkeypatch):
    # join never raises, so record instead: an idle unload() must not probe CUDA (or import torch) for nothing.
    seen = []
    monkeypatch.setattr(g8, "_EARLY_PREWARM", {})
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: seen.append("capture") or False
    )
    monkeypatch.setattr(g8, "_thread_compiling", lambda: seen.append("compiling") or False)
    g8.join_early_probe_prewarm()
    assert seen == []
