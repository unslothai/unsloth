# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--kv-resident-seqs: with the kvu-r15/final3 contract a multi-slot pool holds the sliding windows of R
resident sequences only (the server parks the rest). Studio plans today's launch first, then caps R only
where that buys context in the same memory: the throughput-safe R by default, 1 only when needed or opted
into (UNSLOTH_KV_RESIDENT_SEQS). A build that parks without the pins frees no VRAM: parking stays off there
unless forced."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_BACKEND_DIR = str(Path(HERE).parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import llama_server_preempt as preempt  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

pytestmark = pytest.mark.xdist_group("llama_server_preempt_resident")


# ------------------------------------------------------------------ policy


@pytest.mark.parametrize(
    "n,w,u,hybrid,want",
    [
        # Gemma-4 26B: 4 slots, W 1024, U 2048 -> 2 (reviewer 3 section 5); U 512 -> every slot.
        (4, 1024, 2048, False, 2),
        (4, 1024, 512, False, 4),
        # Muse-Glimmer: W 2048, U 512 -> 4 (R = 1 is a concurrency trade there).
        (4, 2048, 512, False, 4),
        # Two slots whose windows fit in W + U cells.
        (2, 1024, 2048, False, 1),
        # Padding: pad256(1000 + 1100) = 2304 >= 2 x 1000.
        (2, 1000, 1100, False, 1),
        # Hybrid recurrent models keep 2 rows on a multi-slot plan.
        (2, 1024, 2048, True, 2),
        (4, 0, 512, True, 4),
        (1, 1024, 512, False, 1),
    ],
)
def test_throughput_safe_resident(n, w, u, hybrid, want):
    assert preempt.throughput_safe_resident(n, w, u, recurrent_rows = hybrid) == want


def test_candidates_are_safe_two_and_one_below_the_slots():
    assert preempt.resident_candidates(4, 2) == (2, 1)
    assert preempt.resident_candidates(4, 3) == (3, 2, 1)
    assert preempt.resident_candidates(4, 4) == (2, 1)
    assert preempt.resident_candidates(2, 1) == (1,)
    assert preempt.resident_candidates(1, 1) == ()


def test_choose_resident_keeps_concurrency_unless_the_context_is_needed():
    choose = preempt.choose_resident
    # Gemma 24 GB shape: R=2 already gains, so the throughput-safe cap wins over R=1's extra context.
    assert choose({2: 150000, 1: 160000}, base_ctx = 140000, safe = 2) == 2
    # No cap gains context: keep the uncapped plan.
    assert choose({2: 140000, 1: 140000}, base_ctx = 140000, safe = 2) == 0
    # Only R=1 is safe and it gains.
    assert choose({1: 150000}, base_ctx = 140000, safe = 1) == 1
    # Muse shape: no capped plan keeps 4 users batched and the uncapped context is enough.
    assert choose({2: 45000, 1: 53760}, base_ctx = 36864, safe = 4) == 0
    # ... but under the needed context, R=1 buys it.
    assert choose({2: 26000, 1: 30000}, base_ctx = 20000, safe = 4) == 1
    # The safe cap gains but stays under the needed context: the smaller cap that reaches more.
    assert choose({2: 24000, 1: 30000}, base_ctx = 20000, safe = 2) == 1
    # Hybrid recurrent models never drop below 2 rows on their own.
    assert choose({2: 24000, 1: 30000}, base_ctx = 20000, safe = 2, recurrent_rows = True) == 2
    assert choose({1: 30000}, base_ctx = 20000, safe = 2, recurrent_rows = True) == 0


def test_resident_cap_needs_parking_the_contract_and_no_kill_switch():
    cap = preempt.resident_cap_possible
    assert cap(parking = True, has_resident_marker = True, env = {})
    assert not cap(parking = False, has_resident_marker = True, env = {})
    assert not cap(parking = True, has_resident_marker = False, env = {})
    for kill in ("LLAMA_KVU_RESIDENT",):
        assert not cap(parking = True, has_resident_marker = True, env = {kill: "0"})
        assert cap(parking = True, has_resident_marker = True, env = {kill: "1"})
    for arch in ("deepseek4", "deepseek41"):
        assert not cap(parking = True, has_resident_marker = True, architecture = arch, env = {})


@pytest.mark.parametrize(
    "extra_args,env,want",
    [
        (["--kv-resident-seqs", "2"], {}, 2),
        (["--kv-resident-seqs=3"], {}, 3),
        (["--kv_resident_seqs", "0"], {}, 0),
        (["--kv_resident_seqs=2"], {}, 2),
        (None, {"LLAMA_ARG_KV_RESIDENT_SEQS": "2"}, 2),
        (["--kv-resident-seqs", "3"], {"LLAMA_ARG_KV_RESIDENT_SEQS": "2"}, 3),
        (["--kv-resident-seqs", "x"], {}, None),
        (["--kv-resident-seqs", "1", "--kv_resident_seqs", "0"], {}, 0),
    ],
)
def test_the_users_resident_count_in_any_spelling(extra_args, env, want):
    assert preempt.user_kv_resident_seqs(extra_args, env) == want


@pytest.mark.parametrize(
    "args,env,want",
    [
        (["--preempt-ram", "4096"], {}, 4096),
        (["--preempt-ram=1916"], {}, 1916),
        (["--preempt_ram", "0"], {}, 0),
        (["--preempt_ram=-1"], {}, -1),
        ([], {"LLAMA_ARG_PREEMPT_RAM": "2048"}, 2048),
        (["--preempt-ram", "8"], {"LLAMA_ARG_PREEMPT_RAM": "2048"}, 8),
        ([], {}, None),
    ],
)
def test_the_effective_parking_budget(args, env, want):
    assert preempt.extra_args_preempt_ram(args, env) == want


def test_parking_planned_reads_aliases_and_env():
    caps = {"supports_kv_unified": True}

    def planned(extra_args = None, env = None):
        return preempt.parking_planned(
            caps = caps,
            architecture = "gemma4",
            has_preempt_marker = True,
            has_resident_marker = True,
            extra_args = extra_args,
            env = env or {},
        )

    assert planned()
    assert not planned(["--preempt_ram", "0"])
    assert not planned(["--preempt-ram=0"])
    assert not planned(env = {"LLAMA_ARG_PREEMPT_RAM": "0"})
    assert not planned(["--no_kv_unified"])
    assert not planned(["-no-kvu"])
    assert not planned(env = {"LLAMA_ARG_KV_UNIFIED": "0"})
    assert planned(["--no-kv-unified", "--kv_unified"])


def test_parking_without_the_pins_is_dormant_unless_forced():
    caps = {"supports_kv_unified": True}

    def planned(env, resident):
        return preempt.parking_planned(
            caps = caps,
            architecture = "gemma4",
            has_preempt_marker = True,
            has_resident_marker = resident,
            env = env,
        )

    assert not planned({}, False)
    assert planned({preempt.PREEMPT_ENV: "1"}, False)
    assert planned({preempt.PREEMPT_ENV: "on"}, False)
    assert planned({}, True)
    assert not planned({preempt.PREEMPT_ENV: "0"}, True)


def test_a_hybrid_model_on_an_unfixed_build_parks_only_when_asked():
    def planned(extra_args = None, **env):
        return preempt.parking_planned(
            caps = {"supports_kv_unified": True},
            architecture = "qwen35",
            has_preempt_marker = True,
            has_resident_marker = True,
            hybrid_unfixed = True,
            extra_args = extra_args,
            env = env,
        )

    def capped(extra_args = None, **env):
        return preempt.resident_cap_possible(
            parking = True,
            has_resident_marker = True,
            architecture = "qwen35",
            hybrid_unfixed = True,
            extra_args = extra_args,
            env = env,
        )

    assert not planned() and not planned(UNSLOTH_KV_RESIDENT_SEQS = "2")
    assert planned(**{preempt.PREEMPT_ENV: "1"})
    assert planned(["--preempt-ram", "4096"]) and planned(LLAMA_ARG_PREEMPT_RAM = "4096")
    # Parking alone does not stall: only a count somebody names caps the rows.
    assert not capped() and not capped(["--preempt-ram", "4096"])
    assert capped(["--kv-resident-seqs", "2"]) and capped(UNSLOTH_KV_RESIDENT_SEQS = "2")


def test_an_unmeasured_host_parks_only_when_asked():
    caps = {"supports_kv_unified": True}

    def planned(extra_args = None, **env):
        return preempt.parking_planned(
            caps = caps,
            architecture = "gemma4",
            has_preempt_marker = True,
            has_resident_marker = True,
            measured = False,
            extra_args = extra_args,
            env = env,
        )

    assert not planned()
    assert planned(**{preempt.PREEMPT_ENV: "1"})
    assert planned(["--preempt-ram", "4096"])
    assert planned(LLAMA_ARG_PREEMPT_RAM = "4096")
    assert not planned(["--preempt-ram", "0"])


@pytest.mark.parametrize(
    "args,removed",
    [
        (["--preempt-recompute"], True),
        (["--preempt_recompute"], True),
        (["--no-preempt-recompute"], False),
        (["-c", "4096"], False),
    ],
)
def test_recompute_stripped_in_every_spelling(args, removed):
    out, did = preempt.strip_preempt_recompute(["-np", "4", *args])
    assert did == removed
    assert not any(preempt.flag_name(a) == "--preempt-recompute" for a in out)


def test_props_report_the_applied_resident_count_and_recompute():
    base = {"enabled": True, "ram_mib": 2048, "notices": 2}
    assert preempt.parse_props_preempt({"preempt": base}).resident == 0
    assert preempt.parse_props_preempt({"preempt": {**base, "resident": 1}}).resident == 1
    assert preempt.parse_props_preempt({"preempt": {**base, "resident": "x"}}).resident == 0
    assert preempt.parse_props_preempt({"preempt": base}).parks
    # A server that may recompute is not the swap-only server Studio admits by slots for.
    rec = preempt.parse_props_preempt({"preempt": {**base, "recompute": True}})
    assert rec.recompute and not rec.parks


def test_studio_opt_in():
    assert preempt.studio_resident_opt_in({}) is None
    assert preempt.studio_resident_opt_in({"UNSLOTH_KV_RESIDENT_SEQS": "1"}) == 1
    assert preempt.studio_resident_opt_in({"UNSLOTH_KV_RESIDENT_SEQS": "0"}) is None
    assert preempt.studio_resident_opt_in({"UNSLOTH_KV_RESIDENT_SEQS": "x"}) is None
    assert preempt.studio_resident_opt_in({"UNSLOTH_KV_RESIDENT_SEQS": "auto"}) is None
    assert preempt.studio_resident_auto({"UNSLOTH_KV_RESIDENT_SEQS": " Auto "})
    assert not any(preempt.studio_resident_auto(e) for e in ({}, {"UNSLOTH_KV_RESIDENT_SEQS": "1"}))


# ------------------------------------------------------------------ marker probe

_PRE = b"LLAMA_ARG_PREEMPT_RAM\0"
_RES = b"LLAMA_ARG_KV_RESIDENT_SEQS\0"
_SRV = preempt.KV_RESIDENT_SERVER_MARKERS[0] + b" %d\0"
# Contract 2: the same pins before the parking fixes.
_SRV_UNFIXED = b"recurrent state rows at once, but this server keeps %d\0"
_LIB = b"".join(preempt.KV_RESIDENT_LIB_MARKERS)


def _build(
    root: Path,
    *,
    server: bytes = b"",
    common: bytes = b"",
    core: bytes = b"",
    static = False,
):
    """llama-server naming its libs (DT_NEEDED stand-in, NUL-ended), libllama-common and libllama beside it."""
    root.mkdir(parents = True, exist_ok = True)
    names = b"" if static else b"libllama-common.so.1\0libllama.so.1\0"
    (root / "llama-server").write_bytes(b"\x7fELF fake\0" + names + server)
    if not static:
        (root / "libllama-common.so.1").write_bytes(b"common\0libllama.so.1\0" + common)
        (root / "libllama.so.1").write_bytes(b"libllama\0" + core)
    return str(root / "llama-server")


def _without(marker_env: str) -> bytes:
    return b"".join(
        m for m in preempt.KV_RESIDENT_LIB_MARKERS if not m.startswith(marker_env.encode() + b"\0")
    )


@pytest.mark.parametrize(
    "server,common,core,want",
    [
        (_SRV, _PRE + _RES, _LIB, (True, False, True)),
        # r14.2: parking, no resident-window contract.
        (b"", _PRE, b"", (True, False, False)),
        # Every pin, without the parking fixes.
        (_SRV_UNFIXED, _PRE + _RES, _LIB, (True, False, False)),
        # final2: every pin but not the n_cmpl family guard of final3.
        (b"", _PRE + _RES, _LIB, (True, False, False)),
        # Each pin the pricing relies on, missing in turn (rsrows / qsapool for hybrid and Qwen4 too).
        (_SRV, _PRE + _RES, _without("LLAMA_KVU_RESIDENT"), (True, False, False)),
        (_SRV, _PRE + _RES, _without("LLAMA_KVU_RSROWS"), (True, False, False)),
        (_SRV, _PRE + _RES, _without("LLAMA_KVU_QSAPOOL"), (True, False, False)),
        (_SRV, _PRE, _LIB, (True, False, False)),
        (_SRV, _RES, _LIB, (False, False, False)),
        # Only a kill switch's prefix: never a match.
        (
            _SRV,
            _PRE + _RES,
            _LIB.replace(b"LLAMA_KVU_RESIDENT\0", b"LLAMA_KVU_RESIDENTX\0"),
            (True, False, False),
        ),
    ],
)
def test_resident_contract_needs_every_marker(tmp_path, server, common, core, want):
    binary = _build(tmp_path, server = server, common = common, core = core)
    assert lc._server_preempt_markers(binary) == want


def test_a_build_without_the_lone_chat_attention_path_carries_the_contract(tmp_path):
    """The LLAMA_KVU_FAST_* pins change no memory, so a build may leave them out, or have them."""
    core = b"LLAMA_KVU_RESIDENT\0LLAMA_KVU_RSROWS\0LLAMA_KVU_QSAPOOL\0"
    binary = _build(tmp_path / "a", server = _SRV, common = _PRE + _RES, core = core)
    assert lc._server_preempt_markers(binary) == (True, False, True)
    core += b"LLAMA_KVU_FAST_ROWS\0LLAMA_KVU_FAST_PARKLAYOUT\0"
    binary = _build(tmp_path / "b", server = _SRV, common = _PRE + _RES, core = core)
    assert lc._server_preempt_markers(binary) == (True, False, True)


def test_a_static_server_carries_the_contract_itself(tmp_path):
    binary = _build(tmp_path, server = _PRE + _RES + _SRV + _LIB, static = True)
    assert lc._server_preempt_markers(binary) == (True, False, True)


def test_a_stale_unlinked_libllama_never_completes_the_contract(tmp_path):
    """Reviewer 1 defect 8: the linked libllama.so.1 lacks a pin, an unlinked libllama.so.0 beside it has it."""
    binary = _build(tmp_path, server = _SRV, common = _PRE + _RES, core = _without("LLAMA_KVU_RSROWS"))
    assert lc._server_preempt_markers(binary) == (True, False, False)
    (tmp_path / "libllama.so.0").write_bytes(b"stale\0" + _LIB)
    (tmp_path / "libllama.so").write_bytes(b"stale\0" + _LIB)
    assert lc._server_preempt_markers(binary) == (True, False, False)


def test_resident_markers_fail_closed(tmp_path):
    assert lc._server_preempt_markers(None) == (False, False, False)
    assert lc._server_preempt_markers(str(tmp_path / "missing")) == (False, False, False)


def test_the_free_row_marker_is_read_from_the_server_in_one_piece(tmp_path):
    text = b"slot %d: no recurrent state row is free: the saved chat is loaded when the request starts\n\0"
    assert preempt.HYBRID_RESTORE_MARKERS[0] in text
    waits = lc._server_waits_for_a_free_row
    assert waits(_build(tmp_path / "a", server = _SRV + text, common = _PRE + _RES, core = _LIB))
    assert not waits(_build(tmp_path / "b", server = _SRV, common = _PRE + _RES, core = _LIB))
    halves = text.replace(b"is free: the", b"is free:\0the")
    assert not waits(_build(tmp_path / "c", server = _SRV + halves, common = _PRE, core = _LIB))
    assert not waits(None) and not waits(str(tmp_path / "missing"))


def test_contract_is_versioned():
    assert preempt.KV_RESIDENT_CONTRACT == 4
    assert len(preempt.KV_RESIDENT_LIB_MARKERS) == len(preempt.KV_RESIDENT_LIB_ENVS) == 3


# ------------------------------------------------------------------ pricing


def _swa_probe(resident: int) -> LlamaCppBackend:
    probe = LlamaCppBackend(manages_processes = False)
    pattern = [(i + 1) % 6 != 0 for i in range(30)]
    probe._n_layers = len(pattern)
    probe._sliding_window_pattern = pattern
    probe._sliding_window = 1024
    probe._n_kv_heads = 8
    probe._n_heads = 16
    probe._kv_key_length = 128
    probe._kv_value_length = 128
    probe._kv_resident_seqs_planned = resident
    return probe


def test_sliding_windows_priced_for_the_resident_sequences():
    def kv(resident, n_parallel):
        return _swa_probe(resident)._estimate_kv_cache_bytes(
            65536, "q8_0", n_parallel = n_parallel, kv_unified = True
        )

    # One resident window prices the -np 1 cache whatever the slot count.
    assert kv(1, 4) == kv(0, 1) == kv(1, 1)
    assert kv(0, 4) > kv(1, 4)
    assert kv(2, 4) == kv(0, 2)
    # A cap at or above the slots changes nothing.
    assert kv(4, 4) == kv(8, 4) == kv(0, 4)
    assert _swa_probe(1)._swa_window_slots(4) == 1
    assert _swa_probe(0)._swa_window_slots(4) == 4
    assert _swa_probe(3)._swa_window_slots(2) == 2


def test_layer_weights_use_the_resident_windows():
    """Reviewer 1 defect 5: per-layer KV weights and the byte total share one SWA geometry."""

    def weights(resident, n_parallel):
        return _swa_probe(resident)._kv_layer_weights(65536, n_parallel = n_parallel, kv_unified = True)

    assert weights(1, 4) == weights(0, 1)
    assert weights(2, 4) == weights(0, 2)
    assert sum(weights(1, 4)) < sum(weights(0, 4))
    # Same ratio as the byte totals.
    probe = _swa_probe(1)
    total = probe._estimate_kv_cache_bytes(65536, None, n_parallel = 4, kv_unified = True)
    total0 = _swa_probe(0)._estimate_kv_cache_bytes(65536, None, n_parallel = 1, kv_unified = True)
    assert total == total0


def test_parking_budget_prices_the_final_target_and_drafter(monkeypatch):
    """Reviewer 1 defect 6: --swa-full, the micro-batch and any drafter's state reach --preempt-ram."""
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 512 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: 512 * 1024)
    )
    probe = _swa_probe(1)

    def mib(**kw):
        return probe._preempt_ram_for_launch(32768, cache_type_kv = None, n_parallel = 2, **kw)

    compact = mib(n_ubatch = 512)
    assert mib(n_ubatch = 512, swa_full = True) > compact
    assert mib(n_ubatch = 2048) > compact
    assert mib(n_ubatch = 512, draft_bytes = 1 << 30) == compact + 2 * 1024


# ------------------------------------------------------------------ resident plan


def _plan_probe(
    monkeypatch,
    *,
    window = 1024,
    hybrid = False,
):
    probe = _swa_probe(0)
    probe._sliding_window = window
    if not window:
        probe._sliding_window_pattern = None
    probe._preempt_hybrid_rows = hybrid
    return probe


def _cost(
    probe,
    n_parallel,
    ub = 2048,
):
    def cost(ctx):
        return probe._estimate_kv_cache_bytes(
            ctx, None, n_parallel = n_parallel, kv_unified = True, n_ubatch = ub
        )

    return cost


def test_auto_picks_the_throughput_safe_cap_and_spends_it_on_context(monkeypatch):
    monkeypatch.delenv(preempt.STUDIO_RESIDENT_ENV, raising = False)
    probe = _plan_probe(monkeypatch)
    base = _cost(probe, 4)(65536)
    plan = probe._plan_kv_resident(
        n_parallel = 4,
        ctx = 65536,
        ctx_hi = 262144,
        ubatch = 2048,
        cost = _cost(probe, 4),
        memory_bound = True,
        env = {preempt.STUDIO_RESIDENT_ENV: "auto"},
    )
    assert plan["resident"] == 2 and plan["studio_flag"]
    assert plan["ctx"] > 65536 and plan["ctx"] % 256 == 0
    assert probe._kv_resident_seqs_planned == 2
    # Same memory: the capped plan (priced at R=2) never costs more than the uncapped one.
    assert _cost(probe, 4)(plan["ctx"]) <= base < _cost(probe, 4)(plan["ctx"] + 256 * 4)


def test_auto_keeps_the_uncapped_plan_without_a_context_gain(monkeypatch):
    probe = _plan_probe(monkeypatch)
    # Not memory-bound (a policy or the native context set -c): nothing to gain, no cap.
    assert (
        probe._plan_kv_resident(
            n_parallel = 4,
            ctx = 65536,
            ctx_hi = 262144,
            ubatch = 2048,
            cost = _cost(probe, 4),
            memory_bound = False,
            env = {preempt.STUDIO_RESIDENT_ENV: "auto"},
        )
        is None
    )
    assert probe._kv_resident_seqs_planned == 0
    # Already at the asked context.
    assert (
        probe._plan_kv_resident(
            n_parallel = 4,
            ctx = 65536,
            ctx_hi = 65536,
            ubatch = 2048,
            cost = _cost(probe, 4),
            memory_bound = True,
            env = {preempt.STUDIO_RESIDENT_ENV: "auto"},
        )
        is None
    )
    # One slot never caps.
    assert (
        probe._plan_kv_resident(
            n_parallel = 1,
            ctx = 65536,
            ctx_hi = 262144,
            ubatch = 2048,
            cost = _cost(probe, 1),
            memory_bound = True,
            env = {preempt.STUDIO_RESIDENT_ENV: "auto"},
        )
        is None
    )


def test_opt_in_and_user_counts(monkeypatch):
    probe = _plan_probe(monkeypatch)
    kw = dict(
        n_parallel = 4, ctx = 65536, ctx_hi = 262144, ubatch = 2048, cost = _cost(probe, 4), memory_bound = True
    )
    one = probe._plan_kv_resident(**kw, env = {preempt.STUDIO_RESIDENT_ENV: "1"})
    assert one["resident"] == 1 and one["studio_flag"]
    two = probe._plan_kv_resident(**kw, env = {preempt.STUDIO_RESIDENT_ENV: "auto"})
    assert one["ctx"] > two["ctx"]
    # Nobody asked: every chat keeps its window.
    assert probe._plan_kv_resident(**kw, env = {}) is None
    user = probe._plan_kv_resident(**kw, extra_args = ["--kv_resident_seqs", "3"], env = {})
    assert user["resident"] == 3 and not user["studio_flag"]
    assert probe._plan_kv_resident(**kw, extra_args = ["--kv-resident-seqs", "0"], env = {}) is None
    assert probe._plan_kv_resident(**kw, env = {"LLAMA_ARG_KV_RESIDENT_SEQS": "4"}) is None


def test_hybrid_models_keep_two_rows(monkeypatch):
    probe = _plan_probe(monkeypatch, hybrid = True)
    plan = probe._plan_kv_resident(
        n_parallel = 2,
        ctx = 65536,
        ctx_hi = 262144,
        ubatch = 2048,
        cost = _cost(probe, 2),
        memory_bound = True,
        env = {preempt.STUDIO_RESIDENT_ENV: "auto"},
    )
    # Two slots, two rows: no cap at all.
    assert plan is None
    plan = probe._plan_kv_resident(
        n_parallel = 4,
        ctx = 65536,
        ctx_hi = 262144,
        ubatch = 2048,
        cost = _cost(probe, 4),
        memory_bound = True,
        env = {preempt.STUDIO_RESIDENT_ENV: "auto"},
    )
    assert plan["resident"] == 2


# ------------------------------------------------------------------ the spawned argv


def _planned(
    probe,
    *,
    resident = 1,
    slots = 4,
    ctx = 80000,
    base = 65536,
    studio_flag = True,
):
    probe._kv_resident_plan = {
        "resident": resident,
        "slots": slots,
        "ctx": ctx,
        "base_ctx": base,
        "studio_flag": studio_flag,
        "why": "test",
    }
    probe._kv_resident_seqs_planned = resident
    probe._preempt_ram_studio = 2048


_ARGV = [
    "llama-server",
    "-c",
    "80000",
    "--parallel",
    "4",
    "--kv-unified",
    "--preempt-ram",
    "2048",
    "--kv-resident-seqs",
    "1",
]


def test_an_attempt_that_keeps_the_cap_is_untouched():
    probe = _swa_probe(0)
    _planned(probe)
    assert probe._reconcile_kv_parking(list(_ARGV), {}) == _ARGV
    assert probe._kv_resident_seqs_planned == 1


@pytest.mark.parametrize(
    "rewrite,env",
    [
        # Single-sequence fallback (reviewer 1 defect 7).
        (lambda a: [x if x != "4" else "1" for x in a], {}),
        # A later --kv_resident_seqs 0 (reviewer 1 defect 1C).
        (lambda a: a + ["--kv_resident_seqs", "0"], {}),
        # --preempt_ram 0 or --no_kv_unified appended.
        (lambda a: a + ["--preempt_ram", "0"], {}),
        (lambda a: a + ["--no_kv_unified"], {}),
        # A kill switch in the child env.
        (lambda a: a, {"LLAMA_KVU_RESIDENT": "0"}),
        # A slot count other than the plan's.
        (lambda a: [x if x != "4" else "3" for x in a], {}),
    ],
)
def test_an_attempt_without_the_cap_loses_its_context(rewrite, env):
    probe = _swa_probe(0)
    _planned(probe)
    out = probe._reconcile_kv_parking(rewrite(list(_ARGV)), dict(env))
    assert H.flag(out, "-c") == "65536"
    assert probe._kv_resident_seqs_planned == 0 and probe._kv_resident_plan is None


def test_a_one_slot_attempt_launches_like_a_clean_one_slot_plan():
    probe = _swa_probe(0)
    _planned(probe)
    out = probe._reconcile_kv_parking([x if x != "4" else "1" for x in _ARGV], {})
    assert "--preempt-ram" not in out and "--kv-resident-seqs" not in out


def test_a_users_cap_is_kept_and_only_studios_is_dropped():
    probe = _swa_probe(0)
    _planned(probe, resident = 2, studio_flag = False)
    argv = [*_ARGV[:-2], "--kv-resident-seqs", "2"]
    argv = [x if x != "4" else "3" for x in argv]
    out = probe._reconcile_kv_parking(argv, {})
    assert H.flag(out, "--kv-resident-seqs") == "2" and H.flag(out, "-c") == "65536"


@pytest.mark.parametrize(
    "argv,env",
    [
        (["--preempt-ram", "128", "--preempt-recompute"], {}),
        (["--preempt-ram=1916", "--preempt_recompute"], {"LLAMA_ARG_PREEMPT_RECOMPUTE": "1"}),
        ([], {"LLAMA_ARG_PREEMPT_RAM": "4096", "LLAMA_ARG_PREEMPT_RECOMPUTE": "1"}),
        (["--preempt-ram", "-1"], {"LLAMA_ARG_PREEMPT_RECOMPUTE": "true"}),
    ],
)
def test_swap_only_after_every_argument_is_merged(argv, env):
    """Reviewer 1/3 defect 4: whoever named the budget, no recompute opt-in reaches a parking server."""
    probe = _swa_probe(0)
    env = dict(env)
    out = probe._reconcile_kv_parking(["llama-server", "--parallel", "4", *argv], env)
    assert not any(preempt.flag_name(a) == "--preempt-recompute" for a in out)
    assert "LLAMA_ARG_PREEMPT_RECOMPUTE" not in env


def test_no_parking_leaves_the_argv_alone():
    probe = _swa_probe(0)
    env = {"LLAMA_ARG_PREEMPT_RECOMPUTE": "1"}
    argv = ["llama-server", "--parallel", "4", "--preempt-recompute"]
    assert probe._reconcile_kv_parking(list(argv), env) == argv


# ------------------------------------------------------------------ launch plans


MODELS = ("gemma4_26b_a4b_q4kxl", "qwen38_27b_q4kxl")
PROFILES = (
    "auto",
    "kvpre_r142",
    "kvpre_r142_on",
    "kvpre_r15",
    "kvpre_r15_off",
    "kvpre_r15_kill",
    "kvpre_r15_recompute",
    "kvpre_r15_user2",
    "kvpre_r15_ram",
    "kvpre_r15_ram_rec",
    "kvpre_r15_u0",
    "kvpre_r15_auto",
    "kvpre_r15_opt1",
)
# (group, model, vram): reviewer 1 defect 2's cells and a hybrid iSWA model.
EXTRA = (
    ("cuda-linux", "gemma4_26b_a4b_q4kxl", 24),
    ("cuda-win", "gemma4_26b_a4b_q4kxl", 16),
    ("cuda-linux", "inkling2_mini_q4kxl", 16),
)
# PCs whose parking budget (25% of what the load leaves) is below one full cache.
SHORT_RAM = (
    ("cuda-linux@r32", "gemma4_26b_a4b_q4kxl", 16),
    ("cuda-linux@r16", "muse_glimmer_q4kxl", 24),
)
SHORT_RAM_PROFILES = (
    "auto",
    "kvpre_r142_on",
    "kvpre_r15",
    "kvpre_r15_opt1",
    "kvpre_r15_user1",
    "kvpre_r15_ram",
)
# Qwen3.5's architecture (qwen35moe) with four slots.
HYBRID = "qwen36_35b_a3b_q4kxl"
# Launches without parking.
BASES = ("auto", "pin_oi_lib")
_PARKING = ("--preempt-ram", "--kv-resident-seqs", "-c", "--ctx-size")


def _cid(
    model,
    profile,
    group = "cuda-linux",
    vram = 16,
):
    group, _, ram = group.partition("@")
    return f"{group}|{model}|v{vram:02d}|g4|{ram or 'r64'}|{profile}"


def _keys():
    keys = [("cuda-linux", m, 16, p) for m in MODELS for p in PROFILES]
    # A 16 GB host: parking RAM may be gone once the prompt cache and spill are reserved.
    keys += [("cuda-linux@r16", m, 16, p) for m in MODELS for p in ("auto", "kvpre_r15")]
    keys += [(g, m, v, p) for g, m, v in SHORT_RAM for p in SHORT_RAM_PROFILES]
    # One full cache fits here, but not together with the drafter's weights.
    keys += [("cuda-linux@r32", "muse_glimmer_q4kxl", 24, p) for p in ("auto", "kvpre_r142_on")]
    keys += [(g, m, v, p) for g, m, v in EXTRA for p in ("auto", "kvpre_r15", "kvpre_r15_opt1")]
    keys += [
        ("cuda-linux", "gemma4_26b_a4b_q4kxl", 16, p) for p in ("pin_oi_lib", "kvpre_r15_pins")
    ]
    keys += [
        ("cuda-linux", "inkling2_mini_q4kxl", 16, p) for p in ("kvpre_rowfix", "kvpre_rowfix_on")
    ]
    keys += [
        ("cuda-linux", HYBRID, 24, p)
        for p in ("auto", "kvpre_r15", "kvpre_r15_ram", "kvpre_rowfix", "kvpre_rowfix_on")
    ]
    keys += [
        ("cuda-win", "muse_glimmer_q4kxl", 24, p) for p in ("auto", "kvpre_r15", "kvpre_r15_ram")
    ]
    return keys


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    root = tmp_path_factory.mktemp("kv_resident")
    out = root / "plan.json"
    ids = {_cid(m, p, g, v): (g, m, v, p) for g, m, v, p in _keys()}
    pat = "^(" + "|".join(c.replace("|", r"\|") for c in ids) + ")$"
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--out",
            str(out),
            "-j",
            "4",
            "--root",
            str(root / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = 900,
        env = {**os.environ, "LAUNCH_PLAN_FILTER": pat},
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        data = json.load(f)
    res = data["results"]
    assert set(res) == set(ids)
    return {
        key: {
            "argv": H.normalize(res[cid]["argv"], data["models_dir"]),
            "env": res[cid]["env_added"] or {},
        }
        for cid, key in ids.items()
    }


def _p(
    plans,
    model,
    profile,
    group = "cuda-linux",
    vram = 16,
):
    return plans[(group, model, vram, profile)]


def _strip(argv, *flags):
    out = list(argv)
    for name in flags:
        while name in out:
            i = out.index(name)
            out = out[:i] + out[i + 2 :]
    return out


def _ctx(argv):
    return int(H.flag(argv, "-c", "--ctx-size"))


def _env(plan, profile):
    # The profile's own variables, and library paths that name each cell's work dir.
    drop = set(H.PROFILES[profile].get("env", {})) | {"LD_LIBRARY_PATH", "PATH"}
    return {k: v for k, v in plan["env"].items() if k not in drop}


@pytest.mark.parametrize("model", MODELS)
def test_parking_without_the_pins_keeps_todays_plan(plans, model):
    auto = _p(plans, model, "auto")["argv"]
    assert _p(plans, model, "kvpre_r142")["argv"] == auto
    assert _p(plans, model, "kvpre_r15_off")["argv"] == auto
    assert "--preempt-ram" not in auto and "--kv-resident-seqs" not in auto


@pytest.mark.parametrize(
    "key",
    # Extras change today's plan too (e.g. Gemma's resident-assistant rule needs none): profiles without them.
    [k for k in _keys() if k[3] not in BASES and not H.PROFILES[k[3]].get("extra_args")],
    ids = lambda k: "|".join(map(str, k)),
)
def test_a_parking_plan_never_costs_a_single_user_anything(plans, key):
    """Rule 5: same slots, context, cache types, drafter, checkpoints, placement and env opt-ins as today; only the
    parking flags are new. Fewer windows and the longer -c they pay for only when the user asks."""
    group, model, vram, profile = key
    # The build with the released libraries' switches is compared with the same build without parking.
    base = "pin_oi_lib" if profile == "kvpre_r15_pins" else "auto"
    auto = _p(plans, model, base, group, vram)
    plan = plans[key]
    if profile in ("kvpre_r15_auto", "kvpre_r15_opt1"):
        assert _ctx(plan["argv"]) >= _ctx(auto["argv"])
    else:
        assert _ctx(plan["argv"]) == _ctx(auto["argv"])
        assert "--kv-resident-seqs" not in plan["argv"]
    extras = [str(a) for a in H.PROFILES[profile].get("extra_args") or []]
    argv = _strip(plan["argv"], *_PARKING)
    for token in extras:
        if token in argv:
            argv.remove(token)
    assert argv == _strip(auto["argv"], *_PARKING)
    assert _env(plan, profile) == _env(auto, base)


def test_gemma_16gb_parks_with_every_window_and_todays_context(plans):
    m = "gemma4_26b_a4b_q4kxl"
    auto, on = _p(plans, m, "auto")["argv"], _p(plans, m, "kvpre_r15")["argv"]
    assert H.flag(on, "--parallel", "-np") == "2" and int(H.flag(on, "--preempt-ram")) > 0
    assert "--kv-resident-seqs" not in on and _ctx(on) == _ctx(auto)
    # Asked for, two slots (W 1024, U 2048) hold one window and spend the other on context.
    fewer = _p(plans, m, "kvpre_r15_auto")["argv"]
    assert H.flag(fewer, "--kv-resident-seqs") == "1" and fewer.count("--kv-resident-seqs") == 1
    assert int(H.flag(fewer, "--preempt-ram")) > 0 and _ctx(fewer) > _ctx(auto)


def test_parking_keeps_kv_lending_and_its_reserve(plans):
    """The launch of a real 16 GB card: the KV cache is lent, so parking must not lose the lending or the larger reserve."""
    m = "gemma4_26b_a4b_q4kxl"
    today, on = _p(plans, m, "pin_oi_lib"), _p(plans, m, "kvpre_r15_pins")
    assert int(H.flag(on["argv"], "--preempt-ram")) > 0
    assert "--kv-resident-seqs" not in on["argv"]
    assert _ctx(on["argv"]) == _ctx(today["argv"])
    assert H.flag(on["argv"], "--fit-target") == H.flag(today["argv"], "--fit-target") == "576"
    lend = {k: v for k, v in today["env"].items() if "KV_LEND" in k or "GROW_FLOOR" in k}
    assert lend["LLAMA_KV_LEND"] == "8192" and lend["LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"] == "288"
    assert lend.items() <= on["env"].items()


def test_windows_parks_only_when_asked(plans):
    """Parking was not measured on Windows: the plans there stay today's. A budget the user typed is kept."""
    m = "muse_glimmer_q4kxl"
    auto = _p(plans, m, "auto", "cuda-win", 24)["argv"]
    assert _p(plans, m, "kvpre_r15", "cuda-win", 24)["argv"] == auto
    assert H.flag(_p(plans, m, "kvpre_r15_ram", "cuda-win", 24)["argv"], "--preempt-ram") == "4096"
    g = "gemma4_26b_a4b_q4kxl"
    today = _p(plans, g, "auto", "cuda-win", 16)["argv"]
    assert _p(plans, g, "kvpre_r15", "cuda-win", 16)["argv"] == today


def test_a_launch_on_the_cpu_parks_only_when_asked(tmp_path):
    """NVIDIA files on a PC without a usable card, or a model the user sends to the CPU."""
    build = {"preempt_lib": True, "kvres_lib": True}
    cpu = ["--device", "none"]
    profiles = {
        "card": build,
        "no_card": {**build, "no_card": True},
        "no_card_on": {**build, "no_card": True, "env": {preempt.PREEMPT_ENV: "1"}},
        "cpu": {**build, "extra_args": cpu},
        "cpu_ram": {**build, "extra_args": [*cpu, "--preempt-ram", "4096"]},
    }
    ids = {p: _cid("gemma4_e4b_q4kxl", p) for p in profiles}
    [plans] = H.plan_variants(tmp_path, [(list(ids.values()), {})], profiles)
    argv = {p: plans[cid][2] for p, cid in ids.items()}
    assert all(int(H.flag(a, "--parallel", "-np")) > 1 for a in argv.values())
    assert {p for p, a in argv.items() if "--preempt-ram" in a} == {"card", "no_card_on", "cpu_ram"}
    assert argv["cpu_ram"].count("--preempt-ram") == 1
    assert H.flag(argv["cpu_ram"], "--preempt-ram") == "4096"


@pytest.mark.parametrize("model,vram", [(HYBRID, 24), ("inkling2_mini_q4kxl", 16)])
def test_a_hybrid_model_keeps_todays_launch(plans, model, vram):
    """Without the free-row fix a saved chat that goes on can stop every chat for a while; with it hybrid models are
    still not measured: today's launch to the last flag on both builds, parking only when the user asks."""
    auto = _p(plans, model, "auto", vram = vram)
    assert int(H.flag(auto["argv"], "--parallel", "-np")) > 1
    for profile in ("kvpre_r15", "kvpre_rowfix"):
        plan = _p(plans, model, profile, vram = vram)
        assert plan["argv"] == auto["argv"] and _env(plan, profile) == _env(auto, "auto")
    asked = _p(plans, model, "kvpre_rowfix_on", vram = vram)["argv"]
    assert int(H.flag(asked, "--preempt-ram")) > 0
    gemma = _p(plans, "gemma4_26b_a4b_q4kxl", "kvpre_r15")["argv"]
    assert int(H.flag(gemma, "--preempt-ram")) > 0


def test_a_users_budget_stays_on_a_hybrid_model_without_a_cap_from_studio(plans):
    ram = _p(plans, HYBRID, "kvpre_r15_ram", vram = 24)["argv"]
    assert ram.count("--preempt-ram") == 1 and H.flag(ram, "--preempt-ram") == "4096"
    assert "--kv-resident-seqs" not in ram


def test_qwen38_keeps_its_one_slot_plan(plans):
    """Reviewer 3 defect 8: no 4-slot plan without a context gain; GGML_ALLOC_PACK_Q and LLAMA_MTP_VERIFY_KV stay."""
    m = "qwen38_27b_q4kxl"
    for profile in ("kvpre_r15", "kvpre_r142_on", "kvpre_r15_kill"):
        plan = _p(plans, m, profile)
        assert H.flag(plan["argv"], "--parallel", "-np") in (None, "1")
        assert plan["env"].get("GGML_ALLOC_PACK_Q") == "1"
        assert plan["env"].get("LLAMA_MTP_VERIFY_KV") == "1"
        assert "--kv-resident-seqs" not in plan["argv"]


def test_a_users_budget_is_kept_with_todays_context(plans):
    m = "gemma4_26b_a4b_q4kxl"
    ram = _p(plans, m, "kvpre_r15_ram")["argv"]
    assert ram.count("--preempt-ram") == 1 and H.flag(ram, "--preempt-ram") == "4096"
    assert "--kv-resident-seqs" not in ram and _ctx(ram) == _ctx(_p(plans, m, "auto")["argv"])


@pytest.mark.parametrize("model", MODELS)
def test_swap_only_whoever_named_the_budget(plans, model):
    for profile in ("kvpre_r15_ram_rec", "kvpre_r15_recompute"):
        plan = _p(plans, model, profile)
        if "--preempt-ram" not in plan["argv"] and not any(
            a.startswith("--preempt-ram=") for a in plan["argv"]
        ):
            # One slot, no budget anywhere: the server never parks, so its opt-in is inert.
            assert profile == "kvpre_r15_recompute"
            continue
        assert not any(preempt.flag_name(a) == "--preempt-recompute" for a in plan["argv"])
        assert "LLAMA_ARG_PREEMPT_RECOMPUTE" not in plan["env"]
    assert _p(plans, model, "kvpre_r15_recompute")["argv"] == _p(plans, model, "kvpre_r15")["argv"]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("profile", ["kvpre_r15_kill", "kvpre_r15_u0"])
def test_no_cap_no_discount(plans, model, profile):
    """A kill switch or the user's --kv_resident_seqs 0: today's context, no Studio cap."""
    plan = _p(plans, model, profile)["argv"]
    assert _ctx(plan) == _ctx(_p(plans, model, "auto")["argv"])
    if profile == "kvpre_r15_u0":
        assert H.flag(plan, "--kv_resident_seqs") == "0" and "--kv-resident-seqs" not in plan
    else:
        assert "--kv-resident-seqs" not in plan


@pytest.mark.parametrize("model", MODELS)
def test_users_resident_count_is_never_overridden(plans, model):
    user = _p(plans, model, "kvpre_r15_user2")["argv"]
    assert user.count("--kv-resident-seqs") == 1 and H.flag(user, "--kv-resident-seqs") == "2"


@pytest.mark.parametrize("model", MODELS)
def test_a_cap_needs_the_budget_it_rides_on(plans, model):
    """Reviewer 1 defect 1B: on a host short of parking RAM after placement no cap is priced or emitted."""
    plan = _p(plans, model, "kvpre_r15", "cuda-linux@r16")["argv"]
    if "--kv-resident-seqs" in plan:
        assert int(H.flag(plan, "--preempt-ram")) > 0
    else:
        assert _ctx(plan) == _ctx(_p(plans, model, "auto", "cuda-linux@r16")["argv"])


@pytest.mark.parametrize("group,model,vram", SHORT_RAM)
def test_a_budget_below_one_full_cache_keeps_todays_plan(plans, group, model, vram):
    """One request at a time is worse than the fair share: no --preempt-ram, so no cap and no grown context."""
    auto = _p(plans, model, "auto", group, vram)["argv"]
    assert int(H.flag(auto, "--parallel", "-np")) > 1
    for profile in ("kvpre_r142_on", "kvpre_r15", "kvpre_r15_opt1"):
        assert _p(plans, model, profile, group, vram)["argv"] == auto
    # A typed cap stays in the argv (the server ignores it without a budget) and is not priced.
    typed = _p(plans, model, "kvpre_r15_user1", group, vram)["argv"]
    assert "--preempt-ram" not in typed and H.flag(typed, "--kv-resident-seqs") == "1"
    assert _ctx(typed) == _ctx(auto)


@pytest.mark.parametrize("group,model,vram", SHORT_RAM)
def test_a_typed_budget_is_kept_however_small(plans, group, model, vram):
    ram = _p(plans, model, "kvpre_r15_ram", group, vram)["argv"]
    assert ram.count("--preempt-ram") == 1 and H.flag(ram, "--preempt-ram") == "4096"


def test_enough_host_ram_still_parks(plans):
    argv = _p(plans, "gemma4_26b_a4b_q4kxl", "kvpre_r15")["argv"]
    assert int(H.flag(argv, "--preempt-ram")) > 4096
    # The drafter's weights stay loaded, so they do not count against one full cache.
    argv = _p(plans, "muse_glimmer_q4kxl", "kvpre_r142_on", "cuda-linux@r32", 24)["argv"]
    assert int(H.flag(argv, "--preempt-ram")) > 0


@pytest.mark.parametrize("group,model,vram", [e for e in EXTRA if "gemma4" in e[1]])
def test_opt_in_one_window(plans, group, model, vram):
    auto = _p(plans, model, "auto", group, vram)["argv"]
    one = _p(plans, model, "kvpre_r15_opt1", group, vram)["argv"]
    if group == "cuda-linux" and int(H.flag(auto, "--parallel", "-np") or 1) > 1:
        assert H.flag(one, "--kv-resident-seqs") == "1"
        assert _ctx(one) >= _ctx(_p(plans, model, "kvpre_r15", group, vram)["argv"])
    else:
        assert "--kv-resident-seqs" not in one and one == auto


def test_parking_lost_after_the_context_grew_restores_todays_plan(plans, tmp_path):
    """Host RAM below the reserve when the grown -c is priced: no cap, so no grown context either."""
    m = "gemma4_26b_a4b_q4kxl"
    cid = _cid(m, "kvpre_r15_auto")
    out = tmp_path / "plan.json"
    r = subprocess.run(
        [sys.executable, os.path.join(HERE, "_launch_plan_harness.py"), "--out", str(out)]
        + ["--root", str(tmp_path / "work")],
        capture_output = True,
        text = True,
        timeout = 900,
        env = {
            **os.environ,
            "LAUNCH_PLAN_FILTER": "^" + cid.replace("|", r"\|") + "$",
            "LAUNCH_PLAN_PREEMPT_FLIP": "1",
        },
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        data = json.load(f)
    argv = H.normalize(data["results"][cid]["argv"], data["models_dir"])
    assert "--preempt-ram" not in argv and "--kv-resident-seqs" not in argv
    assert _ctx(argv) == _ctx(_p(plans, m, "auto")["argv"])
