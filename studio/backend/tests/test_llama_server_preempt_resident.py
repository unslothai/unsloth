# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--kv-resident-seqs: with the unified-KV parity pins a multi-slot pool holds the sliding windows of the
resident sequences only (the server parks the rest), so Studio keeps the slots and prices one window.
A build that parks without the pins frees no VRAM, so Studio leaves parking off there unless forced."""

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


# ------------------------------------------------------------------ policy


def test_resident_needs_parking_the_pins_and_no_kill_switch():
    plan = preempt.kv_resident_seqs_planned
    assert plan(parking = True, has_resident_marker = True, env = {}) == 1
    assert plan(parking = False, has_resident_marker = True, env = {}) == 0
    assert plan(parking = True, has_resident_marker = False, env = {}) == 0
    assert plan(parking = True, has_resident_marker = True, env = {"LLAMA_KVU_RESIDENT": "0"}) == 0
    assert plan(parking = True, has_resident_marker = True, env = {"LLAMA_KVU_RESIDENT": "1"}) == 1
    for arch in ("deepseek4", "deepseek41"):
        assert plan(parking = True, has_resident_marker = True, architecture = arch, env = {}) == 0


@pytest.mark.parametrize(
    "extra_args,env,want",
    [
        (["--kv-resident-seqs", "2"], {}, 2),
        (["--kv-resident-seqs=3"], {}, 3),
        (["--kv-resident-seqs", "0"], {}, 0),
        (None, {"LLAMA_ARG_KV_RESIDENT_SEQS": "2"}, 2),
        (["--kv-resident-seqs", "3"], {"LLAMA_ARG_KV_RESIDENT_SEQS": "2"}, 3),
        (["--kv-resident-seqs", "x"], {}, 1),
    ],
)
def test_the_users_resident_count_wins(extra_args, env, want):
    assert (
        preempt.kv_resident_seqs_planned(
            parking = True, has_resident_marker = True, extra_args = extra_args, env = env
        )
        == want
    )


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


def test_props_report_the_applied_resident_count():
    base = {"enabled": True, "ram_mib": 2048, "notices": 2}
    assert preempt.parse_props_preempt({"preempt": base}).resident == 0
    assert preempt.parse_props_preempt({"preempt": {**base, "resident": 1}}).resident == 1
    assert preempt.parse_props_preempt({"preempt": {**base, "resident": "x"}}).resident == 0


# ------------------------------------------------------------------ marker probe


def _build(
    root: Path,
    *,
    common: bytes,
    core: bytes,
    static: bytes = b"",
):
    root.mkdir(parents = True, exist_ok = True)
    (root / "llama-server").write_bytes(
        b"\x7fELF fake\0libllama-common.so.1\0libllama.so.1\0" + static
    )
    (root / "libllama-common.so.1").write_bytes(b"common\0" + common)
    (root / "libllama.so.1").write_bytes(b"libllama\0" + core)
    return str(root / "llama-server")


_PRE = b"LLAMA_ARG_PREEMPT_RAM\0"
_RES = b"LLAMA_ARG_KV_RESIDENT_SEQS\0"
_LIB = b"LLAMA_KVU_RESIDENT\0LLAMA_KVU_FAST_PARKLAYOUT\0"


@pytest.mark.parametrize(
    "common,core,static,want",
    [
        (_PRE + _RES, _LIB, b"", (True, False, True)),
        # r14.2: parking, no resident-window pins.
        (_PRE, b"", b"", (True, False, False)),
        # Half a stack: the option without the cache code, or the reverse, or no parking at all.
        (_PRE + _RES, b"LLAMA_KVU_RESIDENT\0", b"", (True, False, False)),
        (_PRE, _LIB, b"", (True, False, False)),
        (_RES, _LIB, b"", (False, False, False)),
        # Only the kill switch's prefix: never a match.
        (
            _PRE + _RES,
            b"LLAMA_KVU_RESIDENTX\0LLAMA_KVU_FAST_PARKLAYOUT\0",
            b"",
            (True, False, False),
        ),
        # A static server carries libllama's code itself.
        (b"", b"", _PRE + _RES + _LIB, (True, False, True)),
    ],
)
def test_resident_markers_need_both_halves(tmp_path, common, core, static, want):
    binary = _build(tmp_path, common = common, core = core, static = static)
    assert lc._server_preempt_markers(binary) == want


def test_resident_markers_fail_closed(tmp_path):
    assert lc._server_preempt_markers(None) == (False, False, False)
    assert lc._server_preempt_markers(str(tmp_path / "missing")) == (False, False, False)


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
    "kvpre_r15_userram",
    "kvpre_r15@r16",
)


def _cid(model, profile):
    profile, _, ram = profile.partition("@")
    return f"cuda-linux|{model}|v16|g4|{ram or 'r64'}|{profile}"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    root = tmp_path_factory.mktemp("kv_resident")
    out = root / "plan.json"
    ids = [_cid(m, p) for m in MODELS for p in PROFILES]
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
        (m, p): {
            "argv": H.normalize(res[_cid(m, p)]["argv"], data["models_dir"]),
            "env": res[_cid(m, p)]["env_added"] or {},
        }
        for m in MODELS
        for p in PROFILES
    }


def _strip(argv, *flags):
    out = list(argv)
    for name in flags:
        while name in out:
            i = out.index(name)
            out = out[:i] + out[i + 2 :]
    return out


def _ctx(argv):
    return int(H.flag(argv, "-c", "--ctx-size"))


@pytest.mark.parametrize("model", MODELS)
def test_parking_without_the_pins_keeps_todays_plan(plans, model):
    auto = plans[(model, "auto")]["argv"]
    assert plans[(model, "kvpre_r142")]["argv"] == auto
    assert plans[(model, "kvpre_r15_off")]["argv"] == auto
    assert "--preempt-ram" not in auto and "--kv-resident-seqs" not in auto


@pytest.mark.parametrize("model", MODELS)
def test_a_pinned_build_parks_with_one_resident_window(plans, model):
    on = plans[(model, "kvpre_r15")]["argv"]
    assert int(H.flag(on, "--preempt-ram")) > 0
    assert H.flag(on, "--kv-resident-seqs") == "1" and on.count("--kv-resident-seqs") == 1
    assert "--kv-unified" in on
    assert int(H.flag(on, "--parallel", "-np")) >= int(
        H.flag(plans[(model, "auto")]["argv"], "--parallel", "-np")
    )


def test_one_resident_window_buys_context_for_a_sliding_window_model(plans):
    m = "gemma4_26b_a4b_q4kxl"
    forced = plans[(m, "kvpre_r142_on")]["argv"]
    on = plans[(m, "kvpre_r15")]["argv"]
    # Same slots, more context; nothing else moves but the parking budget.
    assert H.flag(on, "--parallel", "-np") == H.flag(forced, "--parallel", "-np")
    assert _ctx(on) > _ctx(forced) == _ctx(plans[(m, "auto")]["argv"])
    drop = ("--preempt-ram", "--kv-resident-seqs", "-c", "--ctx-size")
    assert _strip(on, *drop) == _strip(forced, *drop)


@pytest.mark.parametrize("model", MODELS)
def test_kill_switch_prices_a_window_per_slot(plans, model):
    kill = plans[(model, "kvpre_r15_kill")]
    assert "--kv-resident-seqs" not in kill["argv"]
    # Parking alone, exactly as on a build without the pins (forced on).
    assert _strip(kill["argv"], "--preempt-ram") == _strip(
        plans[(model, "kvpre_r142_on")]["argv"], "--preempt-ram"
    )
    assert kill["env"].get("LLAMA_KVU_RESIDENT") == "0"


@pytest.mark.parametrize("model", MODELS)
def test_users_resident_count_is_never_overridden(plans, model):
    user = plans[(model, "kvpre_r15_user2")]["argv"]
    assert user.count("--kv-resident-seqs") == 1 and H.flag(user, "--kv-resident-seqs") == "2"


@pytest.mark.parametrize("model", MODELS)
def test_recompute_opt_in_never_reaches_the_server(plans, model):
    rec = plans[(model, "kvpre_r15_recompute")]
    assert rec["argv"] == plans[(model, "kvpre_r15")]["argv"]
    assert "LLAMA_ARG_PREEMPT_RECOMPUTE" not in rec["env"]
    assert "--preempt-recompute" not in rec["argv"]


@pytest.mark.parametrize("model", MODELS)
def test_a_typed_parking_budget_keeps_the_resident_cap(plans, model):
    argv = plans[(model, "kvpre_r15_userram")]["argv"]
    assert H.flag(argv, "--preempt-ram") == "4096" and argv.count("--preempt-ram") == 1
    assert H.flag(argv, "--kv-resident-seqs") == "1"
    assert _ctx(argv) == _ctx(plans[(model, "kvpre_r15")]["argv"])


@pytest.mark.parametrize("model", MODELS)
def test_a_low_ram_host_keeps_the_priced_resident_cap(plans, model):
    argv = plans[(model, "kvpre_r15@r16")]["argv"]
    assert int(H.flag(argv, "--preempt-ram")) > 0
    assert H.flag(argv, "--kv-resident-seqs") == "1"


def test_one_slot_floor_only_where_asked():
    kw = dict(target_pool_bytes = 1 << 30, draft_pool_bytes = 0, slots = 4)
    tight = dict(available_mib = 8192, total_mib = 16384, expert_host_bytes = 4096 << 20)
    assert preempt.preempt_ram_mib(**kw, **tight) == 0
    assert preempt.preempt_ram_mib(**kw, **tight, min_one_slot = True) == 1024 + 64
    # Codex's case: 8192 MiB available, 7168 MiB kept by the load: the floor stays within the 1024 left.
    left = dict(available_mib = 8192, total_mib = 16384, expert_host_bytes = 7168 << 20)
    assert preempt.preempt_ram_mib(**kw, **left, min_one_slot = True) == 1024
    gone = dict(available_mib = 8192, total_mib = 16384, expert_host_bytes = 8192 << 20)
    assert preempt.preempt_ram_mib(**kw, **gone, min_one_slot = True) == 1
    assert preempt.preempt_ram_mib(**kw, **gone) == 0
