# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import _launch_plan_harness as H
import pytest
from core.inference import llama_cpp as L
from utils import rocm_pal_env

pytestmark = pytest.mark.xdist_group("windows_radeon_counts_desktop")

TOTAL = 16 * 1019
QWEN, GEMMA, DENSE = "qwen4_35b_a3b_q4kxl", "gemma4_26b_a4b_q4kxl", "qwen38_27b_q4kxl"
NO_LEND = (GEMMA, "qwen4_35b_a3b_iq3xxs")
KEEPS_CTX = ("inkling2_mini_q4kxl", "qwen36_35b_a3b_q4kxl")
SPILLS = (QWEN, *NO_LEND, *KEEPS_CTX)
HELD = (0, 717, 1638, 2560)
SMALL = 600
LOW_RAM_MIB = 18 * 1024
KEPT = rocm_pal_env.LLAMA_RESOURCE_CACHE_ENV
OLDER_LIB = {"lib_without": ["GGML_HIP_FREE_WAIT_MS"]}


def _cid(
    model,
    held,
    ram = 64,
    low = "",
):
    return f"rocm-win|{model}|v16|g4|r{ram}|held{held}{low}"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles = {}
    for held in (*HELD, SMALL):
        counters = {
            "own": TOTAL,
            "Dedicated Usage": held,
            "Shared Usage": 0,
            "Total Committed": held,
        }
        profiles[f"held{held}"] = {"wddm": counters}
        profiles[f"held{held}low"] = {"wddm": counters, "avail_mib": LOW_RAM_MIB}
        profiles[f"held{held}older"] = {"wddm": counters, **OLDER_LIB}
    cids = [_cid(m, held) for m in (*SPILLS, DENSE) for held in HELD]
    cids += [_cid(m, SMALL) for m in NO_LEND]
    cids += [_cid(QWEN, held, 32, low) for held in HELD for low in ("", "low", "older")]
    rows = H.plan_variants(
        tmp_path_factory.mktemp("plans"), [(cids, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles
    )[0]
    return {cid: (row[0], row[1]) for cid, row in rows.items()}


def _flag(row, name):
    argv = row[0]["argv"]
    return argv[argv.index(name) + 1] if name in argv else None


def _drafts(row):
    return _flag(row, "--spec-type"), _flag(row, "--spec-draft-n-max")


@pytest.mark.parametrize("model", SPILLS)
@pytest.mark.parametrize("held", HELD[1:])
def test_a_spilling_moe_stays_inside_the_memory_that_is_left(plans, model, held):
    _, _, total, free = H.fake_gpu(H.cell_from_id(f"rocm-win|{model}|v16|g4|r64|auto"))
    target = int(_flag(plans[_cid(model, held)], "--fit-target"))
    assert free - target + held <= total - 512


@pytest.mark.parametrize("model, ram", [(QWEN, 32), *((m, 64) for m in (QWEN, *KEEPS_CTX))])
@pytest.mark.parametrize("held", HELD[1:])
def test_other_programs_cost_no_context_slot_or_drafter(plans, model, ram, held):
    empty, beside = plans[_cid(model, 0, ram)], plans[_cid(model, held, ram)]
    assert int(_flag(beside, "-c")) >= int(_flag(empty, "-c")) >= 65536
    assert _flag(beside, "--parallel") == _flag(empty, "--parallel")
    assert _drafts(beside) == _drafts(empty)
    assert _flag(beside, "--cache-type-k") == _flag(empty, "--cache-type-k")


@pytest.mark.parametrize(
    "model, held", [(NO_LEND[0], SMALL), (NO_LEND[1], SMALL), (NO_LEND[1], HELD[1])]
)
def test_the_context_stays_where_the_launch_fits_beside_other_programs(plans, model, held):
    empty, beside = plans[_cid(model, 0)], plans[_cid(model, held)]
    for name in ("-c", "--cache-type-k", "--parallel"):
        assert _flag(beside, name) == _flag(empty, name)
    assert int(_flag(beside, "--fit-target")) > int(_flag(empty, "--fit-target"))


@pytest.mark.parametrize("held", HELD[2:])
@pytest.mark.parametrize("model, ram, lib", [*((m, 64, "") for m in NO_LEND), (QWEN, 32, "older")])
def test_without_lending_the_context_leaves_room_for_the_expert_cache(plans, model, ram, lib, held):
    empty, beside = plans[_cid(model, 0, ram, lib)], plans[_cid(model, held, ram, lib)]
    shorter = int(_flag(beside, "-c")) < int(_flag(empty, "-c"))
    assert shorter or (_flag(empty, "--cache-type-k"), _flag(beside, "--cache-type-k")) == (
        None,
        "q8_0",
    )
    assert int(_flag(beside, "-c")) >= 65536
    assert _flag(beside, "--parallel") == _flag(empty, "--parallel")
    assert _drafts(beside)[0] == _drafts(empty)[0]
    assert "LLAMA_KV_LEND" not in beside[0]["env_added"]


@pytest.mark.parametrize("missing", [L._KV_LEND_STEP_ENV, L._HIP_FREE_WAIT_ENV])
def test_the_long_context_needs_a_llama_cpp_that_grows_the_kv_safely(monkeypatch, missing):
    names = {L._KV_LEND_STEP_ENV, L._HIP_FREE_WAIT_ENV}
    monkeypatch.setattr(L, "_llama_lib_dir", lambda binary: "lib")
    monkeypatch.setattr(L, "_lib_has_bytes", lambda *a: True)
    monkeypatch.setattr(L, "_lib_reads_env", lambda lib, globs, name: name in names)
    for name in ("LLAMA_KV_LEND", "UNSLOTH_KV_LEND", L._SHARE_COMPUTE_BUFFERS_ENV, *names):
        monkeypatch.delenv(name, raising = False)
    path, free = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 16239
    lends = L._qwen4_rocm_lends_in_steps
    assert lends(path, "bin", False, free)
    assert not lends(path.replace("Q4_K_XL", "Q4_K_M"), "bin", False, free)
    assert not lends(path, "bin", True, free)
    assert not lends(path, "bin", False, 12 * 1024)
    monkeypatch.setenv("UNSLOTH_KV_LEND", "off")
    assert not lends(path, "bin", False, free)
    monkeypatch.delenv("UNSLOTH_KV_LEND")
    monkeypatch.setenv(L._SHARE_COMPUTE_BUFFERS_ENV, "1")
    assert not lends(path, "bin", False, free)
    monkeypatch.delenv(L._SHARE_COMPUTE_BUFFERS_ENV)
    monkeypatch.setenv(L._HIP_FREE_WAIT_ENV, "0")
    assert not lends(path, "bin", False, free)
    monkeypatch.delenv(L._HIP_FREE_WAIT_ENV)
    names.remove(missing)
    assert not lends(path, "bin", False, free)


@pytest.mark.parametrize("model", SPILLS)
@pytest.mark.parametrize("held", HELD)
def test_prompts_leave_the_memory_of_other_programs_alone(plans, model, held):
    env = plans[_cid(model, held)][0]["env_added"]
    names = L._LM_POOL_ENV, L._CUDA_GRAPH_RESERVE_ENV, L._LM_GROW_FLOOR_ENV
    limits = [env.get(name) for name in names]
    _, _, total, free = H.fake_gpu(H.cell_from_id(f"rocm-win|{model}|v16|g4|r64|auto"))
    others = free - (total - held) if held else 0
    grow = 512
    if model == QWEN:
        others += L._WINDOWS_RADEON_UNSEEN_MIB
        grow += L._WINDOWS_RADEON_GROW_FLOOR_MIB
    want = [str(others + mib) for mib in (384, 384, grow)]
    assert limits == (want if others else [None] * 3)


@pytest.mark.parametrize("held", HELD)
@pytest.mark.parametrize("ram", [32, 64])
def test_qwen4_keeps_lending_its_unused_kv(plans, held, ram):
    env = plans[_cid(QWEN, held, ram)][0]["env_added"]
    assert env.get("LLAMA_KV_LEND") == "32768"
    assert env.get("LLAMA_KV_LEND_STEP") == "16384"


@pytest.mark.parametrize("held", HELD)
def test_a_prompt_buffer_made_on_a_full_card_stays_in_video_memory(plans, held):
    # #27950: it went to system RAM, and long prompts were read 3 to 7 times slower.
    _, _, total, free = H.fake_gpu(H.cell_from_id(f"rocm-win|{QWEN}|v16|g4|r64|auto"))
    others = free - (total - held) if held else 0
    row = plans[_cid(QWEN, held)]
    want = L._QWEN4_ROCM_LEND_FIT_TARGET + L._KV_LEND_PROMPT_ROOM_MIB + others
    assert int(_flag(row, "--fit-target")) == want + L._WINDOWS_RADEON_UNSEEN_MIB
    assert row[0]["env_added"][KEPT] == "64"


@pytest.mark.parametrize("model", [*NO_LEND, *KEEPS_CTX, DENSE])
def test_a_launch_that_makes_its_prompt_buffer_once_keeps_its_plan(plans, model):
    for held in HELD:
        row = plans[_cid(model, held)]
        assert row[0]["env_added"][KEPT] == "1024"
    assert "LLAMA_KV_LEND" not in row[0]["env_added"]


@pytest.mark.parametrize("own", [None, "2048"])
def test_less_freed_memory_is_kept_only_over_studios_own_limit(monkeypatch, own):
    monkeypatch.delenv(KEPT, raising = False)
    env = {KEPT: own or "1024"}
    if own:
        monkeypatch.setenv(KEPT, own)
    assert rocm_pal_env.keep_less_freed_vram(env) == (own is None)
    assert env == {KEPT: own or "64"}
    assert not rocm_pal_env.keep_less_freed_vram({})


def test_only_the_measured_launch_gets_the_extra_reserve(monkeypatch):
    arch, name = sorted(L._QWEN4_ARCHS)[0], "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    lending = {"LLAMA_KV_LEND": "32768"}

    def lends(
        env = lending,
        arch = arch,
        name = name,
        free = (16239,),
    ):
        return L._windows_radeon_lends_kv(["llama-server", "-m", f"/m/{name}"], env, arch, free)

    monkeypatch.delenv(L._WINDOWS_AMD_COUNTS_OTHERS_ENV, raising = False)
    monkeypatch.setattr(L.sys, "platform", "win32")
    assert lends()
    assert not lends(arch = "gemma4")
    assert not any(lends(env) for env in ({}, {"LLAMA_KV_LEND": "0"}, {"LLAMA_KV_LEND": "x"}))
    for other in (name.replace("Q4_K_XL", "Q4_K_M"), "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf"):
        assert not lends(name = other)
    for free in (None, (), (12 * 1024,), (20 * 1024,), (24 * 1024,), (16239, 16239)):
        assert not lends(free = free)
    with monkeypatch.context() as off:
        off.setenv(L._WINDOWS_AMD_COUNTS_OTHERS_ENV, "0")
        assert not lends()
    monkeypatch.setattr(L.sys, "platform", "linux")
    assert not lends()


@pytest.mark.parametrize("held", HELD)
def test_qwen4_without_the_expert_cache_keeps_its_plan(plans, held):
    env = plans[_cid(QWEN, held, 32, "low")][0]["env_added"]
    assert env[KEPT] == "1024"


def test_a_growth_step_the_user_set_stays(monkeypatch):
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a: True)
    step = L._kv_lend_step_beside_others_env
    monkeypatch.delenv("LLAMA_KV_LEND", raising = False)
    grown = {"LLAMA_KV_LEND_STEP": "16384", "LLAMA_KV_LEND": "32768"}
    assert step({"LLAMA_KV_LEND": "20480"}, None) == grown
    with monkeypatch.context() as user:
        user.setenv("LLAMA_KV_LEND", "20480")
        assert step({"LLAMA_KV_LEND": "20480"}, None) == {"LLAMA_KV_LEND_STEP": "16384"}
    assert step({}, None) == step({"LLAMA_KV_LEND": "0"}, None) == {}
    assert step({"LLAMA_KV_LEND": "20480", "LLAMA_KV_LEND_STEP": "8192"}, None) == {}
    monkeypatch.setenv("LLAMA_KV_LEND_STEP", "0")
    assert step({"LLAMA_KV_LEND": "20480"}, None) == {}


@pytest.mark.parametrize("held", HELD)
def test_qwen4_drafts_without_the_expert_cache_too(plans, held):
    row = plans[_cid(QWEN, held, 32, "low")]
    assert _flag(row, "--moe-cache-mib") is None
    assert _drafts(row) == ("draft-mtp", "2")
    assert _flag(row, "-c") == _flag(plans[_cid(QWEN, 0, 32, "low")], "-c")


def test_a_dense_model_keeps_its_layers(plans):
    assert len({plans[_cid(DENSE, held)][1] for held in HELD}) == 1


def test_the_context_gives_way_where_the_expert_cache_would_be_too_small():
    share = L._cache_share_beside_others
    assert share(0.4, 0, 20 << 30) == 0.4
    assert share(0.4, 1024, 20 << 30) == pytest.approx(0.35)
    assert share(0.4, 2900, 12 << 30) == 0.25
    assert share(0.2, 2900, 12 << 30) == 0.2


@pytest.mark.parametrize(
    "free, others, seen",
    [((13808,), 2431, (16239,)), ((12000,), 0, (12000,)), ((8000, 8000), 1024, (8000, 8000))],
)
def test_programs_beside_a_model_do_not_make_a_smaller_card(free, others, seen):
    backend = L.LlamaCppBackend.__new__(L.LlamaCppBackend)
    backend._detected_gpu_free_mib, backend._amd_others_ctx_mib = free, others
    assert backend._card_class_free_mib() == seen


def test_prompt_limits_keep_what_a_launch_or_the_user_asks_for(monkeypatch):
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a: True)
    pool, floor = L._LM_POOL_ENV, L._LM_GROW_FLOOR_ENV
    graphs = {L._CUDA_GRAPH_RESERVE_ENV: "1884"}
    room = L._prompt_room_beside_others_env
    assert room({}, 1500, 16304, None) == {pool: "1884", floor: "2012", **graphs}
    assert room({}, 1500, 12272, None) == {pool: "1884", **graphs}
    assert room({pool: "1884", floor: "2012", **graphs}, 1500, 16304, None) == {}
    assert room({pool: "320", **graphs}, 1500, 12272, None) == {pool: "1884"}
    monkeypatch.setenv(pool, "64")
    assert room({}, 1500, 12272, None) == graphs
