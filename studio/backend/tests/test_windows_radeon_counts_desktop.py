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
Q4_K_M = {"hide": ["dflash-*"], "rename": "Qwen4-35B-A3B-UD-Q4_K_M"}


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
        profiles[f"held{held}q4_k_m"] = {"wddm": counters, **Q4_K_M}
    cids = [_cid(m, held) for m in (*SPILLS, DENSE) for held in HELD]
    cids += [_cid(m, SMALL) for m in NO_LEND]
    cids += [_cid(QWEN, held, 32, low) for held in HELD for low in ("", "low", "older", "q4_k_m")]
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
    assert lends(path.replace("Q4_K_XL", "Q4_K_M"), "bin", False, free)
    assert not lends(path.replace("Q4_K_XL", "IQ4_XS"), "bin", False, free)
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
    others = L._WINDOWS_RADEON_UNSEEN_MIB + (free - (total - held) if held else 0)
    grow = 512 + (160 if model == QWEN else 256)
    assert limits == [str(others + mib) for mib in (384, 384, grow)]


@pytest.mark.parametrize("held", HELD)
@pytest.mark.parametrize("ram", [32, 64])
def test_qwen4_keeps_lending_its_unused_kv(plans, held, ram):
    env = plans[_cid(QWEN, held, ram)][0]["env_added"]
    assert env.get("LLAMA_KV_LEND") == "32768"
    assert env.get("LLAMA_KV_LEND_STEP") == "16384"


@pytest.mark.parametrize("held", HELD)
def test_a_prompt_buffer_made_on_a_full_card_stays_in_video_memory(plans, held):
    # #27950: system-RAM prompt buffers made long prompts 3 to 7 times slower.
    _, _, total, free = H.fake_gpu(H.cell_from_id(f"rocm-win|{QWEN}|v16|g4|r64|auto"))
    others = free - (total - held) if held else 0
    row = plans[_cid(QWEN, held)]
    want = L._QWEN4_ROCM_LEND_FIT_TARGET + L._KV_LEND_PROMPT_ROOM_MIB + others
    assert int(_flag(row, "--fit-target")) == want + L._WINDOWS_RADEON_UNSEEN_MIB
    assert row[0]["env_added"][KEPT] == "64"


@pytest.mark.parametrize("held", HELD)
def test_ud_q4_k_m_gets_the_launch_of_ud_q4_k_xl(plans, held):
    # #23388: it kept 1,024 MiB of freed memory, and lost context beside other programs.
    row, same = plans[_cid(QWEN, held, 32, "q4_k_m")], plans[_cid(QWEN, held, 32)]
    assert "UD-Q4_K_M" in _flag(row, "-m")
    names = "-c", "--cache-type-k", "--parallel", "--moe-cache-mib"
    assert [_flag(row, name) for name in names] == [_flag(same, name) for name in names]
    # Without these 128 MiB every group of four prompt batches was split in two.
    assert int(_flag(row, "--fit-target")) == int(_flag(same, "--fit-target")) + 128
    assert _drafts(row) == _drafts(same)
    names = KEPT, "LLAMA_KV_LEND", L._KV_LEND_STEP_ENV, L._LM_POOL_ENV
    env, want = row[0]["env_added"], same[0]["env_added"]
    assert [env.get(name) for name in names] == [want[name] for name in names]
    assert int(env[L._LM_GROW_FLOOR_ENV]) == int(want[L._LM_GROW_FLOOR_ENV]) + 192


@pytest.mark.parametrize("typed", [("--fit-target", "512"), ("--fit", "off")])
def test_a_reserve_of_your_own_keeps_ud_q4_k_m_as_it_was(tmp_path, typed):
    held = {"own": TOTAL, "Dedicated Usage": 1536, "Shared Usage": 0, "Total Committed": 1536}
    profiles = {"typed": {**Q4_K_M, "wddm": held, "extra_args": [*typed]}}
    cid, release = f"rocm-win|{QWEN}|v16|g4|r32|typed", {"LAUNCH_PLAN_RELEASE": "1"}
    off = {"UNSLOTH_KV_LEND": "off"}
    now, before = H.plan_variants(tmp_path, [([cid], {}, release), ([cid], off, release)], profiles)
    assert "LLAMA_KV_LEND" not in now[cid][0]["env_added"]
    assert _flag(now[cid], "-c") == _flag(before[cid], "-c")


def test_a_longer_context_never_costs_ud_q4_k_m_its_expert_cache(tmp_path):
    held = {"own": TOTAL, "Dedicated Usage": 2560, "Shared Usage": 0, "Total Committed": 2560}
    profiles = {f"ram{mib}": {**Q4_K_M, "wddm": held, "avail_mib": mib} for mib in (23000, 27000)}
    cids = [f"rocm-win|{QWEN}|v16|g4|r32|{name}" for name in profiles]
    runs = [(cids, env, {"LAUNCH_PLAN_RELEASE": "1"}) for env in ({}, {"UNSLOTH_KV_LEND": "off"})]
    now, before = H.plan_variants(tmp_path, runs, profiles)
    short, enough = cids
    # Little RAM: the longer context would leave too little of it for the experts.
    for name in ("-c", "--moe-cache-mib", "--cache-type-k"):
        assert _flag(now[short], name) == _flag(before[short], name)
    assert "--moe-cache-mib" in now[short][0]["argv"]
    assert int(_flag(now[enough], "-c")) > int(_flag(before[enough], "-c"))
    assert "--moe-cache-mib" in now[enough][0]["argv"]


def test_other_programs_leave_the_prompt_batch_of_ud_q4_k_m_alone(tmp_path):
    settings = {"auto": {}, "np4": {"n_parallel": 4}, "q4": {"kv": "q4_0"}, "c32k": {"ctx": 32768}}
    profiles = {}
    for held in (0, 1536, 2560):
        counters = dict.fromkeys(("Dedicated Usage", "Total Committed"), held)
        wddm = {"own": TOTAL, "Shared Usage": 0, **counters}
        for name, own in settings.items():
            profiles[f"{name}{held}"] = {**Q4_K_M, "wddm": wddm, "avail_mib": 28000, **own}
    # Little RAM: the larger batch would leave none of it for the experts.
    typed = {"ctx": 143616, "kv": "q8_0", "avail_mib": 22000}
    profiles["short"] = {**profiles["auto2560"], **typed}
    cid = f"rocm-win|{QWEN}|v16|g4|r32|{{}}".format
    runs = [([*map(cid, profiles)], {}, {"LAUNCH_PLAN_RELEASE": "1"})]
    now = H.plan_variants(tmp_path, runs, profiles)[0]
    batch = {name: _flag(now[cid(name)], "--ubatch-size") for name in profiles}
    for name in ("auto", "np4", "q4"):
        assert {batch[f"{name}{held}"] for held in (0, 1536, 2560)} == {"1024"}, name
    # Too short to lend: it keeps the smaller batch that main starts here.
    assert batch["c32k2560"] == "1536"
    short = now[cid("short")][0]
    assert "--moe-cache-mib" in short["argv"] and "LLAMA_KV_LEND" in short["env_added"]


def test_ud_q4_k_m_lends_only_with_the_room_for_it(tmp_path):
    on, off = {}, {L._WINDOWS_AMD_COUNTS_OTHERS_ENV: "0"}
    profiles = {
        "q4_k_m": Q4_K_M,
        "older": {**Q4_K_M, **OLDER_LIB},
        "part_free": {**Q4_K_M, "free_mib": 16000},
    }
    launch = f"rocm-win|{QWEN}|v{{}}|g4|r32|{{}}".format
    runs = [([launch(16, "q4_k_m"), launch(16, "older"), launch(24, "part_free")], on)]
    runs.append(([launch(16, "q4_k_m")], off))
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(tmp_path, [(*run, release) for run in runs], profiles)
    lends = {cid.split("|", 2)[2]: "LLAMA_KV_LEND" in r[0]["env_added"] for cid, r in new.items()}
    assert lends == {
        "v16|g4|r32|q4_k_m": True,
        "v16|g4|r32|older": False,
        "v24|g4|r32|part_free": False,
    }
    for row, *_ in old.values():
        assert "LLAMA_KV_LEND" not in row["env_added"] and row["env_added"][KEPT] == "1024"


@pytest.mark.parametrize("model", [*NO_LEND, *KEEPS_CTX])
@pytest.mark.parametrize("held", HELD)
def test_every_expert_cache_leaves_room_for_what_the_driver_hides(plans, model, held):
    # #27950: buffers in system RAM, or less than 256 MiB left.
    _, _, total, free = H.fake_gpu(H.cell_from_id(f"rocm-win|{model}|v16|g4|r64|auto"))
    others = free - (total - held) if held else 0
    row = plans[_cid(model, held)]
    want = {
        GEMMA: 768 + 608,
        NO_LEND[1]: 992 + 608,
        KEEPS_CTX[0]: 1024 + 416,
        KEEPS_CTX[1]: 512 + 608,
    }
    assert int(_flag(row, "--fit-target")) == want[model] + others
    assert row[0]["env_added"][KEPT] == "64"
    assert "LLAMA_KV_LEND" not in row[0]["env_added"]


def test_a_dense_model_keeps_the_usual_limit_for_freed_memory(plans):
    assert {plans[_cid(DENSE, held)][0]["env_added"][KEPT] for held in HELD} == {"1024"}


@pytest.mark.parametrize("own", [None, "2048"])
def test_less_freed_memory_is_kept_only_over_studios_own_limit(monkeypatch, own):
    monkeypatch.delenv(KEPT, raising = False)
    env = {KEPT: own or "1024"}
    if own:
        monkeypatch.setenv(KEPT, own)
    assert rocm_pal_env.keep_less_freed_vram(env) == (own is None)
    assert env == {KEPT: own or "64"}
    assert not rocm_pal_env.keep_less_freed_vram({})


def test_only_the_measured_launches_get_the_extra_reserve(monkeypatch):
    lending, rooms = {"LLAMA_KV_LEND": "32768"}, L._WINDOWS_RADEON_ROOMS
    qwen, iq3 = L._QWEN4_LONG_CTX_QUANTS

    def room(
        name = iq3,
        gb = 12,
        env = {},
        held = 137,
        cache = "auto",
    ):
        cmd = ["llama-server", "-m", f"/m/{name}-00001-of-00002.gguf", "--moe-cache-mib", cache]
        return L._windows_radeon_room(cmd, env, (gb * 1022,), (gb * 1022 - held,))

    for name in (L._WINDOWS_AMD_COUNTS_OTHERS_ENV, "LLAMA_KV_LEND"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(L.sys, "platform", "win32")
    for name, sizes in rooms.items():
        for gb in (6, 8, 10, 12, 16, 20, 24, 32, 48):
            assert room(name, gb, lending) == sizes.get(gb)
    # UD-Q4_K_XL at 8 GB is not measured with enough room yet.
    assert room(iq3, 8) == (784, 400, None) and room(qwen, 8) is None
    others = (
        "qwen4-35b-a3b-ud-q4_k_s",
        "qwen3.8-flash-next-ud-q4_k_xl",
        "gemma-4-31b-it-ud-q4_k_xl",
    )
    assert not any(room(name, gb, lending) for name in others for gb in (8, 12, 16, 20, 24))
    assert room() and not room(cache = "0")
    for name in (qwen, L._QWEN4_Q4_K_M):
        assert not room(name, 16) and not room(name, 16, lending, held = 1700)
    cmd = ["-m", f"/m/{iq3}.gguf", "--moe-cache-mib", "auto"]
    for totals in (None, (), (12272, 12272)):
        assert not L._windows_radeon_room(cmd, {}, totals, (12135,))
    with monkeypatch.context() as typed:
        typed.setenv("LLAMA_KV_LEND", "8192")
        assert not room() and room(qwen, 16, lending)
    with monkeypatch.context() as off:
        off.setenv(L._WINDOWS_AMD_COUNTS_OTHERS_ENV, "0")
        assert not room()
    monkeypatch.setattr(L.sys, "platform", "linux")
    assert not room()


def test_the_reserve_is_added_to_the_fit_target_that_counts():
    more = L._raise_fit_target_argv
    assert more(["-c", "8"], 416) == ["-c", "8", "--fit-target", "1440"]
    assert more(["--fit-target", "512", "-fitt", "992"], 416)[-1] == "1408"
    assert more(["--fit-target", "1,2"], 416) == ["--fit-target", "1,2"]


def test_a_small_card_pays_for_the_reserve_with_unused_kv(monkeypatch):
    names = ("LLAMA_KV_LEND", L._KV_LEND_STEP_ENV, L._LM_WHOLE_MAX_ENV, L._HIP_FREE_WAIT_ENV)
    for name in (*names, "UNSLOTH_KV_LEND"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a: True)
    monkeypatch.setattr(L, "_lib_has_bytes", lambda *a: True)
    room = L._qwen4_windows_radeon_small_card_env
    whole = {L._LM_WHOLE_MAX_ENV: "0.10"}
    lends = {"LLAMA_KV_LEND": "16384", L._KV_LEND_STEP_ENV: "8192"}
    one = ["-c", "32768", "--parallel", "1"]
    assert room(one, {}, None) == {**whole, **lends}
    assert room(["-c", "32512", "--parallel", "1"], {}, None) == whole
    assert room(["-c", "32768", "--parallel", "2"], {}, None) == whole
    assert room(one, whole, None) == lends
    for env in (
        {"LLAMA_KV_LEND": "0"},
        {L._SHARE_COMPUTE_BUFFERS_ENV: "1"},
        {L._HIP_FREE_WAIT_ENV: "0"},
    ):
        assert room(one, env, None) == whole
    monkeypatch.setenv("UNSLOTH_KV_LEND", "off")
    assert room(one, {}, None) == whole
    monkeypatch.setattr(L, "_lib_reads_env", lambda *a: False)
    assert room(one, {}, None) == {}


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
    assert room({}, 1500, 12272, None, floor = True) == {pool: "1884", floor: "2012", **graphs}
    assert room({pool: "1884", floor: "2012", **graphs}, 1500, 16304, None) == {}
    assert room({pool: "320", **graphs}, 1500, 12272, None) == {pool: "1884"}
    monkeypatch.setenv(pool, "64")
    assert room({}, 1500, 12272, None) == graphs
