# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

import _launch_plan_harness as H

pytestmark = pytest.mark.xdist_group("test_qwen4_12gb_iq3_kernels")

KERNELS = {
    "GGML_CUDA_HC_STEP_FUSE",
    "GGML_CUDA_Q8_1_ONCE",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_MOE_MISS_STREAM",
    "GGML_CUDA_HC_PRE_FINE",
    "LLAMA_MOE_CACHE_IDS_IN_PLACE",
    "GGML_CUDA_CACHE_ASSIGN_QUICK",
}
SHARE = {"LLAMA_MOE_CPU_MISS", "LLAMA_MOE_CPU_POOL_PROMOTE"}
CARD = dict(cpus = 12, phys = 8, free_mib = 11900, width = 16)
RTX30 = dict(CARD, cuda_card = ("NVIDIA GeForce RTX 3060", "8.6"))
PROFILES = {
    "rtx30": RTX30,
    "rtx50": dict(CARD, cuda_card = ("NVIDIA GeForce RTX 5070", "12.0")),
    "q8": dict(RTX30, extra_args = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]),
    "ub1024": dict(RTX30, extra_args = ["--ubatch-size", "1024"]),
    "wsl": dict(RTX30, wsl = True),
    "off": dict(RTX30, env = {"UNSLOTH_CUDA_QWEN4_STEP_KERNELS": "0"}),
}
CELLS = {
    **{f"iq3_{name}": f"cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g3|r64|{name}" for name in PROFILES},
    "iq3_win": "cuda-win|qwen4_35b_a3b_iq3xxs|v12|g3|r64|rtx30",
    "iq3_pcie4": "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r64|rtx30",
    "q4_rtx30": "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g3|r64|rtx30",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("iq3_12gb"),
        [(list(CELLS.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        PROFILES,
    )
    return {name: set(rows[cell][0]["env_added"]) for name, cell in CELLS.items()}


@pytest.mark.parametrize("name", ["iq3_rtx30", "iq3_pcie4"])
def test_iq3_gets_the_kernels_without_the_share(plans, name):
    assert KERNELS <= plans[name] and not SHARE & plans[name]


def test_q4_keeps_both(plans):
    assert KERNELS | SHARE <= plans["q4_rtx30"]


@pytest.mark.parametrize("name", ["iq3_rtx50", "iq3_ub1024", "iq3_wsl", "iq3_off", "iq3_win"])
def test_untimed_launches_get_neither(plans, name):
    assert not (KERNELS | SHARE) & plans[name]


def test_iq3_long_chain_is_additive(tmp_path):
    H.needs_fork()
    extra = {
        "two": dict(RTX30, n_parallel = 2),
        "four": dict(RTX30, n_parallel = 4),
        "slow": dict(RTX30, width = 8),
        "room": dict(RTX30, extra_args = ["--fit-target", "1300"]),
        "more": dict(RTX30, extra_args = ["--spec-draft-n-max", "3"]),
    }
    cases = {
        **CELLS,
        **{k: f"cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g3|r64|{k}" for k in extra},
    }
    cells = list(cases.values())
    switch = {"UNSLOTH_QWEN4_IQ3_LONG_CHAIN": "off"}
    base, trial, killed = H.plan_variants(
        tmp_path,
        [
            (cells, env, {"LAUNCH_PLAN_RELEASE": "1"})
            for env in (
                switch,
                {},
                {"UNSLOTH_MOE_PROMPT_CHAIN_LAYER": "off"},
            )
        ],
        {**PROFILES, **extra},
    )
    chain = {
        "LLAMA_MOE_PROMPT_CHAIN": "1",
        "LLAMA_MOE_EXPERTS_AT": "1",
        "LLAMA_MOE_PROMPT_CHAIN_LAYER": "1",
        "LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "384",
        "GGML_CUDA_GRAPH_RESERVE_MIB": "384",
    }
    for name, c in cases.items():
        before, after = base[c][0]["env_added"], trial[c][0]["env_added"]
        assert base[c][2] == trial[c][2]
        if name in ("iq3_rtx30", "iq3_pcie4", "iq3_q8"):
            assert not chain.keys() & before.keys()
            assert after == {**before, **chain}
            assert KERNELS <= after.keys() and not SHARE & after.keys()
            assert killed[c][0]["env_added"] == before
        else:
            assert after == before, name


def test_chosen_8_bit_kv_gets_autos_batch_and_kernels(tmp_path):
    H.needs_fork()
    typed = {"extra_args": ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]}
    page = {"kv": "q8_0"}
    timed = {"typed": dict(RTX30, **typed), "page": dict(RTX30, **page)}
    untimed = {
        "two": dict(RTX30, n_parallel = 2, **page),
        "wsl": dict(RTX30, wsl = True, **page),
        "held": dict(RTX30, **page, free_mib = 11400),
        "slow": dict(RTX30, width = 4, **page),
        "rtx40": dict(CARD, cuda_card = ("NVIDIA GeForce RTX 4070", "8.9"), **page),
        "batch": dict(RTX30, kv = "q8_0", extra_args = ["--batch-size", "2048"]),
        "ubatch": dict(RTX30, kv = "q8_0", extra_args = ["--ubatch-size", "2048"]),
        "ctx64k": dict(RTX30, kv = "q8_0", ctx = 65536),
        "ctx100k": dict(RTX30, kv = "q8_0", ctx = 100000),
        "nogroups": dict(RTX30, kv = "q8_0", env = {"UNSLOTH_QWEN4_PROMPT_GROUPS": "0"}),
        "drafts": dict(RTX30, kv = "q8_0", extra_args = ["--spec-draft-n-max", "3"]),
        "none": dict(RTX30, kv = "q8_0", extra_args = ["--spec-type", "none"]),
    }
    names = [*timed, *untimed, "auto"]
    cell = {n: f"cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g3|r64|{n}" for n in names}
    cell["windows"] = "cuda-win|qwen4_35b_a3b_iq3xxs|v12|g3|r64|page"
    before, now = H.plan_variants(
        tmp_path,
        [
            (list(cell.values()), env, {"LAUNCH_PLAN_RELEASE": "1"})
            for env in ({"UNSLOTH_QWEN4_IQ3_Q8_AS_AUTO": "0"}, {})
        ],
        {**timed, **untimed, "auto": RTX30},
    )
    auto = now[cell["auto"]][0]
    lend = {k for k in auto["env_added"] if k.startswith("LLAMA_KV_LEND_")}
    for name in timed:
        row = now[cell[name]][0]
        argv = row["argv"]
        assert [H.flag(argv, f) for f in ("-c", "--ubatch-size", "--batch-size")] == [
            "131072",
            "1536",
            "3072",
        ]
        assert H.flag(argv, "--cache-type-k") == H.flag(argv, "--cache-type-v") == "q8_0"
        assert H.flag(argv, "--fit-target") == H.flag(auto["argv"], "--fit-target")
        assert row["env_added"].keys() == auto["env_added"].keys() - lend
        assert row["env_added"].keys() > before[cell[name]][0]["env_added"].keys()
    for name in {*cell} - {*timed}:
        (was, *_, was_argv), (is_now, *_, argv) = before[cell[name]], now[cell[name]]
        assert (argv, is_now["env_added"]) == (was_argv, was["env_added"]), name
