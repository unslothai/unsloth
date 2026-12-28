# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Measured pin opt-ins reach the env of the llama-server child that load_model really spawns."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("pin_opt_ins_launch")

CELLS = {
    "g12": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib",
    "g12_ot": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib_ot",
    "g12_off": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib_off",
    "g24": "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|pin_oi_lib",
    "g16_rocm": "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|pin_oi_lib",
    "q38_rocm24": "rocm-linux|qwen38_27b_q4kxl|v24|g4|r64|pin_oi_lib",
    "q38_r9700": "rocm-linux|qwen38_27b_q4kxl|v32|g4|r64|pin_oi_lib",
    "g16_rocm_hip": "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|hip_auto_pin_oi",
    "g16_rocm_hip_stock": "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|hip_auto_lib",
    "q4_rocm16": "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|pin_oi_lib",
    "q4_rocm16_nomark": "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|pin_oi_lib_nomark",
    "q4_rdna4": "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|hip_cpu_miss_lib",
    "iq3_rdna4": "rocm-linux|qwen4_35b_a3b_iq3xxs|v16|g4|r64|hip_cpu_miss_lib",
    "g16": "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|pin_oi_lib",
    "g16_no_keep": "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|pin_oi_lib_no_keep",
    "q4_16": "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|pin_oi_lib",
    "q4_16_nomark": "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|pin_oi_lib_nomark",
    "q38_16": "cuda-linux|qwen38_27b_q4kxl|v16|g4|r64|pin_oi_lib",
    "q35_8": "cuda-linux|qwen35_9b_q4kxl|v08|g4|r64|pin_oi_lib",
    "ink": "cuda-linux|inkling2_mini_q4kxl_dspark|v24|g4|r32|pin_oi_lib",
    "q4": "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|pin_oi_lib",
    "g12_stock": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|auto",
    "ink_cpu": "cpu-linux|inkling2_mini_q4kxl|v00|g0|r32|pin_oi_lib",
    "ink_cpu_off": "cpu-linux|inkling2_mini_q4kxl|v00|g0|r32|pin_oi_lib_fp4_off",
    "ink_cpu_stock": "cpu-linux|inkling2_mini_q4kxl|v00|g0|r32|auto",
    "g_cpu": "cpu-linux|gemma4_26b_a4b_q4kxl|v00|g0|r32|pin_oi_lib",
    "g_cpu16": "cpu-linux|gemma4_26b_a4b_q4kxl|v00|g0|r16|pin_oi_lib",
    "q4_cpu": "cpu-linux|qwen4_35b_a3b_q4kxl|v00|g0|r64|pin_oi_lib",
    "ink12_ot": "cuda-linux|inkling2_mini_q4kxl|v12|g4|r64|pin_oi_lib_ot",
    "ink12": "cuda-linux|inkling2_mini_q4kxl|v12|g4|r64|pin_oi_lib",
    "ink16": "cuda-linux|inkling2_mini_q4kxl|v16|g4|r64|pin_oi_lib",
    "ink24": "cuda-linux|inkling2_mini_q4kxl|v24|g4|r64|pin_oi_lib",
    "nc16": "cuda-linux|nemochonk_95b_a7b_q4kxl|v16|g4|r64|pin_oi_lib",
    "nc24": "cuda-linux|nemochonk_95b_a7b_q4kxl|v24|g4|r128|pin_oi_lib",
    "nc24_nomark": "cuda-linux|nemochonk_95b_a7b_q4kxl|v24|g4|r128|pin_oi_lib_nomark",
    "nc24_off": "cuda-linux|nemochonk_95b_a7b_q4kxl|v24|g4|r128|pin_oi_lib_off",
    "g12_no_keep": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib_no_keep",
    "g12_nomark": "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|pin_oi_lib_nomark",
    "g_strix": "rocm-linux|gemma4_26b_a4b_q4kxl|v100|g4|r128|gfx1151_torch_pin_oi",
    "g_strix_chat": "rocm-linux|gemma4_26b_a4b_q4kxl|v100|g4|r128|gfx1151_hip_pin_oi",
    "ink_strix": "vulkan-linux|inkling2_mini_q4kxl_dspark|v100|g4|r64|gfx1151_vk_pin_oi",
    "ink_strix_win": "vulkan-win|inkling2_mini_q4kxl_dspark|v100|g4|r64|gfx1151_vk_pin_oi",
}
FP4 = "GGML_CPU_FP4_ROWS4"
NUCLEUS = "LLAMA_DEV_TOPK_NUCLEUS"
ROUTE4 = "GGML_CPU_Q4K_ROUTE4"
TAIL = "LLAMA_SERVER_LM_TAIL_MERGE"
ALLOC_PLANS = "GGML_ALLOC_PLANS"
CHAIN = "LLAMA_MOE_PROMPT_CHAIN"
EXPERTS_AT = "LLAMA_MOE_EXPERTS_AT"
CHAIN_LAYER, UPMIX = "LLAMA_MOE_PROMPT_CHAIN_LAYER", "GGML_CUDA_HC_UPMIX"
GRAPH_RESERVE = "GGML_CUDA_GRAPH_RESERVE_MIB"
KV_LEND = "LLAMA_KV_LEND"
KV_LEND_CARRY = "LLAMA_KV_LEND_CARRY"
LOGITS_PRESERVE = "LLAMA_SHARED_LOGITS_PRESERVE"
# Pictures read on the card while the projector stays in RAM (#27355).
PICTURES = "LLAMA_MMPROJ_VISIT"
KV_LEND_KEEPS = tuple(f"{KV_LEND}_{n}" for n in ("KEEP", "SHRINK", "SHRINK_FIRST", "STEP"))
POOL_FLUSH = "GGML_CUDA_POOL_CROSS_FLUSH"
HIP_DOWN_DMA = "LLAMA_HIP_PROMPT_DOWN_DMA"
HIP_MULTI = "GGML_HIP_MMVQ_MULTI"
HIP_UNROLL = "GGML_HIP_MMVQ_DENSE_UNROLL"
HIP_WIDE = "GGML_HIP_MMVQ_WIDE"
EARLY_RES = "LLAMA_MOE_CACHE_EARLY_RESIDENT"
SHARE = "LLAMA_SHARE_COMPUTE_BUFFERS"
BSUM = "LLAMA_LOGITS_BSUM"
HOST_FAST = "LLAMA_LM_HOST_FAST"
FREE_FLOOR = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB"
HEADROOM = "GGML_SCHED_PREFETCH_HEADROOM_MIB"
FA_TILES = "GGML_CPU_FA_QUERY_TILES"
FA_PACK8 = "GGML_CPU_FA_PACK_K8"
PINS = (
    "LLAMA_GRAMMAR_INDEX",
    "LLAMA_GRAMMAR_TILES",
    "GGML_CUDA_FA_SERIAL_KV",
    "GGML_CPU_MMID_LOCAL_WIDE",
)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    root = tmp_path_factory.mktemp("pin_oi")
    out = root / "plan.json"
    pat = "^(" + "|".join(c.replace("|", r"\|") for c in CELLS.values()) + ")$"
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
        res = json.load(f)["results"]
    assert set(res) == set(CELLS.values())
    return {k: res[cid] for k, cid in CELLS.items()}


def _pins(row):
    assert row.get("argv"), row.get("error")
    env = row.get("env_added") or {}
    return {k for k in PINS if env.get(k) == "1"}


def test_gemma_moe_cache_launch_gets_its_rows(plans):
    assert _pins(plans["g12"]) == {
        "LLAMA_GRAMMAR_INDEX",
        "LLAMA_GRAMMAR_TILES",
        "GGML_CUDA_FA_SERIAL_KV",
    }
    assert "--moe-cache-mib" in plans["g12"]["argv"]


def test_cpu_experts_launch_gets_mmid_wide_not_serial_kv(plans):
    assert _pins(plans["g12_ot"]) == {
        "LLAMA_GRAMMAR_INDEX",
        "LLAMA_GRAMMAR_TILES",
        "GGML_CPU_MMID_LOCAL_WIDE",
    }


def test_resident_gemma_skips_the_cache_row(plans):
    assert _pins(plans["g24"]) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}


def test_rocm_gets_only_the_host_side_rows(plans):
    assert _pins(plans["g16_rocm"]) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}


def test_rocm_frees_idle_buffers_for_the_picture_encoder(plans):
    for name, on_card in (("q38_rocm24", True), ("q4_rocm16", False), ("g16_rocm", False)):
        row = plans[name]
        assert "--mmproj" in row["argv"]
        assert ("--no-mmproj-offload" not in row["argv"]) is on_card
        assert (row["env_added"].get(POOL_FLUSH) == "1") is on_card
    for name in ("g24", "q4", "g_cpu"):
        assert POOL_FLUSH not in plans[name]["env_added"]


def test_qwen4_gets_the_grammar_rows(plans):
    assert _pins(plans["q4"]) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}


def test_inkling_dspark_is_left_alone(plans):
    assert plans["ink"].get("argv") and _pins(plans["ink"]) == set()


def test_kill_switches(plans):
    # TILES is stacked on INDEX, so switching INDEX off drops both.
    assert _pins(plans["g12_off"]) == set()


def test_build_without_the_switches_is_left_alone(plans):
    assert _pins(plans["g12_stock"]) == set()
    stock = dict(plans["g12_stock"]["env_added"] or {})
    on = {
        k: v
        for k, v in (plans["g12"]["env_added"] or {}).items()
        if k
        not in PINS
        + KV_LEND_KEEPS
        + (
            NUCLEUS,
            ROUTE4,
            TAIL,
            KV_LEND,
            KV_LEND_CARRY,
            EARLY_RES,
            SHARE,
            LOGITS_PRESERVE,
            PICTURES,
        )
    }
    assert on == stock
    assert _env(plans["g12"], PICTURES) == "1"
    # Same plan apart from the added env and the larger --fit-target.
    argv = list(plans["g12"]["argv"])
    at = argv.index("--fit-target") + 1
    assert (argv[at], H.flag(plans["g12_stock"]["argv"], "--fit-target")) == ("896", "512")
    argv[at] = "512"
    plain = {**plans["g12"], "argv": argv, "env_added": {}}
    assert H.summary(plain) == H.summary({**plans["g12_stock"], "env_added": {}})


def _fp4(row):
    assert row.get("argv"), row.get("error")
    return (row.get("env_added") or {}).get(FP4)


def test_cpu_only_nvfp4_launch_gets_fp4_rows4(plans):
    assert _fp4(plans["ink_cpu"]) == "2"
    assert _fp4(plans["ink_cpu_off"]) is None
    assert _fp4(plans["ink_cpu_stock"]) is None
    plain = {**plans["ink_cpu"], "env_added": {}}
    assert H.summary(plain) == H.summary({**plans["ink_cpu_stock"], "env_added": {}})


def test_spilled_nvfp4_experts_get_fp4_rows4(plans):
    assert _fp4(plans["ink12_ot"]) == "2"
    assert (plans["ink12_ot"].get("env_added") or {}).get("GGML_CPU_MMID_LOCAL_WIDE") == "1"


def test_fp4_rows4_needs_nvfp4_weights_on_the_cpu(plans):
    assert _fp4(plans["g_cpu"]) is None
    assert _fp4(plans["ink24"]) is None
    for key in ("g12", "g12_ot", "g24", "g16_rocm", "ink", "q4"):
        assert _fp4(plans[key]) is None, key


def _env(row, name):
    assert row.get("argv"), row.get("error")
    return (row.get("env_added") or {}).get(name)


def test_nucleus_reaches_single_gpu_cuda_launches_only(plans):
    for key in ("g12", "g12_ot", "g24", "q4", "ink", "ink12_ot", "ink24"):
        assert _env(plans[key], NUCLEUS) == "1", key
    for key in ("g16_rocm", "g_cpu", "ink_cpu", "g12_stock", "ink_cpu_stock"):
        assert _env(plans[key], NUCLEUS) is None, key


def test_kept_buffer_plans_reach_qwen35_9b_only(plans):
    assert _env(plans["q35_8"], ALLOC_PLANS) == "1"
    for key in set(plans) - {"q35_8"}:
        assert _env(plans[key], ALLOC_PLANS) is None, key


def test_route4_reaches_gemma_q4k_experts_on_the_cpu_only(plans):
    for key in ("g_cpu", "g12_ot"):
        assert _env(plans[key], ROUTE4) == "1", key
    for key in ("g12", "g24", "g16_rocm", "q4", "ink_cpu", "ink12_ot", "g12_stock"):
        assert _env(plans[key], ROUTE4) is None, key


def test_prompt_switches_reach_measured_launches_that_keep_256_mib_free(plans):
    assert H.flag(plans["q4"]["argv"], "--ubatch-size") == "2048"
    assert H.flag(plans["q4"]["argv"], "--load-mode") == "none"
    for key in CELLS:
        floor, graphs = (int(_env(plans[key], name) or 0) for name in (FREE_FLOOR, GRAPH_RESERVE))
        roomy = floor >= 288 and graphs >= 224
        measured = key == "q4" or (key in ("q4_16", "q4_16_nomark") and roomy)
        want = "1" if measured else None
        assert _env(plans[key], CHAIN) == _env(plans[key], EXPERTS_AT) == want, key
        if key == "q4" or not measured:
            assert _env(plans[key], CHAIN_LAYER) is _env(plans[key], UPMIX) is None, key


def test_nemochonk_spilled_launch_gets_pair_pack_and_mix(plans):
    env = plans["nc16"].get("env_added") or {}
    assert plans["nc16"].get("argv") and "--moe-cache-mib" in plans["nc16"]["argv"]
    assert env.get("GGML_ALLOC_NEMO_PAIR") == "1" and env.get("LLAMA_NEMOCHONK_LM_MIX") == "1"
    for key in ("g12", "g24", "q4", "ink", "g_cpu"):
        row = plans[key].get("env_added") or {}
        assert "GGML_ALLOC_NEMO_PAIR" not in row and "LLAMA_NEMOCHONK_LM_MIX" not in row, key
        assert "LLAMA_Q35_ORDER" not in row, key


def test_tail_merge_reaches_measured_single_gpu_cuda_and_rocm_qwen4_launches_only(plans):
    for key in ("nc16", "g12", "q4", "ink", "q4_rocm16", "q4_rocm16_nomark"):
        assert _env(plans[key], TAIL) == "1", key
    for key in ("g16_rocm", "g16_rocm_hip", "g_cpu", "ink_cpu", "g12_stock", "ink_cpu_stock"):
        assert _env(plans[key], TAIL) is None, key


def test_hip_prompt_down_dma_reaches_spilled_rocm_qwen4_launches_only(plans):
    for key in ("q4_rocm16", "q4_rocm16_nomark"):
        assert "--moe-cache-mib" in plans[key]["argv"], key
        assert _env(plans[key], HIP_DOWN_DMA) == "1", key
    for key in (
        "g16_rocm",
        "g16_rocm_hip",
        "q4_16",
        "q4",
        "g12",
        "ink12",
        "nc16",
        "g_cpu",
        "ink_cpu",
        "g12_stock",
    ):
        assert _env(plans[key], HIP_DOWN_DMA) is None, key


def test_hip_prompt_down_dma_skips_iq3_experts(plans):
    assert _env(plans["q4_rdna4"], HIP_DOWN_DMA) == "1"
    for key in ("q4_rdna4", "iq3_rdna4"):
        assert "--moe-cache-mib" in plans[key]["argv"], key
    assert _env(plans["iq3_rdna4"], HIP_DOWN_DMA) is None


def test_hip_mmvq_dense_reaches_mtp_launches_on_gfx1201_only(plans):
    for key in ("q4_rdna4", "q4_rocm16", "g16_rocm", "g16_rocm_hip"):
        argv = plans[key]["argv"]
        assert argv[argv.index("--spec-type") + 1] == "draft-mtp"
        assert _env(plans[key], HIP_MULTI) == "1", key
        assert _env(plans[key], HIP_UNROLL) == "8", key
    for key in ("g16_rocm_hip_stock", "q4", "q4_16", "g12", "g_cpu", "g12_stock"):
        assert _env(plans[key], HIP_MULTI) is None, key
        assert _env(plans[key], HIP_UNROLL) is None, key


def test_early_resident_reaches_spilled_cuda_gemma4_launches_only(plans):
    for key in ("g12", "g16"):
        assert "--moe-cache-mib" in plans[key]["argv"], key
        assert _env(plans[key], EARLY_RES) == "1", key
    for key in (
        "g12_ot",
        "g24",
        "g16_rocm",
        "g16_rocm_hip",
        "q4_16",
        "q4",
        "ink12",
        "ink",
        "nc16",
        "g_cpu",
        "g12_stock",
    ):
        assert _env(plans[key], EARLY_RES) is None, key


def test_draw_and_prompt_memory_rows_reach_the_cuda_launches_they_help(plans):
    want = {
        **{k: {BSUM: "1"} for k in ("ink", "ink12", "ink12_ot", "ink16", "ink24")},
        **{k: {HOST_FAST: "1"} for k in ("g16", "g16_no_keep")},
        **{k: {FREE_FLOOR: "192"} for k in ("q4_16", "q4_16_nomark")},
        "q38_16": {HEADROOM: "128"},
    }
    for key, cell in CELLS.items():
        names = (BSUM, FREE_FLOOR, HEADROOM) + (() if cell.startswith("rocm") else (HOST_FAST,))
        got = {n: _env(plans[key], n) for n in names if _env(plans[key], n) is not None}
        assert got == want.get(key, {}), key


def test_cpu_fa_tiles_and_pack_k8_reach_cpu_only_gemma4_launches_only(plans):
    assert _env(plans["g_cpu"], FA_TILES) == "1"
    assert _env(plans["g_cpu"], FA_PACK8) == "1"
    assert _env(plans["g_cpu"], "GGML_CPU_FA_DECODE_ROWS") == "1"
    assert _env(plans["g_cpu"], "GGML_CPU_FA_V4") == "1"
    assert _env(plans["g_cpu"], "GGML_CPU_REPACK_Q51") == "1"
    # 16 GB: the packed experts would not be pageable
    assert _env(plans["g_cpu16"], "GGML_CPU_FA_DECODE_ROWS") == "1"
    assert _env(plans["g_cpu16"], "GGML_CPU_REPACK_Q51") is None
    for key in (
        "g12",
        "g12_ot",
        "g24",
        "g16_rocm",
        "q4",
        "ink_cpu",
        "ink_cpu_stock",
        "g12_stock",
    ):
        assert _env(plans[key], FA_TILES) is None, key
        assert _env(plans[key], FA_PACK8) is None, key
        assert _env(plans[key], "GGML_CPU_FA_DECODE_ROWS") is None, key
        assert _env(plans[key], "GGML_CPU_FA_V4") is None, key
        assert _env(plans[key], "GGML_CPU_REPACK_Q51") is None, key


def test_cpu_q8_three_reaches_cpu_only_qwen4_launches_only(plans):
    assert _env(plans["q4_cpu"], "GGML_CPU_Q8_THREE") == "1"
    for key in ("q4", "q4_16", "q4_rocm16", "g_cpu", "g_cpu16", "ink_cpu", "g12_ot"):
        assert _env(plans[key], "GGML_CPU_Q8_THREE") is None, key


def test_text_only_retry_carries_the_logits_guard_too(tmp_path):
    retry = {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"}
    row = H.plan_variants(tmp_path, [([CELLS["g12"]], {}, retry)])[0][CELLS["g12"]][0]
    assert row["retry_via_start"]
    for env in (row["env_added"], row["retry_env_added"]):
        assert (env[f"{KV_LEND}_KEEP"], env[LOGITS_PRESERVE]) == ("2", "0")


def test_kv_lend_reaches_only_the_launches_that_earn_it_back(plans):
    lending = ("g12", "g12_no_keep", "g16", "ink16", "nc24", "q4_rocm16", "q4_rdna4")
    for key in lending:
        keeps = key in ("g12", "g16")
        assert "--moe-cache-mib" in plans[key]["argv"], key
        assert _env(plans[key], KV_LEND) == ("8192" if keeps else "20480"), key
        assert _env(plans[key], SHARE) == "0", key
        kept = [_env(plans[key], name) for name in KV_LEND_KEEPS]
        assert kept == (["2", "1", "1", "8192"] if keeps else [None] * 4), key
    # CUDA, Inkling 2 on 12 GB, Gemma 4 on ROCm, CPU and stock builds.
    for key in CELLS:
        if key not in lending:
            assert _env(plans[key], KV_LEND) is None, key
        assert _env(plans[key], KV_LEND_CARRY) is None, key
    # Lending changes the environment alone.
    for lend, plain in (
        ("g12", "g12_nomark"),
        ("g16", "g16_no_keep"),
        ("nc24", "nc24_nomark"),
        ("q4_rocm16", "q4_rocm16_nomark"),
    ):
        argv = [
            [
                a
                for a in plans[k]["argv"][1:]
                if "api-key" not in a and "/" not in a and not a.isdigit()
            ]
            for k in (lend, plain)
        ]
        assert argv[0] == argv[1], lend


def test_hip_mmvq_wide_reaches_qwen38_27b_on_the_r9700_only(plans):
    assert "--spec-type" in plans["q38_r9700"]["argv"]
    for key in CELLS:
        assert _env(plans[key], HIP_WIDE) == ("1" if key == "q38_r9700" else None), key
    assert _env(plans["q38_r9700"], HIP_MULTI) == "1"
    assert _env(plans["q38_rocm24"], HIP_MULTI) is None


def test_rocm_16gb_gemma_keeps_sharing_compute_buffers(plans):
    share = "LLAMA_SHARE_COMPUTE_BUFFERS"
    # Lending would turn the sharing off, and Gemma 4 does not lend on ROCm.
    assert _env(plans["g16_rocm_hip_stock"], share) == "1"
    assert _env(plans["g16_rocm_hip_stock"], KV_LEND) is None
    assert _env(plans["g16_rocm_hip"], share) == "1"
    assert _env(plans["g16_rocm_hip"], KV_LEND) is None
    stock = {k: v for k, v in plans["g16_rocm_hip_stock"]["env_added"].items() if k != share}
    opted = {
        k: v
        for k, v in plans["g16_rocm_hip"]["env_added"].items()
        if k
        not in PINS
        + (
            NUCLEUS,
            ROUTE4,
            TAIL,
            KV_LEND,
            KV_LEND_CARRY,
            HIP_MULTI,
            HIP_UNROLL,
            share,
            PICTURES,
        )
    }
    assert opted == stock
    assert _env(plans["g16_rocm_hip"], PICTURES) == "1"
    plain = {**plans["g16_rocm_hip"], "env_added": {}}
    assert H.summary(plain) == H.summary({**plans["g16_rocm_hip_stock"], "env_added": {}})


def test_strix_halo_prompt_switches_reach_the_launch(plans):
    f16, situ = "GGML_HIP_MMQ_F16_WMMA", "GGML_VK_SITU"
    got = {}
    for name, row in plans.items():
        assert row.get("argv"), row.get("error")
        env = row.get("env_added") or {}
        got[name] = {k for k in (f16, situ) if env.get(k) == "1"}
    assert {k: v for k, v in got.items() if v} == {
        "g_strix": {f16},
        "g_strix_chat": {f16},
        "ink_strix": {situ},
        "ink_strix_win": {situ},
    }


@pytest.fixture(scope = "module")
def rtx50_plans(tmp_path_factory):
    H.needs_fork()
    card = {"pin_oi_lib": True, "total_mib": 32607, "wsl": True}
    profiles = {
        "at_limit": {**card, "free_mib": 31760},
        "empty": {**card, "free_mib": 32128},
        "empty_linux": {**card, "free_mib": 32128, "wsl": False},
        "user_ctx": {**card, "free_mib": 32128, "ctx": 218368},
        "text": {**card, "free_mib": 32128, "disable_vision": True},
        "text_linux": {**card, "free_mib": 32128, "disable_vision": True, "wsl": False},
        "cpu_encoder": {**card, "free_mib": 32128, "env": {"LLAMA_ARG_MMPROJ_OFFLOAD": "0"}},
        "second_card": {
            **card,
            "free_mib": 32128,
            "pin_oi_lib": False,
            "lib_names": ["LLAMA_SHARE_ENCODER_BUFFERS"],
            "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
            "second_gpu": "NVIDIA GeForce RTX 3060|12288|11900|8.6",
        },
    }
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl|v32|g4|r64|"
    (got,) = H.plan_variants(
        tmp_path_factory.mktemp("rtx50"), [([cell + n for n in profiles], {})], profiles
    )
    return {n: got[cell + n] for n in profiles}


def test_qwen4_whole_on_rtx50_in_wsl2_shares_the_picture_buffer(rtx50_plans):
    name = "LLAMA_SHARE_ENCODER_BUFFERS"
    on = {n for n, (row, *_) in rtx50_plans.items() if _env(row, name) == "1"}
    assert on == {"at_limit", "empty", "second_card"}


def test_qwen4_whole_on_rtx50_in_wsl2_limits_only_an_automatic_context(rtx50_plans):
    ctx = {n: int(H.flag(argv, "-c")) for n, (_row, _text, argv) in rtx50_plans.items()}
    assert ctx["empty"] == ctx["at_limit"] == ctx["second_card"] < ctx["empty_linux"]
    assert ctx["user_ctx"] == 218368
    assert ctx["text"] == ctx["text_linux"]
