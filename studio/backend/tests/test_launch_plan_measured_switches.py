# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

STRIX = {
    "card": "AMD Radeon(TM) 8060S Graphics",
    "total_mib": 100575,
    "free_mib": 100418,
    "ram_mib": 130000,
    "avail_mib": 115836,
    "rocm_torch": "gfx1151",
    "apu_pool_mib": (100418, 100575),
}
Q8_LIB = {"prompt_kernel_lib": True, "q8_group_lib": True}
RX9060 = {"card": "AMD Radeon RX 9060 XT", "rocm_torch": "gfx1200"}
PROFILES = {
    "strix": STRIX,
    "strix_torch": {**STRIX, "large_apu": True},
    "strix_two": {**STRIX, "n_parallel": 2},
    "strix_64": {
        **STRIX,
        "total_mib": 48000,
        "free_mib": 47843,
        "ram_mib": 64200,
        "avail_mib": 57000,
        "apu_pool_mib": (47843, 48000),
    },
    "auto": H.PROFILES["auto"],
    "two": {**H.PROFILES["auto"], "n_parallel": 2},
    "four": {**H.PROFILES["auto"], "n_parallel": 4},
    "rx9060": RX9060,
    "rx9060_q8": {**RX9060, **Q8_LIB},
    "rx9060_old": {**RX9060, "prompt_kernel_lib": True},
    "rx9070_q8": {"card": "AMD Radeon RX 9070 XT", "rocm_torch": "gfx1201", **Q8_LIB},
    "rx7800_q8": {"card": "AMD Radeon RX 7800 XT", "rocm_torch": "gfx1101", **Q8_LIB},
    "r9700": {"rocm_torch": "gfx1201"},
    "r9700_two": {"rocm_torch": "gfx1201", "n_parallel": 2},
}
INKLING = "rocm-linux|inkling2_mini_q4kxl|v16|g4|r64|rx9060"
SKIP = {"GGML_HIP_FA_STEP_SKIP": "1"}
Q8_GROUP = {
    "GGML_HIP_FA_256_Q8": "1",
    "GGML_HIP_FA_256_GROUP": "1",
    "LLAMA_QSA_COMPACT_INDEXER": "1",
    "LLAMA_QSA_BIT_MASK": "1",
}
ADDED = {
    "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r32|rx9060_q8": Q8_GROUP,
    "rocm-linux|qwen4_35b_a3b_iq3xxs|v16|g4|r24|rx9060_q8": Q8_GROUP,
    "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|rx9070_q8": Q8_GROUP,
    INKLING: {"LLAMA_MOE_BORROW_VISITS": "1"},
    "rocm-linux|inkling2_mini_q4kxl_dspark|v32|g4|r64|r9700_two": SKIP,
    "rocm-linux|inkling2_mini_q4kxl_dspark|v32|g4|r64|r9700": SKIP,
    "rocm-linux|inkling2_mini_q4kxl|v32|g4|r64|r9700": SKIP,
    "rocm-linux|inkling2_mini_q4kxl_dspark|v100|g4|r128|strix": SKIP,
    "rocm-linux|inkling2_mini_q4kxl_dspark|v100|g4|r128|strix_torch": SKIP,
    "rocm-linux|inkling2_mini_q4kxl|v100|g4|r128|strix": SKIP,
    "rocm-linux|inkling2_mini_q4kxl|v100|g4|r128|strix_torch": SKIP,
    "rocm-linux|inkling2_mini_iq2xxs|v100|g4|r128|strix": SKIP,
    "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|two": {"LLAMA_KV_ROW_PACK": "1"},
    "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|four": {"LLAMA_KV_ROW_PACK": "1"},
    "rocm-linux|gemma4_26b_a4b_q4kxl|v32|g4|r64|r9700": {
        "GGML_ALLOC_PLANS": "1",
        "GGML_ALLOC_PLANS_COMPACT": "64",
    },
}
OTHERS = [
    "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r16|rx9060_q8",
    "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r24|rx9060_q8",
    "rocm-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|rx9070_q8",
    "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|rx7800_q8",
    "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r32|rx9060_old",
    "rocm-win|qwen4_35b_a3b_q4kxl|v16|g4|r32|rx9060_q8",
    "rocm-linux|inkling2_mini_q4kxl|v100|g4|r128|strix_two",
    "rocm-linux|inkling2_mini_q4kxl_dspark|v48|g4|r64|strix_64",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|auto",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v32|g4|r64|auto",
    "cuda-win|gemma4_26b_a4b_q4kxl|v24|g4|r64|two",
    "rocm-linux|inkling2_mini_q4kxl|v32|g4|r64|r9700_two",
    "rocm-linux|inkling2_mini_q4kxl|v16|g4|r32|rx9060",
    "rocm-linux|inkling2_mini_q4kxl|v32|g4|r64|rx9060",
    "rocm-win|inkling2_mini_q4kxl|v16|g4|r64|rx9060",
    "cuda-linux|inkling2_mini_q4kxl|v16|g4|r64|auto",
]


def test_only_the_timed_launches_get_the_switches(tmp_path):
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    cells = [*ADDED, *OTHERS]
    switches = {
        f"UNSLOTH_{name}": "off"
        for name in (
            "ALLOC_PLANS",
            "HIP_FA_256_Q8",
            "HIP_FA_STEP_SKIP",
            "KV_ROW_PACK",
            "MOE_BORROW_VISITS",
        )
    }
    on, off = H.plan_variants(
        tmp_path, [(cells, {}, release), (cells, switches, release)], profiles = PROFILES
    )
    for cell in cells:
        assert on[cell][2] == off[cell][2], cell
        assert on[cell][0]["env_added"] == {
            **off[cell][0]["env_added"],
            **ADDED.get(cell, {}),
        }, cell
