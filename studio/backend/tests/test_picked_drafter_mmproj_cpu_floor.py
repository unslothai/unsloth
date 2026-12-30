# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys

import _launch_plan_harness as H
import pytest

linux = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
_SWITCH = "UNSLOTH_PICKED_DRAFTER_MMPROJ_CPU"


def _ctx_kv_cpu(plan):
    argv = plan[2]
    return (
        int(H.flag(argv, "-c") or 0),
        H.flag(argv, "--cache-type-k") or "f16",
        "--no-mmproj-offload" in argv,
    )


@linux
def test_picked_dflash_without_small_mmproj_sibling_pins_bf16_projector_like_auto(tmp_path):
    hide_small = (
        "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
        "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    )
    profiles = {
        "picked_bf16": {"spec": "dflash", "hide": hide_small},
        "picked_user_bf16": {
            "spec": "dflash",
            "extra_args": ("--mmproj", "{dir}/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"),
        },
        "picked_with_small": {"spec": "dflash"},
    }
    ids = [
        "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|picked_bf16",
        "rocm-linux|muse_glimmer_q4kxl|v24|g4|r64|picked_bf16",
        "vulkan-linux|muse_glimmer_q4kxl|v24|g4|r64|picked_bf16",
        "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|picked_user_bf16",
        "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|picked_with_small",
    ]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path / "plans",
        [(ids, {_SWITCH: "0"}, release), (ids, {}, release)],
        profiles,
    )

    for g in ("cuda-linux", "rocm-linux", "vulkan-linux"):
        pick_cid = f"{g}|muse_glimmer_q4kxl|v24|g4|r64|picked_bf16"
        off_ctx, off_kv, off_cpu = _ctx_kv_cpu(off[pick_cid])
        on_ctx, on_kv, on_cpu = _ctx_kv_cpu(on[pick_cid])
        assert off_cpu is False and off_kv == "q8_0" and off_ctx <= 43_008
        assert on_cpu is True and on_kv == "f16" and on_ctx >= 367_872

    user_cid = "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|picked_user_bf16"
    assert _ctx_kv_cpu(off[user_cid]) == (38_912, "q8_0", False)
    assert _ctx_kv_cpu(on[user_cid])[1:] == ("f16", True)
    assert _ctx_kv_cpu(on[user_cid])[0] >= 367_872

    small_cid = "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|picked_with_small"
    assert on[small_cid][2] == off[small_cid][2]
    assert "--no-mmproj-offload" not in on[small_cid][2]


@linux
def test_projector_stays_on_the_gpu_when_the_cpu_would_not_double_the_context(tmp_path):
    hide = ("*mmproj*Q8_0.gguf", "*mmproj*Q4_K_M.gguf")
    profiles = {
        "mtp": {"spec": "mtp", "n_parallel": 4, "hide": hide},
        "mtp_2100": {"spec": "mtp", "n_parallel": 4, "vram_used_mib": 2100, "hide": hide},
        "mtp_2800": {"spec": "mtp", "n_parallel": 4, "vram_used_mib": 2800, "hide": hide},
        "dflash_2100": {"spec": "dflash", "n_parallel": 4, "vram_used_mib": 2100, "hide": hide},
        "small_21000": {"spec": "dflash", "total_mib": 24564, "free_mib": 21000},
        "small_21500": {"spec": "dflash", "total_mib": 24564, "free_mib": 21500},
    }
    ids = [
        "cuda-linux|gemma4_12b_q4kxl|v12|g4|r64|mtp",
        "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|mtp_2100",
        "cuda-linux|qwen36_35b_a3b_mtp_q4kxl|v32|g4|r64|mtp_2800",
        "cuda-linux|qwen38_27b_q4kxl|v24|g4|r64|dflash_2100",
        "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|small_21000",
        "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|small_21500",
    ]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path / "plans",
        [(ids, {_SWITCH: "0"}, release), (ids, {}, release)],
        profiles,
    )
    for cid in ids:
        assert _ctx_kv_cpu(on[cid]) == _ctx_kv_cpu(off[cid])
        assert "--no-mmproj-offload" not in on[cid][2]
