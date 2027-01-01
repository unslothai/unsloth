# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest
from core.inference import llama_cpp as lc

pytestmark = pytest.mark.xdist_group("inkling_idle_chats_windows")

RTX_5090 = ("NVIDIA GeForce RTX 5090", "12.0", 32_607)
RTX_4090 = ("NVIDIA GeForce RTX 4090", "8.9", 24_564)
CASES = {
    # name: system, card, MiB free, more settings, LLAMA_KV_RANGE
    "free": ("win", RTX_5090, 31_000, {}, True),
    "timed": ("win", RTX_5090, 27_000, {}, True),
    "edge": ("win", RTX_5090, 25_601, {}, True),
    "24gb_free": ("win", RTX_5090, 25_600, {}, True),
    "one_chat": ("win", RTX_5090, 27_000, {"n_parallel": 1}, False),
    "linux": ("linux", RTX_5090, 27_000, {}, False),
    "rtx_4090": ("win", RTX_4090, 23_500, {}, False),
}


def test_a_reply_skips_idle_chats_on_a_partly_used_rtx_5090(tmp_path):
    H.needs_fork()
    profiles, cells = {}, {}
    for name, (system, (gpu, sm, total), free, more, _) in CASES.items():
        profiles[name] = {
            "width": 16,
            **more,
            "cuda_card": (gpu, sm),
            "total_mib": total,
            "free_mib": free,
        }
        cells[name] = f"cuda-{system}|inkling2_mini_q4kxl_dspark|v32|g4|r64|{name}"
    (rows,) = H.plan_variants(
        tmp_path, [([*cells.values()], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles
    )
    got = {k: "LLAMA_KV_RANGE" in rows[cell][0]["env_added"] for k, cell in cells.items()}
    assert got == {k: case[-1] for k, case in CASES.items()}
    # The launch that attention was timed with (GGML_CUDA_SKIP_IDLE_CELLS).
    timed = {
        k: lc._inkling2_drafts_beside_idle_chats(rows[c][0]["argv"], {}) for k, c in cells.items()
    }
    assert timed["free"] and not timed["one_chat"]


def test_attention_skips_idle_chats_only_with_autos_kv_type(tmp_path):
    H.needs_fork()
    skip = "GGML_CUDA_SKIP_IDLE_CELLS"
    (gpu, sm, total), profiles = RTX_5090, {}
    more = {
        "auto": {},
        "picked": {"kv": "f16"},
        "typed": {"extra_args": ["--cache-type-k", "f16", "--cache-type-v", "f16"]},
        "quantized": {"kv": "q8_0"},
    }
    for name, values in more.items():
        card = {"cuda_card": (gpu, sm), "total_mib": total, "free_mib": 31_800, "width": 16}
        profiles[name] = {**card, **values, "lib_names": [skip]}
        profiles[name + "_old"] = {**card, **values}
    cells = {k: f"cuda-win|inkling2_mini_q4kxl_dspark|v32|g4|r64|{k}" for k in profiles}
    (rows,) = H.plan_variants(
        tmp_path, [([*cells.values()], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles
    )
    run = {k: rows[cell][0] for k, cell in cells.items()}

    def types(launch):
        return [
            v for f, v in zip(launch["argv"], launch["argv"][1:]) if f.startswith("--cache-type")
        ]

    assert run["auto"]["env_added"][skip] == "1"
    for name in ("picked", "typed", "quantized"):
        new, old = run[name], run[name + "_old"]
        assert new["env_added"] == old["env_added"] and types(new) == types(old), name
    assert types(run["picked"]) == ["f16", "f16"]
