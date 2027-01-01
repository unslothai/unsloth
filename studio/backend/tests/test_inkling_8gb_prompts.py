# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.xdist_group("inkling_8gb_prompts"),
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
]

RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
Q3 = "inkling2_mini_q3kxl|v08|g4|r64"
GROUPS = {
    "LLAMA_MOE_LAYER_MAJOR_LOOP": "1",
    "LLAMA_SERVER_CKPT_INCALL": "1",
    "LLAMA_MOE_PROMPT_LEND": "1",
    "LLAMA_MOE_LAYER_MAJOR_BATCH": "4096",
    "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB": "320",
    "LLAMA_BATCH_CUTS_BALANCE": "0",
}


def _card(
    name = "NVIDIA GeForce RTX 4060",
    cc = "8.9",
    free = 7756,
    **more,
):
    return {"cuda_card": (name, cc), "width": 8, "total_mib": 8188, "free_mib": free, **more}


def _rtx3070(**more):
    return _card("NVIDIA GeForce RTX 3070", "8.6", 7500, width = 16, **more)


SAME = {
    "other_card": ("cuda-linux|" + Q3, _card("NVIDIA GeForce RTX 4060 Laptop GPU")),
    "slow_link": ("cuda-linux|" + Q3, _card(width = 4)),
    "desktop": ("cuda-linux|" + Q3, _card(free = 7300)),
    "windows": ("cuda-win|" + Q3, _card()),
    "other_quant": ("cuda-linux|inkling2_mini_q4kxl|v08|g4|r64", _card()),
    "typed_ctx": ("cuda-linux|" + Q3, _card(ctx = 32768)),
    "picked_kv": ("cuda-linux|" + Q3, _card(kv = "q8_0")),
    "typed_ubatch": ("cuda-linux|" + Q3, _card(extra_args = ["--ubatch-size", "512"])),
    "typed_ubatch_1024": ("cuda-linux|" + Q3, _card(extra_args = ["-ub", "1024"])),
    "typed_ubatch_2048": ("cuda-linux|" + Q3, _card(extra_args = ["-ub", "2048"])),
    "typed_batch": ("cuda-linux|" + Q3, _card(extra_args = ["-b", "4096"])),
    "typed_kv": ("cuda-linux|" + Q3, _card(extra_args = ["--cache-type-k", "q8_0"])),
    "after_a_crash": ("cuda-linux|" + Q3, _card(oom_headroom_mib = 1024)),
    "lends_nothing": ("cuda-linux|" + Q3, _card(env = {"LLAMA_KV_LEND": "0"})),
    "shares_buffers": ("cuda-linux|" + Q3, _card(env = {"LLAMA_SHARE_COMPUTE_BUFFERS": "1"})),
    "build_without_lending": ("cuda-linux|" + Q3, _card(lib_without = ["LLAMA_KV_LEND"])),
    # Set in the settings panel, which compares the launch with Auto's.
    "set_ctx": ("cuda-linux|" + Q3, _card(ctx = 65536)),
    "set_ctx_3070": ("cuda-linux|" + Q3, _rtx3070(ctx = 32768)),
    "set_ctx_3070_long": ("cuda-linux|" + Q3, _rtx3070(ctx = 65536)),
    "set_ubatch_2048": ("cuda-linux|" + Q3, _card(n_ubatch = 2048)),
    "set_ubatch_512": ("cuda-linux|" + Q3, _rtx3070(n_ubatch = 512)),
    "set_batch": ("cuda-linux|" + Q3, _card(n_batch = 2048)),
    "set_mmap": ("cuda-linux|" + Q3, _card(load_mode = "mmap")),
    "set_mlock": ("cuda-linux|" + Q3, _rtx3070(load_mode = "mlock")),
    "two_chats": ("cuda-linux|" + Q3, _card(n_parallel = 2)),
}


FASTER = {
    "rtx_4060": _card(),
    "least_free": _card(free = 7480),
    "no_projector": _card(disable_vision = True),
    "rtx_3070": _card("NVIDIA GeForce RTX 3070", "8.6", width = 16),
    "rtx_5060": _card("NVIDIA GeForce RTX 5060", "12.0"),
}


OOM = "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer: out of memory"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    profiles = {"ink8_" + k: p for k, (_c, p) in SAME.items()}
    profiles |= {"ink8_" + k: p for k, p in FASTER.items()}
    cells = {k: f"{c}|ink8_{k}" for k, (c, _p) in SAME.items()}
    cells |= {k: f"cuda-linux|{Q3}|ink8_{k}" for k in FASTER}
    profiles["ink8_failed"] = _card(first_start_prints = OOM)
    cells["failed"] = f"cuda-linux|{Q3}|ink8_failed"
    variants = [
        (list(cells.values()), env, RELEASE)
        for env in (
            {},
            {"UNSLOTH_INKLING_8GB_UBATCH": "0"},
            {"UNSLOTH_INKLING_8GB_PROMPT_GROUPS": "0"},
        )
    ]
    runs = H.plan_variants(tmp_path_factory.mktemp("ink8"), variants, profiles = profiles)
    return [{k: run[c][0] for k, c in cells.items()} for run in runs]


def _num(row, name):
    value = H.flag(row["argv"], name)
    return None if value is None else int(value)


@pytest.mark.parametrize("name", FASTER)
def test_an_8gb_card_reads_prompts_in_groups_of_two_steps(plans, name):
    now, old, no_groups = (p[name] for p in plans)
    assert _num(old, "--ubatch-size") is None and _num(old, "--fit-target") == 640
    for row in (now, no_groups):
        assert _num(row, "--ubatch-size") == 2048 and _num(row, "--fit-target") == 672
        assert H.flag(row["argv"], "--moe-cache-mib") == "auto"
        assert _num(row, "--parallel") == 1 and _num(row, "-c") > _num(old, "-c")
        assert row["env_added"]["LLAMA_KV_LEND"] == "8192"
    assert GROUPS.items() <= now["env_added"].items()
    assert not set(GROUPS) & (set(no_groups["env_added"]) | set(old["env_added"]))


@pytest.mark.parametrize("name", SAME)
def test_every_other_launch_stays(plans, name):
    now, old, _ = (p[name] for p in plans)
    assert now["error"] is None
    assert H.summary(now) == H.summary(old) and now["env_added"] == old["env_added"]
    assert "LLAMA_MOE_LAYER_MAJOR_LOOP" not in now["env_added"]


def test_after_a_failed_start_the_launch_is_the_former_one(plans):
    now, old, _ = plans
    failed = now["failed"]
    assert H.flag(failed["first_argv"], "--ubatch-size") == "2048"
    assert H.summary(failed) == H.summary(old["rtx_4060"])
    assert "LLAMA_MOE_LAYER_MAJOR_LOOP" not in failed["env_added"]
    # Without the larger steps nothing new happens after a failed start.
    assert H.flag(old["failed"]["argv"], "--moe-cache-mib") in (None, "0")
