# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

import _launch_plan_harness as H

pytestmark = pytest.mark.xdist_group("test_qwen4_16gb_slow_link")
LENT = {
    "LLAMA_KV_LEND": "8192",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
    "LLAMA_KV_LEND_REPLY_ROOM": "1024",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
    "LLAMA_MOE_PROMPT_CHAIN": "1",
    "LLAMA_MOE_EXPERTS_AT": "1",
}
KEPT = {
    "LLAMA_MOE_CPU_MISS": "1",
    "LLAMA_MOE_CPU_POOL_PROMOTE": "4",
    "LLAMA_PROMPT_ONE_PASS_MIN": "auto",
    "LLAMA_SERVER_CKPT_INCALL": "1",
    "LLAMA_MOE_PROMPT_LEND": "1",
    "LLAMA_MOE_LAYER_MAJOR_BATCH": "12288",
    "LLAMA_BATCH_CUTS_BALANCE": "0",
    "LLAMA_MOE_PROMPT_LEND_FLOOR_MIB": "480",
    "LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "288",
    "GGML_CUDA_GRAPH_RESERVE_MIB": "224",
}


def _card(
    name = "5060 Ti",
    width = 8,
    free = 15_800,
    **more,
):
    return dict(
        cuda_card = (f"NVIDIA GeForce RTX {name}", "8.9" if name.startswith("40") else "12.0"),
        width = width,
        free_mib = free,
        cpus = 32,
        phys = 16,
        **more,
    )


LENDS = {
    "pcie3_x8": (3, _card()),
    "pcie4_x4": (4, _card(width = 4)),
    "rtx5080": (3, _card("5080")),
    "eight_cores": (3, _card() | {"cpus": 16, "phys": 8}),
    "no_vision": (3, _card(disable_vision = True)),
    "second_start": (3, _card(first_start_fails = True)),
    "panel_as_auto": (
        3,
        _card(ctx = 65_536, n_parallel = 2, n_ubatch = 1024, kv = "f16", depth = 2),
    ),
    "typed_as_auto": (3, _card(extra_args = ["-c", "65536"])),
}
STAYS = {
    "rtx4060ti": (3, _card("4060 Ti")),
    "six_cores": (3, _card() | {"cpus": 12, "phys": 6}),
    "wsl": (3, _card(wsl = True)),
    "desktop": (3, _card(free = 15_000)),
    "one_chat": (3, _card(n_parallel = 1)),
    "four_chats": (3, _card(extra_args = ["-np", "4"])),
    "typed_target": (3, _card(extra_args = ["--fit-target", "608"])),
    "typed_cache": (3, _card(extra_args = ["--moe-cache-mib", "4096"])),
    "three_drafts": (3, _card(extra_args = ["--spec-draft-n-max", "3"])),
    "eight_bits": (
        3,
        _card(extra_args = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]),
    ),
    "no_lending": (3, _card(env = {"UNSLOTH_KV_LEND": "0"})),
    "off": (3, _card(env = {"UNSLOTH_QWEN4_16GB_LEND": "off"})),
    "no_one_pass": (3, _card(env = {"UNSLOTH_MOE_PROMPT_ONE_PASS": "0"})),
    "no_misses": (3, _card(env = {"UNSLOTH_MOE_CPU_MISS": "0"})),
    "limit_by_hand": (3, _card(env = {"LLAMA_MOE_CPU_LIMIT": "2"})),
    "typed_threads": (3, _card(extra_args = ["--threads", "14"])),
    "typed_pictures": (3, _card(extra_args = ["--image-max-tokens", "2048"])),
    "typed_cache_ram": (3, _card(extra_args = ["--cache-ram", "4096"])),
    "panel_context": (3, _card(ctx = 32_768)),
    "panel_drafts": (3, _card(depth = 3)),
    "panel_four_chats": (3, _card(n_parallel = 4)),
    "two_cards": (3, _card(second_gpu = "NVIDIA GeForce RTX 3060|12288|12020|8.6")),
    # Hand-set variables block lending, even at the launch's own values.
    **{
        f"env_{name}": (3, _card(env = {name: value}))
        for name, value in (
            *LENT.items(),
            *KEPT.items(),
            ("LLAMA_ARG_THREADS", "14"),
            ("LLAMA_ARG_CTX_SIZE", "65536"),
            ("LLAMA_ARG_N_PARALLEL", "2"),
            ("LLAMA_ARG_SPEC_TYPE", "none"),
            ("LLAMA_ARG_SPEC_DRAFT_N_MAX", "3"),
            ("LLAMA_ARG_CACHE_TYPE_K", "f16"),
            ("LLAMA_ARG_FIT_TARGET", "736"),
        )
    },
}

PROMOTE = "LLAMA_MOE_CPU_POOL_PROMOTE"
# The same launch, but the processor computes missing experts as before.
NO_WORKERS = {
    "eight_cores": LENDS["eight_cores"],
    "ten_cores": (3, _card() | {"cpus": 20, "phys": 10}),
    "workers_off": (3, _card(env = {"UNSLOTH_MOE_CPU_POOL": "off"})),
    # Workers set by hand stay as they are, and so does the launch around them.
    "pool_0": (3, _card(env = {"LLAMA_MOE_CPU_POOL": "0"})),
    "pool_1": (3, _card(env = {"LLAMA_MOE_CPU_POOL": "1"})),
    "pool_of_4": (3, _card(env = {"LLAMA_MOE_CPU_POOL_THREADS": "4"})),
    "pool_of_8": (3, _card(env = {"LLAMA_MOE_CPU_POOL_THREADS": "8"})),
}
LENDS |= NO_WORKERS
LENDS["threads_as_auto"] = (3, _card(extra_args = ["--threads", "16"]))


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cells = {**LENDS, **STAYS}
    ids = {
        name: f"cuda-linux|qwen4_35b_a3b_q4kxl|v16|g{gen}|r64|slow_{name}"
        for name, (gen, _profile) in cells.items()
    }
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("slow16"),
        [(list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        {f"slow_{name}": profile for name, (_gen, profile) in cells.items()},
    )
    return {name: (rows[cell][0]["env_added"], rows[cell][2]) for name, cell in ids.items()}


@pytest.mark.parametrize("name", LENDS)
def test_the_drafter_and_lent_chat_memory_behind_a_slow_link(plans, name):
    env, argv = plans[name]
    for key, value in {**LENT, **KEPT}.items():
        assert env.get(key) == value, key
    workers = {"LLAMA_MOE_CPU_POOL": "1", "LLAMA_MOE_CPU_POOL_THREADS": "8"}
    if name in NO_WORKERS:
        by_hand = NO_WORKERS[name][1].get("env", {})
        workers = {k: by_hand[k] for k in workers if k in by_hand}
    assert {
        k: v for k, v in env.items() if k.startswith("LLAMA_MOE_CPU_POOL") and k != PROMOTE
    } == (workers)
    assert "LLAMA_MOE_CPU_LIMIT" not in env
    for flag, value in (
        ("--fit-target", "736"),
        ("--moe-cache-mib", "16384"),
        ("-c", "65536"),
        ("--ubatch-size", "1024"),
        ("--spec-type", "draft-mtp"),
        ("--spec-draft-n-max", "2"),
    ):
        assert H.flag(argv, flag) == value, flag
    assert "--cpu-moe" in argv and "-ot" in argv


@pytest.mark.parametrize("name", STAYS)
def test_launches_that_were_not_timed_stay(plans, name):
    env, argv = plans[name]
    assert "--cpu-moe" not in argv and "-ot" not in argv
    assert "LLAMA_MOE_CPU_POOL" not in env
    assert name.endswith("REPLY_ROOM") or "LLAMA_KV_LEND_REPLY_ROOM" not in env
    if name == "typed_target":
        assert H.flag(argv, "--fit-target") == "608"
        assert env["LLAMA_MOE_LAYER_MAJOR_POOL_MIB"] == "288"
