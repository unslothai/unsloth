# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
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
    "half_used_16gb": (
        "cuda-linux|" + Q3,
        _card("NVIDIA GeForce RTX 4060 Ti", total_mib = 16380),
    ),
    "second_card": (
        "cuda-linux|" + Q3,
        _card(second_gpu = "NVIDIA GeForce RTX 3060|12288|12020|8.6"),
    ),
    "wsl": ("cuda-linux|" + Q3, _card(wsl = True)),
    "vulkan": ("vulkan-linux|" + Q3, _card()),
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
    "after_a_crash_8100": ("cuda-linux|" + Q3, _card(free = 8100, oom_headroom_mib = 1024)),
    "lends_nothing": ("cuda-linux|" + Q3, _card(env = {"LLAMA_KV_LEND": "0"})),
    "shares_buffers": ("cuda-linux|" + Q3, _card(env = {"LLAMA_SHARE_COMPUTE_BUFFERS": "1"})),
    "build_without_lending": ("cuda-linux|" + Q3, _card(lib_without = ["LLAMA_KV_LEND"])),
    # Set in the settings panel, which compares the launch with Auto's.
    "set_ctx": ("cuda-linux|" + Q3, _card(ctx = 65536)),
    "set_ctx_3070": ("cuda-linux|" + Q3, _rtx3070(ctx = 32768)),
    "set_ctx_3070_long": ("cuda-linux|" + Q3, _rtx3070(ctx = 65536)),
    "set_ubatch_512": ("cuda-linux|" + Q3, _rtx3070(n_ubatch = 512)),
    "set_batch": ("cuda-linux|" + Q3, _card(n_batch = 2048)),
    "set_mmap": ("cuda-linux|" + Q3, _card(load_mode = "mmap")),
    "set_mlock": ("cuda-linux|" + Q3, _rtx3070(load_mode = "mlock")),
    "two_chats": ("cuda-linux|" + Q3, _card(n_parallel = 2)),
    "set_no_ram_reserve": ("cuda-linux|" + Q3, _card(no_ram_reserve = True)),
    "set_keep_resident": ("cuda-linux|" + Q3, _card(keep_resident = True)),
    "set_cache_ram": ("cuda-linux|" + Q3, _card(cache_ram = 4096)),
    **{
        f"set_drafter_{spec}": ("cuda-linux|" + Q3, _card(spec = spec))
        for spec in ("off", "mtp", "dflash")
    },
    **{
        "typed" + "_".join(args): ("cuda-linux|" + Q3, _card(extra_args = list(args)))
        for args in (
            ("-c", "32768"),
            ("-np", "2"),
            ("--fit-target", "1024"),
            ("-ngl", "20"),
            ("-np", "1"),
            ("-ctxcp", "8"),
            ("-t", "8"),
            ("--mlock",),
            ("--no-mmproj", "-c", "32768"),
            ("--cache-ram", "2048"),
            ("--spec-type", "none"),
        )
    },
    **{
        name: ("cuda-linux|" + Q3, _card(env = {name: value}))
        for name, value in (
            # Also the value that the launch itself sets.
            ("LLAMA_MOE_LAYER_MAJOR_LOOP", "1"),
            ("LLAMA_MOE_LAYER_MAJOR", "0"),
            ("LLAMA_MOE_LAYER_MAJOR_BATCH", "8192"),
            ("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB", "480"),
            ("LLAMA_MOE_PROMPT_LEND", "0"),
            ("LLAMA_SERVER_CKPT_INCALL", "0"),
            ("LLAMA_BATCH_CUTS_BALANCE", "1"),
            ("LLAMA_KV_LEND_KEEP", "1"),
            ("UNSLOTH_MOE_PROMPT_CHAIN", "off"),
            ("LLAMA_ARG_CTX_SIZE", "32768"),
            ("LLAMA_ARG_N_PARALLEL", "2"),
            ("LLAMA_ARG_CACHE_TYPE_K", "q8_0"),
            ("LLAMA_ARG_FIT_TARGET", "1024"),
            ("LLAMA_ARG_SPEC_TYPE", "none"),
            ("LLAMA_ARG_UBATCH", "2048"),
            ("LLAMA_ARG_CACHE_RAM", "4096"),
            ("LLAMA_ARG_CTX_CHECKPOINTS", "8"),
            ("LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "300"),
            ("GGML_CUDA_GRAPH_RESERVE_MIB", "512"),
            ("UNSLOTH_CPU_THREADS", "4"),
            ("UNSLOTH_VRAM_FRACTION", "0.94"),
        )
    },
}


FASTER = {
    "rtx_4060": _card(),
    "least_free": _card(free = 7480),
    "one_chat_set": _card(n_parallel = 1),
    "auto_ubatch_set": _card(n_ubatch = 2048),
    # The same context with and without pictures.
    "no_pictures": _card(disable_vision = True),
    "no_pictures_argument": _card(extra_args = ["--no-mmproj"]),
    "no_pictures_variable": _card(env = {"LLAMA_ARG_MMPROJ_AUTO": "0"}),
    "temperature": _card(extra_args = ["--temp", "0.5"]),
    "rtx_3070": _card("NVIDIA GeForce RTX 3070", "8.6", width = 16),
    "rtx_4060_ti": _card("NVIDIA GeForce RTX 4060 Ti"),
    "rtx_5060": _card("NVIDIA GeForce RTX 5060", "12.0"),
}


CRASHES = {
    "no_memory": "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer: out of memory",
    "no_projector": "clip: unknown projector type",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    profiles = {"ink8_" + k: p for k, (_c, p) in SAME.items()}
    profiles |= {"ink8_" + k: p for k, p in FASTER.items()}
    cells = {k: f"{c}|ink8_{k}" for k, (c, _p) in SAME.items()}
    cells |= {k: f"cuda-linux|{Q3}|ink8_{k}" for k in FASTER}
    for name, says in CRASHES.items():
        profiles["ink8_" + name] = _card(first_start_prints = says)
        cells[name] = f"cuda-linux|{Q3}|ink8_{name}"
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
    if name == "auto_ubatch_set":
        assert _num(old, "--ubatch-size") == 2048
    else:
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
    # A variable set by hand counts as added when it has the value of the launch.
    assert name == "LLAMA_MOE_LAYER_MAJOR_LOOP" or GROUPS.keys() - now["env_added"].keys()


@pytest.mark.parametrize("name", CRASHES)
def test_after_a_failed_start_comes_the_former_second_start(plans, name):
    now, old, _ = (p[name] for p in plans)
    assert H.flag(now["first_argv"], "--ubatch-size") == "2048"
    assert old["first_argv"] != old["argv"]
    assert H.summary(now) == H.summary(old) and now["env_added"] == old["env_added"]


# A new setting of a load fails this test: add it to _PLANNED_SETTINGS, or here if it plans nothing.
PLANS_NOTHING = """
    model_identifier gguf_path verified_gguf hf_repo hf_variant hf_token engram_precision audio_codec_path
    mmproj_path mtp_draft_path dspark_draft_path dflash_draft_path is_vision disable_vision
    gpu_ids gpu_ids_are_vulkan_ordinals gpu_layers preserve_multi_gpu_on_layer refuse_partial_gpu_fit cpu_fallback
    chat_template_override reasoning_budget reasoning_budget_message open_chat_tokens max_seq_length_auto_derived
    extra_args_inherited compare_mtp_draft force_reload
"""
BY_NAME = """
    n_ctx n_cpu_moe tensor_parallel gpu_memory_mode speculative_type n_parallel n_parallel_from_default extra_args
"""


def test_the_rule_for_settings_made_by_hand_knows_every_setting():
    from core.inference import llama_cpp
    names = {field.name for field in dataclasses.fields(llama_cpp.GgufLoadIntent)}
    assert names == {*llama_cpp._PLANNED_SETTINGS, *BY_NAME.split(), *PLANS_NOTHING.split()}
