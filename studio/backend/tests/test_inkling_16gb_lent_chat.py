# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Inkling 2 Mini UD-Q3_K_XL on a 16 GB RTX 50 beside a desktop: Auto's launch lends its unused chat memory, no other does."""

import os
import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.xdist_group("inkling_16gb_lent_chat"),
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
]

SWITCH = "UNSLOTH_KV_LEND"
LENT = {
    "LLAMA_KV_LEND": "40960",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "20480",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
}
# The Q3 file's own folder has no drafter: that of the Q4 cell lends it.
DSPARK = "unsloth__Inkling-2-Mini-GGUF__dspark/dspark-Inkling-2-Mini-Q8_0.gguf"
Q3 = "inkling2_mini_q3kxl|v16|g4|r64"
FILES = {"hide": ("mmproj-BF16.gguf",), "more_files": (DSPARK,)}


def _card(
    name = "NVIDIA GeForce RTX 5060 Ti",
    cc = "12.0",
    free = 14463,
    total = 16311,
    **more,
):
    return {"cuda_card": (name, cc), "total_mib": total, "free_mib": free, **FILES, **more}


LENDS = {
    "rtx_5060_ti": _card(),
    "rtx_5080": _card("NVIDIA GeForce RTX 5080", total = 16303),
    "least_free": _card(free = 14400),
    "most_free": _card(free = 14700),
    "no_pictures": _card(disable_vision = True),
    "no_pictures_argument": _card(extra_args = ["--no-mmproj"]),
    "temperature": _card(extra_args = ["--temp", "0.5"]),
    "two_chats_set": _card(n_parallel = 2),
}
STAYS = {
    "rtx_4080": _card("NVIDIA GeForce RTX 4080", "8.9", total = 16376),
    "rtx_a4000": _card("NVIDIA RTX A4000", "8.6", total = 16376),
    "laptop": _card("NVIDIA GeForce RTX 5090 Laptop GPU"),
    "half_used_24gb": _card("NVIDIA GeForce RTX 4090", "8.9", total = 24564),
    "second_card": _card(second_gpu = "NVIDIA GeForce RTX 3060|12288|12020|8.6"),
    "less_free": _card(free = 14000),
    "slow_link": _card(width = 4),
    "wsl": _card(wsl = True),
    "set_ctx": _card(ctx = 131072),
    "set_kv": _card(kv = "q8_0"),
    "set_batch": _card(n_batch = 2048),
    "set_ubatch": _card(n_ubatch = 1024),
    "set_load_mode": _card(load_mode = "none"),
    "set_chats": _card(n_parallel = 1),
    "set_drafter": _card(spec = "ngram-mod"),
    "set_cache_ram": _card(cache_ram = 2048),
    "set_no_ram_reserve": _card(no_ram_reserve = True),
    "after_a_memory_crash": _card(oom_headroom_mib = 1024),
    **{
        "typed" + "_".join(args): _card(extra_args = list(args))
        for args in (
            ("-c", "140000"),
            ("-np", "2"),
            ("-ub", "512"),
            ("-b", "4096"),
            ("-ctk", "q8_0"),
            ("-t", "8"),
            ("--fit-target", "672"),
            ("--cache-ram", "2048"),
            ("-ctxcp", "8"),
            ("-ngl", "20"),
            ("--mlock",),
        )
    },
    **{
        name: _card(env = {name: value})
        for name, value in (
            *LENT.items(),
            ("LLAMA_MOE_LAYER_MAJOR", "0"),
            ("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB", "480"),
            ("GGML_CUDA_GRAPH_RESERVE_MIB", "512"),
            ("LLAMA_ARG_CTX_SIZE", "140000"),
            ("LLAMA_ARG_N_PARALLEL", "2"),
            ("LLAMA_ARG_UBATCH", "512"),
            ("LLAMA_ARG_FIT_TARGET", "672"),
            ("UNSLOTH_CPU_THREADS", "4"),
            ("UNSLOTH_INKLING_8GB_UBATCH", "0"),
            ("UNSLOTH_VRAM_FRACTION", "0.94"),
        )
    },
}
CELLS = {
    **{
        "windows": ("cuda-win|" + Q3, _card()),
        "vulkan": ("vulkan-linux|" + Q3, _card()),
        "other_file": ("cuda-linux|inkling2_mini_q4kxl_dspark|v16|g4|r64", _card(more_files = ())),
    },
    **{k: ("cuda-linux|" + Q3, p) for k, p in STAYS.items()},
}
CRASHES = {
    "no_memory": "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer: out of memory",
    "no_projector": "clip: unknown projector type",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cells = {**CELLS, **{k: ("cuda-linux|" + Q3, p) for k, p in LENDS.items()}}
    cells |= {k: ("cuda-linux|" + Q3, _card(first_start_prints = v)) for k, v in CRASHES.items()}
    ids = {k: f"{cell}|ink16l_{k}" for k, (cell, _p) in cells.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = H.plan_variants(
        tmp_path_factory.mktemp("ink16l"),
        [(list(ids.values()), env, release) for env in ({}, {SWITCH: "off"})],
        profiles = {f"ink16l_{k}": p for k, (_c, p) in cells.items()},
    )
    # Each run links the model's files into a folder of its own.
    names = lambda argv: [os.path.basename(x) if x.endswith(".gguf") else x for x in argv]
    return [{k: (*run[i][:2], names(run[i][2])) for k, i in ids.items()} for run in runs]


@pytest.mark.parametrize("name", LENDS)
def test_autos_launch_lends_and_keeps_all_else(plans, name):
    (on, _, argv), (off, _, off_argv) = (p[name] for p in plans)
    assert not LENT.keys() & off["env_added"].keys()
    assert on["env_added"] == {**off["env_added"], **LENT}
    # A full chat takes the lent memory back, so this start keeps more free.
    at = argv.index("--fit-target") + 1
    assert (argv[at], off_argv[at]) == ("790", "736")
    assert argv[:at] + argv[at + 1 :] == off_argv[:at] + off_argv[at + 1 :]
    assert H.flag(on["argv"], "--moe-cache-mib") == "auto"
    assert 131072 < int(H.flag(on["argv"], "-c")) <= 163840


@pytest.mark.parametrize("name", CELLS)
def test_every_other_launch_stays(plans, name):
    (on, _, argv), (off, _, off_argv) = (p[name] for p in plans)
    assert argv == off_argv and on["env_added"] == off["env_added"]
    # A variable of the user's own counts as added.
    assert name in LENT or not LENT.keys() & on["env_added"].keys()


@pytest.mark.parametrize("name", CRASHES)
def test_after_a_failed_start_comes_the_former_second_start(plans, name):
    (on, _, argv), (off, _, off_argv) = (p[name] for p in plans)
    assert argv == off_argv and on["env_added"] == off["env_added"]
