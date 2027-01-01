# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""NemoChonk on a card shared with other programs: only a launch that Auto sizes alone changes."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.inference.llama_cpp as lc  # noqa: E402

AUTO = {"model_identifier": "x", "n_ctx": 0, "n_parallel": 4, "n_parallel_from_default": True}


@pytest.mark.parametrize(
    "asked",
    [
        {},
        {"load_mode": "auto", "speculative_type": "auto"},
        {"speculative_type": "default"},
        {"extra_args": ("--temp", "0.7")},
    ],
)
def test_auto_is_not_set_by_hand(asked):
    intent = lc.GgufLoadIntent(**{**AUTO, **asked})
    assert not lc._nemochonk_set_by_hand(intent, {"LLAMA_ARG_THREADS": "8", "LLAMA_KV_LEND": ""})


@pytest.mark.parametrize(
    "asked",
    [
        {"n_ctx": 65536},
        {"n_parallel": 1, "n_parallel_from_default": False},
        {"n_ubatch": 1024},
        {"n_batch": 2048},
        {"cache_ram": 4096},
        {"cache_ram": 0},
        {"ctx_checkpoints": 4},
        {"cache_type_kv": "q8_0"},
        {"cache_type_kv": "f16"},
        {"load_mode": "none"},
        {"speculative_type": "off"},
        {"speculative_type": "mtp"},
        {"spec_draft_n_max": 1},
        *(
            {"extra_args": tuple(args.split())}
            for args in (
                "-c 65536",
                "-np 2",
                "-ub 1024",
                "-b 1024",
                "--fit-target 512",
                "-ctk q8_0",
                "-ngl 20",
                "--no-mmproj",
                "--spec-draft-n-max 1",
                "--spec-draft-n-ubatch 256",
                "--spec-type none",
                "--moe-cache-mib 2048",
                "--no-mmap",
                "--cache-ram 4096",
                "-cram 4096",
            )
        ),
    ],
)
def test_a_flag_or_a_choice_in_the_panel_is_set_by_hand(asked):
    assert lc._nemochonk_set_by_hand(lc.GgufLoadIntent(**{**AUTO, **asked}), {})


@pytest.mark.parametrize(
    "name, value",
    [
        ("LLAMA_ARG_CTX_SIZE", "65536"),
        ("LLAMA_ARG_N_PARALLEL", "2"),
        ("LLAMA_ARG_UBATCH", "1024"),
        ("LLAMA_ARG_BATCH", "1024"),
        ("LLAMA_ARG_FIT_TARGET", "512"),
        ("LLAMA_ARG_CACHE_TYPE_K", "q8_0"),
        ("LLAMA_ARG_N_GPU_LAYERS", "20"),
        ("LLAMA_ARG_SPEC_TYPE", "none"),
        ("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "256"),
        ("LLAMA_ARG_MOE_CACHE_MIB", "2048"),
        ("LLAMA_ARG_CACHE_RAM", "4096"),
        ("LLAMA_ARG_LOAD_MODE", "mmap"),
        # The values these launches set themselves, also the same number.
        ("LLAMA_KV_LEND", "20480"),
        ("LLAMA_KV_LEND", "0"),
        ("LLAMA_SHARE_COMPUTE_BUFFERS", "0"),
        ("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB", "304"),
        ("LLAMA_MOE_LAYER_MAJOR_LEND_RETRY", "1"),
        ("LLAMA_MTP_DRAFT_HEAD_NEMOCHONK", "1"),
        ("LLAMA_MTP_DRAFT_HEAD_EXTRA", "512"),
    ],
)
def test_a_variable_is_set_by_hand(name, value):
    assert lc._nemochonk_set_by_hand(lc.GgufLoadIntent(**AUTO), {name: value})
