# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Muse on a 24 GB RTX 40 that also drives a desktop: the DFlash drafter with the small projector."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

pytestmark = [
    pytest.mark.xdist_group("dflash_fetched_only_if_used"),
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
]

LOW, HIGH = lc._DFLASH_MMPROJ_SIBLING_FREE_MIB
SMALL = ("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
WITH_DRAFTER = {
    "low": {"free_mib": LOW},
    "mid": {"free_mib": 22_600},
    "high": {"free_mib": HIGH},
    "open_chat": {"open_chat_tokens": 140_000},
    "fit_off": {"extra_args": ["--fit", "off"]},
    "fa_auto": {"extra_args": ["-fa", "auto"]},
}
AS_BEFORE = {
    "below": {"free_mib": LOW - 1},
    "above": {"free_mib": HIGH + 1},
    "typed_long": {"ctx": 262_144},
    "typed_short": {"ctx": 150_016},
    "typed_flag": {"extra_args": ["-c", "150016"]},
    "f16": {"kv": "f16"},
    "one_chat": {"n_parallel": 1},
    "long_chat": {"open_chat_tokens": 195_000},
    "rtx3090": {"cuda_card": ("NVIDIA GeForce RTX 3090", "8.6")},
    "rtx6000ada": {"cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"), "total_mib": 49_140},
    "no_small_projector": {"hide": SMALL},
    "floor_off": {"env": {"UNSLOTH_MMPROJ_DRAFTER_FLOOR": "0"}},
    "projector_on_cpu": {"extra_args": ["--no-mmproj-offload"]},
    "model_on_cpu": {"extra_args": ["--device", "none"]},
    "dflash_off": {"env": {"UNSLOTH_AUTO_DFLASH": "0"}},
    # The drafter leaves too little context beside these, or Auto's plan is not the one that starts.
    "layers": {"extra_args": ["-ngl", "30"]},
    "all_layers": {"extra_args": ["-ngl", "all"]},
    "micro_batch": {"extra_args": ["-ub", "4096", "-b", "4096"]},
    "micro_batch_in_env": {"env": {"LLAMA_ARG_UBATCH": "4096"}},
    "full_window": {"extra_args": ["--swa-full"]},
    "kv_in_ram": {"extra_args": ["--no-kv-offload"]},
    "no_flash_attention": {"extra_args": ["-fa", "off"]},
}
# The finished plan with the drafter keeps less than 60% of the context or loses the drafter: today's launch starts.
COMPARED = {
    "f16_in_env": {"env": {"LLAMA_ARG_CACHE_TYPE_K": "f16", "LLAMA_ARG_CACHE_TYPE_V": "f16"}},
    "q8_projector_only": {"free_mib": 22_500, "hide": SMALL[1:]},
    "open_chat_at_the_edge": {"free_mib": 22_290, "open_chat_tokens": 161_000},
}
AS_BEFORE.update(COMPARED)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    card = {
        "pin_oi_lib": True,
        "total_mib": 24_564,
        "free_mib": LOW,
        "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
    }
    profiles, cells = {}, {}
    for name, change in {**WITH_DRAFTER, **AS_BEFORE, "windows": {}}.items():
        profiles[f"muse24_{name}"] = {**card, **change}
        system = "win" if name == "windows" else "linux"
        cells[name] = f"cuda-{system}|muse_glimmer_q4kxl|v24|g4|r64|muse24_{name}"
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("muse24"),
        [([*cells.values()], {}), ([*cells.values()], {lc._DFLASH_MMPROJ_SIBLING_ENV: "0"})],
        profiles,
    )
    return {name: (on[cid], off[cid]) for name, cid in cells.items()}


@pytest.mark.parametrize("name", WITH_DRAFTER)
def test_auto_takes_the_drafter_with_the_small_projector(plans, name):
    (row, summary, argv), (old_row, _, old_argv) = plans[name]
    assert row["dflash_fetched"] is True and old_row["dflash_fetched"] is False
    assert "--model-draft" in argv and "--model-draft" not in old_argv
    assert "mmproj=mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in summary
    assert "--no-mmproj-offload" not in argv
    assert H.flag(argv, "--parallel") == H.flag(old_argv, "--parallel") == "4"
    assert H.flag(argv, "--spec-type") == "ngram-mod,draft-dflash"
    assert H.flag(argv, "--cache-type-k") == "q8_0"
    ctx, before = (int(H.flag(a, "-c")) for a in (argv, old_argv))
    assert max(160_000, 0.6 * before) <= ctx < before


@pytest.mark.parametrize("name", [*AS_BEFORE, "windows"])
def test_every_other_launch_stays_as_it_was(plans, name):
    (row, summary, argv), (old_row, old_summary, _) = plans[name]
    if name not in COMPARED:
        assert row["dflash_fetched"] == old_row["dflash_fetched"]
    assert summary == old_summary
    if name.startswith("typed"):
        assert int(H.flag(argv, "-c")) == AS_BEFORE[name].get("ctx", 150_016)
        assert "--model-draft" not in argv
    if name == "long_chat":
        assert int(H.flag(argv, "-c")) > 195_000


def test_the_chat_length_reaches_the_plan():
    from core.inference.llama_cpp import GgufLoadIntent
    from models.inference import LoadRequest
    from routes.inference import _gguf_request_intent

    request = LoadRequest(model_path = "/m/Muse.gguf", open_chat_tokens = 195_000)
    intent = _gguf_request_intent(
        GgufLoadIntent(model_identifier = "/m/Muse.gguf"),
        request,
        chat_template_override = None,
        extra_args = None,
        gpu_ids = None,
        n_parallel = 4,
    )
    assert intent.open_chat_tokens == 195_000
