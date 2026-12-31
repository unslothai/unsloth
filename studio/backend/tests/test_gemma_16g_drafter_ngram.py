# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402
from _sparse_file import extend_sparse  # noqa: E402

pytestmark = pytest.mark.xdist_group("gemma_16g_drafter_ngram")

UD_Q2_K_XL_BYTES = 10_546_934_240
RTX5080 = {
    "cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"),
    "total_mib": 16_303,
    "free_mib": 14_900,
}
WINDOWS = {**RTX5080, "free_mib": 15_400}
RTX4080 = {**RTX5080, "cuda_card": ("NVIDIA GeForce RTX 4080", "8.9"), "total_mib": 16_376}
NEW = {
    "rtx5080": RTX5080,
    "rtx5080_low": {**RTX5080, "free_mib": 14_800},
    "rtx5080_high": {**RTX5080, "free_mib": 15_300},
    "rtx4080": RTX4080,
    "prompt_cache_over_1_gib": {**RTX5080, "avail_mib": 8_000},
}
# The same launch, but the user chose how many tokens are drafted.
DRAFTS_BY_HAND = {
    "drafts_field": {**RTX5080, "depth": 2},
    "drafts_argument": {**RTX5080, "extra_args": ["--spec-draft-n-max", "2"]},
    "drafts_variable": {**RTX5080, "env": {"LLAMA_ARG_SPEC_DRAFT_N_MAX": "3"}},
}
AS_BEFORE = {
    "one_chat_with_drafter": {**RTX5080, "free_mib": 14_500},
    "ctx": {**RTX5080, "ctx": 65_536},
    "ngram_picked": {**RTX5080, "spec": "ngram"},
    "projector_pinned": {**RTX5080, "extra_args": ["--mmproj-offload"]},
    "pictures_on_the_cpu": {**RTX5080, "env": {"UNSLOTH_MMPROJ_VISIT": "0"}},
    "little_ram": {**RTX5080, "avail_mib": 5_000},
    "prompt_cache_under_1_gib": {**RTX5080, "avail_mib": 7_000},
    "rtx3090_held": {
        "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"),
        "total_mib": 24_576,
        "free_mib": 14_900,
    },
    "rtx4090_held": {
        "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"),
        "total_mib": 24_564,
        "free_mib": 15_200,
    },
    "a4000": {"cuda_card": ("NVIDIA RTX A4000", "8.6"), "total_mib": 16_376, "free_mib": 14_900},
    "wsl": {**RTX5080, "wsl": True},
}


def _facts(argv):
    return {
        "ctx": int(H.flag(argv, "-c")),
        "chats": H.flag(argv, "--parallel"),
        "kv": H.flag(argv, "--cache-type-k"),
        "ubatch": H.flag(argv, "--ubatch-size"),
        "spec": H.flag(argv, "--spec-type"),
        "ram": "--no-mmproj-offload" in argv,
    }


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    work = tmp_path_factory.mktemp("gemma_16g")
    models = work / "models"
    H.materialize(str(models))
    # The header of UD-Q4_K_XL with the size of UD-Q2_K_XL: only the size decides here.
    with open(next(models.rglob("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")), "r+b") as f:
        extend_sparse(f, UD_Q2_K_XL_BYTES)
    profiles, cells = {}, {}
    for name, card in {**NEW, **DRAFTS_BY_HAND, **AS_BEFORE, "windows": WINDOWS}.items():
        profiles[f"g16_{name}"] = card
        system = "win" if name == "windows" else "linux"
        gen = 5 if card["cuda_card"][1] == "12.0" else 4
        ram = 16 if name.startswith("prompt_cache") else 64
        cells[name] = f"cuda-{system}|gemma4_26b_a4b_q4kxl|v16|g{gen}|r{ram}|g16_{name}"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    new, old = H.plan_variants(
        work,
        [
            (list(cells.values()), {}, release),
            (list(cells.values()), {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}, release),
        ],
        profiles,
    )
    return {name: (new[cid][2], old[cid][2], new[cid][1]) for name, cid in cells.items()}


@pytest.mark.parametrize("name", NEW)
def test_the_drafter_returns_beside_four_chats(plans, name):
    argv, old_argv, summary = plans[name]
    now, before = _facts(argv), _facts(old_argv)
    assert before["spec"] == "ngram-mod" and "--model-draft" not in old_argv
    assert now["spec"] == "ngram-mod,draft-mtp" and "--model-draft" in argv
    assert H.flag(argv, "--spec-ngram-mod-n-match") == "24"
    assert now["ram"] and not before["ram"] and "LLAMA_MMPROJ_VISIT=1" in summary
    assert now["chats"] == before["chats"] == "4"
    assert now["ctx"] > before["ctx"]
    assert (now["kv"], now["ubatch"]) == (before["kv"], before["ubatch"])


@pytest.mark.parametrize("name", [*AS_BEFORE, "windows"])
def test_no_other_launch_puts_ngram_before_the_drafter(plans, name):
    assert _facts(plans[name][0])["spec"] != "ngram-mod,draft-mtp"


def test_the_saved_chats_keep_a_gib_of_ram(plans):
    kept, today, _ = plans["prompt_cache_under_1_gib"]
    assert kept == today
    new, today, _ = plans["prompt_cache_over_1_gib"]
    assert 1024 <= int(H.flag(new, "--cache-ram")) < int(H.flag(today, "--cache-ram"))


def test_three_and_four_writing_chats_draft_one_token(plans):
    """Timed on an RTX 5080 only."""
    for name, (_, _, summary) in plans.items():
        assert ("LLAMA_SPEC_DEPTH_LOAD=3:1" in summary) == name.startswith(
            ("rtx5080", "prompt_cache_over")
        ), name
    for name in DRAFTS_BY_HAND:
        facts = _facts(plans[name][0])
        assert (facts["spec"], facts["chats"]) == ("ngram-mod,draft-mtp", "4"), name
