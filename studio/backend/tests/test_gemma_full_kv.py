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

pytestmark = pytest.mark.xdist_group("gemma_full_kv")

UD_Q2_K_XL_BYTES = 10_546_934_240
RTX5080 = {
    "cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"),
    "total_mib": 16_303,
    "free_mib": 15_800,
}
RTX4080 = {**RTX5080, "cuda_card": ("NVIDIA GeForce RTX 4080", "8.9"), "total_mib": 16_376}
FULL_KV = {
    "rtx5080": RTX5080,
    "rtx5080_15600": {**RTX5080, "free_mib": 15_600},
    "rtx5080_over_131072": {**RTX5080, "free_mib": 16_100},
    "rtx4080": RTX4080,
}
DRAFTER_BACK = {"rtx4080_15640": {**RTX4080, "free_mib": 15_640}}
# UD-Q4_K_XL on a 24 GB card that a desktop shares.
SHARED_24 = {
    f"{name}_{free}": {"cuda_card": card, "total_mib": total, "free_mib": free}
    for name, card, total in (
        ("rtx3090", ("NVIDIA GeForce RTX 3090", "8.6"), 24_576),
        ("rtx4090", ("NVIDIA GeForce RTX 4090", "8.9"), 24_564),
    )
    for free in (21_900, 22_350, 22_950)
}
RTX4090 = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24_564}
SHARED_24_AS_BEFORE = {
    # By hand the drafter keeps its four chats, not one with 16-bit K/V.
    "typed_drafter_four_chats": {
        **RTX4090,
        "free_mib": 22_016,
        "spec": "mtp",
        "hide": ("mmproj-BF16.gguf",),
        "q8_mmproj": True,
    },
    "typed_drafter_one_chat": {**RTX4090, "free_mib": 23_000, "spec": "mtp"},
    "swa_full": {**RTX4090, "free_mib": 23_400, "extra_args": ["--swa-full"]},
    # Not timed there: video memory can move into RAM unseen.
    "windows_24g": {**RTX4090, "free_mib": 22_600},
    "wsl2_24g": {**RTX4090, "free_mib": 22_600, "wsl": True},
}
# Any setting by hand: as an argument, a variable or a field of the settings.
BY_HAND = {
    f"by_hand_{free}_{i}": {**SHARED_24["rtx3090_22350"], "free_mib": free, **typed}
    for free in (21_300, 22_350)
    for i, typed in enumerate(
        (
            {"extra_args": ["-ub", "512"]},
            {"extra_args": ["-np", "1"]},
            {"extra_args": ["--spec-draft-n-max", "3"]},
            {"extra_args": ["--image-max-tokens", "2048"]},
            {"env": {"LLAMA_ARG_SPEC_TYPE": "none"}},
            {"env": {"LLAMA_ARG_N_PARALLEL": "4"}},
            {"env": {"LLAMA_MMPROJ_VISIT": "1"}},
            {"n_parallel": 1},
            {"n_ubatch": 1024},
            {"load_mode": "mmap"},
            {"depth": 3},
        )
    )
    # With these micro-batches the older rule already moves the picture encoder.
    if free != 21_300 or typed not in ({"extra_args": ["-ub", "512"]}, {"n_ubatch": 1024})
}
AS_BEFORE = {
    "two_chats": {**RTX5080, "n_parallel": 2},
    "typed_8_bit": {**RTX5080, "kv": "q8_0"},
    "ctx": {**RTX5080, "ctx": 65_536},
    "projector_pinned": {**RTX5080, "extra_args": ["--mmproj-offload"]},
    "little_ram": {**RTX5080, "avail_mib": 5_000},
    "windows": {**RTX5080, "free_mib": 15_400},
}


def _facts(argv):
    return {
        "ctx": int(H.flag(argv, "-c")),
        "chats": int(H.flag(argv, "--parallel")),
        "kv": H.flag(argv, "--cache-type-k"),
        "ubatch": H.flag(argv, "--ubatch-size"),
        "spec": H.flag(argv, "--spec-type"),
        "ram": "--no-mmproj-offload" in argv,
    }


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    work = tmp_path_factory.mktemp("gemma_full_kv")
    models = work / "models"
    H.materialize(str(models))
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off = {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}
    every = {**SHARED_24, **SHARED_24_AS_BEFORE, **BY_HAND}
    shared = {
        name: f"cuda-{'win' if name.startswith('windows') else 'linux'}|gemma4_26b_a4b_q4kxl|v24|g4|r64|fk_{name}"
        for name in every
    }
    got = H.plan_variants(
        tmp_path_factory.mktemp("gemma_24g_full_kv"),
        [(list(shared.values()), {}, release), (list(shared.values()), off, release)],
        {f"fk_{name}": card for name, card in every.items()},
    )
    facts = {name: tuple(_facts(g[cid][2]) for g in got) for name, cid in shared.items()}
    # The header of UD-Q4_K_XL with the size of UD-Q2_K_XL: only the size decides here.
    with open(next(models.rglob("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")), "r+b") as f:
        extend_sparse(f, UD_Q2_K_XL_BYTES)
    profiles, cells = {}, {}
    for name, card in {**FULL_KV, **DRAFTER_BACK, **AS_BEFORE}.items():
        profiles[f"fk_{name}"] = card
        system = "win" if name == "windows" else "linux"
        gen = 5 if card["cuda_card"][1] == "12.0" else 4
        cells[name] = f"cuda-{system}|gemma4_26b_a4b_q4kxl|v16|g{gen}|r64|fk_{name}"
    new, old = H.plan_variants(
        work,
        [
            (list(cells.values()), {}, release),
            (list(cells.values()), off, release),
        ],
        profiles,
    )
    return facts | {name: (_facts(new[cid][2]), _facts(old[cid][2])) for name, cid in cells.items()}


@pytest.mark.parametrize("name", [*FULL_KV, *SHARED_24])
def test_sixteen_bit_kv_and_a_longer_context(plans, name):
    now, before = plans[name]
    assert before["kv"] == "q8_0" and not before["ram"]
    assert now["kv"] is None and now["ram"]
    assert now["ctx"] > before["ctx"] * 1.09
    for same in ("chats", "ubatch", "spec"):
        assert now[same] == before[same], same


@pytest.mark.parametrize("name", DRAFTER_BACK)
def test_the_drafter_is_not_lost_just_below_its_room(plans, name):
    now, before = plans[name]
    assert before["spec"] == "ngram-mod" and now["spec"] == "ngram-mod,draft-mtp"
    assert now["ctx"] > before["ctx"] and now["chats"] == before["chats"]
    assert (now["kv"], now["ubatch"]) == (before["kv"], before["ubatch"])


@pytest.mark.parametrize("name", BY_HAND)
def test_settings_by_hand_keep_their_launch(plans, name):
    now, before = plans[name]
    assert now == before


@pytest.mark.parametrize("name", AS_BEFORE)
def test_other_launches_keep_their_kv_and_projector(plans, name):
    now, before = plans[name]
    if name == "typed_8_bit":
        assert now["kv"] == before["kv"] == "q8_0" and now["ctx"] >= before["ctx"]
    else:
        assert now == before


@pytest.mark.parametrize("name", ("windows_24g", "wsl2_24g"))
def test_windows_and_wsl2_keep_their_launch(plans, name):
    now, before = plans[name]
    assert now == before and now["kv"] == "q8_0" and not now["ram"]


def test_a_drafter_or_full_window_set_by_hand_keeps_chats_and_context(plans):
    now, before = plans["typed_drafter_four_chats"]
    assert now == before and (now["chats"], now["kv"], now["ram"]) == (4, "q8_0", False)
    now, before = plans["typed_drafter_one_chat"]
    assert now == before and (now["chats"], now["kv"]) == (1, "q8_0")
    now, before = plans["swa_full"]
    assert now["ctx"] > before["ctx"] and now["ram"] and now["chats"] == 4
