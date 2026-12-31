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
RTX3090 = {"cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "total_mib": 24_576}
SMALL = ("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
VISIT_OFF = {"env": {"UNSLOTH_MMPROJ_VISIT": "0"}}
WITH_DRAFTER = {
    "low": {"free_mib": LOW, **VISIT_OFF},
    "mid": {"free_mib": 22_600, **VISIT_OFF},
    "high": {"free_mib": HIGH, **VISIT_OFF},
    "open_chat": {"open_chat_tokens": 140_000, **VISIT_OFF},
    "little_ram": {"avail_mib": 7_000},
    "keeps_context_off": {"env": {"UNSLOTH_MMPROJ_KEEPS_CONTEXT": "0"}},
}
IN_RAM = {
    "ram_low": {"free_mib": LOW},
    "ram_mid": {"free_mib": 22_600},
    "ram_high": {"free_mib": HIGH},
    "ram_above": {"free_mib": 23_375},
    "ram_fit_off": {"extra_args": ["--fit", "off"]},
    "ram_fa_auto": {"extra_args": ["-fa", "auto"]},
    "ram_long_chat": {"open_chat_tokens": 195_000},
    "ram_no_small_projector": {"hide": SMALL},
    "ram_large_projector": {"env": {"UNSLOTH_MMPROJ_SMALL_SIBLING": "0"}},
    "gap_high": {"free_mib": LOW - 1},
    "gap_mid": {"free_mib": 21_000},
    "gap_low": {"free_mib": 20_100},
    "gap_open_chat": {"free_mib": 22_200, "open_chat_tokens": 195_000},
}
LONGER = {
    "empty_low": {"free_mib": 23_400},
    "empty_mid": {"free_mib": 23_800},
    "empty_high": {"free_mib": 24_200},
    "empty_four_chats": {"free_mib": 23_800, "n_parallel": 4},
    "empty_long_chat": {"free_mib": 23_600, "open_chat_tokens": 195_000},
}
AS_BEFORE = {
    "gap_below": {"free_mib": lc._DFLASH_MMPROJ_IN_RAM_FREE_MIB[0] - 1},
    "above_with_pictures_on_the_card": {"free_mib": HIGH + 1, **VISIT_OFF},
    "gap_typed": {"free_mib": 21_000, "ctx": 150_016},
    "gap_four_chats": {"free_mib": 21_000, "n_parallel": 4},
    "gap_little_ram": {"free_mib": 21_000, "avail_mib": 6_000},
    "gap_pictures_on_the_cpu": {"free_mib": 21_000, **VISIT_OFF},
    "empty_pictures_on_the_card": {"free_mib": 23_600, **VISIT_OFF},
    "empty_little_ram": {"free_mib": 23_600, "avail_mib": 6_000},
    "empty_f16": {"free_mib": 23_600, "kv": "f16"},
    "empty_typed": {"free_mib": 23_600, "ctx": 150_016},
    "empty_one_chat": {"free_mib": 23_600, "n_parallel": 1},
    "empty_typed_drafter": {"free_mib": 24_200, "extra_args": ["--spec-type", "draft-dflash"]},
    "four_chats_with_pictures_on_the_card": {"n_parallel": 4, **VISIT_OFF},
    "empty_rtx3090": {**RTX3090, "free_mib": 24_000},
    "rtx3090": RTX3090,
    "rtx3090_gap": {**RTX3090, "free_mib": 21_000},
    "typed_long": {"ctx": 262_144},
    "typed_short": {"ctx": 150_016},
    "typed_flag": {"extra_args": ["-c", "150016"]},
    "f16": {"kv": "f16"},
    "one_chat": {"n_parallel": 1},
    "long_chat": {"open_chat_tokens": 195_000, **VISIT_OFF},
    "titan_rtx": {"cuda_card": ("NVIDIA TITAN RTX", "7.5"), "total_mib": 24_576},
    "rtx5090_laptop": {
        "cuda_card": ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0"),
        "total_mib": 24_463,
    },
    "l4": {"cuda_card": ("NVIDIA L4", "8.9"), "total_mib": 23_034},
    "rtx6000ada": {"cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"), "total_mib": 49_140},
    "no_small_projector": {"hide": SMALL, **VISIT_OFF},
    "floor_off": {"env": {"UNSLOTH_MMPROJ_DRAFTER_FLOOR": "0"}},
    "projector_on_cpu": {"extra_args": ["--no-mmproj-offload"]},
    "model_on_cpu": {"extra_args": ["--device", "none"]},
    "dflash_off": {"env": {"UNSLOTH_AUTO_DFLASH": "0"}},
    # The drafter leaves too little context beside these, or Auto's plan is not the one that starts.
    "layers": {"extra_args": ["-ngl", "30"]},
    "all_layers": {"extra_args": ["-ngl", "all"]},
    "micro_batch": {"extra_args": ["-ub", "4096", "-b", "4096"], **VISIT_OFF},
    "micro_batch_in_env": {"env": {"LLAMA_ARG_UBATCH": "4096", **VISIT_OFF["env"]}},
    "full_window": {"extra_args": ["--swa-full"]},
    "kv_in_ram": {"extra_args": ["--no-kv-offload"]},
    "no_flash_attention": {"extra_args": ["-fa", "off"]},
}
COMPARED = {
    "gap_too_short": {"free_mib": 20_010},
    "gap_long_chat": {"free_mib": 20_100, "open_chat_tokens": 190_000},
    "gap_chat_needs_the_context": {"free_mib": 21_000, "open_chat_tokens": 195_000},
    "f16_in_env": {
        "env": {
            "LLAMA_ARG_CACHE_TYPE_K": "f16",
            "LLAMA_ARG_CACHE_TYPE_V": "f16",
            **VISIT_OFF["env"],
        }
    },
    "q8_projector_only": {"free_mib": 22_500, "hide": SMALL[1:], **VISIT_OFF},
    "open_chat_at_the_edge": {"free_mib": 22_290, "open_chat_tokens": 161_000, **VISIT_OFF},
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
    for name, change in {**WITH_DRAFTER, **IN_RAM, **LONGER, **AS_BEFORE, "windows": {}}.items():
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


@pytest.mark.parametrize("name", IN_RAM)
def test_the_projector_waits_in_ram_for_the_drafter(plans, name):
    (row, summary, argv), (old_row, _, old_argv) = plans[name]
    assert row["dflash_fetched"] is True and old_row["dflash_fetched"] is False
    assert "--model-draft" in argv and "--model-draft" not in old_argv
    assert "--no-mmproj-offload" in argv and "--no-mmproj-offload" not in old_argv
    assert "LLAMA_MMPROJ_VISIT=1" in summary
    projector, before = (Path(H.flag(a, "--mmproj")).name for a in (argv, old_argv))
    assert projector == before
    assert H.flag(argv, "--parallel") == H.flag(old_argv, "--parallel") == "4"
    assert H.flag(argv, "--spec-type") == "ngram-mod,draft-dflash"
    # No launch pays for the drafter with K/V bits: Muse is less exact with 8-bit K/V.
    full_kv = name not in ("ram_no_small_projector", "ram_large_projector")
    assert H.flag(old_argv, "--cache-type-k") == (None if full_kv else "q8_0")
    assert H.flag(argv, "--cache-type-k") is None
    ctx, before = (int(H.flag(a, "-c")) for a in (argv, old_argv))
    if full_kv:
        assert before > ctx >= max(65_536, IN_RAM[name].get("open_chat_tokens", 0) + 32_768)
    else:
        assert ctx >= max(160_000, before)


@pytest.mark.parametrize("name", LONGER)
def test_a_free_card_gets_more_context_beside_the_drafter(plans, name):
    (_, summary, argv), (_, _, old_argv) = plans[name]
    assert "--model-draft" in argv and "--model-draft" in old_argv
    assert "--no-mmproj-offload" in argv and "LLAMA_MMPROJ_VISIT=1" in summary
    assert H.flag(argv, "--parallel") == H.flag(old_argv, "--parallel") == "4"
    assert H.flag(argv, "--cache-type-k") == H.flag(old_argv, "--cache-type-k")
    assert int(H.flag(argv, "-c")) > 1.5 * int(H.flag(old_argv, "-c"))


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


def test_more_context_leaves_a_gib_for_the_saved_chats():
    from core.inference.auto_one_card import Plan
    today, longer = Plan(202752, 4, True, True, True), Plan(349440, 4, True, True, False)
    for before, after, starts in ((2635, 1841, True), (1635, 841, False), (900, 900, True)):
        again = lc._SmallMmprojPlan(today, in_ram = True, cache_mib = before)
        if starts:
            again.settle(longer, None, after)
            continue
        with pytest.raises(lc._SmallMmprojPlan) as back:
            again.settle(longer, None, after)
        assert not back.value.on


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


def test_a_server_that_dies_with_the_projector_in_ram_starts_without_the_drafter(tmp_path):
    H.needs_fork()
    card = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24_564}
    profiles = {"gap": {**card, "pin_oi_lib": True, "free_mib": 21_000}}
    cell = "cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|gap"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, died = H.plan_variants(
        tmp_path,
        [
            ([cell], {lc._DFLASH_MMPROJ_SIBLING_ENV: "0"}, release),
            ([cell], {}, {**release, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"}),
        ],
        profiles,
    )
    row = died[cell][0]
    assert "--model-draft" in row["argv"] and "--no-mmproj-offload" in row["argv"]
    assert H.normalize(row["retry_argv"], str(tmp_path / "models")) == off[cell][2]


def test_large_pictures_keep_their_detail(tmp_path):
    H.needs_fork()
    card = {"total_mib": 24_564, "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9")}
    profiles = {
        "low": {**card, "free_mib": 20_100},
        "mid": {**card, "free_mib": 22_000},
        "high": {**card, "free_mib": 23_380},
        "large_file_only": {**card, "free_mib": 22_600, "hide": SMALL},
        "typed": {**card, "free_mib": 22_000, "extra_args": ["--image-max-tokens", "1500"]},
        "typed_large": {**card, "free_mib": 22_000, "extra_args": ["--image-max-tokens", "4096"]},
        "off": {**card, "free_mib": 22_000, "env": {"UNSLOTH_IMAGE_DETAIL": "0"}},
        "large_file_only_margin": {
            **card,
            "free_mib": 22_600,
            "hide": SMALL,
            "extra_args": ["--fit-target", "1024"],
        },
        "empty": {**card, "free_mib": 24_000},
        # It has the drafter with 16-bit K/V: no 8-bit K/V for the room that large pictures need.
        "empty_large_file_only": {**card, "free_mib": 24_000, "hide": SMALL},
    }
    cells = {k: f"cuda-linux|muse_glimmer_q4kxl|v24|g4|r64|{k}" for k in profiles}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [
            ([*cells.values()], {}, release),
            ([*cells.values()], {lc._DFLASH_MMPROJ_SIBLING_ENV: "0"}, release),
        ],
        profiles,
    )
    for name, tokens in (
        ("low", "2048"),
        ("mid", "2048"),
        ("high", "2048"),
        ("large_file_only", "4096"),
        ("typed", "1500"),
        ("off", None),
        ("large_file_only_margin", None),
        ("empty", "2048"),
    ):
        argv, old_argv = on[cells[name]][2], off[cells[name]][2]
        assert "--no-mmproj-offload" in argv and "--no-mmproj-offload" not in old_argv, name
        for a in (argv, old_argv):
            assert H.flag(a, "--image-max-tokens") == tokens, name
        assert H.flag(argv, "--cache-type-k") is None and "--model-draft" in argv, name
    ctx = {name: int(H.flag(on[cell][2], "-c")) for name, cell in cells.items()}
    assert ctx["typed"] == ctx["mid"]
    # The room for larger pictures would leave the drafter less than 0.6 of the context.
    assert on[cells["typed_large"]][2] == off[cells["typed_large"]][2]
    assert ctx["large_file_only"] < ctx["large_file_only_margin"]
    cell = cells["empty_large_file_only"]
    argv = on[cell][2]
    for f in ("-c", "--image-max-tokens"):
        assert H.flag(argv, f) == H.flag(off[cell][2], f)
    assert H.flag(argv, "--image-max-tokens") == "2048"
    assert "--model-draft" in argv and not H.flag(argv, "--cache-type-k")


def test_pictures_read_on_the_card_from_ram_keep_2048_tokens(tmp_path):
    H.needs_fork()
    cards = {
        "rtx4090": ("linux", 24, 24_564, ("NVIDIA GeForce RTX 4090", "8.9"), 24_000),
        "rtx3090": ("linux", 24, 24_576, ("NVIDIA GeForce RTX 3090", "8.6"), 23_576),
        "rtx3090_windows": ("win", 24, 24_576, ("NVIDIA GeForce RTX 3090", "8.6"), 23_576),
        "rtx5090": ("linux", 32, 32_607, ("NVIDIA GeForce RTX 5090", "12.0"), 24_600),
        "no_drafter": ("linux", 24, 24_564, ("NVIDIA GeForce RTX 4090", "8.9"), 21_000),
        "on_the_cpu": ("linux", 24, 24_564, ("NVIDIA GeForce RTX 4090", "8.9"), 24_000),
        "rtx5080": ("linux", 16, 16_303, ("NVIDIA GeForce RTX 5080", "12.0"), 15_300),
    }
    profiles, cells = {}, {}
    for name, (system, size, total, card, free) in cards.items():
        profiles[name] = {
            "cuda_card": card,
            "total_mib": total,
            "free_mib": free,
            "hide": SMALL,
            "env": {"UNSLOTH_MMPROJ_VISIT": "0"} if name == "on_the_cpu" else {},
        }
        cells[name] = f"cuda-{system}|muse_glimmer_q4kxl|v{size}|g4|r64|{name}"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    now, plain = H.plan_variants(
        tmp_path,
        [
            ([*cells.values()], {}, release),
            ([*cells.values()], {"UNSLOTH_IMAGE_DETAIL": "0"}, release),
        ],
        profiles,
    )
    for name, cell in cells.items():
        argv = now[cell][2]
        assert "--no-mmproj-offload" in argv, name
        want = None if name in ("no_drafter", "on_the_cpu", "rtx5080") else "2048"
        assert H.flag(argv, "--image-max-tokens") == want, name
        assert H.flag(argv, "-c") == H.flag(plain[cell][2], "-c"), name
