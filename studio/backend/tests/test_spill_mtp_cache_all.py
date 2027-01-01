# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import inspect
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(HERE)
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

import _launch_plan_harness as H  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

# Expert shares with and without MTP reserve, and the all_moe floor.
NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR = 0.0524, 0.149, 0.0672
PCIE = lc._PCIE_LANE_GBPS


@pytest.mark.parametrize(
    "share_with, share_without, floor, link, expected",
    [
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[4] * 16, True),
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[4] * 8, True),
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[5] * 8, True),
        # CPU experts tie at or below this link speed, so keep the drafter.
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[3] * 8, False),
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, lc._MOE_CACHE_WEAK_LINK_MAX_GBPS, False),
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, None, False),
        (0.30, 0.40, NEMO_FLOOR, PCIE[4] * 16, False),
        (NEMO_FLOOR, 0.20, NEMO_FLOOR, PCIE[4] * 16, False),
        (0.01, 0.05, NEMO_FLOOR, PCIE[4] * 16, False),
        # At or above the all_moe band without the drafter, --fit wins.
        (0.05, lc._MOE_CACHE_ALL_MAX_RESIDENT_SHARE, 0.06, PCIE[4] * 16, False),
        (None, NEMO_WITHOUT, NEMO_FLOOR, PCIE[4] * 16, False),
        (NEMO_WITH, None, NEMO_FLOOR, PCIE[4] * 16, False),
    ],
)
def test_drafter_alone_blocks_all_moe_cache(share_with, share_without, floor, link, expected):
    assert (
        lc._drafter_alone_blocks_all_moe_cache(share_with, share_without, floor, link) is expected
    )


def test_gemma_twin_is_unchanged():
    assert lc._drafter_alone_blocks_cache(0.249, 0.29) is True
    assert lc._drafter_alone_blocks_cache(NEMO_WITH, NEMO_WITHOUT) is False


@pytest.mark.parametrize(
    "value, mode",
    [
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        ("0", "off"),
        ("off", "off"),
        ("1", "on"),
        ("on", "on"),
    ],
)
def test_switch_values(value, mode):
    env = {} if value is None else {lc._SPILL_MTP_CACHE_ALL_ENV: value}
    assert lc._moe_switch(lc._SPILL_MTP_CACHE_ALL_ENV, env) == mode


# (idx, free MiB) rows, total MiB by index.
ONE_16 = ([(0, 15800)], {0: 16303})
ONE_16_HI = ([(0, 16500)], {0: 16376})
ONE_12 = ([(0, 11800)], {0: 12227})
ONE_24 = ([(0, 23900)], {0: 24564})
ONE_32 = ([(0, 31800)], {0: 32607})
TWO_16 = ([(0, 15800), (1, 15800)], {0: 16303, 1: 16303})


@pytest.mark.parametrize(
    "arch, gpus, env, expected",
    [
        ("nemochonk", ONE_16, {}, True),
        ("nemochonk", ONE_16_HI, {}, True),
        ("nemochonk", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "auto"}, True),
        ("nemochonk", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "0"}, False),
        ("nemochonk", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "off"}, False),
        ("nemochonk", ONE_12, {}, False),
        ("nemochonk", ONE_24, {}, False),
        ("nemochonk", ONE_32, {}, False),
        ("nemochonk", TWO_16, {}, False),
        ("nemochonk", ([], {}), {}, False),
        ("nemochonk", ([(0, 15800)], {}), {}, False),
        ("qwen4exp", ONE_16, {}, False),
        ("qwen3next", ONE_16, {}, False),
        (None, ONE_16, {}, False),
        ("nemochonk", ONE_12, {lc._SPILL_MTP_CACHE_ALL_ENV: "1"}, True),
        ("qwen3next", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "1"}, True),
        ("qwen3next", TWO_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "on"}, True),
    ],
)
def test_default_scope(arch, gpus, env, expected):
    detected, totals = gpus
    assert lc._spill_mtp_cache_all_wanted(arch, detected, totals, env) is expected


IQ2_XXS, Q2_K_XL = 26_760_020_512, 36_550 * 1024**2


@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, True),
        ({"env": {lc._SPILL_MTP_CACHE_ALL_ENV: "0"}}, False),
        ({"architecture": "qwen4exp"}, False),
        # UD-Q4_K_XL would lose a quarter of its context, the files between were not timed.
        ({"file_bytes": Q2_K_XL}, False),
        # 48 GB of RAM: the experts are mapped.
        ({"avail_mib": 43008}, False),
        ({"avail_mib": None}, False),
        ({"detected_gpus": [(0, 11800), (1, 11800)]}, False),
        ({"total_by_idx": {0: 11264}}, False),
        ({"total_by_idx": {0: 10240}}, True),
        ({"total_by_idx": {0: 10240}, "file_bytes": Q2_K_XL}, False),
        ({"total_by_idx": {0: 8192}}, False),
        ({"total_by_idx": {0: 12288}}, True),
        ({"total_by_idx": {0: 24564}}, False),
    ],
)
def test_a_10_or_12gb_card_takes_the_cache_in_the_measured_launch(monkeypatch, change, expected):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    base = {
        "architecture": "nemochonk",
        "detected_gpus": ONE_12[0],
        "total_by_idx": ONE_12[1],
        "env": {},
        "file_bytes": IQ2_XXS,
        "avail_mib": 57344,
    }
    assert lc._spill_mtp_cache_all_wanted(**{**base, **change}) is expected
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: False)
    assert lc._spill_mtp_cache_all_wanted(**{**base, **change}) is False


@pytest.mark.parametrize(
    "link, expected", [(lc._PCIE_LANE_GBPS[4] * 16, True), (lc._PCIE_LANE_GBPS[3] * 8, False)]
)
def test_default_scope_still_needs_a_fast_link(link, expected):
    assert lc._spill_mtp_cache_all_wanted("nemochonk", *ONE_16, {}) is True
    assert (
        lc._drafter_alone_blocks_all_moe_cache(NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, link)
        is expected
    )


def _gate_clause():
    tree = ast.parse(inspect.getsource(lc))
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BoolOp) or not isinstance(node.op, ast.Or):
            continue
        src = ast.unparse(node)
        if "_spill_mtp_cache_all_wanted" in src and "_GEMMA_SPILL_MTP_CACHE_ENV" in src:
            hits.append(node)
    assert len(hits) == 1, [ast.unparse(h)[:200] for h in hits]
    return hits[0]


def test_gate_scope_is_checked_before_the_probes():
    gemma_arm, all_arm = _gate_clause().values
    assert "_GEMMA_SPILL_MTP_CACHE_ENV" in ast.unparse(gemma_arm)
    assert isinstance(all_arm, ast.BoolOp) and isinstance(all_arm.op, ast.And)
    first = all_arm.values[0]
    assert (
        isinstance(first, ast.Call) and ast.unparse(first.func) == "_spill_mtp_cache_all_wanted"
    ), ast.unparse(first)
    rest = " ".join(ast.unparse(v) for v in all_arm.values[1:])
    assert "_engaged_is_mtp" in rest and "_moe_cache_all_moe" in rest
    assert "not in _MOE_PIN_FOR_CACHE_ARCHS" in rest


def test_gemma_is_never_in_the_default_scope():
    assert not (lc._SPILL_MTP_CACHE_DEFAULT_ARCHS & lc._MOE_PIN_FOR_CACHE_ARCHS)


@pytest.mark.parametrize(
    "pci, links, detected, expected",
    [
        (True, {0: PCIE[4] * 16, 1: PCIE[3] * 8}, [(1, 15800)], PCIE[3] * 8),
        (True, {0: PCIE[4] * 16, 1: PCIE[3] * 8}, [(0, 15800)], PCIE[4] * 16),
        (True, {0: PCIE[4] * 16, 1: PCIE[3] * 8}, [(0, 15800), (1, 15800)], PCIE[3] * 8),
        # Unreadable link, ids that are torch ordinals, or no card: keep the drafter.
        (True, {0: PCIE[4] * 16}, [(1, 15800)], None),
        (True, {}, [(0, 15800)], None),
        (False, {0: PCIE[4] * 16}, [(0, 15800)], None),
        (None, {0: PCIE[4] * 16}, [(0, 15800)], None),
        (True, {0: PCIE[4] * 16}, [], None),
    ],
)
def test_planned_gpus_host_link(monkeypatch, pci, links, detected, expected):
    B = lc.LlamaCppBackend
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", pci)
    monkeypatch.setattr(B, "_nvidia_host_links", staticmethod(lambda: dict(links)))
    assert B._planned_gpus_host_link(detected) == expected
    if detected == [(1, 15800)] and expected is not None:
        assert (
            lc._drafter_alone_blocks_all_moe_cache(NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, expected)
            is False
        )


def test_gate_reads_the_planned_cards_link():
    src = inspect.getsource(lc.LlamaCppBackend)
    i = src.index("_drafter_alone_blocks_all_moe_cache(")
    window = src[i - 600 : i]
    assert "_planned_gpus_host_link(_detected_gpus)" in window
    assert "_nvidia_host_link()" not in window


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_12gb_card_keeps_the_drafter_where_the_cache_would_be_too_small(tmp_path):
    """UD-Q4_K_XL, switch on: at its context there is less cache than the smallest one timed."""
    cells = [f"cuda-linux|nemochonk_95b_a7b_q4kxl|v12|g4|r128|f{free}" for free in (11600, 12200)]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    profiles = {
        c.rsplit("|", 1)[1]: {
            "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"),
            "total_mib": 12288,
            "free_mib": int(c.rsplit("|f", 1)[1]),
            "ram_mib": 130172,
            "avail_mib": 114688,
        }
        for c in cells
    }
    today, cached = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {lc._SPILL_MTP_CACHE_ALL_ENV: "1"}, release)],
        profiles = profiles,
    )
    for cell in cells:
        assert "--model-draft" in today[cell][2] and cached[cell][2] == today[cell][2], cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_launch_with_the_cache_that_does_not_start_gets_its_drafter_back(tmp_path):
    # The fixture is UD-Q4_K_XL: count it as the smaller file that was timed.
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 3080", "8.6"),
        "total_mib": 10240,
        "free_mib": 9872,
        "ram_mib": 130172,
        "avail_mib": 114688,
        "constants": {
            "_SPILL_MTP_CACHE_12GB_MAX_BYTES": 2**40,
            "_SPILL_MTP_CACHE_12GB_LEAST_BYTES": 1,
        },
    }
    profiles = {
        "starts": card,
        "exits": {**card, "first_start_exits": True},
        "drafter": {**card, "constants": {}},
    }
    cell = "cuda-linux|nemochonk_95b_a7b_q4kxl|v10|g4|r128|"
    (rows,) = H.plan_variants(
        tmp_path,
        [([cell + name for name in profiles], {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles = profiles,
    )
    starts, exits, drafter = (rows[cell + name][2] for name in profiles)
    assert "--moe-cache-mib" in starts and "--model-draft" not in starts
    assert "--moe-cache-mib" not in exits and exits == drafter


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_16gb_card_with_other_programs_keeps_a_long_context_without_the_drafter(tmp_path):
    """With a micro-batch of 2,048 this launch lost three quarters of its context."""
    # The fixture is UD-Q4_K_XL: count it as the smaller file that was timed.
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 4080", "8.9"),
        "total_mib": 16376,
        "free_mib": 14200,
        "ram_mib": 130172,
        "avail_mib": 114688,
    }
    profiles = {
        "timed": {**card, "constants": {"_SPILL_MTP_CACHE_12GB_MAX_BYTES": 2**40}},
        "larger": card,
    }
    profiles["typed"] = {**profiles["timed"], "extra_args": ["--fit-target", "512"]}
    profiles["typed larger"] = {**card, "extra_args": ["--fit-target", "512"]}
    profiles["variable"] = {**profiles["timed"], "env": {"LLAMA_KV_LEND": "0"}}
    profiles["20 GB"] = {**profiles["timed"], "total_mib": 20475}
    profiles["larger 20 GB"] = {**card, "total_mib": 20475}
    cell = "cuda-linux|nemochonk_95b_a7b_q4kxl|v16|g4|r128|"
    (rows,) = H.plan_variants(
        tmp_path,
        [([cell + name for name in profiles], {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles = profiles,
    )
    (timed, env), (larger, _), (typed, _), (before_typed, _), (variable, _), *card20 = (
        (rows[cell + name][2], rows[cell + name][0]["env_added"]) for name in profiles
    )
    assert "--moe-cache-mib" in timed and "--model-draft" not in timed
    assert H.flag(timed, "--ubatch-size") == "1024"
    assert H.flag(timed, "--fit-target") == "768"
    assert env["LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"] == "304"
    context, before = (int(H.flag(argv, "-c", "--ctx-size")) for argv in (timed, larger))
    assert context > 3 * before
    assert H.flag(larger, "--fit-target") != "768"
    # A flag or a variable of the user's own, and a card of another size: the launch stays as it was.
    assert typed == before_typed
    assert variable == larger
    assert card20[0] == card20[1]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_12gb_rules_leave_the_switch_alone_on_a_10gb_card(tmp_path):
    """Switch on: the 12 GB launch's least cache size once kept the drafter here, at 32,768 tokens."""
    cell = "cuda-linux|nemochonk_95b_a7b_q4kxl|v10|g4|r64|f9300"
    profiles = {
        "f9300": {
            "cuda_card": ("NVIDIA GeForce RTX 3080", "8.6"),
            "total_mib": 10240,
            "free_mib": 9300,
            "ram_mib": 65024,
            "avail_mib": 57221,
        }
    }
    env = {lc._SPILL_MTP_CACHE_ALL_ENV: "1"}
    (plan,) = H.plan_variants(
        tmp_path, [([cell], env, {"LAUNCH_PLAN_RELEASE": "1"})], profiles = profiles
    )
    argv = plan[cell][2]
    assert "--model-draft" not in argv
    assert int(H.flag(argv, "-c", "--ctx-size")) > 150_000


@pytest.mark.parametrize(
    "total_mib, file_bytes, least_mib",
    [
        (10240, IQ2_XXS, 3350),
        # Another file keeps the general rule when the switch is on: nothing else was timed on 10 GB.
        (10240, Q2_K_XL, None),
        (11264, IQ2_XXS, None),
        (12288, IQ2_XXS, 3350),
        (12288, Q2_K_XL, 4300),
    ],
)
def test_the_least_cache_is_the_one_timed_on_the_card(
    monkeypatch, total_mib, file_bytes, least_mib
):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    card = ("nemochonk", [(0, total_mib - 400)], {0: total_mib}, file_bytes)
    least = lc._spill_mtp_cache_12gb_card(*card)
    assert least == (least_mib and least_mib * 1024**2)
    monkeypatch.setenv(lc._SPILL_MTP_CACHE_ALL_ENV, "1")
    assert lc._spill_mtp_cache_12gb_card(*card) == (least if total_mib > 11776 else None)
