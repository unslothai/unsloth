# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_SPILL_MTP_CACHE_ALL: the gemma-4 "drafter alone blocks the expert cache" trade for the other all_moe MoEs
with an Auto MTP drafter, only behind a link faster than the weak-link bound. On by default for NemoChonk on one
16 GB-class CUDA card (where it was measured); 1 opts every all_moe arch and VRAM class in, 0 turns it off."""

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

import core.inference.llama_cpp as lc  # noqa: E402

# NemoChonk-Nano-95B-A7B UD-Q4_K_XL, RTX 5070 Ti 16 GB, Studio Auto (2 slots, 286720 ctx): the planner's resident
# expert share is 5.2% with the MTP reserve and 14.9% without it; the all_moe floor is 6.7% (two token sets).
NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR = 0.0524, 0.149, 0.0672
PCIE = lc._PCIE_LANE_GBPS


@pytest.mark.parametrize(
    "share_with, share_without, floor, link, expected",
    [
        # PCIe 4 x16 (5070 Ti / 4090 boards), PCIe 4 x8 (4060 Ti), PCIe 5 x8 (5060 Ti on a Gen5 board): drop.
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[4] * 16, True),
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[4] * 8, True),
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[5] * 8, True),
        # PCIe 3 x8 (5060 Ti on a Gen3 board) and the bound itself: CPU experts tie there, keep the drafter.
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, PCIE[3] * 8, False),
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, lc._MOE_CACHE_WEAK_LINK_MAX_GBPS, False),
        # An unreadable link keeps the drafter.
        (NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, None, False),
        # The cache already runs beside the drafter (24 / 32 GB): nothing to trade.
        (0.30, 0.40, NEMO_FLOOR, PCIE[4] * 16, False),
        (NEMO_FLOOR, 0.20, NEMO_FLOOR, PCIE[4] * 16, False),
        # Under the floor either way (10-12 GB): dropping the drafter buys no cache.
        (0.01, 0.05, NEMO_FLOOR, PCIE[4] * 16, False),
        # At or above the all_moe band without the drafter: the --fit split wins there.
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
    # The gemma-4 rule keeps its own band and needs no link.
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


# (idx, free MiB) rows as the planner's _detected_gpus, and the probed totals by index.
ONE_16 = ([(0, 15800)], {0: 16303})  # RTX 5070 Ti / 4080 / 5060 Ti 16 GB
ONE_16_HI = ([(0, 16500)], {0: 16376})
ONE_12 = ([(0, 11800)], {0: 12227})  # RTX 5070 / 4070 12 GB
ONE_24 = ([(0, 23900)], {0: 24564})
ONE_32 = ([(0, 31800)], {0: 32607})
TWO_16 = ([(0, 15800), (1, 15800)], {0: 16303, 1: 16303})


@pytest.mark.parametrize(
    "arch, gpus, env, expected",
    [
        # Default scope: NemoChonk on one 16 GB-class card.
        ("nemochonk", ONE_16, {}, True),
        ("nemochonk", ONE_16_HI, {}, True),
        ("nemochonk", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "auto"}, True),
        # Kill switch.
        ("nemochonk", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "0"}, False),
        ("nemochonk", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "off"}, False),
        # Unmeasured VRAM classes and multi-GPU stay off by default.
        ("nemochonk", ONE_12, {}, False),
        ("nemochonk", ONE_24, {}, False),
        ("nemochonk", ONE_32, {}, False),
        ("nemochonk", TWO_16, {}, False),
        ("nemochonk", ([], {}), {}, False),
        ("nemochonk", ([(0, 15800)], {}), {}, False),
        # Other all_moe archs stay off by default.
        ("qwen4exp", ONE_16, {}, False),
        ("qwen3next", ONE_16, {}, False),
        (None, ONE_16, {}, False),
        # The opt-in reaches every arch and VRAM class.
        ("nemochonk", ONE_12, {lc._SPILL_MTP_CACHE_ALL_ENV: "1"}, True),
        ("qwen3next", ONE_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "1"}, True),
        ("qwen3next", TWO_16, {lc._SPILL_MTP_CACHE_ALL_ENV: "on"}, True),
    ],
)
def test_default_scope(arch, gpus, env, expected):
    detected, totals = gpus
    assert lc._spill_mtp_cache_all_wanted(arch, detected, totals, env) is expected


@pytest.mark.parametrize(
    "link, expected", [(lc._PCIE_LANE_GBPS[4] * 16, True), (lc._PCIE_LANE_GBPS[3] * 8, False)]
)
def test_default_scope_still_needs_a_fast_link(link, expected):
    # NemoChonk on 16 GB is in scope by default, yet PCIe 3 x8 (5060 Ti on a Gen3 board) keeps the drafter.
    assert lc._spill_mtp_cache_all_wanted("nemochonk", *ONE_16, {}) is True
    assert (
        lc._drafter_alone_blocks_all_moe_cache(NEMO_WITH, NEMO_WITHOUT, NEMO_FLOOR, link)
        is expected
    )


def _gate_clause():
    """The ``or`` arm of the Auto drafter/cache trade's arch gate, from the planner's source."""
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
    # The scope check (env + arch + one card's VRAM, no I/O) comes first, so out of scope there is no all_moe scan
    # and no link query; the gemma arm alone decides.
    gemma_arm, all_arm = _gate_clause().values
    assert "_GEMMA_SPILL_MTP_CACHE_ENV" in ast.unparse(gemma_arm)
    assert isinstance(all_arm, ast.BoolOp) and isinstance(all_arm.op, ast.And)
    first = all_arm.values[0]
    assert (
        isinstance(first, ast.Call) and ast.unparse(first.func) == "_spill_mtp_cache_all_wanted"
    ), ast.unparse(first)
    rest = " ".join(ast.unparse(v) for v in all_arm.values[1:])
    assert "_engaged_is_mtp" in rest and "_moe_cache_all_moe" in rest
    # gemma4 never takes the new arm (its own rule and kill switch stay in charge).
    assert "not in _MOE_PIN_FOR_CACHE_ARCHS" in rest


def test_gemma_is_never_in_the_default_scope():
    assert not (lc._SPILL_MTP_CACHE_DEFAULT_ARCHS & lc._MOE_PIN_FOR_CACHE_ARCHS)


@pytest.mark.parametrize(
    "pci, links, detected, expected",
    [
        # The picked card's own link, not another card's faster one (PCIe 3 x8 picked beside PCIe 4 x16).
        (True, {0: PCIE[4] * 16, 1: PCIE[3] * 8}, [(1, 15800)], PCIE[3] * 8),
        (True, {0: PCIE[4] * 16, 1: PCIE[3] * 8}, [(0, 15800)], PCIE[4] * 16),
        # Several planned cards (=1): the slowest decides.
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
