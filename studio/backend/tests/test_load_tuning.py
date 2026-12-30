# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _launch_plan_harness as H  # noqa: E402

from core.inference import load_planner as lp  # noqa: E402
from core.inference import load_tuning as lt  # noqa: E402

LIMITS = lp.UbatchLimits(full = 2048, steps = (1536, 1024), full_min_kept = 0.9, smallest_min_kept = 0.8)


def _facts(**kw):
    card = kw.pop("card", "nvidia geforce rtx 4090")
    facts = dict(
        architecture = "qwen4exp",
        file_name = "qwen4-35b-a3b-ud-q4_k_xl-00001-of-00002.gguf",
        cards = [(0, 23200)],
        backend = lambda: "cuda",
        linux_x86 = lambda: True,
        link_gbps = lambda: 31.5,
        card_named = lambda pattern: pattern.search(card) is not None,
        block_drafter = True,
        picked_cards = None,
        tensor_parallel = False,
        ctx = 0,
        slots = 1,
        kv_type = None,
        picked_q8 = False,
        experts = (None, None),
        resident_share = None,
        switched_off = lambda _name: False,
        shared_assistant = lambda: False,
    )
    return lt.SpillFacts(**{**facts, **kw})


def _matching(**kw):
    return lt.matching(_facts(**kw), lt.SPILL_TUNING)


GEMMA = dict(
    architecture = "gemma4",
    file_name = "gemma-4-26b-a4b-it-ud-q4_k_xl.gguf",
    cards = [(0, 11000)],
    ctx = 170_000,
    kv_type = "q8_0",
    experts = (128, 8),
    resident_share = 0.25,
    shared_assistant = lambda: True,
)
TEN_GB = dict(cards = [(0, 9928)], link_gbps = lambda: lt.PCIE_3_X16_GBPS)
Q8 = dict(cards = [(0, 24100)], picked_q8 = True, slots = 2)


@pytest.mark.parametrize(
    "facts, rows",
    [
        ({}, (lt.QWEN4_4090,)),
        (dict(cards = [(0, 23552)]), (lt.QWEN4_4090,)),
        (dict(cards = [(0, 22 * 1024)]), ()),
        (dict(cards = [(0, 23200), (1, 23200)]), ()),
        (dict(cards = []), ()),
        (dict(picked_cards = [0]), (lt.QWEN4_4090,)),
        (dict(picked_cards = [1]), ()),
        (dict(block_drafter = False), ()),
        (dict(link_gbps = lambda: None), ()),
        (dict(card = "nvidia rtx 4500 ada generation"), ()),
        (Q8, (lt.QWEN4_PICKED_Q8,)),
        ({**Q8, "card": "nvidia geforce rtx 3090"}, (lt.QWEN4_PICKED_Q8,)),
        ({**Q8, "slots": 3}, ()),
        ({**Q8, "picked_q8": False}, ()),
        (TEN_GB, (lt.QWEN4_10GB,)),
        ({**TEN_GB, "cards": [(0, 11264)]}, ()),
        ({**TEN_GB, "link_gbps": lambda: 31.5}, ()),
        (dict(backend = lambda: "rocm", ctx = 65537), (lt.QWEN4_ROCM_LONG_CTX,)),
        (dict(backend = lambda: "rocm", ctx = 65536), ()),
        (GEMMA, (lt.GEMMA_PAIR,)),
        ({**GEMMA, "ctx": 169_999}, ()),
        ({**GEMMA, "resident_share": 0.5}, ()),
        ({**GEMMA, "resident_share": None}, ()),
        ({**GEMMA, "kv_type": None}, ()),
        ({**GEMMA, "slots": 2}, ()),
        ({**GEMMA, "shared_assistant": lambda: False}, ()),
    ],
)
def test_the_rows_a_load_matches(facts, rows):
    assert _matching(**facts) == rows


@pytest.mark.parametrize("facts, row", [({}, lt.QWEN4_4090), (Q8, lt.QWEN4_PICKED_Q8)])
def test_a_switch_turns_its_row_off(facts, row):
    assert _matching(**facts, switched_off = lambda name: name == row.switch) == ()


def test_a_load_that_no_row_describes_runs_no_probe():
    def probe(*_a):
        raise AssertionError("probed the host for an unrelated model")

    probes = dict.fromkeys(
        ("switched_off", "shared_assistant", "backend", "linux_x86", "link_gbps", "card_named"),
        probe,
    )
    assert _matching(architecture = "llama", **probes) == ()


def test_a_row_changes_only_the_full_step():
    kept = lambda ub, *rows: LIMITS.min_kept(ub, lambda: rows)  # noqa: E731
    assert (kept(2048), kept(1536), kept(1024)) == (0.9, 0.9, 0.8)
    assert kept(2048, lt.QWEN4_4090) == 0.88 and kept(2048, lt.QWEN4_PICKED_Q8) == 0.86
    assert kept(1536, lt.QWEN4_4090) == 0.9 and kept(1024, lt.QWEN4_4090) == 0.8
    assert kept(2048, lt.QWEN4_10GB) == 0.9


def test_only_the_full_step_looks_at_the_card():
    asked = []
    for ubatch in (512, 896, 1024, 1536, 2048):
        LIMITS.min_kept(ubatch, lambda ub = ubatch: asked.append(ub) or ())
    assert asked == [2048]


def test_the_groups_cover_every_row_once():
    grouped = [*lt.FULL_STEP_TUNING, *lt.SMALLER_STEP_TUNING, *lt.ADDED_STEP_TUNING]
    assert sorted(row.name for row in grouped) == sorted(row.name for row in lt.SPILL_TUNING)


def test_steps_a_row_rules_out():
    widths = LIMITS.steps
    assert lp.spill_ubatch_steps(widths, ()) == ([1536, 1024], [])
    assert lp.spill_ubatch_steps(widths, (lt.QWEN4_10GB,)) == ([1024], [(1536, lt.QWEN4_10GB)])
    # 1536 does not divide the batch: dropped without naming a card.
    assert lp.spill_ubatch_steps(widths, (lt.QWEN4_ROCM_LONG_CTX,)) == ([1024], [])


def test_a_settled_row_survives_a_failed_probe_but_not_another_load():
    unread = {**Q8, "link_gbps": lambda: None}
    ask = lambda **kw: lt.matching(_facts(**kw), lt.SPILL_TUNING, lt.PICKED_Q8_TUNING)  # noqa: E731
    assert _matching(**unread) == () and ask(**unread) == (lt.QWEN4_PICKED_Q8,)
    assert ask(**{**unread, "slots": 3}) == ask(**{**unread, "block_drafter": False}) == ()


def test_a_lookup_cannot_leave_a_fact_out():
    with pytest.raises(TypeError, match = "resident_share"):
        facts = dataclasses.asdict(_facts())
        lt.SpillFacts(**{k: v for k, v in facts.items() if k != "resident_share"})


def test_every_row_can_take_effect():
    for row in lt.SPILL_TUNING:
        # The first lookup of these runs before the context is planned.
        assert not row.picked_q8 or (row.above_ctx < 0 and row.resident_share is None), row.name
        assert not row.skip_ubatches or row.switch, row.name
        assert set(row.skip_ubatches) <= set(LIMITS.steps), row.name
        assert all(512 < ub < LIMITS.full for ub in row.add_ubatches), row.name
        assert not row.batch_ubatches or row.add_ubatches, row.name


def test_every_row_changes_something():
    defaults = {f.name: f.default for f in dataclasses.fields(lt.SpillTuning)}
    for row in lt.SPILL_TUNING:
        effects = ("min_kept", "skip_ubatches", "divides", "add_ubatches")
        assert any(getattr(row, name) != defaults[name] for name in effects), row.name


QWEN4 = dict(architecture = "qwen4exp", quant = "ud-q4_k_xl", backend = "cuda")
UNTIMED = dict(
    cuda_card = ("NVIDIA RTX 4500 Ada Generation", "8.9"),
    total_mib = 24564,
    free_mib = 23200,
)
# (hardware, profile, the groups a new entry joins, the entry)
NEW_ENTRIES = {
    "full": (
        "v24|g4",
        UNTIMED,
        ["FULL_STEP_TUNING"],
        dict(
            card = "rtx 4500 ada",
            free_mib = [22528, 23552],
            min_link_gbps = lt.PCIE_4_X8_GBPS,
            above_ctx = 100_000,
            kv_type = "q8_0",
            resident_share = [0.01, 0.99],
            min_kept = 0.8,
        ),
    ),
    "picked_q8": (
        "v24|g4",
        {**UNTIMED, "free_mib": 24100, "kv": "q8_0"},
        ["PICKED_Q8_TUNING", "FULL_STEP_TUNING"],
        dict(card = "rtx 4500 ada", picked_q8 = True, block_drafter = True, min_kept = 0.8),
    ),
    "added": (
        "v10|g3",
        H.PROFILES["rows_txt16"],
        ["ADDED_STEP_TUNING"],
        dict(resident_share = [0.01, 0.99], add_ubatches = [1280], batch_ubatches = 2),
    ),
}


@pytest.fixture(scope = "module")
def launches(tmp_path_factory):
    H.needs_fork()
    profiles, ids = {}, {}
    for kind, (hardware, profile, groups, entry) in NEW_ENTRIES.items():
        row = {**QWEN4, "name": kind, **entry}
        profiles[kind] = profile
        profiles[f"{kind}_new"] = {**profile, "tuning": {group: [row] for group in groups}}
        for name in (kind, f"{kind}_new"):
            ids[name] = f"cuda-linux|qwen4_35b_a3b_q4kxl|{hardware}|r64|{name}"
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("new_entries"),
        [(list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles,
    )
    return {name: rows[cell][2] for name, cell in ids.items()}


@pytest.mark.parametrize(
    "kind, before, after", [("full", 1536, 2048), ("picked_q8", 1536, 2048), ("added", 1024, 1280)]
)
def test_a_new_entry_changes_the_launch_without_new_loader_code(launches, kind, before, after):
    ubatch = lambda name: int(H.flag(launches[name], "--ubatch-size"))  # noqa: E731
    assert (ubatch(kind), ubatch(f"{kind}_new")) == (before, after)


def test_an_added_step_sets_its_batch(launches):
    assert H.flag(launches["added_new"], "-b", "--batch-size") == "2560"
