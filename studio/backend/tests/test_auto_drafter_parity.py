# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import datetime
import re
from pathlib import Path

import pytest

GOLDEN = Path(__file__).parent / "fixtures" / "launch_plan" / "golden.txt"
KINDS = ("dspark", "dflash", "mtp")
AMD_GROUPS = {
    "rocm-linux": "cuda-linux",
    "rocm-win": "cuda-win",
    "vulkan-linux": "cuda-linux",
}
# (AMD group, model, VRAM GB, RAM GB) -> reason; delete an entry once its plan matches.
ALLOWED: dict[tuple[str, str, int, int], str] = {
    ("vulkan-linux", "inkling2_mini_q4kxl_dspark", 24, 32): "DSpark costs too much context",
    ("rocm-linux", "qwen4_35b_a3b_q4kxl", 12, 32): "too many experts in RAM for MTP",
    ("rocm-win", "qwen4_35b_a3b_q4kxl", 12, 32): "too many experts in RAM for MTP",
    # Radeon run due 2026-12-31: then these draft too, or the reason is a number.
    (
        "rocm-linux",
        "qwen4_35b_a3b_iq3xxs",
        8,
        32,
    ): "MTP with a small expert cache: Radeon run due 2026-12-31",
    (
        "vulkan-linux",
        "qwen4_35b_a3b_iq3xxs",
        8,
        32,
    ): "MTP with a small expert cache: Radeon run due 2026-12-31",
    # 2 drafts beside a small expert cache: with ROCm they write 4% slower at this size, since Studio keeps 113,920 tokens
    # there and only 13% of the experts fit (R9700 held to a 10 GB card). Vulkan is being measured.
    (
        "rocm-linux",
        "qwen4_35b_a3b_q4kxl",
        10,
        32,
    ): "MTP is slower so far: next Radeon run due 2026-12-31",
    (
        "vulkan-linux",
        "qwen4_35b_a3b_q4kxl",
        10,
        32,
    ): "MTP with a small expert cache: Radeon run due 2026-12-31",
    **{
        (group, model, vram, ram): "MTP, DFlash2 not measured with experts in RAM"
        for group in AMD_GROUPS
        for model, vram in (("qwen4_35b_a3b_iq3xxs", 16), ("qwen4_35b_a3b_q4kxl", 24))
        for ram in ((32,) if group == "vulkan-linux" else (16, 32, 64))
    },
}


def _kind(spec: str) -> str:
    return next((k for k in KINDS if re.search(rf"(^|,){k}\b", spec)), "none")


def _auto_plans(text: str) -> dict[tuple[str, str, int, int], str]:
    plans = {}
    for line in text.splitlines():
        cell, _, plan = line.partition("  ")
        parts = cell.split("|")
        spec = re.search(r"\bspec=(\S+)", plan)
        if len(parts) == 6 and parts[5] == "auto" and spec:
            group, model, vram, _gen, ram, _profile = parts
            plans[(group, model, int(vram[1:]), int(ram[1:]))] = _kind(spec.group(1))
    return plans


def _mismatches(plans):
    out = {}
    for (group, *cell), amd in plans.items():
        nvidia = plans.get((AMD_GROUPS.get(group), *cell), "none")
        if nvidia != "none" and amd != nvidia:
            out[(group, *cell)] = f"NVIDIA {nvidia}, AMD {amd}"
    return out


def _overdue(allowed, today):
    due = {c: re.search(r"due (\d{4}-\d\d-\d\d)", why) for c, why in allowed.items()}
    return [c for c, m in due.items() if m and today.isoformat() > m[1]]


def test_no_allowed_plan_is_overdue():
    late = _overdue(ALLOWED, datetime.date.today())
    assert (
        not late
    ), f"the date in ALLOWED has passed, let these draft or give the measured reason: {late}"


def test_an_overdue_plan_is_seen():
    allowed = {"dated": "Radeon run due 2026-12-31", "measured": "MTP is slower"}
    assert _overdue(allowed, datetime.date(2026, 12, 31)) == []
    assert _overdue(allowed, datetime.date(2027, 1, 1)) == ["dated"]


def test_amd_auto_drafts_like_nvidia():
    plans = _auto_plans(GOLDEN.read_text(encoding = "utf-8"))
    compared = [c for c in plans if (AMD_GROUPS.get(c[0]), *c[1:]) in plans]
    assert {c[0] for c in compared} == set(AMD_GROUPS)
    found = _mismatches(plans)
    new = {c: why for c, why in found.items() if c not in ALLOWED}
    assert not new, f"Auto drafts differently on AMD without a reason in ALLOWED: {new}"
    stale = [c for c in ALLOWED if c not in found]
    assert not stale, f"these plans match now, delete them from ALLOWED: {stale}"


@pytest.mark.parametrize(
    "amd, ok",
    [
        ("dflash:3+md", True),
        ("ngram-mod:24/48/64,dflash:7+md", True),
        ("mtp:2", False),
        ("none", False),
    ],
)
def test_the_check_sees_a_lost_drafter(amd, ok):
    text = (
        "cuda-linux|m|v24|g4|r64|auto  c=1 spec=dflash:3+md fit=on\n"
        f"rocm-linux|m|v24|g4|r64|auto  c=1 spec={amd} fit=on\n"
    )
    assert (_mismatches(_auto_plans(text)) == {}) is ok
