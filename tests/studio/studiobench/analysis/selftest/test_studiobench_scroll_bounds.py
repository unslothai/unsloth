# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

_STUDIO_TESTS = Path(__file__).resolve().parents[3]
if str(_STUDIO_TESTS) not in sys.path:
    sys.path.insert(0, str(_STUDIO_TESTS))

from studiobench.analysis import behaviour as B  # noqa: E402
from studiobench.analysis import parity as P  # noqa: E402


def _capture(
    mounted: int,
    total: int,
    digest: str = "d",
) -> dict:
    return {
        "parity_attempted": True,
        "root_kind": "thread",
        "digest": digest,
        "chars": 100,
        "messages": [
            {"i": i, "role": "assistant", "digest": f"{digest}{i}", "chars": 10}
            for i in range(mounted)
        ],
        "overlays": [],
        "styles": {"elements": mounted, "digest": "s", "capped": False},
        "mounted_messages": mounted,
        "thread_total": total,
    }


def _row(action: str, capture: dict, **expect) -> dict:
    return {
        "row_type": "action",
        "action": action,
        "ran": True,
        "expect_ok": True,
        "expect": dict(expect),
        "timings": {},
        "parity": capture,
        "census": {"viewport_scroll_height": 10_000},
    }


def _scroll_row(
    mounted,
    *,
    fraction = 1.0,
    bottom = 9_200,
    commanded = 5_880,
    client = None,
):
    row = _row(
        "scroll_after",
        _capture(mounted, 18),
        travel_fraction = fraction,
        travelled_px = round(fraction * commanded),
        commanded_px = commanded,
        bottom = bottom,
    )
    if client is not None:
        row["census"]["viewport_client_height"] = client
    return row


def test_an_extent_inside_the_declared_allowance_is_not_reported_broken():
    base = _scroll_row(18, bottom = 9_200, client = 800)
    treat = _scroll_row(6, bottom = 8_600, client = 800)
    treat["census"]["viewport_scroll_height"] = 9_400  # 6% out: inside EXTENT_TOLERANCE
    got = B.compare_behaviour(base, treat)
    assert got["verdict"] == P.MATCH, got
    checks = {c["invariant"]: c for c in got["checks"]}
    assert checks["scroll_bottom_agrees"]["ok"] is True, checks["scroll_bottom_agrees"]
    assert checks["scroll_extent"]["ok"] is True, checks["scroll_extent"]


def test_an_extent_outside_the_declared_allowance_is_still_reported_broken():
    base = _scroll_row(18, bottom = 9_200, client = 800)
    treat = _scroll_row(6, bottom = 4_200, client = 800)
    treat["census"]["viewport_scroll_height"] = 5_000
    got = B.compare_behaviour(base, treat)
    assert got["verdict"] == B.BROKEN, got
    assert "scroll_bottom_agrees" in got["reason"], got


def test_the_extent_is_reconstructed_so_both_checks_answer_about_one_scrollbar():
    """Extent is bottom plus client height, so both checks measure one scrollbar."""
    base = _scroll_row(18, bottom = 9_200, client = 800)
    treat = _scroll_row(6, bottom = 8_600, client = 800)
    treat["census"]["viewport_scroll_height"] = 9_400
    checks = {c["invariant"]: c for c in B.compare_behaviour(base, treat)["checks"]}
    assert "6.0% drift" in checks["scroll_bottom_agrees"]["detail"], checks
    assert "6.0% drift" in checks["scroll_extent"]["detail"], checks
    assert "scroll extent" in checks["scroll_bottom_agrees"]["detail"], checks


def test_a_payload_with_no_client_height_falls_back_and_says_so():
    base = _scroll_row(18, bottom = 9_200)
    treat = _scroll_row(6, bottom = 9_100)
    checks = {c["invariant"]: c for c in B.compare_behaviour(base, treat)["checks"]}
    assert "no client height on both arms" in checks["scroll_bottom_agrees"]["detail"], checks
    assert checks["scroll_bottom_agrees"]["ok"] is True, checks


def test_one_arm_missing_its_client_height_does_not_compare_an_extent_with_a_bottom():
    base = _scroll_row(18, bottom = 1_200, client = 800)
    treat = _scroll_row(18, bottom = 1_200)
    for row in (base, treat):
        row["census"]["viewport_scroll_height"] = 2_000
    got = B.compare_behaviour(base, treat)
    checks = {c["invariant"]: c for c in got["checks"]}
    assert checks["scroll_bottom_agrees"]["ok"] is True, checks
    assert "1200.0 vs 1200.0" in checks["scroll_bottom_agrees"]["detail"], checks
    assert got["verdict"] == P.MATCH, got


def test_client_heights_that_disagree_are_not_treated_as_a_shared_offset():
    base = _scroll_row(18, bottom = 9_200, client = 800)
    treat = _scroll_row(18, bottom = 8_000, client = 2_000)
    got = B.compare_behaviour(base, treat)
    checks = {c["invariant"]: c for c in got["checks"]}
    assert checks["scroll_bottom_agrees"]["ok"] is False, checks
    assert "client heights differ: 800.0 vs 2000.0" in checks["scroll_bottom_agrees"]["detail"]
    assert checks["scroll_extent"]["ok"] is True, checks
    assert got["verdict"] == B.BROKEN, got


def test_client_heights_that_agree_are_still_treated_as_a_shared_offset():
    base = _scroll_row(18, bottom = 9_200, client = 800)
    treat = _scroll_row(6, bottom = 8_600, client = 800)
    treat["census"]["viewport_scroll_height"] = 9_400
    checks = {c["invariant"]: c for c in B.compare_behaviour(base, treat)["checks"]}
    assert "scroll extent 10000.0 vs 9400.0" in checks["scroll_bottom_agrees"]["detail"], checks
    assert checks["scroll_bottom_agrees"]["ok"] is True, checks


def test_a_gesture_that_overshot_its_command_is_reported():
    base = _scroll_row(18, fraction = 1.0, bottom = 9_200, client = 800)
    treat = _scroll_row(6, fraction = 2.0, bottom = 9_200, client = 800)
    got = B.compare_behaviour(base, treat)
    assert got["verdict"] == B.BROKEN, got
    assert "scroll_travelled:treatment" in got["reason"], got


def test_an_ordinary_estimate_correction_still_passes_the_ceiling():
    base = _scroll_row(18, fraction = 1.0, bottom = 9_200, client = 800)
    treat = _scroll_row(6, fraction = 1.1, bottom = 9_200, client = 800)
    got = B.compare_behaviour(base, treat)
    assert got["verdict"] == P.MATCH, got
    checks = {c["invariant"]: c for c in got["checks"]}
    assert "allowed 0.9 to 1.170" in checks["scroll_travelled:treatment"]["detail"], checks


def test_the_ceiling_grants_the_tolerance_against_the_extent_not_against_bottom():
    """The ceiling applies EXTENT_TOLERANCE to the extent, not to bottom."""
    base = _scroll_row(18, fraction = 1.0, bottom = 9_200, client = 800)
    inside = _scroll_row(6, fraction = 1.16, bottom = 9_200, client = 800)
    got = B.compare_behaviour(base, inside)
    assert got["verdict"] == P.MATCH, got
    checks = {c["invariant"]: c for c in got["checks"]}
    assert (
        "of the pair's 10000.0 px reference extent"
        in checks["scroll_travelled:treatment"]["detail"]
    )

    outside = _scroll_row(6, fraction = 1.171, bottom = 9_200, client = 800)
    beyond = B.compare_behaviour(base, outside)
    assert beyond["verdict"] == B.BROKEN, beyond
    assert "scroll_travelled:treatment" in beyond["reason"], beyond


def test_the_ceiling_and_the_extent_check_enforce_one_tolerance_on_one_quantity():
    base = _scroll_row(18, fraction = 1.0, bottom = 9_200, client = 800)
    treat = _scroll_row(6, fraction = (5_880 + 950) / 5_880, bottom = 8_250, client = 800)
    treat["census"]["viewport_scroll_height"] = 9_050

    got = B.compare_behaviour(base, treat)
    checks = {c["invariant"]: c for c in got["checks"]}
    assert checks["scroll_extent"]["ok"] is True, checks
    assert "9.5% drift, 10% allowed" in checks["scroll_extent"]["detail"], checks
    assert checks["scroll_travelled:treatment"]["ok"] is True, checks
    assert "allowed 0.9 to 1.170" in checks["scroll_travelled:treatment"]["detail"], checks
    assert (
        "of the pair's 10000.0 px reference extent"
        in (checks["scroll_travelled:treatment"]["detail"])
    ), checks

    beyond = _scroll_row(6, fraction = (5_880 + 1_060) / 5_880, bottom = 8_250, client = 800)
    beyond["census"]["viewport_scroll_height"] = 9_050
    worse = B.compare_behaviour(base, beyond)
    assert worse["verdict"] == B.BROKEN, worse
    assert "scroll_travelled:treatment" in worse["reason"], worse


def test_an_arm_with_no_extent_does_not_borrow_its_partners_ceiling():
    """A ceiling borrowed from the partner arm could invent a failure."""
    base = _scroll_row(18, fraction = 1.0, bottom = 9_200, client = 800)
    treat = _scroll_row(6, fraction = 2.0, bottom = None, client = 800)
    treat["census"]["viewport_scroll_height"] = None

    checks = {c["invariant"]: c for c in B.compare_behaviour(base, treat)["checks"]}
    assert checks["scroll_travelled:treatment"]["ok"] is True, checks
    assert "NO CEILING" in checks["scroll_travelled:treatment"]["detail"], checks


def test_the_lower_bound_still_catches_a_gesture_that_was_snapped_back():
    base = _scroll_row(18, fraction = 1.0, bottom = 9_200, client = 800)
    treat = _scroll_row(6, fraction = 0.1, bottom = 9_200, client = 800)
    assert B.compare_behaviour(base, treat)["verdict"] == B.BROKEN


def test_a_row_with_no_extent_gets_the_lower_bound_and_no_ceiling():
    """A zero ceiling would fail every correct arm."""
    base = _scroll_row(18, fraction = 1.0, bottom = 9_200, client = 800)
    treat = _scroll_row(6, fraction = 2.0, bottom = 9_200, client = 800)
    del treat["expect"]["bottom"]
    del base["expect"]["bottom"]
    checks = {c["invariant"]: c for c in B.compare_behaviour(base, treat)["checks"]}
    assert checks["scroll_travelled:treatment"]["ok"] is True, checks
    assert "NO CEILING" in checks["scroll_travelled:treatment"]["detail"], checks
