# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The long-chat gate's WebKit leg: verdicts, known ceilings and rechecks (CI wiring: test_webkit_leg_ci.py)."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _area_matrix as am  # noqa: E402
import _webkit_leg as wk  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _cell(
    open_ms,
    close_ms = 50.0,
    frame = 40.0,
):
    return {
        "status": "OK",
        "reps": 3,
        "open_ms": open_ms,
        "open_frame": frame,
        "close_ms": close_ms,
        "close_frame": frame,
    }


def _result(
    short,
    long_,
    engine = "webkit_mac",
    mode = "default",
    surface = "browser_pane",
):
    return {
        (engine, mode, wk.SHORT): {"cells": {surface: short}},
        (engine, mode, wk.LONG): {"cells": {surface: long_}},
    }


@pytest.mark.parametrize(
    "short, long_, fails",
    [
        (150, 500, True),  # Round 11's macOS WebKit pane: 144-165 -> 460-562 ms
        (150, 180, False),
        (60, 190, False),  # over 2.5x but under 200 ms
        (300, 700, False),  # under 2.5x
    ],
)
def test_open_time_ratio(short, long_, fails):
    rows = [
        v for v in wk.judge(_result(_cell(short), _cell(long_)), known = {}) if v["metric"] == "open"
    ]
    assert [v["fail"] for v in rows] == [fails]
    if fails:
        known = {"webkit_mac:default:browser_pane:open": 4.0}
        assert not [
            v for v in wk.judge(_result(_cell(short), _cell(long_)), known = known) if v["fail"]
        ]


def test_long_frame_fails_and_can_be_pinned():
    res = _result(_cell(100, frame = 30), _cell(120, frame = 300))
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == [
        "open_frame",
        "close_frame",
    ]
    known = {
        "webkit_mac:default:browser_pane:open_frame": 350,
        "webkit_mac:default:browser_pane:close_frame": 350,
    }
    assert not [v for v in wk.judge(res, known = known) if v["fail"]]


def test_a_surface_that_stops_running_in_the_long_chat_fails():
    res = _result(_cell(100), {"status": "NOT_RUN: never reached sel"})
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == ["run"]


def test_a_long_page_that_does_not_load_fails():
    res = {("webkit_mac", "default", wk.LONG): {"error": "did not load"}}
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == ["load"]


def test_a_short_page_that_does_not_load_fails():
    res = {
        ("webkit_mac", "default", wk.SHORT): {"error": "did not load"},
        ("webkit_mac", "default", wk.LONG): {"cells": {"browser_pane": _cell(10_000)}},
    }
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == ["load"]


def test_a_surface_without_a_short_baseline_fails():
    res = _result({"status": "NOT_RUN: never reached sel"}, _cell(10_000))
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == ["run"]


def test_a_surface_that_runs_at_neither_length_fails():
    res = _result({"status": "NOT_RUN: a"}, {"status": "NOT_RUN: b"})
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == ["run"]


@pytest.mark.parametrize("ended", [True, False])
def test_a_page_is_measured_only_after_the_app_warm_up(monkeypatch, ended):
    seen = []
    monkeypatch.setattr(am, "wait_warm_up", lambda page: seen.append(page) or ended)
    mode = next(m for m in am.app_modes() if m["name"] == "default")
    page = wk.WebKitPage(MagicMock(), "http://x", wk.SHORT, mode, "webkit")
    assert seen == [page.page] and page.quiet is ended


def test_a_crashed_engine_worker_fails_every_planned_page(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("webkit did not launch")

    class _Server:
        def shutdown(self):
            pass

    monkeypatch.setattr(wk, "_engine_worker", boom)
    monkeypatch.setattr(wk.am, "serve_app", lambda dist: (_Server(), "http://x"))
    res = wk.measure(Path("."), modes = ["default"], engines = ["webkit_mac"], log = lambda *a, **k: None)
    assert set(res) == {
        ("webkit_mac", "default", wk.SHORT),
        ("webkit_mac", "default", wk.SCROLL_SHORT),
        ("webkit_mac", "default", wk.LONG),
    }
    assert all("webkit did not launch" in page["error"] for page in res.values())
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == ["load", "load", "load"]


def test_short_floor_keeps_instant_surfaces_from_inflating_the_ratio():
    v = [v for v in wk.judge(_result(_cell(5), _cell(210)), known = {}) if v["metric"] == "open"][0]
    assert v["ratio"] == pytest.approx(210 / wk.SHORT_FLOOR_MS)


def test_a_recheck_only_lowers_readings():
    first = _result(_cell(150), _cell(600, frame = 300))
    again = _result(_cell(140), _cell(400, frame = 320))
    merged = wk.lower(first, again)
    cell = merged[("webkit_mac", "default", wk.LONG)]["cells"]["browser_pane"]
    assert cell["open_ms"] == 400 and cell["open_frame"] == 300


def test_a_shorter_recheck_scroll_never_lowers_a_full_scroll_reading():
    def scroll(ms, px):
        return {
            ("webkit_mac", "default", wk.LONG): {
                "cells": {"thread_scroll": {"status": "OK", "open_ms": ms, "scrolled": px}}
            }
        }

    def got(merged):
        return merged[("webkit_mac", "default", wk.LONG)]["cells"]["thread_scroll"]

    assert got(wk.lower(scroll(900, 1200), scroll(100, 0))) == {
        "status": "OK",
        "open_ms": 900,
        "scrolled": 1200,
    }
    assert got(wk.lower(scroll(100, 343), scroll(400, 1200))) == {
        "status": "OK",
        "open_ms": 400,
        "scrolled": 1200,
    }
    assert got(wk.lower(scroll(900, 1200), scroll(400, 1200)))["open_ms"] == 400


def test_every_surface_is_a_matrix_area_with_a_timing_predicate():
    for name in wk.SURFACES:
        spec = am.AREAS[name]
        if spec["open"][0] != "scroll":
            wk.pred_js(spec["ready"], 0, "x")
        if spec.get("close"):
            wk.pred_js(spec["gone"], 1, "x")


def test_known_ceilings_name_their_fix():
    text = (Path(wk.__file__)).read_text(encoding = "utf-8")
    block = text[text.index("\nKNOWN_DEFAULT") : text.index("\nKNOWN = {")]
    for key in wk.KNOWN_DEFAULT:
        engine, mode, surface, metric = key.split(":")
        assert engine in wk.ENGINES and mode in wk.MODES and surface in wk.SURFACES
        assert metric in ("open", "close", "open_frame", "close_frame")
    if wk.KNOWN_DEFAULT:
        assert "Fix work:" in block


def test_a_frame_that_is_already_long_in_the_short_chat_is_a_mount_cost_not_a_long_chat_one():
    # WebKit on a CI runner draws a 300-600 ms frame mounting Settings at 1 turn.
    res = _result(_cell(600, frame = 400), _cell(620, frame = 450))
    assert not [v for v in wk.judge(res, known = {}) if v["fail"]]


def _scroll(
    ms,
    scrolled,
    frame = 40.0,
):
    return {"status": "OK", "reps": 3, "open_ms": ms, "open_frame": frame, "scrolled": scrolled}


def _scroll_result(
    short,
    long_,
    short_turns = None,
):
    return {
        ("webkit_linux", "default", short_turns or wk.SCROLL_SHORT): {
            "cells": {"thread_scroll": short}
        },
        ("webkit_linux", "default", wk.LONG): {"cells": {"thread_scroll": long_}},
    }


def test_the_thread_scroll_has_a_short_arm_that_can_scroll_the_whole_distance():
    assert wk.SCROLL_SHORT > wk.SHORT and wk.SCROLL_SHORT < wk.LONG
    plan = wk.WEBKIT.pages(wk.SURFACES)
    assert plan[wk.SCROLL_SHORT] == ["thread_scroll"]
    assert "thread_scroll" not in plan[wk.SHORT] and plan[wk.LONG] == wk.SURFACES
    # The Firefox leg has no thread scroll and keeps one short page.
    import _firefox_leg as ff

    assert set(ff.FIREFOX.pages(ff.FIREFOX.surfaces)) == {ff.FIREFOX.short, ff.FIREFOX.long}


def test_equal_scrolls_are_judged_on_time_against_the_scroll_short_arm():
    verdicts = wk.judge(_scroll_result(_scroll(380, 1200), _scroll(1078, 1200)), known = {})
    by = {v["metric"]: v for v in verdicts}
    assert not by["distance"]["fail"]
    assert by["open"]["fail"] and by["open"]["ratio"] == pytest.approx(1078 / 380)
    assert not [
        v
        for v in wk.judge(_scroll_result(_scroll(380, 1200), _scroll(420, 1200)), known = {})
        if v["fail"]
    ]


@pytest.mark.parametrize("short_px", [0, 343, None])
def test_a_short_arm_that_cannot_scroll_the_distance_fails_loudly(short_px):
    # Sabotage: the 1-turn chat (343 px of range) or one with none times idle frames, not scrolling;
    # its tiny ratio must not read as a pass.
    short = (
        _scroll(400, short_px)
        if short_px is not None
        else {"status": "OK", "reps": 3, "open_ms": 400.0}
    )
    verdicts = wk.judge(_scroll_result(short, _scroll(420, 1200)), known = {})
    assert [v["metric"] for v in verdicts if v["fail"]] == ["distance"]
    assert not [
        v for v in verdicts if v["metric"] == "open"
    ], "unequal scrolls are not timed against each other"
    lines = wk.table(_scroll_result(short, _scroll(420, 1200)), verdicts)
    assert any("1200 px!" in line for line in lines)


def test_a_long_arm_that_did_not_scroll_fails():
    verdicts = wk.judge(_scroll_result(_scroll(400, 0), _scroll(400, 0)), known = {})
    assert [v["metric"] for v in verdicts if v["fail"]] == ["distance"]


def test_the_thread_scroll_is_not_judged_against_the_one_turn_page():
    res = {
        ("webkit_linux", "default", wk.SHORT): {"cells": {"browser_pane": _cell(150)}},
        ("webkit_linux", "default", wk.LONG): {
            "cells": {"browser_pane": _cell(160), "thread_scroll": _scroll(400, 1200)}
        },
    }
    # Its short page is missing: no baseline, so a gap, not a pass against the wrong page.
    assert [v["metric"] for v in wk.judge(res, known = {}) if v["fail"]] == []
    res[("webkit_linux", "default", wk.SCROLL_SHORT)] = {
        "cells": {"thread_scroll": {"status": "NOT_RUN: x"}}
    }
    assert [(v["surface"], v["metric"]) for v in wk.judge(res, known = {}) if v["fail"]] == [
        ("thread_scroll", "run")
    ]


def test_no_webkit_cost_is_tolerated_today():
    assert wk.KNOWN_DEFAULT == {}
