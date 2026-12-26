# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The long-chat gate's area matrix covers every appearance mode and every keyboard-opened surface."""

import http.server
import re
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _area_matrix as am  # noqa: E402

MODEL = am.MODEL_TS.read_text(encoding = "utf-8")
MATERIALS = am.parse_registry(MODEL, "MATERIALS")
LENS_MODES = am.parse_registry(MODEL, "LENS_MODES")


def test_registries_are_what_the_app_sanitizes_with():
    # A value outside these lists is dropped by the store, so they are every mode a user can pick.
    assert "MATERIALS.includes(" in MODEL and "LENS_MODES.includes(" in MODEL
    assert (
        am.DEFAULT["material"] in MATERIALS
        and am.DEFAULT["lens"] in LENS_MODES
        and am.GLASS in MATERIALS
    )


def test_every_material_and_lens_mode_is_measured():
    modes = am.modes(MATERIALS, LENS_MODES)
    names = {m["name"] for m in modes}
    for material in MATERIALS:
        if material != am.DEFAULT["material"]:
            assert material in names, f"material {material} is not in the area matrix"
    for lens in LENS_MODES:
        if lens != am.DEFAULT["lens"]:
            assert any(
                m["set"]["lens"] == lens for m in modes
            ), f"lens mode {lens} is not in the area matrix"
    assert {
        "name": "aurora",
        "base": "default",
        "set": {**am.DEFAULT, "material": "aurora"},
    } in am.modes(MATERIALS + ["aurora"], LENS_MODES)


def test_every_mode_is_measured_at_the_short_length():
    jobs = am.plan(am.app_modes(), "default", full = False)
    assert {m["name"] for t, m, _ in jobs if t == am.SHORT} == {m["name"] for m in am.app_modes()}
    assert [m["name"] for t, m, _ in jobs if t == am.LONG] == ["default"]
    for t, m, areas in jobs:
        # every material runs every area; a setting layered on one runs the areas it changes
        assert areas == (am.with_deps(am.VARIANT_AREAS) if am.is_variant(m) else list(am.AREAS))
    # an area that reuses an open dialog brings the area that opened it
    assert "settings_tabs" in am.with_deps(["settings_scroll"])
    assert set(am.VARIANT_AREAS) <= set(am.AREAS)
    full = am.plan(am.app_modes(), "all", full = True)
    assert len(full) == 2 * len(am.app_modes()) and all(a == list(am.AREAS) for _, _, a in full)


def test_every_keyboard_shortcut_is_an_area_or_says_why_not():
    ids = am.shortcut_ids(am.SHORTCUTS_TS.read_text(encoding = "utf-8"))
    listed = set(am.SHORTCUT_AREAS) | {i for group in am.SHORTCUT_NOT_AREAS.values() for i in group}
    missing = [i for i in ids if i not in listed]
    assert not missing, (
        f"new keyboard shortcut(s) {missing}: add each to SHORTCUT_AREAS in tests/studio/_area_matrix.py with the area "
        "that measures what it opens (add an area if none does), or to SHORTCUT_NOT_AREAS with the reason"
    )
    stale = listed - set(ids)
    assert not stale, f"shortcuts listed in _area_matrix.py that no longer exist: {sorted(stale)}"
    assert set(am.SHORTCUT_AREAS.values()) <= set(am.AREAS)


def test_coverage_matcher():
    triggers = {
        "dropdown-menu-trigger:Chat options": 1,
        "reasoning-trigger:Worked for 3s": 40,
        "context-menu-trigger:Gate 40 turns": 1,
        "popover-trigger:Request failed (404)": 1,
        "dropdown-menu-trigger:Brand new menu": 1,
    }
    assert am.uncovered(triggers) == ["dropdown-menu-trigger:Brand new menu"]


@pytest.fixture
def length_blocking(monkeypatch):
    """The paint / main-thread length rule as it judges once LENGTH_TIME_BLOCKING is switched on."""
    monkeypatch.setattr(am, "LENGTH_TIME_BLOCKING", True)


def _page(cells):
    return {"cells": {a: {"status": "OK", **c} for a, c in cells.items()}}


def _result(pages):
    return {"pages": pages, "modes": {m["name"]: m for m in am.app_modes()}, "areas": ["a"]}


@pytest.mark.parametrize(
    "short, long_, fails",
    [(1000, 1000, False), (1000, 5000, True), (100, 1000, False), (4000, 7000, False)],
)
def test_length_check(short, long_, fails, monkeypatch):
    monkeypatch.setattr(am, "COUNT_FLOOR", 3000)
    pages = {
        (am.SHORT, "default"): _page({"a": {"elements": short, "layout_objects": 0, "cpu_ms": 10}}),
        (am.LONG, "default"): _page({"a": {"elements": long_, "layout_objects": 0, "cpu_ms": 10}}),
    }
    rows = [
        v
        for v in am.judge(_result(pages), known = "")
        if v["kind"] == "length" and v["metric"] == "elements"
    ]
    assert [v["fail"] for v in rows] == [fails]
    if fails:
        assert not [v for v in am.judge(_result(pages), known = "length:a=6") if v["fail"]]


@pytest.mark.parametrize(
    "base, mode, fails", [(100, 300, False), (100, 500, True), (10, 60, False)]
)
def test_appearance_check(base, mode, fails, monkeypatch):
    monkeypatch.setattr(am, "MAX_RATIO", 4.0)
    monkeypatch.setattr(am, "CPU_FLOOR_MS", 80.0)
    pages = {
        (am.SHORT, "default"): _page({"a": {"elements": 10, "cpu_ms": base}}),
        (am.SHORT, "frosted"): _page({"a": {"elements": 10, "cpu_ms": mode}}),
    }
    rows = [
        v
        for v in am.judge(_result(pages), known = "")
        if v["kind"] == "appearance" and v["metric"] == "cpu_ms"
    ]
    assert [v["fail"] for v in rows] == [fails]


# Highest readings on the GitHub runners the gate uses: identical code spans about 1.35x across 25
# runs; scrolls pause the Glass blur (glass-motion.ts), so worst readings fell from 8.3x (thread)
# and 14.0x (Settings) to at most 4.9x in local and runner runs.
RUNNER_READINGS = [
    ("liquid", "thread_scroll", 2.8),
    ("blurred", "settings_scroll", 2.9),
    ("liquid", "type", 3.3),
    (am.GLASS, "message_click", 4.0),
    ("liquid", "message_click", 3.5),
    (am.GLASS, "api_monitor", 1.8),
]


@pytest.mark.parametrize("mode, area, ratio", RUNNER_READINGS)
def test_shipped_ceilings_clear_runner_noise_but_not_a_real_regression(
    mode, area, ratio, monkeypatch
):
    monkeypatch.setattr(am, "MAX_RATIO", 4.0)

    def verdict(r):
        pages = {
            (am.SHORT, "default"): _page({area: {"elements": 10, "cpu_ms": 100}}),
            (am.SHORT, mode): _page({area: {"elements": 10, "cpu_ms": 100 * r}}),
        }
        result = {**_result(pages), "areas": [area]}
        [row] = [
            v
            for v in am.judge(result, known = am.KNOWN_DEFAULT)
            if v["kind"] == "appearance" and v["metric"] == "cpu_ms" and v["mode"] == mode
        ]
        return row["fail"]

    assert not verdict(
        ratio
    ), f"{mode}:{area} at {ratio}x, a reading main already gets, fails the shipped ceiling"
    assert verdict(
        ratio * 1.5
    ), f"{mode}:{area} at 1.5x main's worst reading still passes; the ceiling catches nothing"


def test_glass_ceilings_are_named_per_area_and_hold_the_api_monitor_fix(monkeypatch):
    monkeypatch.setattr(am, "MAX_RATIO", 4.0)
    limits = am.known_limits(am.KNOWN_DEFAULT)
    assert not [
        k for k in limits if k[1] == "*"
    ], "a wildcard ceiling hides every area's glass cost"
    assert not [
        k for k in limits if k[1] == "message_click"
    ], "message_click needs no ceiling once reset() presses no Escape for an expanded section"
    for mode in ("frosted", "blurred", "liquid", am.GLASS):
        pages = {
            (am.SHORT, "default"): _page({"api_monitor": {"elements": 10, "cpu_ms": 80}}),
            # The fade coming back: 240 ms, 3x the default's 80 ms.
            (am.SHORT, mode): _page({"api_monitor": {"elements": 10, "cpu_ms": 240}}),
        }
        result = {**_result(pages), "areas": ["api_monitor"]}
        [row] = [
            v
            for v in am.judge(result, known = am.KNOWN_DEFAULT)
            if v["kind"] == "appearance" and v["metric"] == "cpu_ms"
        ]
        assert row["fail"], f"{mode}: the API monitor's fade coming back passes the gate"


def test_an_area_that_stops_running_fails():
    pages = {
        (am.SHORT, "default"): _page({"a": {"elements": 10, "cpu_ms": 10}}),
        (am.SHORT, "frosted"): {"cells": {"a": {"status": "NOT_RUN: control not found"}}},
    }
    [bad] = [v for v in am.judge(_result(pages), known = "") if v["fail"]]
    assert bad["kind"] == "broken" and bad["mode"] == "frosted"
    pages[(am.SHORT, "default")] = {"cells": {"a": {"status": "NOT_RUN: control not found"}}}
    assert any(
        v["kind"] == "broken" and v["mode"] == "default" for v in am.judge(_result(pages), known = "")
    )


def test_trace_windows_split_by_marks():
    ev = [
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1, "args": {"name": "CrRendererMain"}},
        {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "Renderer"}},
        {
            "ph": "I",
            "name": "TimeStamp",
            "ts": 100,
            "pid": 1,
            "tid": 1,
            "args": {"data": {"message": "gate:begin:a"}},
        },
        {
            "ph": "X",
            "name": "UpdateLayoutTree",
            "cat": "devtools.timeline",
            "ts": 110,
            "dur": 2000,
            "pid": 1,
            "tid": 1,
            "args": {"elementCount": 7},
        },
        {
            "ph": "X",
            "name": "RunTask",
            "cat": "toplevel",
            "ts": 105,
            "dur": 5000,
            "tdur": 4000,
            "pid": 1,
            "tid": 1,
        },
        {
            "ph": "I",
            "name": "TimeStamp",
            "ts": 9000,
            "pid": 1,
            "tid": 1,
            "args": {"data": {"message": "gate:end:a"}},
        },
        {
            "ph": "X",
            "name": "UpdateLayoutTree",
            "cat": "devtools.timeline",
            "ts": 9500,
            "dur": 1000,
            "pid": 1,
            "tid": 1,
            "args": {"elementCount": 99},
        },
    ]
    row = am.split_trace(ev)["a"]
    assert row["elements"] == 7 and row["cpu_ms"] == 4.0 and row["longest_task_ms"] == 5.0


def test_owner_token_shows_every_settings_tab():
    import base64
    import json

    # Same decode as sessionAccount() in features/auth/account-session.ts.
    payload = am.auth_token().split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert (
        isinstance(claims["sub"], str)
        and claims["role"] == "owner"
        and claims["exp"] > 4_000_000_000
    )
    # Every tab the dialog declares, so a parse that drops tabs fails here and a new tab needs no edit.
    dialog = (am.SRC / "features" / "settings" / "settings-dialog.tsx").read_text(encoding = "utf-8")
    block = re.search(r"SETTINGS_TABS[^=]*=\s*\[(.*?)^\]", dialog, re.S | re.M)
    declared = re.findall(r'\bid:\s*"([a-z0-9-]+)"', block.group(1) if block else dialog)
    assert len(declared) > 10 and sorted(am.settings_tabs()) == sorted(declared)


_TABS = len(am.settings_tabs())


class _FakePage:
    def __init__(self, result):
        self.result = result

    def evaluate(
        self,
        script,
        arg = None,
    ):
        return self.result


@pytest.mark.parametrize(
    "got, ok, words",
    [
        ({"count": _TABS, "missing": [], "failed": []}, True, ""),
        ({"count": 13, "missing": [], "failed": []}, False, f"only 13 of {_TABS}"),
        ({"count": _TABS, "missing": ["agents"], "failed": []}, False, "never committed"),
        ({"count": _TABS, "missing": [], "failed": ["data"]}, False, "error boundary"),
    ],
)
def test_settings_tabs_area_fails_when_a_panel_is_not_measured(got, ok, words):
    page = object.__new__(am.Page)
    page.page, page.last_error = _FakePage(got), ""
    assert page.act(("tabs", None)) is ok
    assert words in page.last_error


@pytest.mark.parametrize(
    "where, moved, ok",
    [
        ("thread", am.SCROLL_PX, True),
        ("thread", 343, False),  # a 1-turn chat: idle frames, not a scroll
        ("thread", None, False),
        ("dialog", 300, True),  # Settings scrolls what it has
    ],
)
def test_a_thread_scroll_that_cannot_scroll_the_whole_distance_is_not_a_reading(where, moved, ok):
    page = object.__new__(am.Page)
    page.page, page.last_error = _FakePage(moved), ""
    assert page.act(("scroll", where)) is ok
    assert page.scrolled == moved


def test_the_webkit_leg_judges_scroll_distance_itself():
    import _webkit_leg as wk

    page = object.__new__(wk.WebKitPage)
    page.page, page.last_error = _FakePage(343), ""
    assert page.act(("scroll", "thread")) is True and page.scrolled == 343


class _Closed(Exception):
    pass


class _SweepFails:
    applied, errors = {}, []

    def __init__(self, *args):
        pass

    def sweep(self, areas):
        raise _Closed("Target page, context or browser has been closed")

    def close(self):
        raise _Closed("already closed")


def _jobs():
    modes = {m["name"]: m for m in am.app_modes()}
    return [
        (am.SHORT, modes["default"], ["type"]),
        (am.SHORT, modes["frosted"], ["type"]),
        (am.LONG, modes["default"], ["type"]),
    ]


def test_a_page_that_breaks_mid_sweep_fails_the_gate():
    out: dict = {}
    am._run_jobs(
        None, _jobs()[:2], "http://x", out, lambda *a, **k: None, 0.0, page_factory = _SweepFails
    )
    assert set(out) == {(am.SHORT, "default"), (am.SHORT, "frosted")}
    assert all("error" in v and "_Closed" in v["error"] for v in out.values())
    # a page no worker reported is an error too
    am.fill_missing(out, _jobs())
    assert "no result" in out[(am.LONG, "default")]["error"]
    result = {"pages": out, "modes": {m["name"]: m for m in am.app_modes()}, "areas": ["type"]}
    broken = [v for v in am.judge(result, known = "") if v["fail"]]
    assert {(v["turns"], v["mode"]) for v in broken} == set(out)


def test_missing_default_page_fails_coverage(monkeypatch):
    out = {(t, m["name"]): {"error": "measuring the page failed: _Closed"} for t, m, _ in _jobs()}
    fake = {
        "pages": out,
        "modes": {m["name"]: m for m in am.app_modes()},
        "areas": ["type"],
        "seconds": 0.0,
    }
    monkeypatch.setattr(am, "measure", lambda *a, **k: fake)
    lines, failures, details, _ = am.run(Path("unused"), [])
    assert any("no popup-trigger list" in f for f in failures)
    assert sum("measuring the page failed" in f for f in failures) == len(out)


def test_a_length_failure_that_appears_after_a_recheck_is_measured_again(
    monkeypatch, length_blocking
):
    # CI (message_menu, Liquid 3D): a failed appearance check rechecked only the short page, which
    # then exposed a length failure on a long reading nobody had measured again.
    cell = lambda cpu, main: {
        "elements": 10,
        "layout_objects": 0,
        "cpu_ms": cpu,
        "main_ms": main,
        "paint_ms": 5,
    }
    pages = {
        (am.SHORT, "default"): _page({"type": cell(100, 90)}),
        (am.SHORT, "frosted"): _page({"type": cell(2000, 506)}),
        (am.LONG, "default"): _page({"type": cell(110, 100)}),
        (am.LONG, "frosted"): _page({"type": cell(400, 354)}),
    }
    fake = {
        "pages": pages,
        "modes": {m["name"]: m for m in am.app_modes()},
        "areas": ["type"],
        "seconds": 0.0,
    }
    monkeypatch.setattr(am, "measure", lambda *a, **k: fake)
    calls = []

    def remeasure(result, items, log):
        calls.append(sorted(items))
        for turns, mode, area in items:
            reading = {"status": "OK", "elements": 10, "layout_objects": 0, "paint_ms": 5}
            reading.update(
                {"cpu_ms": 200, "main_ms": 95}
                if turns == am.SHORT
                else {"cpu_ms": 220, "main_ms": 120}
            )
            result["pages"][(turns, mode)]["cells"][area].setdefault("again", []).extend(
                [reading] * am.RECHECKS
            )

    monkeypatch.setattr(am, "remeasure", remeasure)
    _, failures, _, _ = am.run(Path("unused"), [], log = lambda *a, **k: None)
    assert calls[0] == [(am.SHORT, "frosted", "type")]
    assert calls[1] == [(am.LONG, "frosted", "type")]
    assert not [f for f in failures if "costs more as the chat grows" in f]


def test_an_appearance_failure_that_appears_after_a_recheck_is_measured_again(monkeypatch):
    # CI, main, Liquid 3D at 200 turns: a background-thread burst hit every look of the sweep;
    # another mode's failure rechecked only the default page, so Liquid 3D was judged 6.5x against
    # 6x, though its own recheck reads 1.6x.
    cell = (
        lambda cpu: {
            "elements": 70,
            "layout_objects": 200,
            "cpu_ms": cpu,
            "main_ms": 60,  # flat, so the paint / CPU length rule (rechecked even report-only) stays out of it
            "paint_ms": 15,
        }
    )
    pages = {
        (am.SHORT, "default"): _page({"type": cell(150)}),
        (am.SHORT, "frosted"): _page({"type": cell(160)}),
        (am.SHORT, am.GLASS): _page({"type": cell(230)}),
        (am.LONG, "default"): _page({"type": cell(1266)}),
        (am.LONG, "frosted"): _page({"type": cell(9000)}),
        (am.LONG, am.GLASS): _page({"type": cell(1005)}),
    }
    fake = {
        "pages": pages,
        "modes": {m["name"]: m for m in am.app_modes()},
        "areas": ["type"],
        "seconds": 0.0,
    }
    monkeypatch.setattr(am, "measure", lambda *a, **k: fake)
    calm = {"default": 154, "frosted": 300, am.GLASS: 250}
    calls = []

    def remeasure(result, items, log):
        calls.append(sorted(items))
        for turns, mode, area in items:
            for name in ("default", mode):
                reading = {"status": "OK", **cell(calm[name])}
                result["pages"][(turns, name)]["cells"][area].setdefault("again", []).extend(
                    [reading] * am.RECHECKS
                )

    monkeypatch.setattr(am, "remeasure", remeasure)
    _, failures, _, _ = am.run(Path("unused"), [], log = lambda *a, **k: None)
    assert calls[0] == [(am.LONG, "frosted", "type")]
    assert calls[1] == [(am.LONG, am.GLASS, "type")]
    assert not [f for f in failures if "makes area type cost" in f]


def test_every_area_opened_by_a_shortcut_or_toggle_proves_it_happened():
    # A key press always "succeeds"; only a visible change shows the app acted on it.
    for name, spec in am.AREAS.items():
        if spec["open"] and spec["open"][0] == "key":
            assert (
                spec["ready"][0] != "settle"
            ), f"{name}: shortcut area must wait for what it opens"
            if spec.get("close"):
                assert (
                    spec["gone"][0] != "settle"
                ), f"{name}: shortcut area must wait for what it closes"
    assert (
        am.AREAS["sidebar_toggle"]["ready"][0] == "changed"
        and am.AREAS["sidebar_toggle"]["gone"][0] == "restored"
    )
    assert am.AREAS["api_monitor"]["ready"] == ("sel", '[data-testid="api-monitor-panel"]')
    assert am.AREAS["rename_chat"]["ready"] == ("overlay",)


def test_message_click_is_a_trusted_click_that_must_move_focus():
    spec = am.AREAS["message_click"]
    assert spec["open"][0] == "pclick" and spec["ready"][0] == "focusin"


def _matches(selector: str, attrs: dict) -> bool:
    term = r'(:not\()?\[([\w-]+)(?:(\$?=)"?([^"\]]*)"?)?\]\)?'

    def simple(op, name, value):
        have = attrs.get(name)
        if op is None:
            return have is not None
        return have is not None and (have.endswith(value) if op == "$=" else have == value)

    for alt in selector.split(","):
        alt = alt.strip()
        if alt == "[cmdk-root]" or re.fullmatch(f"(?:{term})+", alt):
            parts = re.findall(term, alt)
            if all(simple(op or None, n, v) != bool(neg) for neg, n, op, v in parts):
                return True
        else:
            raise AssertionError(f"_matches cannot read {alt!r}; extend it")
    return False


@pytest.mark.parametrize(
    "attrs, overlay",
    [
        ({"data-slot": "collapsible-content", "data-state": "open"}, False),
        ({"data-slot": "accordion-content", "data-state": "open"}, False),
        ({"data-slot": "reasoning-content", "data-state": "open"}, False),
        ({"data-slot": "tool-fallback-content", "data-state": "open"}, False),
        ({"data-slot": "tool-group-content", "data-state": "open"}, False),
        ({"data-slot": "dropdown-menu-content", "data-state": "open"}, True),
        ({"data-slot": "popover-content", "data-state": "open"}, True),
        ({"data-slot": "select-content", "data-state": "open"}, True),
        ({"data-slot": "dialog-content", "data-state": "open"}, True),
        ({"role": "dialog"}, True),
        ({"role": "menu"}, True),
        ({"cmdk-root": ""}, True),
        ({"data-slot": "popover-content", "data-state": "closed"}, False),
    ],
)
def test_an_expanded_section_is_not_an_overlay(attrs, overlay):
    assert _matches(am.OVER, attrs) == overlay, attrs
    assert f"const OVER = '{am.OVER}'" in am.PROBE


def test_area_status_needs_open_and_close():
    spec = {"ready": ("overlay",), "gone": ("overlay_gone",)}
    assert am.area_status(spec, True, True) == "OK"
    assert am.area_status(spec, False, True).startswith("NOT_RUN: never reached overlay")
    assert "overlay_gone after closing" in am.area_status(spec, True, False)


def test_an_area_without_a_complete_trace_window_is_not_ok():
    ev = [
        {
            "ph": "I",
            "name": "TimeStamp",
            "ts": 100,
            "pid": 1,
            "tid": 1,
            "args": {"data": {"message": "gate:begin:a"}},
        },
        {
            "ph": "I",
            "name": "TimeStamp",
            "ts": 900,
            "pid": 1,
            "tid": 1,
            "args": {"data": {"message": "gate:end:a"}},
        },
        # b lost its end mark (a full trace buffer drops the tail)
        {
            "ph": "I",
            "name": "TimeStamp",
            "ts": 1000,
            "pid": 1,
            "tid": 1,
            "args": {"data": {"message": "gate:begin:b"}},
        },
    ]
    counters = am.split_trace(ev)
    assert "a" in counters and "b" not in counters
    cells = am.finish_cells(
        ["a", "b", "c"], {"a": "OK", "b": "OK", "c": "NOT_RUN: control not found"}, {}, counters
    )
    assert cells["a"]["status"] == "OK"
    assert cells["b"]["status"].startswith("NOT_RUN: its trace window is incomplete")
    assert cells["c"]["status"] == "NOT_RUN: control not found"
    # and the default page's incomplete area fails the gate instead of reading as zero cost
    pages = {(am.SHORT, "default"): {"cells": cells}}
    result = {
        "pages": pages,
        "modes": {m["name"]: m for m in am.app_modes()},
        "areas": ["a", "b", "c"],
    }
    assert {v["area"] for v in am.judge(result, known = "") if v["fail"]} == {"b", "c"}


class _LosesData:
    applied, errors, page = {}, [], None
    losses = 0

    def __init__(self, *args):
        pass

    def sweep(self, areas):
        if _LosesData.losses > 0:
            _LosesData.losses -= 1
            raise am.TraceDataLoss("Chromium reported trace data loss")
        return {a: {"status": "OK", "cpu_ms": 1.0} for a in areas}

    def close(self):
        pass


def test_trace_data_loss_is_retried_once_then_fails():
    modes = {m["name"]: m for m in am.app_modes()}
    job = [(am.LONG, modes["frosted"], ["type"])]
    _LosesData.losses = 1
    out: dict = {}
    am._run_jobs(None, job, "http://x", out, lambda *a, **k: None, 0.0, page_factory = _LosesData)
    assert out[(am.LONG, "frosted")]["cells"]["type"]["status"] == "OK"
    _LosesData.losses = 2
    out = {}
    am._run_jobs(None, job, "http://x", out, lambda *a, **k: None, 0.0, page_factory = _LosesData)
    assert "TraceDataLoss" in out[(am.LONG, "frosted")]["error"]


def test_trace_buffer_holds_a_long_page():
    # a 200-turn sweep collects ~200k events (~60-100 MB); the buffer must be well above that
    assert am.TRACE_BUFFER_KB >= 200 * 1024


def test_settings_ready_marker_is_set_from_inside_the_panel_suspense():
    # A marker on the pane outside <Suspense> names the selected tab even while the Loading fallback
    # shows; it must come from a layout effect in the resolved panel subtree instead.
    import re

    src = (am.SRC / "features" / "settings" / "settings-dialog.tsx").read_text(encoding = "utf-8")
    suspense = re.search(r"<Suspense\b.*?</Suspense>", src, re.S).group(0)
    assert re.search(
        r"<PanelCommitted\b[^>]*>\s*<Tab\b", suspense
    ), "the panel must render inside PanelCommitted"
    committed = re.search(r"function PanelCommitted\b.*?\n}\n", src, re.S).group(0)
    # rendered by the resolved subtree itself, so the Suspense fallback removes it
    assert re.search(r"<span hidden[^>]*data-settings-panel-ready=\{tab\}", committed)
    assert (
        "data-settings-panel=" not in src
    ), "a pane-level marker would read ready before the panel resolves"
    assert "data-settings-panel-ready=" in am.TABS and "data-settings-panel-failed" in am.TABS


@pytest.mark.parametrize(
    "short, long_, fails",
    [
        (15, 104, True),  # Round 11's Settings paint behind the overlay at 1 vs 150 turns
        (100, 240, False),  # under 2.5x
        (10, 55, False),  # over 2.5x, but under 50 ms more
        (40, 140, True),
    ],
)
def test_paint_length_check(short, long_, fails, length_blocking):
    pages = {
        (am.SHORT, "default"): _page(
            {"a": {"elements": 10, "layout_objects": 0, "cpu_ms": 10, "paint_ms": short}}
        ),
        (am.LONG, "default"): _page(
            {"a": {"elements": 10, "layout_objects": 0, "cpu_ms": 10, "paint_ms": long_}}
        ),
    }
    rows = [v for v in am.judge(_result(pages), known = "") if v["metric"] == "paint_ms"]
    assert [v["fail"] for v in rows] == [fails]
    if fails:
        assert not [v for v in am.judge(_result(pages), known = "paint:a=8") if v["fail"]]
        assert not [v for v in am.judge(_result(pages), known = "paint@default:a=8") if v["fail"]]


def test_paint_length_check_keeps_the_cheapest_reading():
    # A recheck that reads lower clears a noisy first reading (the minimum of the sweeps is judged).
    long_cell = {
        "elements": 10,
        "layout_objects": 0,
        "cpu_ms": 10,
        "paint_ms": 300,
        "again": [{"status": "OK", "paint_ms": 30, "cpu_ms": 10}],
    }
    pages = {
        (am.SHORT, "default"): _page(
            {"a": {"elements": 10, "layout_objects": 0, "cpu_ms": 10, "paint_ms": 20}}
        ),
        (am.LONG, "default"): _page({"a": long_cell}),
    }
    assert not [v for v in am.judge(_result(pages), known = "") if v["fail"]]


@pytest.mark.parametrize("metric", ["paint_ms", "main_ms"])
def test_length_ratio_divides_by_the_median_short_reading(metric, length_blocking):
    # CI, reasoning_toggle (Liquid 3D): short readings 23 / 34 / 49 ms, long 76 ms. The cheapest short
    # reading (23) made it 3.3x; over the median (34) it is 2.2x and passes.
    short_cell = {
        "elements": 10,
        "layout_objects": 0,
        metric: 23,
        "again": [{"status": "OK", metric: 49}, {"status": "OK", metric: 34}],
    }
    long_cell = {
        "elements": 10,
        "layout_objects": 0,
        metric: 90,
        "again": [{"status": "OK", metric: 76}],
    }
    pages = {
        (am.SHORT, "default"): _page({"a": short_cell}),
        (am.LONG, "default"): _page({"a": long_cell}),
    }
    rows = [
        v
        for v in am.judge(_result(pages), known = "")
        if v["metric"] == metric and v["kind"] == "length"
    ]
    assert [(v["value"], v["base_value"], v["fail"]) for v in rows] == [(76, 34, False)]
    # A real growth still fails over the same median: 34 -> 300 ms is 8.8x and 266 ms more.
    long_cell = {
        "elements": 10,
        "layout_objects": 0,
        metric: 310,
        "again": [{"status": "OK", metric: 300}],
    }
    pages[(am.LONG, "default")] = _page({"a": long_cell})
    rows = [
        v
        for v in am.judge(_result(pages), known = "")
        if v["metric"] == metric and v["kind"] == "length"
    ]
    assert [(v["value"], v["base_value"], v["fail"]) for v in rows] == [(300, 34, True)]


def test_cpu_length_growth_needs_the_cpu_floor_as_well_as_the_ratio(length_blocking):
    # GitHub runner, Liquid 3D tool_toggle after rechecks: 51 -> 132 ms is 2.6x but only 81 ms more, inside
    # the 2-core runner spread for message-level actions; paint keeps the 50 ms floor.
    def rows(short, long):
        cells = lambda v: {
            "elements": 10,
            "layout_objects": 0,
            "main_ms": v,
            "paint_ms": v,
            "again": [{"status": "OK", "main_ms": v, "paint_ms": v}],
        }
        pages = {
            (am.SHORT, "default"): _page({"a": cells(short)}),
            (am.LONG, "default"): _page({"a": cells(long)}),
        }
        return {
            v["metric"]: v["fail"]
            for v in am.judge(_result(pages), known = "")
            if v["kind"] == "length" and v["metric"] in ("main_ms", "paint_ms")
        }

    assert am.length_floor_ms("main_ms") == am.TIME_LENGTH_CPU_FLOOR_MS == 250
    assert am.length_floor_ms("paint_ms") == am.TIME_LENGTH_FLOOR_MS == 50
    assert rows(51, 132) == {"main_ms": False, "paint_ms": True}
    # The synthetic per-message walk on a menu open: about +1 s at 200 turns.
    assert rows(547, 1535) == {"main_ms": True, "paint_ms": True}


def test_length_time_checks_block_by_default():
    # Blocking since the length cells are judged on fresh-page rechecks (no spilled-over first reading).
    assert am.LENGTH_TIME_BLOCKING is True
    assert not [
        k for k in am.known_limits(am.KNOWN_DEFAULT) if k[0].split("@")[0] in ("cpu", "paint")
    ], "paint / CPU length ceilings were for single first readings; rechecks replace them"


def test_length_time_checks_can_report_only(monkeypatch):
    monkeypatch.setattr(am, "LENGTH_TIME_BLOCKING", False)
    pages = {
        (am.SHORT, "default"): _page(
            {
                "a": {
                    "elements": 10,
                    "layout_objects": 0,
                    "cpu_ms": 80,
                    "main_ms": 80,
                    "paint_ms": 15,
                }
            }
        ),
        (am.LONG, "default"): _page(
            {
                "a": {
                    "elements": 10,
                    "layout_objects": 0,
                    "cpu_ms": 90,
                    "main_ms": 400,
                    "paint_ms": 104,
                }
            }
        ),
    }
    result = _result(pages)
    verdicts = am.judge(result, known = "")
    rows = [v for v in verdicts if v["kind"] == "length" and v["metric"] in ("paint_ms", "main_ms")]
    assert [(v["metric"], v["would_fail"], v["fail"]) for v in rows] == [
        ("paint_ms", True, False),
        ("main_ms", True, False),
    ]
    # Even report-only, rechecked at both lengths: a first LONG reading carries spilled work.
    assert am.recheck_keys(verdicts) == [(am.SHORT, "default", "a"), (am.LONG, "default", "a")]
    text = "\n".join(am.table(result, verdicts))
    assert "would fail (report-only, not failing the gate): default/a paint 15->104 ms" in text


def test_cpu_length_check(length_blocking):
    pages = {
        (am.SHORT, "default"): _page(
            {"a": {"elements": 10, "layout_objects": 0, "cpu_ms": 80, "main_ms": 80}}
        ),
        (am.LONG, "default"): _page(
            {"a": {"elements": 10, "layout_objects": 0, "cpu_ms": 400, "main_ms": 400}}
        ),
    }
    rows = [
        v
        for v in am.judge(_result(pages), known = "")
        if v["metric"] == "main_ms" and v["kind"] == "length"
    ]
    assert [v["fail"] for v in rows] == [True]


def _stream_result(pages):
    return {"pages": pages, "modes": {m["name"]: m for m in am.app_modes()}, "areas": ["stream"]}


@pytest.mark.parametrize(
    "short, long_, fails",
    # main reads 1.4-2.1x for a 2 s stream; 3x is the limit; a small absolute rise never fails
    [(2500, 5200, False), (2500, 9000, True), (40, 180, False), (2500, 7400, False)],
)
def test_stream_is_judged_on_cpu_growth_with_the_chat(short, long_, fails):
    cell = lambda cpu: {"elements": 1200, "layout_objects": 3000, "cpu_ms": cpu}
    pages = {
        (am.SHORT, "default"): _page({"stream": cell(short)}),
        (am.LONG, "default"): _page({"stream": cell(long_)}),
    }
    rows = [
        v
        for v in am.judge(_stream_result(pages), known = "")
        if v["kind"] == "length" and v["metric"] == "cpu_ms"
    ]
    assert [v["fail"] for v in rows] == [fails]
    counts = [v for v in am.judge(_stream_result(pages), known = "") if v["metric"] == "elements"]
    assert counts and not any(v["fail"] for v in counts), "flat counts never fail"


def test_stream_area_is_last_sends_a_fixed_reply_and_waits_for_its_end():
    assert list(am.AREAS)[-2:] == [
        "stream",
        "wait",
    ], "each adds a turn, so they run after every other area"
    spec = am.AREAS["stream"]
    assert spec["setup"] == ("compose", am.STREAM_PROMPT)
    assert spec["open"] == ("key", "Enter") and spec["ready"] == ("streamed", am.STREAM_END)
    frames = am.stream_frames()
    text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames if "choices" in f)
    assert text.rstrip().endswith(am.STREAM_END), "the end text is the last thing drawn"
    assert "```python" in text and "- item 5" in text, "prose, a code fence and a list"
    assert any(f["choices"][0]["delta"].get("reasoning_content") for f in frames if "choices" in f)
    kinds = [f.get("type") for f in frames]
    assert kinds.count("tool_start") == 1 and kinds.count("tool_end") == 1
    assert frames[-1]["choices"][0]["finish_reason"] == "stop"
    assert am.stream_frames() == frames, "deterministic"


def test_the_stub_health_settles_the_hardware_verdict():
    # An unsettled verdict leaves the Train row spinner running, which made every measured action pay
    # an IntersectionObserver pass over the whole chat on each frame (env.ts capabilitiesUnknown).
    health = am.Api(2).bodies["/api/health"]
    assert health.get("version") and health.get("chat_only") is False
    assert not health.get("hardware_detecting") and not health.get("hardware_detection_deferred")


def test_the_stub_has_a_resident_model_and_saves_the_streamed_turn():
    api = am.Api(2)
    assert api.bodies["/api/inference/status"]["active_model"]

    class Route:
        def __init__(self, method, path):
            self.request = type("R", (), {"method": method, "url": "http://x" + path})()
            self.got = None

        def fulfill(
            self,
            status,
            content_type = None,
            body = "",
        ):
            self.got = status

    put = Route("PUT", f"/api/chat/threads/{api.rec['id']}/messages/abc")
    api.handle(put)
    assert put.got == 200
    other = Route("PUT", "/api/chat/threads/other/messages")
    api.handle(other)
    assert other.got == 404, "only the seeded thread's saves are answered"


def test_stream_wait_is_cheap_while_the_reply_streams():
    # polled inside the measured window: no DOM walk until the shim has sent its last frame
    body = am.STREAMED.split("if (!window.__gateStreamDone) return false;")
    assert len(body) == 2 and "querySelector" not in body[0]
    assert "__gateStreamDone = true" in am.STREAM_SHIM


def _length_run(monkeypatch, first_long_main, again_long_main):
    """am.run on one area whose main-thread time is 130 ms at SHORT turns; the LONG reading is
    first_long_main, then again_long_main on each fresh-page recheck."""
    cell = lambda main: {
        "elements": 10,
        "layout_objects": 0,
        "cpu_ms": 200,
        "main_ms": main,
        "paint_ms": 5,
    }
    pages = {
        (am.SHORT, "default"): _page({"chat_row_menu": cell(130)}),
        (am.LONG, "default"): _page({"chat_row_menu": cell(first_long_main)}),
    }
    fake = {
        "pages": pages,
        "modes": {m["name"]: m for m in am.app_modes()},
        "areas": ["chat_row_menu"],
        "seconds": 0.0,
    }
    monkeypatch.setattr(am, "measure", lambda *a, **k: fake)
    calls = []

    def remeasure(result, items, log):
        calls.append(sorted(items))
        for turns, mode, area in items:
            reading = {"status": "OK", **cell(130 if turns == am.SHORT else again_long_main)}
            result["pages"][(turns, mode)]["cells"][area].setdefault("again", []).extend(
                [reading] * am.RECHECKS
            )

    monkeypatch.setattr(am, "remeasure", remeasure)
    _, failures, _, _ = am.run(Path("unused"), [], log = lambda *a, **k: None)
    return calls, [f for f in failures if "costs more as the chat grows" in f]


def test_a_spilled_over_first_long_reading_clears_on_recheck(monkeypatch, length_blocking):
    # Gate order, 200 turns: chat_row_menu read 404-518 ms on its first reading and 178-268 ms on a
    # fresh page (130 ms at 40 turns); the work belonged to the areas run before it.
    calls, failures = _length_run(monkeypatch, first_long_main = 470, again_long_main = 220)
    assert calls == [
        [(am.SHORT, "default", "chat_row_menu"), (am.LONG, "default", "chat_row_menu")]
    ]
    assert failures == []


def test_length_growth_that_survives_rechecks_fails(monkeypatch, length_blocking):
    calls, failures = _length_run(monkeypatch, first_long_main = 470, again_long_main = 450)
    assert len(calls) == 1
    assert len(failures) == 1 and "area chat_row_menu (default)" in failures[0]


def test_an_area_under_the_limit_costs_no_recheck(monkeypatch, length_blocking):
    calls, failures = _length_run(monkeypatch, first_long_main = 250, again_long_main = 250)
    assert calls == [] and failures == []


@pytest.mark.parametrize(
    "ambient, fails",
    [
        ([], False),
        ([{"name": "spin", "easing": "linear", "where": "svg.animate-spin"}], True),
    ],
)
def test_ambient_animation_check(ambient, fails, monkeypatch):
    monkeypatch.setattr(am, "AMBIENT_ALLOWED", {})
    pages = {
        (am.SHORT, "default"): _page({"a": {"elements": 10, "cpu_ms": 10, "ambient": ambient}})
    }
    rows = [v for v in am.judge(_result(pages), known = "") if v["kind"] == "ambient"]
    assert [v["fail"] for v in rows] == ([True] if fails else [])
    if fails:
        monkeypatch.setattr(am, "AMBIENT_ALLOWED", {"spin": "measured, harmless"})
        assert not [v for v in am.judge(_result(pages), known = "") if v["kind"] == "ambient"]


def test_an_allowed_ambient_animation_still_fails_in_a_blend_mode():
    glint = {"name": "generating-glint", "easing": "ease-in-out", "where": "span.generating-glint"}
    assert glint["name"] in am.AMBIENT_ALLOWED
    for blend, fails in (("normal", False), ("lighten", True)):
        cell = {"elements": 10, "cpu_ms": 10, "ambient": [{**glint, "blend": blend}]}
        pages = {(am.SHORT, "default"): _page({"a": cell})}
        rows = [v for v in am.judge(_result(pages), known = "") if v["kind"] == "ambient"]
        assert [v["fail"] for v in rows] == ([True] if fails else [])
        assert not fails or "mix-blend-mode: lighten" in rows[0]["why"]


def test_the_waiting_label_glint_has_no_blend_mode():
    # A blend mode on the display-rate glint made `wait` with motion on read 4-4.7x the default look on CI.
    css = (Path(__file__).resolve().parents[2] / "studio/frontend/src/index.css").read_text(
        encoding = "utf-8"
    )
    rules = re.findall(r"([^{}]*\.generating-glint[^{}]*)\{([^{}]*)\}", css)
    assert any("animation: generating-glint" in body for _, body in rules)
    assert not [sel.strip() for sel, body in rules if "mix-blend-mode" in body]


def test_the_desktop_frame_is_measured_against_plain_glass():
    frame = [m for m in am.app_modes() if m["set"].get("frame")]
    assert [(m["name"], m["base"]) for m in frame] == [(f"{am.GLASS}+desktop-frame", am.GLASS)]
    assert "idle" in am.VARIANT_AREAS and "wait" in am.VARIANT_AREAS


def test_every_allowed_ambient_animation_still_exists():
    css = (Path(__file__).resolve().parents[2] / "studio/frontend/src/index.css").read_text(
        encoding = "utf-8"
    )
    for name, why in am.AMBIENT_ALLOWED.items():
        assert why and f"@keyframes {name} " in css, name


# Staging reading at head 894c6c3 on main fd27497: idle read 35 ms in the default look (123 ms the run before), the
# holiday palettes 257-288 ms (their snow and embers run by design), solid+dark 214 ms.
@pytest.mark.parametrize(
    "mode_ms, fails", [(214, False), (288, False), (35 + 150, False), (450, True), (900, True)]
)
def test_idle_ratio_starts_at_its_base_floor(mode_ms, fails, monkeypatch):
    monkeypatch.setattr(am, "MAX_RATIO", 4.0)
    monkeypatch.setattr(am, "CPU_FLOOR_MS", 150.0)
    pages = {
        (am.SHORT, "default"): _page({"idle": {"elements": 10, "cpu_ms": 35}}),
        (am.SHORT, "frosted"): _page({"idle": {"elements": 10, "cpu_ms": mode_ms}}),
    }
    result = {**_result(pages), "areas": ["idle"]}
    [row] = [
        v
        for v in am.judge(result, known = "")
        if v["kind"] == "appearance" and v["metric"] == "cpu_ms"
    ]
    assert row["fail"] is fails


def test_the_page_server_holds_every_request_a_page_opens_at_once():
    # Nothing accepts here, so only the listen queue answers: past it a connection is refused or times out.
    server = am.AppServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    waiting = []
    try:
        for _ in range(40):
            waiting.append(socket.create_connection(server.server_address, timeout = 3))
    finally:
        for connection in waiting:
            connection.close()
        server.server_close()
    assert len(waiting) == 40


def _quiet_after(per_sample):
    """Samples wait_quiet took on a page that runs `per_sample` ms of script in each, then none."""
    clock = {"n": 0}

    def wait(ms):
        assert ms == am.QUIET_SAMPLE_MS
        clock["n"] += 1

    quiet = am.wait_quiet(lambda: sum(per_sample[: clock["n"]]), wait)
    return quiet, clock["n"]


def test_a_page_is_measured_only_after_its_startup_work():
    # Script ms per 250 ms after load, read on main for solid+palette-gingerbread.
    startup = [2, 4, 5, 134, 158, 33, 80, 33, 15, 0, 0, 5, 2, 5, 25, 3]
    quiet, taken = _quiet_after(startup)
    assert quiet and taken == 7 + am.QUIET_SAMPLES


def test_a_page_that_never_rests_is_measured_at_the_limit():
    # A decoration's steady few ms per sample counts as rest; endless work does not.
    assert _quiet_after([8] * 100) == (True, am.QUIET_SAMPLES)
    assert _quiet_after([200] * 1000) == (False, am.QUIET_LIMIT_MS // am.QUIET_SAMPLE_MS)


def test_the_gate_waits_for_the_mark_the_app_sets_when_its_warm_up_ends():
    chat = Path(am.__file__).resolve().parents[2] / "studio/frontend/src/components/assistant-ui"
    warm_up = (chat / "grammar-prewarm.ts").read_text(encoding = "utf-8")
    assert f'PREWARM_DONE_MARK = "{am.WARM_UP_DONE}"' in warm_up
    thread = (chat / "thread.tsx").read_text(encoding = "utf-8")
    assert "performance.mark(PREWARM_DONE_MARK)" in thread


def test_a_page_measured_while_busy_is_named_in_the_log():
    glass = next(m for m in am.app_modes() if m["name"] == "frosted")
    _LosesData.losses, said = 0, []
    for quiet in (True, False):
        factory = type("_Quiet", (_LosesData,), {"quiet": quiet})
        am._run_jobs(
            None,
            [(am.SHORT, glass, ["type"])],
            "http://x",
            {},
            lambda line, **k: said.append(line),
            0.0,
            page_factory = factory,
        )
    assert ["still busy" in line for line in said] == [False, True]
