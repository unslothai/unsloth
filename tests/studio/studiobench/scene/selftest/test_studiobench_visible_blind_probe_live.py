# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve()
_STUDIO_TESTS = _HERE.parents[3]
if str(_STUDIO_TESTS) not in sys.path:
    sys.path.insert(0, str(_STUDIO_TESTS))

from studiobench.analysis import parity as P  # noqa: E402

_DOM_JS = _STUDIO_TESTS / "studiobench" / "scene" / "dom.js"
_PARITY_JS = _STUDIO_TESTS / "studiobench" / "scene" / "parity.js"

_STOP_BUTTON = (
    '<button class="aui-composer-cancel" aria-label="Stop generating">'
    '<span class="aui-sr-only">Stop generating</span></button>'
)
_SEND_BUTTON = (
    '<button class="aui-composer-send" aria-label="Send message">'
    '<span class="aui-sr-only">Send message</span></button>'
)


def _page(
    *,
    tail: str,
    tail_running: bool,
    generating: bool,
    hook: str = "data-status",
    running_value: str = "running",
    tall: bool = False,
    user_body: str = "message 3",
    live_role: str = "assistant",
    drop_tail: bool = False,
    tail_has_parts: bool = True,
) -> str:
    rows = []
    for i in range(1, 5):
        if drop_tail and i == 4:
            # aria-setsize still says four, but the live message is unmounted.
            continue
        role = "user" if i % 2 else "assistant"
        last = i == 4
        if last:
            role = live_role
        body = tail if last else f"message {i}"
        if i == 3:
            body = user_body
        if last and not tail_has_parts:
            # thread.tsx shows only "Generating..." before the first part.
            rows.append(
                f'<div class="row" aria-posinset="{i}" aria-setsize="4">'
                f'<div data-role="{role}"><span>Generating...</span></div></div>'
            )
            continue
        status = running_value if (last and tail_running) else "complete"
        # Complete parts have data-status too, so a rename hits every message.
        attr = f'{hook}="{status}"'
        rows.append(
            f'<div class="row" aria-posinset="{i}" aria-setsize="4">'
            f'<div data-role="{role}"><div {attr}>{body}</div></div></div>'
        )
    height = "600px" if tall else "60px"
    return f"""<!doctype html><meta charset="utf-8">
<style>
  body {{ margin: 0; }}
  .aui-thread-viewport {{ height: 400px; overflow-y: auto; }}
  [data-role] {{ height: {height}; }}
</style>
<div class="aui-thread-root">
  <div class="aui-thread-viewport">{"".join(rows)}</div>
  <div class="aui-composer-root">
    <textarea aria-label="Message input"></textarea>
    {_STOP_BUTTON if generating else _SEND_BUTTON}
  </div>
</div>"""


def _skip_reason() -> str | None:
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return f"playwright is not installed: {exc}"
    return None


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason = _skip_reason() or "")


@pytest.fixture(scope = "module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            b = p.chromium.launch(args = ["--no-sandbox"])
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"chromium could not be launched: {exc}")
        yield b
        b.close()


def _capture(browser, **kw) -> dict:
    """Fresh page: set_content keeps window.__sb and its old observer."""
    page = browser.new_page(viewport = {"width": 900, "height": 700})
    try:
        page.set_content(_page(**kw))
        page.add_script_tag(content = _DOM_JS.read_text(encoding = "utf-8"))
        page.add_script_tag(content = _PARITY_JS.read_text(encoding = "utf-8"))
        got = page.evaluate("() => window.__sb.parityVisible.watch()")
        assert got.get("visible_attempted") is True, got
        page.wait_for_timeout(150)
        cap = page.evaluate("async () => await window.__sb.parityVisible.capture()")
        assert cap.get("visible_attempted") is True, cap
        return cap
    finally:
        page.close()


_SETTLED = dict(tail = "the whole reply, arrived", tail_running = False, generating = False)
# A changed status value blinds only the in-flight signal.
_BLIND = dict(
    tail = "the whole reply, arr", running_value = "streaming", tail_running = True, generating = True
)
# A removed attribute is the one blindness still detectable when windowed.
_BLIND_ATTR = dict(
    tail = "the whole reply, arr", hook = "data-state", tail_running = True, generating = True
)
_MIDSTREAM = dict(tail = "the whole reply, arr", tail_running = True, generating = True)


def test_a_blinded_treatment_is_refused_not_scored_as_a_rendering_difference(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **_BLIND)
    assert base["ever_visible"] == treat["ever_visible"] == [1, 2, 3, 4]
    assert not any(r["in_flight"] for r in base["messages"].values())
    assert not any(r["in_flight"] for r in treat["messages"].values())
    assert base["messages"]["4"]["digest"] != treat["messages"]["4"]["digest"]

    assert treat["in_flight_unplaced"] is True, treat
    assert base["in_flight_unplaced"] is False, base
    got = P.compare_visible(base, treat)
    assert got["verdict"] == P.NOT_COMPARABLE, got
    assert "could not be identified" in got["reason"]
    assert P.compare_visible(treat, base)["verdict"] == P.NOT_COMPARABLE


def test_the_same_moment_on_a_build_with_the_hook_is_still_residue(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **_MIDSTREAM)
    assert treat["messages"]["4"]["in_flight"] is True
    assert treat["in_flight_unplaced"] is False, treat
    got = P.compare_visible(base, treat)
    assert got["verdict"] == P.NOT_COMPARABLE
    assert got["not_digested"] == [4], got


def test_a_settled_pair_is_not_refused(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **_SETTLED)
    assert base["streaming"] is False and treat["streaming"] is False
    assert P.compare_visible(base, treat)["verdict"] == P.MATCH


def test_a_reply_streaming_below_the_fold_refuses_nothing(browser):
    cap = _capture(browser, **dict(_MIDSTREAM, tall = True))
    assert 4 not in cap["ever_visible"], cap["ever_visible"]
    assert cap["streaming"] is True
    assert cap["in_flight_unplaced"] is False, cap


def test_a_lost_conversation_is_still_a_finding_while_a_reply_runs(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **dict(_BLIND, tall = True))
    assert treat["in_flight_unplaced"] is True
    assert base["ever_visible"] != treat["ever_visible"]
    got = P.compare_visible(base, treat)
    assert got["verdict"] == P.DIFFER, got
    assert "DIFFERENT MESSAGES on screen" in got["reason"]


def test_a_changed_user_row_survives_the_blind_refusal(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **dict(_BLIND, user_body = "the user message, rewritten"))
    assert treat["in_flight_unplaced"] is True, treat
    assert base["messages"]["3"]["role"] == treat["messages"]["3"]["role"] == "user"
    assert base["messages"]["3"]["digest"] != treat["messages"]["3"]["digest"]
    got = P.compare_visible(base, treat)
    assert got["verdict"] == P.DIFFER, got
    assert [m for m in got["moved"] if m.startswith("ordinal 3(user)")] == got["moved"], got[
        "moved"
    ]
    assert "cannot be the reply being written" in got["reason"]


def test_the_blind_refusal_still_covers_the_assistant_rows(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **_BLIND)
    assert treat["in_flight_unplaced"] is True
    assert base["messages"]["4"]["digest"] != treat["messages"]["4"]["digest"]
    got = P.compare_visible(base, treat)
    assert got["verdict"] == P.NOT_COMPARABLE, got
    assert got["moved"] == []


def test_a_role_change_on_the_live_row_is_reported_not_elided(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **dict(_MIDSTREAM, live_role = "user"))
    assert treat["messages"]["4"]["in_flight"] is True, treat["messages"]["4"]
    assert base["messages"]["4"]["role"] == "assistant"
    assert treat["messages"]["4"]["role"] == "user"
    got = P.compare_visible(base, treat)
    assert got["verdict"] == P.DIFFER, got
    assert "ordinal 4:role assistant->user" in got["moved"], got["moved"]


def test_the_same_row_with_the_same_role_is_still_residue(browser):
    base = _capture(browser, **_SETTLED)
    treat = _capture(browser, **_MIDSTREAM)
    got = P.compare_visible(base, treat)
    assert got["verdict"] == P.NOT_COMPARABLE
    assert got["not_digested"] == [4], got


def test_a_windowed_arm_that_unmounted_the_live_row_is_not_read_as_blind(browser):
    cap = _capture(browser, **dict(_MIDSTREAM, drop_tail = True))
    assert cap["streaming"] is True
    assert cap["status_hook_present"] is True
    assert 4 not in cap["ever_visible"], cap["ever_visible"]
    assert cap["in_flight_unplaced"] is False, cap


def test_a_windowed_arm_is_still_caught_when_the_hook_itself_is_gone(browser):
    cap = _capture(browser, **dict(_BLIND_ATTR, drop_tail = True))
    assert cap["status_hook_present"] is False
    assert cap["in_flight_unplaced"] is True, cap


def test_a_full_mount_is_still_caught_when_only_the_STATUS_VALUE_changed(browser):
    cap = _capture(browser, **_BLIND)
    assert cap["status_hook_present"] is True
    assert cap["in_flight_unplaced"] is True, cap


def test_what_the_windowed_narrowing_gives_up(browser):
    """Known gap, not intended behaviour."""
    cap = _capture(browser, **dict(_BLIND, drop_tail = True))
    assert cap["status_hook_present"] is True
    assert cap["in_flight_unplaced"] is False, cap


def test_the_gap_before_the_first_part_arrives_is_not_a_blind_probe(browser):
    cap = _capture(browser, **dict(_MIDSTREAM, tail_has_parts = False))
    assert cap["streaming"] is True
    assert cap["status_hook_present"] is True
    assert cap["in_flight_unplaced"] is False, cap


def test_that_gap_is_still_caught_if_no_message_publishes_a_status_at_all(browser):
    cap = _capture(browser, **dict(_BLIND_ATTR, tail_has_parts = False))
    assert cap["status_hook_present"] is False
    assert cap["in_flight_unplaced"] is True, cap
