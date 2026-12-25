# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Numbered controls: a model can name a target, and a stale or secret one is refused."""

import pytest

from core.inference import computer_use
from core.inference.computer_use import actions as actions_mod
from core.inference.computer_use import controls, policy
from core.inference.mcp_images import split_images
from state import computer_use as state

SESSION = "chat-controls"


@pytest.fixture(autouse = True)
def desktop(monkeypatch):
    from core.inference.computer_use import backends, screen
    from utils import host_policy

    monkeypatch.setenv(backends.BACKEND_ENV, "virtual")
    backends.reset_backend()
    state.reset()
    host_policy._reset_loopback_default_state()
    host_policy.apply_stdio_mcp_loopback_default("127.0.0.1")
    chosen = {"enabled": True, "coordinates": "auto", "allowed_apps": [], "blocked_apps": []}
    monkeypatch.setattr(policy, "settings", lambda: dict(chosen))
    monkeypatch.setattr(screen, "_SETTLE_FIRST_S", 0.0)
    monkeypatch.setattr(screen, "_SETTLE_STEP_S", 0.0)
    backend = backends.get_backend()
    yield backend
    backends.reset_backend()
    state.reset()
    host_policy._reset_loopback_default_state()


def run(arguments, **kwargs):
    kwargs.setdefault("session_id", SESSION)
    return computer_use.execute_computer_tool(arguments, **kwargs)


def look():
    result = run({"action": "screenshot"}, approved = True)
    state.session(state.session_key(SESSION)).apps.add("notes")
    return result


def test_a_click_can_name_a_control_instead_of_a_point():
    parsed = actions_mod.parse_actions({"action": "click", "element": "#2"})
    assert parsed[0]["element"] == "2" and "x" not in parsed[0]
    with pytest.raises(ValueError, match = "element"):
        actions_mod.parse_actions({"action": "click"})


def test_a_screenshot_lists_numbered_controls(desktop):
    text, _images = split_images(look())
    assert "#1" in text and "Type here" in text and "OK" in text
    assert "password" not in text


def test_clicking_a_listed_control_presses_it(desktop):
    look()
    result = run({"action": "click", "element": "OK"})
    assert result.startswith("Done: Click")
    assert desktop.presses == 1


def test_typing_into_a_named_field_focuses_it_first(desktop):
    look()
    result = run({"action": "type", "element": "Type here", "text": "hello"})
    assert result.startswith("Done:")
    assert desktop.text == "hello"


def test_a_control_that_moved_is_not_clicked(desktop):
    look()
    desktop.button = (40, 40, 180, 90)
    result = run({"action": "click", "element": "2"})
    assert result.startswith("Error:") and "changed" in result
    assert desktop.presses == 0


def test_an_ambiguous_name_is_refused(desktop):
    desktop.button_name = "Type here"
    look()
    result = run({"action": "click", "element": "Type here"})
    assert result.startswith("Error:") and "more than one" in result
    assert desktop.presses == 0


def test_a_password_field_is_listed_without_its_contents_and_is_not_typed_into(desktop):
    desktop.password_shown = True
    text, _images = split_images(look())
    assert "password field" in text
    assert "secret" not in text and "should-not-be-read" not in text
    refused = run({"action": "type", "element": "password", "text": "hunter2"}, approved = True)
    # The name was stripped, so "password" does not match. The number does.
    assert refused.startswith("Error:")
    shown = state.session(state.session_key(SESSION)).controls
    number = next(item["number"] for item in shown if item["password"])
    refused = run({"action": "type", "element": str(number), "text": "hunter2"}, approved = True)
    assert refused.startswith("Error:") and "password" in refused
    assert ("type", "hunter2") not in desktop.events


def test_a_send_button_asks_before_it_is_clicked(desktop):
    desktop.button_name = "Send"
    look()
    refused = run({"action": "click", "element": "Send"})
    assert refused.startswith("Error:") and "approval" in refused
    assert desktop.presses == 0
    assert run({"action": "click", "element": "Send"}, approved = True).startswith("Done:")
    assert desktop.presses == 1
    assert policy.needs_confirmation({"action": "click", "element": "Send"}, SESSION)


def test_coordinate_clicks_still_land(desktop):
    look()
    frame = state.session(state.session_key(SESSION)).frame
    x, y = frame.from_desktop(640, 450)
    result = run({"action": "click", "x": round(x), "y": round(y)})
    assert result.startswith("Done: Click at")
    assert desktop.presses == 1


def test_a_password_manager_window_is_blacked_out(desktop):
    from core.inference.computer_use.backends import FrontWindow, virtual

    desktop.front = FrontWindow(
        app = "1Password", app_id = "virtual.1password", title = "Vault", pid = 3, bounds = virtual.WINDOW
    )
    desktop.behind = []
    look_result = run({"action": "screenshot"}, approved = True)
    _text, images = split_images(look_result)
    assert images
    import base64
    import io

    from PIL import Image

    picture = Image.open(io.BytesIO(base64.b64decode(images[0]["data"])))
    # The window body is black. The centre pixel can be the pointer drawn on top of it.
    assert picture.getpixel((picture.width // 2, picture.height // 2 - 40))[0] < 8
    assert picture.getpixel((4, 4)) != (0, 0, 0)


def test_risk_words_ignore_a_longer_unrelated_name():
    control = controls.Control(1, "button", "Sender", 0, 0, 20, 20)
    assert controls.risk_reason(control) is None
    risky = controls.Control(2, "button", "Send", 0, 0, 20, 20)
    assert controls.risk_reason(risky)
