# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Who may use computer use, and what it asks about or refuses: no sandbox holds the desktop."""

from __future__ import annotations

import contextlib
import contextvars
import re
import sys
import time
from typing import Any, Iterator, Optional

from .actions import INPUT_OPS
from .backends import Backend, FrontWindow, get_backend
from .keys import Chord, chord_text

ENABLED_SETTING_KEY = "computer_use_enabled"
COORDINATES_SETTING_KEY = "computer_use_coordinates"
MODE_SETTING_KEY = "computer_use_mode"
ALLOWED_APPS_SETTING_KEY = "computer_use_allowed_apps"
BLOCKED_APPS_SETTING_KEY = "computer_use_blocked_apps"
COORDINATE_SETTINGS = ("auto", "pixels", "grid")
# legacy is the screenshot and x/y tool Studio already shipped. harness lists controls and may ask a decision model.
MODE_SETTINGS = ("legacy", "harness")
MAX_ALLOWED_APPS = 100
_MAX_APP_NAME_CHARS = 80

# Families named here answer on a 0-1000 grid whatever the picture's size.
_GRID_MODEL_RE = re.compile(
    r"qwen[-_ ]?3(?:\.\d+)?[-_ ]?vl|qwen3vl|qwen[-_ ]?(?:3\.[5-9]|[4-9])(?!\d)|gemma[-_ ]?4(?!\d)"
    r"|ui[-_ ]?tars(?![-_ ]?1\.5)|gemini|nemotron[-_ ]?3\.5|muse[-_ ]|internvl"
    r"|glm[-_ ]?(?:4\.\d|5(?:\.\d)?)v|doubao|seed[-_ ]?\d",
    re.IGNORECASE,
)

# Image towers measured answering in picture pixels; every newer local family measured uses the grid.
_PIXEL_ENCODERS = frozenset({"qwen2vl_merger", "qwen2.5vl_merger", "qwen2_vl", "qwen2_5_vl"})

_TERMINALS = (
    "terminal", "iterm", "warp", "kitty", "alacritty", "wezterm", "ghostty", "konsole", "xterm",
    "tilix", "terminator", "powershell", "pwsh", "conhost", "mintty", "tabby", "command prompt",
    "git bash",
)  # fmt: skip
_SECRETS = (
    "1password", "bitwarden", "keepass", "keychain", "lastpass", "dashlane", "enpass",
    "passwords", "seahorse", "kwallet", "authenticator", "credential",
)  # fmt: skip
_SYSTEM = (
    "system settings", "system preferences", "systempreferences", "systemsettings", "regedit",
    "control panel", "taskmgr", "task manager", "gnome-control-center", "disk utility",
    "diskutility", "script editor", "scripteditor", "automator", "activity monitor",
    "activitymonitor", "installer",
)  # fmt: skip
_PROTECTED = (
    "securityagent", "coreservicesuiagent", "usernotificationcenter", "loginwindow",
    "authorizationhost", "polkit", "pinentry", "askpass", "gcr-prompter", "kdesu", "consent",
    "credentialuibroker",
)  # fmt: skip
# Cinnamon's shut-down, restart and log-out dialog is "Cinnamon-session-quit.py".
_SESSION_DIALOGS = ("session-quit",)
_EXACT = {"cmd": "a terminal", "wt": "a terminal", "hyper": "a terminal", "mmc": "a system tool"}

# Whole names, since "arc" or "edge" inside another app's name is not a browser.
_BROWSERS = frozenset(
    {
        "google chrome", "chrome", "chromium", "firefox", "safari", "microsoft edge", "msedge",
        "brave browser", "brave", "opera", "vivaldi", "arc", "zen", "orion", "librewolf",
        "waterfox", "duckduckgo", "tor browser", "com.google.chrome", "org.mozilla.firefox",
        "com.apple.safari", "com.microsoft.edgemac", "com.brave.browser",
        "company.thebrowser.browser", "com.operasoftware.opera", "com.vivaldi.vivaldi",
    }
)  # fmt: skip
_OWN_TITLE_RE = re.compile(r"(?:^|[-–—|] )Unsloth(?: [-–—|]|$)")
_OWN_APP_IDS = ("ai.unsloth.studio",)

# Nothing a task needs, and each takes the screen away from the user.
_BLOCKED = {
    "darwin": {"ctrl+cmd+q", "shift+cmd+q", "alt+shift+cmd+q", "alt+cmd+escape", "alt+shift+cmd+escape"},
    "win32": {"cmd+l", "ctrl+alt+delete"},
    "linux": {
        "cmd+l", "ctrl+alt+delete", "ctrl+alt+l",
        # Cinnamon's shut-down dialog and restart.
        "ctrl+alt+end", "ctrl+alt+escape",
        # KDE Plasma up to 5.21: log out, shut down and reboot without confirmation.
        "ctrl+alt+shift+delete", "ctrl+alt+shift+pagedown", "ctrl+alt+shift+pageup",
    },
}  # fmt: skip
# The X server's own kill and text-console switch: xkb's CTRL+ALT key type ignores Super, so they fire with it held too.
_XKB_ACTIONS = {"ctrl+alt+backspace", *(f"ctrl+alt+f{n}" for n in range(1, 13))}
_RISKY = {
    "darwin": {"cmd+q", "cmd+backspace", "shift+cmd+backspace", "alt+shift+cmd+backspace", "alt+cmd+backspace"},
    "win32": {"alt+f4", "shift+delete", "ctrl+shift+delete", "ctrl+shift+escape", "cmd+r", "cmd+x"},
    "linux": {"alt+f4", "shift+delete", "ctrl+shift+delete", "ctrl+alt+t", "alt+f2"},
}  # fmt: skip


def _platform() -> str:
    return "linux" if sys.platform.startswith("linux") else sys.platform


def settings() -> dict:
    """Off and automatic unless the owner chose otherwise; an unreadable store reads as off."""
    try:
        from storage.studio_db import get_app_settings
        stored = get_app_settings(
            [
                ENABLED_SETTING_KEY,
                COORDINATES_SETTING_KEY,
                MODE_SETTING_KEY,
                ALLOWED_APPS_SETTING_KEY,
                BLOCKED_APPS_SETTING_KEY,
            ]
        )
    except Exception:  # noqa: BLE001
        stored = {}
    coordinates = stored.get(COORDINATES_SETTING_KEY)
    mode = stored.get(MODE_SETTING_KEY)
    return {
        "enabled": stored.get(ENABLED_SETTING_KEY) is True,
        "coordinates": coordinates if coordinates in COORDINATE_SETTINGS else "auto",
        "mode": mode if mode in MODE_SETTINGS else "legacy",
        "allowed_apps": _app_names(stored.get(ALLOWED_APPS_SETTING_KEY)),
        "blocked_apps": _app_names(stored.get(BLOCKED_APPS_SETTING_KEY)),
    }


def harness() -> bool:
    """Whether this install uses listed controls and the decision model."""
    return settings().get("mode") == "harness"


def _app_names(value: Any) -> list[str]:
    names: dict[str, str] = {}
    for item in value if isinstance(value, list) else []:
        name = " ".join(item.split()) if isinstance(item, str) else ""
        if name and len(name) <= _MAX_APP_NAME_CHARS:
            names.setdefault(name.casefold(), name)
    return list(names.values())[:MAX_ALLOWED_APPS]


def _save_apps(**lists: list[str]) -> dict:
    from storage.studio_db import upsert_app_settings

    keys = {"allowed": ALLOWED_APPS_SETTING_KEY, "blocked": BLOCKED_APPS_SETTING_KEY}
    upsert_app_settings(
        {keys[kind]: _app_names(names) for kind, names in lists.items()}, read_back = False
    )
    return settings()


def _without(names: list[str], name: str) -> list[str]:
    folded = name.casefold()
    return [app for app in names if app.casefold() != folded]


def allow_app(name: Any) -> dict:
    """Always allow an app. Apps that ask every time and Unsloth itself can't be added."""
    cleaned = _app_names([name])
    if not cleaned:
        raise ValueError("Give the application's name.")
    window = FrontWindow(app = cleaned[0])
    kind = _sensitive_kind(window)
    if kind:
        raise ValueError(f"{cleaned[0]} is {kind}, so it asks every time.")
    if is_own_window(FrontWindow(app = cleaned[0], title = "-")):
        raise ValueError("Unsloth's own window is never controlled.")
    current = settings()
    if is_blocked(cleaned[0], current):
        raise ValueError(f"{cleaned[0]} is blocked. Remove it from the blocked apps first.")
    if len(current["allowed_apps"]) >= MAX_ALLOWED_APPS:
        raise ValueError("The list is full. Remove an app first.")
    return _save_apps(allowed = [*current["allowed_apps"], cleaned[0]])


def remove_allowed_app(name: Any) -> dict:
    name = name if isinstance(name, str) else ""
    return _save_apps(allowed = _without(settings()["allowed_apps"], name))


def block_app(name: Any) -> dict:
    """Blocking wins, so the app also leaves the always-allowed list."""
    cleaned = _app_names([name])
    if not cleaned:
        raise ValueError("Give the application's name.")
    current = settings()
    if len(current["blocked_apps"]) >= MAX_ALLOWED_APPS:
        raise ValueError("The list is full. Remove an app first.")
    return _save_apps(
        blocked = [*current["blocked_apps"], cleaned[0]],
        allowed = _without(current["allowed_apps"], cleaned[0]),
    )


def unblock_app(name: Any) -> dict:
    name = name if isinstance(name, str) else ""
    return _save_apps(blocked = _without(settings()["blocked_apps"], name))


def is_blocked(name: str, current: Optional[dict] = None) -> bool:
    """Whole words, so "Chrome" covers "Google Chrome": a miss is worse than one too many."""
    folded = name.casefold()
    if not folded:
        return False
    return any(
        re.search(rf"(?<!\w){re.escape(app.casefold())}(?!\w)", folded)
        for app in (current or settings())["blocked_apps"]
    )


def blocked_window(window: FrontWindow) -> Optional[str]:
    current = settings()
    for name in (window.app, window.app_id):
        if is_blocked(name, current):
            return window.app or name
    return None


def update_settings(
    *,
    enabled: Optional[bool] = None,
    coordinates: Optional[str] = None,
    mode: Optional[str] = None,
) -> dict:
    changes: dict = {}
    if enabled is not None:
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be true or false.")
        changes[ENABLED_SETTING_KEY] = enabled
    if coordinates is not None:
        if coordinates not in COORDINATE_SETTINGS:
            raise ValueError(f"coordinates must be one of: {', '.join(COORDINATE_SETTINGS)}.")
        changes[COORDINATES_SETTING_KEY] = coordinates
    if mode is not None:
        if mode not in MODE_SETTINGS:
            raise ValueError(f"mode must be one of: {', '.join(MODE_SETTINGS)}.")
        changes[MODE_SETTING_KEY] = mode
    if changes:
        from storage.studio_db import upsert_app_settings
        upsert_app_settings(changes, read_back = False)
    return settings()


def coordinate_mode(model: Any, encoder: Optional[str] = None) -> str:
    """`encoder`: the local model's image tower ("" if unknown); None for a cloud model."""
    chosen = settings()["coordinates"]
    if chosen in ("pixels", "grid"):
        return chosen
    if isinstance(model, str) and _GRID_MODEL_RE.search(model):
        return "grid"
    if encoder is None or encoder.strip().lower() in _PIXEL_ENCODERS:
        return "pixels"
    return "grid"


def host_problem() -> Optional[str]:
    from auth.policy import full_access_permitted

    # The operator's flag alone: a tunnel's tool-call pause is explained by the reachability message below.
    from state.tool_policy import get_cli_tool_policy
    from utils.account_context import via_api_key_context
    from utils.host_policy import serves_this_machine_only

    if not full_access_permitted():
        return "Only the installation owner can use computer use."
    if via_api_key_context():
        return "Computer use works only from the Unsloth app, not through an API key."
    if get_cli_tool_policy() is False:
        return "Tools are disabled on this server, so computer use is off."
    if not serves_this_machine_only():
        return (
            "Computer use is off because this Unsloth server can be reached from other machines "
            "(a network bind, Remote Access, or a hosted notebook). It works only when Unsloth "
            "serves the computer it runs on."
        )
    return None


def unavailable_reason(backend: Optional[Backend] = None) -> Optional[str]:
    problem = host_problem()
    if problem:
        return problem
    return (backend or get_backend()).unavailable_reason()


def offered() -> bool:
    return settings()["enabled"] and unavailable_reason() is None


SETTING_OFF = "Computer use is turned off in Unsloth's settings."
NO_IDLE_TIME = (
    "This desktop can't report when it was last used, so scheduled tasks can't use the computer."
)
USER_IS_BACK = (
    "The user is back at the computer, so nothing was done. Don't use the computer again in this "
    "run; finish your answer without it."
)
USER_IS_BACK_PARTWAY = (
    "The user is back at the computer, so the rest was not done. Done before it: {done}. Don't use "
    "the computer again in this run; finish your answer without it."
)
_unattended_since: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "computer_use_unattended_since", default = None
)


def scheduled_unavailable_reason(backend: Optional[Backend] = None) -> Optional[str]:
    backend = backend or get_backend()
    problem = unavailable_reason(backend)
    if problem:
        return problem
    if not settings()["enabled"]:
        return SETTING_OFF
    if backend.seconds_since_user_input() is None:
        return NO_IDLE_TIME
    return None


def scheduled_unavailable_code(reason: Optional[str]) -> Optional[str]:
    if reason is None:
        return None
    return {SETTING_OFF: "off", NO_IDLE_TIME: "no_idle_time"}.get(reason, "other")


@contextlib.contextmanager
def unattended_computer_use(since: float) -> Iterator[None]:
    token = _unattended_since.set(since)
    try:
        yield
    finally:
        _unattended_since.reset(token)


def in_scheduled_run() -> bool:
    return _unattended_since.get() is not None


def user_is_back(backend: Backend) -> bool:
    """Whether the user used the computer since the run started. Unknown counts as back."""
    since = _unattended_since.get()
    if since is None:
        return False
    idle = backend.seconds_since_user_input()
    return idle is None or time.time() - idle > since


def _sensitive_kind(front: FrontWindow) -> Optional[str]:
    names = [front.app.casefold(), front.app_id.casefold()]
    stems = {name.rsplit(".", 1)[0] if name.endswith(".exe") else name for name in names}
    for stem in stems:
        if stem in _EXACT:
            return _EXACT[stem]
    for words, kind in (
        (_TERMINALS, "a terminal"),
        (_SECRETS, "a password manager"),
        (_SYSTEM, "a system tool"),
        (_SESSION_DIALOGS, "the shut-down and log-out dialog"),
    ):
        if any(word in name for word in words for name in names if name):
            return kind
    return None


def _sensitive_app_name(name: str) -> Optional[str]:
    return _sensitive_kind(FrontWindow(app = name))


def is_own_window(window: FrontWindow) -> bool:
    """Unsloth's own window. A browser whose title can't be read counts too (macOS hides titles)."""
    names = (window.app.casefold(), window.app_id.casefold())
    stems = [name.removesuffix(".exe") for name in names]
    if names[1] in _OWN_APP_IDS or any(
        stem == "unsloth" or stem.startswith("unsloth ") for stem in stems
    ):
        return True
    if not window.title:
        stems = {name.removesuffix(".exe") for name in names}
        return bool(stems & _BROWSERS) or names[0].endswith(" browser")
    return bool(_OWN_TITLE_RE.search(window.title))


def app_allowed(name: str, session: Any) -> bool:
    folded = name.casefold()
    return folded in session.apps or any(
        folded == app.casefold() for app in settings()["allowed_apps"]
    )


def asks_every_time(name: str, app_id: str = "") -> bool:
    return _sensitive_kind(FrontWindow(app = name, app_id = app_id)) is not None


def window_or_front(
    found: Optional[FrontWindow], front: FrontWindow, x: float, y: float
) -> FrontWindow:
    if found:
        return found
    own = is_own_window(FrontWindow(app = front.app, app_id = front.app_id, title = "-"))
    return FrontWindow() if own and not front.contains(x, y) else front


def _window_at(
    action: dict,
    session: Any,
    backend: Backend,
    current: FrontWindow,
    prefix: str = "",
) -> FrontWindow:
    from . import screen

    key = "to_element" if prefix == "to_" else "element"
    if action.get(key):
        from . import controls

        control = controls.listed(session.controls, action[key])
        if control is None:
            return FrontWindow()
        try:
            x, y = control.center()
            found = backend.window_at(x, y)
        except Exception:  # noqa: BLE001
            return current
        return window_or_front(found, current, x, y)
    frame = session.frame
    if frame is None:
        return current
    try:
        point = (action[f"{prefix}x"], action[f"{prefix}y"])
        x, y = frame.to_desktop(*screen.image_point(frame, session.coordinates, *point))
        found = backend.window_at(x, y)
    except Exception:  # noqa: BLE001 - the run itself reports a bad point
        return current
    return window_or_front(found, current, x, y)


def _resolved_app(name: str, backend: Backend) -> str:
    try:
        return backend.resolve_app(name) or name
    except Exception:  # noqa: BLE001 - the run itself reports a name that opens nothing
        return name


def _window_under_pointer(backend: Backend, current: FrontWindow) -> FrontWindow:
    try:
        x, y = backend.cursor()
        found = backend.window_at(x, y)
    except Exception:  # noqa: BLE001 - the app in front answers instead
        return current
    return window_or_front(found, current, x, y)


def _targets(
    actions: list[dict], session: Any, backend: Backend, front: FrontWindow
) -> list[FrontWindow]:
    current = front
    used: list[FrontWindow] = []
    for action in actions:
        op = action["op"]
        if op == "open_app":
            current = FrontWindow(app = _resolved_app(action["name"], backend))
            used.append(current)
        elif op in ("click", "drag"):
            current = (
                _window_at(action, session, backend, current)
                if "x" in action
                else _window_under_pointer(backend, current)
            )
            used.append(current)
            if op == "drag":
                # A drop is input to the app it lands in, which then also takes the keys.
                current = _window_at(action, session, backend, current, "to_")
                used.append(current)
        elif op == "scroll":
            used.append(
                _window_at(action, session, backend, current)
                if "x" in action
                else _window_under_pointer(backend, current)
            )
        elif op in ("type", "key"):
            used.append(current)
    return used


def _distinct(used: list[FrontWindow]) -> list[FrontWindow]:
    seen: dict[str, FrontWindow] = {}
    for window in used:
        if window.app:
            seen.setdefault(window.app, window)
    return list(seen.values())


def windows_used(
    actions: list[dict], session: Any, backend: Backend, front: FrontWindow
) -> list[FrontWindow]:
    """The windows a call's clicks and keys would land in, in order."""
    return _distinct(_targets(actions, session, backend, front))


UNIDENTIFIED = "the app that would get this input can't be identified"


def new_apps(actions: list[dict], session: Any, backend: Backend, front: FrontWindow) -> list[str]:
    """Apps this call would act in that the user has not allowed, here or always."""
    current = settings()
    return [
        window.app
        for window in windows_used(actions, session, backend, front)
        if not _sensitive_kind(window)
        and not is_own_window(FrontWindow(app = window.app, app_id = window.app_id, title = "-"))
        # A blocked app is refused when the call runs, so there is nothing to ask.
        and not blocked_window(window)
        and not app_allowed(window.app, session)
    ]


def hides_screen(window: FrontWindow) -> bool:
    """Password managers are painted out of the screenshot. Their contents are not the task."""
    return _sensitive_kind(window) == "a password manager"


def is_security_prompt(front: FrontWindow) -> bool:
    names = (front.app.casefold(), front.app_id.casefold())
    return any(word in name for word in _PROTECTED for name in names if name)


def blocked_chord(chord: Chord) -> bool:
    platform = _platform()
    if chord_text(chord) in _BLOCKED.get(platform, set()):
        return True
    mods, key = chord
    return (
        platform == "linux"
        and chord_text((tuple(m for m in mods if m != "cmd"), key)) in _XKB_ACTIONS
    )


def risks(
    actions: list[dict],
    front: FrontWindow,
    used: tuple = (),
) -> list[str]:
    """Why these actions ask first, for the approval card. Looking never does."""
    found: list[str] = []
    for item in used:
        window = item if isinstance(item, FrontWindow) else FrontWindow(app = item)
        kind = _sensitive_kind(window)
        if kind:
            found.append(f"{window.app} is {kind}")
    inputs = [action for action in actions if action["op"] in INPUT_OPS and action["op"] != "move"]
    kind = _sensitive_kind(front)
    if inputs and kind:
        found.append(f"{front.app or 'The app in front'} is {kind}")
    risky = _RISKY.get(_platform(), set())
    for action in actions:
        if action["op"] == "key":
            for chord in action["chords"]:
                if chord_text(chord) in risky:
                    found.append(f"{chord_text(chord)} can close or delete things")
        elif action["op"] == "open_app":
            opened = _sensitive_app_name(action["name"])
            if opened:
                found.append(f"{action['name']} is {opened}")
    return list(dict.fromkeys(found))


def control_risks(actions: list[dict], session: Any) -> list[str]:
    """Why a named control asks first. The list is the one the latest screenshot showed."""
    from . import controls

    found: list[str] = []
    for action in actions:
        if action["op"] == "move":
            continue
        for key in ("element", "to_element"):
            query = action.get(key)
            if not query:
                continue
            control = controls.listed(session.controls, query)
            reason = controls.risk_reason(control) if control is not None else None
            if reason:
                found.append(reason)
    return list(dict.fromkeys(found))


def call_asks(arguments: Any, session_id: Optional[str]) -> dict:
    """Why a call asks first, for its approval card. Never raises."""
    from state import computer_use as state

    from .actions import parse_actions

    try:
        actions = parse_actions(arguments)
    except ValueError:
        return {"risks": [], "apps": []}
    try:
        backend = get_backend()
        front = backend.front_window()
        key = state.session_key(session_id)
        session = state.session(key)
        used = _targets(actions, session, backend, front)
        found = risks(actions, front, tuple(_distinct(used)))
        if harness():
            found.extend(control_risks(actions, session))
        if any(not window.app for window in used):
            found.append(UNIDENTIFIED)
        if state.is_stopped(key):
            found.insert(0, "you stopped computer use in this chat")
        return {"risks": found, "apps": new_apps(actions, session, backend, front)}
    except Exception:  # noqa: BLE001 - display only
        return {"risks": [], "apps": []}


def needs_confirmation(arguments: Any, session_id: Optional[str]) -> bool:
    """Ask for a chat's first action, a new app, or anything risky. A bad call is refused when run."""
    from state import computer_use as state

    from .actions import parse_actions

    try:
        actions = parse_actions(arguments)
    except ValueError:
        return False
    key = state.session_key(session_id)
    if not state.is_granted(key):
        return True
    try:
        backend = get_backend()
        front = backend.front_window()
    except Exception:  # noqa: BLE001 - unknown front app: ask
        return True
    session = state.session(key)
    targets = _targets(actions, session, backend, front)
    if any(not window.app for window in targets):
        return True
    used = tuple(_distinct(targets))
    return bool(
        risks(actions, front, used)
        or (harness() and control_risks(actions, session))
        or new_apps(actions, session, backend, front)
    )
