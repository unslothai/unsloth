# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Numbered controls from the accessibility tree, so a model can name a target instead of pointing."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Optional

MAX_CONTROLS = 80
MAX_NAME = 80
# A control that moved farther than this since the screenshot is a different target.
_MOVED_PX = 32
_LAYERS = ("menu", "dialog", "sheet")
_PASSWORD_ROLES = frozenset(
    {"password", "password text", "password field", "axsecuretextfield", "secure text field"}
)
_BACKS_OUT = re.compile(
    r"^(cancel|no|not now|close|back|dismiss|keep|don't.*|do not.*)$",
    re.I,
)
# Whole words only. A control whose own name is one of these asks before it is used.
_RISKY = re.compile(
    r"\b(send|submit|delete|remove|erase|trash|pay|buy|purchase|checkout|transfer|"
    r"publish|unsubscribe|sign in|log in|login|password|empty trash)\b",
    re.I,
)


@dataclass(frozen = True)
class Control:
    number: int
    role: str
    name: str
    x: float
    y: float
    w: float
    h: float
    enabled: bool = True
    password: bool = False
    focused: bool = False
    layer: str = ""
    dialog: str = ""
    value: str = ""

    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    def as_dict(self) -> dict:
        return {
            "number": self.number,
            "role": self.role,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "enabled": self.enabled,
            "password": self.password,
            "focused": self.focused,
            "layer": self.layer,
            "dialog": self.dialog,
            "value": self.value,
        }


def clean(value: Any, limit: int = MAX_NAME) -> str:
    if not isinstance(value, str):
        return ""
    chars = []
    for char in value:
        if char.isprintable():
            chars.append(char)
        elif unicodedata.category(char) != "Cf":
            chars.append(" ")
    return " ".join("".join(chars).split())[:limit]


def _role(value: Any) -> str:
    role = clean(value, 40).casefold()
    if role in _PASSWORD_ROLES or "password" in role or role == "axsecuretextfield":
        return "password field"
    return role or "control"


def prepare(raw: Iterable[Any]) -> list[Control]:
    """Drop controls the screenshot cannot show, then number the rest."""
    kept: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            x, y, w, h = (float(item[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            continue
        if w < 4 or h < 4:
            continue
        role = _role(item.get("role"))
        password = role == "password field" or item.get("password") is True
        if password:
            role = "password field"
        layer = item.get("layer") if item.get("layer") in _LAYERS else ""
        kept.append(
            {
                "role": role,
                "name": "" if password else clean(item.get("name")),
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "enabled": item.get("enabled") is not False,
                "password": password,
                "focused": item.get("focused") is True,
                "layer": layer,
                "dialog": "" if password else clean(item.get("dialog")),
                "value": "" if password else clean(item.get("value"), 60),
            }
        )
    kept.sort(key = lambda item: (0 if item["layer"] else 1, item["y"], item["x"]))
    return [
        Control(number = index, **item) for index, item in enumerate(kept[:MAX_CONTROLS], start = 1)
    ]


def restore(rows: Any) -> list[Control]:
    if not isinstance(rows, list):
        return []
    found = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            found.append(
                Control(
                    number = int(row["number"]),
                    role = str(row.get("role") or "control"),
                    name = str(row.get("name") or ""),
                    x = float(row["x"]),
                    y = float(row["y"]),
                    w = float(row["w"]),
                    h = float(row["h"]),
                    enabled = row.get("enabled") is not False,
                    password = row.get("password") is True,
                    focused = row.get("focused") is True,
                    layer = str(row.get("layer") or ""),
                    dialog = str(row.get("dialog") or ""),
                    value = str(row.get("value") or ""),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return found


def read(backend: Any) -> list[Control]:
    try:
        raw = backend.list_controls()
    except Exception:  # noqa: BLE001 - a missing tree leaves coordinate clicks as they were
        return []
    return prepare(raw or [])


def _query(value: Any) -> str:
    text = clean(str(value), MAX_NAME)
    if text.startswith("#"):
        text = text[1:].strip()
    return text


def _same(shown: Control, fresh: Control) -> bool:
    if shown.role != fresh.role or shown.password != fresh.password or shown.name != fresh.name:
        return False
    sx, sy = shown.center()
    fx, fy = fresh.center()
    return abs(sx - fx) <= _MOVED_PX and abs(sy - fy) <= _MOVED_PX


def same(shown: Control, fresh: Control) -> bool:
    return _same(shown, fresh)


def _match_name(name: str, controls: list[Control]) -> list[Control]:
    folded = name.casefold()
    exact = [control for control in controls if control.name.casefold() == folded]
    if exact:
        return exact
    return [control for control in controls if folded and folded in control.name.casefold()]


def resolve(query: Any, shown: list[Control], fresh: list[Control]) -> Control:
    """The live control a number or name refers to. Raises ValueError with what to do next."""
    wanted = _query(query)
    if not wanted:
        raise ValueError("element must be a control number or name from the latest screenshot.")
    if not fresh:
        raise ValueError(
            "no controls could be read on this screen. Use x and y from the screenshot."
        )
    if wanted.isdigit():
        number = int(wanted)
        listed = next((control for control in shown if control.number == number), None)
        if listed is None:
            raise ValueError(
                f"there is no control {number} on the latest screenshot. Take a screenshot and "
                "choose a number from its list."
            )
        matches = [control for control in fresh if _same(listed, control)]
        if not matches:
            raise ValueError(
                f"control {number} changed since the screenshot, so nothing was done. "
                "Look at the screen again and choose the target from the new list."
            )
        chosen = min(
            matches,
            key = lambda control: (
                abs(control.center()[0] - listed.center()[0])
                + abs(control.center()[1] - listed.center()[1])
            ),
        )
    else:
        pool = fresh
        if shown:
            named = _match_name(wanted, shown)
            if len(named) > 1:
                pool = named
        matches = _match_name(wanted, pool if pool is not fresh else fresh)
        if not matches:
            matches = _match_name(wanted, fresh)
        if not matches:
            raise ValueError(
                f'no control named "{wanted}" is on the screen. Take a screenshot and use a '
                "number from its list, or x and y."
            )
        if len(matches) > 1:
            numbers = ", ".join(str(control.number) for control in matches[:8])
            raise ValueError(
                f'"{wanted}" matches more than one control ({numbers}). Use the number of the '
                "one you mean."
            )
        chosen = matches[0]
        if shown:
            previous = next((control for control in shown if _same(control, chosen)), None)
            if previous is None and any(control.name == chosen.name for control in shown):
                # The name is still there, but not where the screenshot showed it.
                raise ValueError(
                    f'"{wanted}" moved since the screenshot, so nothing was done. Look again.'
                )
    if not chosen.enabled:
        label = chosen.name or chosen.role
        raise ValueError(f"{label} is disabled, so nothing was done.")
    return chosen


def listed(rows: Any, query: Any) -> Optional[Control]:
    """The control a query names on the list from the latest screenshot, if it is unambiguous."""
    shown = restore(rows)
    wanted = _query(query)
    if not shown or not wanted:
        return None
    if wanted.isdigit():
        return next((control for control in shown if control.number == int(wanted)), None)
    matches = _match_name(wanted, shown)
    return matches[0] if len(matches) == 1 else None


def focused(controls: list[Control]) -> Optional[Control]:
    return next((control for control in controls if control.focused), None)


def risk_reason(control: Control) -> Optional[str]:
    """Why using this control asks first. Moving onto it does not."""
    label = control.name or control.role
    text = label.replace("_", " ")
    if _RISKY.search(text):
        return f'"{label}" can send, delete, pay or sign in'
    if (
        control.layer in ("dialog", "sheet")
        and control.dialog
        and _RISKY.search(control.dialog)
        and not _BACKS_OUT.match(control.name or "")
    ):
        return (
            f'the dialog "{control.dialog}" asks about something that can send, delete, pay '
            "or sign in"
        )
    return None


def lines(controls: list[Control], frame: Any, mode: str) -> list[str]:
    """One line per control, with its centre in the coordinate space the model writes."""
    from . import screen

    out = []
    for control in controls:
        cx, cy = frame.from_desktop(*control.center())
        if mode == "grid":
            cx = cx / max(frame.width, 1) * screen.GRID
            cy = cy / max(frame.height, 1) * screen.GRID
        label = control.role
        if control.password:
            label = "password field"
        elif control.name:
            label += f' "{control.name}"'
        if control.value and control.value != control.name:
            label += f' = "{control.value}"'
        if not control.enabled:
            label += " (disabled)"
        if control.layer:
            label += f" (in open {control.layer})"
        out.append(f"#{control.number} {label} @{round(cx)},{round(cy)}")
    return out
