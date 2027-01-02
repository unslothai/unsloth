# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Positions are desktop points, not capture pixels."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

_OWN_INPUT_SLACK_S = 0.5


class BackendError(RuntimeError):
    """Shown to the model: say what to do next."""


@dataclass(frozen = True)
class Display:
    index: int
    x: float
    y: float
    width: float
    height: float
    primary: bool = False

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height


@dataclass(frozen = True)
class FrontWindow:
    app: str = ""
    # macOS bundle id, Windows executable name or Linux WM_CLASS.
    app_id: str = ""
    title: str = ""
    pid: int = 0
    bounds: Optional[tuple[float, float, float, float]] = None
    # The system's own number for it, where there is one.
    handle: int = field(default = 0, compare = False)

    def contains(self, x: float, y: float) -> bool:
        if self.bounds is None:
            return True
        left, top, width, height = self.bounds
        return left <= x < left + width and top <= y < top + height


class Backend:
    name = "none"
    shortcut_modifier = "ctrl"
    os_name = "this computer"
    last_synthetic_input_at: float = 0.0
    last_chat_input_at: float = 0.0
    # Set during a run; a long wait polls it and ends once true.
    cancelled: Optional[Callable[[], bool]] = None
    _user_input_at: Optional[float] = None
    _user_input_lock = threading.Lock()

    def _seconds_since_any_input(self) -> Optional[float]:
        return None

    def seconds_since_user_input(self) -> Optional[float]:
        with self._user_input_lock:
            try:
                idle = self._seconds_since_any_input()
            except Exception:  # noqa: BLE001
                return None
            if idle is None:
                return None
            now = time.time()
            last = now - idle
            if last > self.last_synthetic_input_at + _OWN_INPUT_SLACK_S:
                self._user_input_at = last
            elif self._user_input_at is None:
                self._user_input_at = last - _OWN_INPUT_SLACK_S
            return now - self._user_input_at

    def _cancelled(self) -> bool:
        cancelled = self.cancelled
        return cancelled is not None and cancelled()

    def unavailable_reason(self) -> Optional[str]:
        return None

    def permissions(self) -> dict[str, Optional[bool]]:
        return {"screen": None, "input": None}

    def request_permission(self, kind: str) -> None:
        """Called only from Settings, never by a tool."""

    def displays(self) -> list[Display]:
        raise NotImplementedError

    def capture(self, display: Display) -> Any:
        raise NotImplementedError

    def cursor(self) -> tuple[float, float]:
        raise NotImplementedError

    def move(self, x: float, y: float) -> None:
        raise NotImplementedError

    def click(self, x: float, y: float, button: str, count: int, mods: tuple[str, ...]) -> None:
        raise NotImplementedError

    def drag(self, points: list[tuple[float, float]]) -> None:
        raise NotImplementedError

    def scroll(self, dx: int, dy: int) -> None:
        """Notches: positive dy is down, dx right."""
        raise NotImplementedError

    def key(self, mods: tuple[str, ...], key: Optional[str]) -> None:
        raise NotImplementedError

    def type_text(self, text: str) -> None:
        raise NotImplementedError

    def front_window(self) -> FrontWindow:
        return FrontWindow()

    def window_at(self, x: float, y: float) -> Optional[FrontWindow]:
        front = self.front_window()
        return front if front.bounds is not None and front.contains(x, y) else None

    def window_stack(self) -> Optional[list[tuple[Any, tuple[float, float, float, float]]]]:
        """(identity, bounds), topmost first; None if they can't be listed."""
        return None

    def bring_forward(self, window: FrontWindow) -> bool:
        """Ask for this window to be in front again; False if it cannot be raised."""
        return False

    def resolve_app(self, name: str) -> str:
        return name

    def open_app(self, name: str) -> str:
        raise BackendError("opening an application by name isn't supported on this system.")
