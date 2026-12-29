# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""stable-diffusion.cpp's own output in Studio's log: warnings and errors at once, the rest at debug level."""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

_LEVEL = re.compile(r"\[(E|ERROR|W|WARN|I|INFO|D|DEBUG|V|VERBOSE) *\] ")
_ORIGIN_AT_START = re.compile(r"\[\w+ *\] \S+:\d+ +- ")
_ORIGIN_AT_END = re.compile(r" --- \S+:\d+$")
_PRIVATE = re.compile(r"parse '|split prompt|json parse failed|to metadata:|prompt\"?\s*[:=]", re.I)
_FATAL = re.compile(
    r"GGML_ASSERT|terminate called|what\(\):|\b(?:error|failed|out of memory)\b", re.I
)
_MAX_WARNINGS = 200


class EngineLog:
    """One per engine process; ``feed`` takes its output line by line."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._texts: tuple[str, ...] = ()
        self._warned: set[str] = set()
        self._open: Optional[str] = None
        self._origin_first = False

    def hide(self, texts: Iterable[Any]) -> None:
        lines = (
            line.strip() for text in texts if isinstance(text, str) for line in text.split("\n")
        )
        self._texts = tuple(line for line in lines if len(line) > 3)

    def feed(self, line: str) -> None:
        level = self._level_of(line)
        if level is None or _PRIVATE.search(line) or any(text in line for text in self._texts):
            return
        if level == "debug":
            logger.debug("[%s] %s", self._name, line)
        elif line not in self._warned and len(self._warned) < _MAX_WARNINGS:
            self._warned.add(line)
            (logger.error if level == "error" else logger.warning)("[%s] %s", self._name, line)

    def _level_of(self, line: str) -> Optional[str]:
        """None for a further line of a message: those can hold the prompt."""
        head = _LEVEL.match(line)
        ends = _ORIGIN_AT_END.search(line) is not None
        if head is None:
            if self._open is not None or self._origin_first:
                level = self._open
                if ends:
                    self._open = None
                return level or None
            return "warning" if _FATAL.search(line) else "debug"
        self._origin_first = _ORIGIN_AT_START.match(line) is not None
        level = {"E": "error", "W": "warning"}.get(head[1][0], "debug")
        self._open = None
        if not ends and not self._origin_first:
            self._open = "" if level == "debug" or _PRIVATE.search(line) else level
        return level
