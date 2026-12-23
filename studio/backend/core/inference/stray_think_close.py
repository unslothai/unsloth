# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

_CLOSE = "</think>"


class StrayThinkClose:
    """Drops a ``</think>`` repeated right after the reasoning; one later in the answer is text."""

    def __init__(self) -> None:
        self._armed = False
        self._held = ""

    def arm(self) -> None:
        self._armed = True

    def feed(self, text: str) -> str:
        if not self._armed or not text:
            return text
        self._held += text
        shown = ""
        while True:
            body = self._held.lstrip()
            # Blank space is never held: a second thought may follow it.
            shown += self._held[: len(self._held) - len(body)]
            self._held = body
            if not body.startswith(_CLOSE):
                break
            self._held = body[len(_CLOSE) :]
        if _CLOSE.startswith(body):
            return shown
        return shown + self.flush()

    def flush(self) -> str:
        held, self._held = self._held, ""
        self._armed = False
        return held


def drop_stray_think_close(text: str) -> str:
    stray = StrayThinkClose()
    stray.arm()
    return stray.feed(text) + stray.flush()
