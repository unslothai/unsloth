# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Clock only the calling thread reads: a plain fake of `time` would also feed background threads."""

from __future__ import annotations

import threading


def patch_own_clock(monkeypatch, time_module, name: str, read) -> None:
    real = getattr(time_module, name)
    owner = threading.get_ident()

    def clock():
        return read() if threading.get_ident() == owner else real()

    monkeypatch.setattr(time_module, name, clock)
