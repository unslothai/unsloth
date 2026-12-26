# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A scripted clock that only the calling thread reads.

`module.time` is the one `time` module of the process, so a plain fake of `time.monotonic` also
answers every background thread, and each such read takes a value the test had planned for itself.
"""

from __future__ import annotations

import threading


def patch_own_clock(monkeypatch, time_module, name: str, read) -> None:
    """`time_module.name()` returns `read()` here and the real time in every other thread."""
    real = getattr(time_module, name)
    owner = threading.get_ident()

    def clock():
        return read() if threading.get_ident() == owner else real()

    monkeypatch.setattr(time_module, name, clock)
