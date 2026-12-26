# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import pytest

from core.claw import engine

from .test_claw_connections import _cancel, _turn, provider  # noqa: F401
from .test_claw_service import fresh_provider_clients  # noqa: F401

WINDOW = {"context_window": 8000}
UNCAPPED = {**WINDOW, "compaction_uncapped": True}


@pytest.mark.parametrize(
    "window, saved, expected",
    [
        (None, {}, {}),
        (8000, {}, {**WINDOW, "compaction_threshold": 6000}),
        (
            8000,
            {"auto_compact_percent": 90, "auto_compact_percent_by_model": {"m": 50}},
            {**UNCAPPED, "compaction_percent": 50, "compaction_threshold": 4000},
        ),
        (
            8000,
            {"auto_compact_tokens": 9000, "compaction_mode": "rolling"},
            {**UNCAPPED, "compaction_threshold": 8000, "compaction_mode": "rolling"},
        ),
    ],
)
def test_a_connection_compacts_where_its_settings_say(monkeypatch, window, saved, expected):
    monkeypatch.setattr("routes.providers.cached_catalog_chat_context", lambda *_: window)
    assert engine.connection_compaction({"provider_type": "openrouter", **saved}, "m") == expected
