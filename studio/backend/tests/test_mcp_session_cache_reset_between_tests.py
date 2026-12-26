# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Order-dependent tests."""

from __future__ import annotations

import pytest

from core.inference import mcp_client

pytestmark = pytest.mark.xdist_group("mcp_session_cache_reset_between_tests")


class _Session:
    closed = []

    def close(self):
        _Session.closed.append(self)


def test_a_scoped_call_leaves_its_session_cached():
    session = _Session()
    mcp_client._mcp_sessions[("http://127.0.0.1:1/mcp", (), "chat-1", "owner")] = session
    _Session.closed.clear()
    assert mcp_client._mcp_sessions


def test_the_next_test_starts_with_an_empty_cache_and_the_session_closed():
    assert mcp_client._mcp_sessions == {}
    assert len(_Session.closed) == 1
