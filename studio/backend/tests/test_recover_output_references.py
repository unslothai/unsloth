# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re

import pytest

from core.inference import tools
from . import test_external_tool_result_fits_window as loop


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_spill_records_dir", lambda: str(tmp_path / "records"))
    monkeypatch.setattr(tools, "_get_workdir", lambda session: str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("reader", ["terminal", "python"])
def test_clipped_search_reaches_next_turn_with_readable_result(monkeypatch, sandbox, reader):
    monkeypatch.setattr(tools, "_web_search", lambda *args, **kw: loop._LONG)
    monkeypatch.setattr(loop.loop_mod, "build_rag_autoinject", lambda *args, **kw: None)
    monkeypatch.setattr(loop.loop_mod, "is_high_risk_tool_call", lambda *args: False)
    messages = loop._forwarded(
        [loop._call_turn("c1"), loop._ANSWER_TURN],
        served_window = loop._serves(4096),
        catalog = [loop.WEB, {"type": "function", "function": {"name": reader}}],
    )
    (result,) = loop._results(messages)
    assert result.startswith(loop._LONG[:200])
    assert reader in result and len(result) < len(loop._LONG)
    path = re.search(r"\.unsloth_tool_output/\w+\.txt", result)[0]
    assert (sandbox / path).read_text(encoding = "utf-8") == loop._LONG
    assert loop.estimate_messages_tokens_conservative(messages) < 4096


def test_saved_mcp_text_excludes_studio_keys_and_image_envelope(monkeypatch, sandbox):
    monkeypatch.setattr(tools, "_request_result_room", lambda *_: 768)
    monkeypatch.setattr(tools, "_window_context_tokens", lambda: None)
    envelope = "\n" + tools.MCP_IMAGES_SENTINEL + '[{"data":"AAAA","mimeType":"image/png"}]'
    secret = "sk-unsloth-" + "a" * 32
    result = tools._fit_result_to_room(
        loop._LONG + secret + envelope, "mcp__docs__dump", session_id = "s1", reader = "python"
    )
    assert result.endswith(envelope)
    path = re.search(r"\.unsloth_tool_output/\w+\.txt", result)[0]
    assert (sandbox / path).read_text(encoding = "utf-8") == loop._LONG + "[redacted]"


def test_no_storage_for_shared_or_unreadable_results(monkeypatch, sandbox):
    monkeypatch.setattr(tools, "_request_result_room", lambda *_: 768)
    monkeypatch.setattr(tools, "_window_context_tokens", lambda: None)
    client_only = tools.result_reader_for({"python", "web_search"}, {"python"})
    for session, reader in [(None, "terminal"), ("project-p1", "python"), ("s1", client_only)]:
        result = tools._fit_result_to_room(
            loop._LONG, "web_search", session_id = session, reader = reader
        )
        assert "not retained" in result
    assert not (sandbox / tools._SPILL_DIR).exists()
