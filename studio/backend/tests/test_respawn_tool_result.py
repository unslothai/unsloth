# SPDX-License-Identifier: AGPL-3.0-only

from pathlib import Path

import httpx
import pytest


@pytest.mark.parametrize("rounds", [1, 3])
@pytest.mark.parametrize("tokens", [2047, 2048, 2062])
def test_smaller_respawn_keeps_completed_search(monkeypatch, rounds, tokens):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import test_llama_cpp_tool_loop as loop

    backend, sent = loop._backend_and_payloads(
        monkeypatch,
        [
            [
                loop._tool_call_sse("web_search", {"query": "record of the year"}, "call_1"),
                loop._done(),
            ],
            httpx.ConnectError("server not running"),
            [loop._sse({"content": "Luther"}), loop._done()],
        ],
    )
    backend._supports_reasoning = True
    calls = loop._record_tool_calls(monkeypatch, "Luther won Record of the Year.")

    def count(messages, system, tools, **kwargs):
        if not any(m["role"] == "tool" and "Luther" in m["content"] for m in messages):
            return 1500
        return tokens if tools else 920

    def restart():
        assert backend._effective_context_length == 4096
        backend._effective_context_length = 2048
        return True

    monkeypatch.setattr(backend, "count_chat_tokens", count)
    monkeypatch.setattr(backend, "_respawn_if_dead", restart)
    loop._run_tool_loop(
        backend,
        [{"role": "user", "content": "Which recording won?"}],
        [loop._web_search_tool()],
        max_tool_iterations = rounds,
        enable_thinking = True,
        context_overflow = "truncate_oldest",
    )
    assert len(calls) == 1 and len(sent) == 3
    assert sent[1]["tools"]
    if tokens >= 2048:
        assert sent[2]["thinking_budget_tokens"] == 564
    assert ("tools" in sent[2]) == ("tool_choice" in sent[2]) == (tokens < 2048)
    assert any(m["role"] == "tool" and "Luther" in m["content"] for m in sent[2]["messages"])
