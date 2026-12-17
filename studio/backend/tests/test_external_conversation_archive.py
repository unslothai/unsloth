# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Turns an external provider's fit evicts stay reachable through search_conversation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from starlette.requests import Request

import routes.inference as ri
from core.inference import tools as tools_mod
from core.rag import conversation_archive
from models.inference import ChatCompletionRequest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_external_auto_compaction import _proxy  # noqa: E402
from test_external_provider_sampling_over_the_wire import _Handler  # noqa: E402

THREAD = "thread-external-archive"
_FILLER = "word " * 400
_DOCUMENT = "[PDF: referto.pdf]\nReparto di cardiologia, telefono 055 794 3321."


def _chat() -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": "Answer briefly."}]
    messages.append({"role": "user", "content": f"Read this document.\n\n{_DOCUMENT}"})
    messages.append({"role": "assistant", "content": "I have read the cardiology report."})
    for index in range(10):
        messages.append({"role": "user", "content": f"question {index} {_FILLER}"})
        messages.append({"role": "assistant", "content": f"answer {index} {_FILLER}"})
    messages.append({"role": "user", "content": "Was there a phone number on the report?"})
    return messages


def _persist(thread_id: str, messages: list[dict]) -> None:
    from storage import studio_db
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "t",
            "modelType": "base",
            "modelId": "a-model",
            "createdAt": 1,
        }
    )
    for index, message in enumerate(m for m in messages if m["role"] != "system"):
        studio_db.upsert_chat_message(
            {
                "id": f"{thread_id}-{index}",
                "threadId": thread_id,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 2,
            }
        )


def _payload(thread_id: str | None) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages = [{"role": "user", "content": "latest"}],
        provider_type = "openrouter",
        model = "a-model",
        thread_id = thread_id,
        context_overflow = "truncate_oldest",
        compaction_threshold = 3_000,
        context_window = 4_000,
        max_tokens = 512,
    )


@pytest.fixture
def archive_ready(rag_home, rag_conn, stub_embeddings):
    return rag_conn


def test_an_external_fit_archives_the_turns_it_evicts(archive_ready):
    messages = _chat()
    _persist(THREAD, messages)

    fitted, truncation, _ = ri._fit_external_context(messages, _payload(THREAD))

    assert truncation and truncation["dropped_messages"] > 0
    assert all(_DOCUMENT not in str(m.get("content")) for m in fitted[:-1])
    assert conversation_archive.has_archive(THREAD)


def test_the_evicting_fit_recalls_the_document_into_the_latest_turn(archive_ready):
    # The catalogue is fixed before the fit, so on this turn the model has no search tool.
    messages = _chat()
    _persist(THREAD, messages)

    fitted, truncation, _ = ri._fit_external_context(messages, _payload(THREAD))

    assert truncation["recalled_chunks"] > 0
    assert "055 794 3321" in str(fitted[-1]["content"])
    assert "Was there a phone number on the report?" in str(fitted[-1]["content"])
    # The rewritten latest turn must not hide where the boundary landed.
    assert truncation["boundary_anchor"]


def test_turns_between_compactions_resend_the_prompt_the_provider_cached(
    archive_ready, monkeypatch
):
    import collections

    from core.inference import llama_cpp
    from storage import studio_db

    monkeypatch.setattr(llama_cpp, "_STICKY_RECALL", collections.OrderedDict())
    chat = _chat()
    _persist(THREAD, chat)
    sent = []
    for turn in range(8):
        fitted, truncation, _ = ri._fit_external_context(chat, _payload(THREAD))
        assert truncation["fits"]
        sent.append((fitted, truncation["dropped_messages"]))
        reply = {"role": "assistant", "content": f"answer {turn} " + "word " * 120}
        ask = {"role": "user", "content": f"And what about the ward on floor {turn}?"}
        for offset, message in enumerate((reply, ask)):
            studio_db.upsert_chat_message(
                {
                    "id": f"{THREAD}-later-{turn}-{offset}",
                    "threadId": THREAD,
                    "role": message["role"],
                    "content": [{"type": "text", "text": message["content"]}],
                    "metadata": {"custom": {"contextTruncation": truncation}}
                    if offset == 0
                    else {},
                    "createdAt": 100 + 2 * turn + offset,
                }
            )
        chat = [*chat, reply, ask]

    pairs = list(zip(sent, sent[1:]))
    kept = [(before, after) for (before, cut), (after, later) in pairs if cut == later]
    assert len(kept) >= 2
    for before, after in kept:
        assert "<recalled_conversation>" in json.dumps(before)
        assert after[: len(before)] == before
    assert len(kept) < len(pairs)


def test_a_later_tool_pass_keeps_the_cut_its_turn_compacted_to(archive_ready, monkeypatch):
    import collections

    from core.inference import llama_cpp
    from storage import studio_db

    monkeypatch.setattr(llama_cpp, "_STICKY_RECALL", collections.OrderedDict())
    chat = _chat()
    _persist(THREAD, chat)
    call = {"id": "call_1", "type": "function", "function": {"name": "t", "arguments": "{}"}}
    exchange = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
    ]
    moved = 0
    saved = 0
    for turn in range(8):
        memory = {}
        fitted, truncation, _ = ri._fit_external_context(
            chat, _payload(THREAD), branch = chat, tool_loop = True, refits = memory
        )
        later, again, _ = ri._fit_external_context(
            [*chat, *exchange], _payload(THREAD), branch = chat, tool_loop = True, refits = memory
        )
        assert again["dropped_messages"] == truncation["dropped_messages"]
        assert later[: len(fitted)] == fitted
        moved += saved and truncation["dropped_messages"] != saved
        saved = truncation["dropped_messages"]
        reply = {"role": "assistant", "content": f"answer {turn} " + "word " * 120}
        ask = {"role": "user", "content": f"And what about the ward on floor {turn}?"}
        for offset, message in enumerate((reply, ask)):
            studio_db.upsert_chat_message(
                {
                    "id": f"{THREAD}-pass-{turn}-{offset}",
                    "threadId": THREAD,
                    "role": message["role"],
                    "content": [{"type": "text", "text": message["content"]}],
                    "metadata": {"custom": {"contextTruncation": truncation}}
                    if offset == 0
                    else {},
                    "createdAt": 100 + 2 * turn + offset,
                }
            )
        chat = [*chat, reply, ask]
    assert moved


@pytest.mark.parametrize("blocks_left", [True, False])
def test_a_recall_refit_moves_past_the_rolling_cut_only_while_blocks_remain(
    monkeypatch, blocks_left
):
    from core.inference import llama_cpp

    saved = 8

    def fit(messages, *, sticky_dropped, **kwargs):
        # A fresh fit (0) lands before the saved cut; a sticky one replays what it is given.
        dropped = sticky_dropped or saved - 2
        return messages[dropped:], {
            "fits": True,
            "dropped_messages": dropped,
            "prompt_tokens_after": 100,
        }

    monkeypatch.setattr(llama_cpp, "_fit_with_instruction_pins", fit)
    monkeypatch.setattr(
        llama_cpp, "_sticky_compaction_details", lambda *args, **kwargs: (saved, False, False)
    )
    monkeypatch.setattr(ri, "_recall_needs_compaction", lambda *args: True)
    sent = (100, False, 10) if blocks_left else (0, False, 0)
    monkeypatch.setattr(ri, "_sent_recall", lambda *args: sent)

    _, truncation, _ = ri._fit_external_context(_chat(), _payload(THREAD))

    # A fresh fit that cleared the sent blocks already made room: it keeps the turns it can.
    assert truncation["dropped_messages"] == (saved + 1 if blocks_left else saved - 2)


def test_an_attached_document_from_an_evicted_turn_is_searchable(archive_ready):
    messages = _chat()
    _persist(THREAD, messages)

    ri._fit_external_context(messages, _payload(THREAD))
    result = tools_mod.execute_tool(
        "search_conversation",
        {"query": "cardiology report phone number"},
        thread_id = THREAD,
        timeout = None,
    )

    assert "055 794 3321" in result


def test_a_fit_without_a_thread_archives_nothing(archive_ready):
    fitted, truncation, _ = ri._fit_external_context(_chat(), _payload(None))

    assert truncation and truncation["dropped_messages"] > 0
    assert not conversation_archive.has_archive(THREAD)


def test_a_chat_that_fits_archives_nothing(archive_ready):
    messages = [
        {"role": "user", "content": f"Read this document.\n\n{_DOCUMENT}"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Thanks."},
    ]
    _persist(THREAD, messages)

    fitted, truncation, _ = ri._fit_external_context(messages, _payload(THREAD))

    assert truncation is None
    assert fitted is messages
    assert not conversation_archive.has_archive(THREAD)


def test_an_archive_failure_still_returns_the_fitted_chat(archive_ready, monkeypatch):
    messages = _chat()
    _persist(THREAD, messages)

    def broken(*args, **kwargs):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(conversation_archive, "archive_turns", broken)

    fitted, truncation, _ = ri._fit_external_context(messages, _payload(THREAD))

    assert truncation and truncation["dropped_messages"] > 0
    assert fitted[-1]["content"] == "Was there a phone number on the report?"
    assert "recalled_chunks" not in truncation


def test_an_external_tool_chat_with_an_archive_is_told_about_compaction(monkeypatch):
    monkeypatch.setattr(ri, "_thread_has_conversation_archive", lambda thread_id: True)

    async def connected(self) -> bool:
        return False

    # The tool loop polls for a disconnect and would stop before reaching the provider.
    monkeypatch.setattr(Request, "is_disconnected", connected)
    _, sent = _proxy(
        "openrouter",
        [{"role": "user", "content": "Was there a phone number on the report?"}],
        thread_id = THREAD,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
    )

    names = {tool["function"]["name"] for tool in sent["tools"]}
    system = " ".join(str(m.get("content")) for m in sent["messages"] if m.get("role") == "system")
    assert "search_conversation" in names
    assert "call search_conversation before answering" in system


def test_an_external_tool_chat_without_an_archive_gets_no_compaction_nudge(monkeypatch):
    monkeypatch.setattr(ri, "_thread_has_conversation_archive", lambda thread_id: False)

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    _, sent = _proxy(
        "openrouter",
        [{"role": "user", "content": "hello"}],
        thread_id = THREAD,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
    )

    system = " ".join(str(m.get("content")) for m in sent["messages"] if m.get("role") == "system")
    assert "search_conversation" not in system


def test_a_tool_loop_refit_recalls_for_the_users_turn_not_a_loop_reprompt(
    archive_ready, monkeypatch
):
    branch = _chat()
    _persist(THREAD, branch)
    loop = [
        *branch,
        {"role": "assistant", "content": "I will look it up."},
        {"role": "user", "content": "You described a plan without acting. Call a tool now."},
    ]
    seen = []

    def spy(
        conversation,
        thread_id,
        *,
        branch_messages = None,
        query_messages = None,
        **kwargs,
    ):
        seen.append(tools_mod._last_user_text(query_messages or branch_messages or conversation))
        return None

    monkeypatch.setattr(tools_mod, "build_conversation_recall", spy)

    ri._fit_external_context(loop, _payload(THREAD), branch = branch)

    assert seen == ["Was there a phone number on the report?"]


def test_caller_owned_tools_do_not_halve_the_recall_budget(archive_ready, monkeypatch):
    from core.inference import context_window

    messages = _chat()
    _persist(THREAD, messages)
    seen = []
    real = context_window.retrieval_budget

    def spy(
        *args,
        reply_returns = False,
        **kwargs,
    ):
        seen.append(reply_returns)
        return real(*args, reply_returns = reply_returns, **kwargs)

    monkeypatch.setattr(context_window, "retrieval_budget", spy)
    caller_tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]

    ri._fit_external_context(messages, _payload(THREAD), tools = caller_tools)
    ri._fit_external_context(messages, _payload(THREAD), tools = caller_tools, tool_loop = True)

    assert seen == [False, True]


def test_no_compaction_nudge_when_tool_calls_are_disabled(monkeypatch):
    monkeypatch.setattr(ri, "_thread_has_conversation_archive", lambda thread_id: True)

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    _, sent = _proxy(
        "openrouter",
        [{"role": "user", "content": "Was there a phone number on the report?"}],
        thread_id = THREAD,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        tool_choice = "none",
    )

    system = " ".join(str(m.get("content")) for m in sent["messages"] if m.get("role") == "system")
    assert "call search_conversation" not in system


def test_a_tool_result_found_this_turn_stays_in_the_prompt(archive_ready):
    """The fit shortens this turn's results rather than evicting them (#16187)."""
    finding = "The ZEBRA-4471 valve opens at 37 bar"
    request = _chat()[:3] + [
        {"role": "user", "content": "What pressure does the ZEBRA-4471 valve open at?"}
    ]
    _persist(THREAD, request)
    loop = list(request)
    for index in range(6):
        call_id = f"c{index}"
        loop.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "web_search", "arguments": f'{{"query": "v{index}"}}'},
                    }
                ],
            }
        )
        found = f"{finding}. " if index == 0 else ""
        loop.append({"role": "tool", "tool_call_id": call_id, "content": found + _FILLER})
    loop.append({"role": "user", "content": "You have used all available tool calls. Answer now."})

    fitted, truncation, _ = ri._fit_external_context(
        loop, _payload(THREAD), branch = request, tool_loop = True
    )

    assert truncation is None
    assert any(m["role"] == "tool" and finding in m["content"] for m in fitted)
    assert fitted[3] is loop[3]


def _tools_off_proxy(
    monkeypatch,
    *,
    archive: bool = True,
    **fields,
):
    """A connection chat sent the way the chat tab sends it with Tools off: enable_tools false."""
    monkeypatch.setattr(
        ri, "_thread_has_conversation_archive", lambda thread_id: archive and bool(thread_id)
    )

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    _, sent = _proxy(
        "openrouter",
        [{"role": "user", "content": "What was my first message in this chat?"}],
        thread_id = fields.pop("thread_id", THREAD),
        enable_tools = False,
        **fields,
    )
    names = [tool["function"]["name"] for tool in sent.get("tools") or []]
    system = " ".join(str(m.get("content")) for m in sent["messages"] if m.get("role") == "system")
    return names, system


def test_tools_off_still_offers_search_conversation_alone_once_the_thread_has_an_archive(
    monkeypatch,
):
    names, system = _tools_off_proxy(monkeypatch)

    assert names == ["search_conversation"]
    assert "call search_conversation before answering" in system


def test_tools_off_offers_nothing_before_the_thread_has_an_archive(monkeypatch):
    names, system = _tools_off_proxy(monkeypatch, archive = False)

    assert names == []
    assert "search_conversation" not in system


def test_tools_off_offers_nothing_without_a_saved_thread(monkeypatch):
    names, _ = _tools_off_proxy(monkeypatch, thread_id = None)

    assert names == []


def test_tools_off_keeps_tool_choice_none(monkeypatch):
    names, system = _tools_off_proxy(monkeypatch, tool_choice = "none")

    assert names == []
    assert "search_conversation" not in system


def test_tools_off_leaves_a_callers_own_tools_alone(monkeypatch):
    lookup = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    names, _ = _tools_off_proxy(monkeypatch, tools = [lookup])

    assert names == ["lookup"]


def test_tools_off_offers_nothing_when_tool_calls_are_switched_off(monkeypatch):
    names, _ = _tools_off_proxy(monkeypatch, max_tool_calls_per_message = 0)

    assert names == []


@pytest.mark.parametrize("marked", [True, False])
def test_tools_off_recall_after_earlier_studio_tool_calls(monkeypatch, marked):
    monkeypatch.setattr(ri, "_thread_has_conversation_archive", lambda thread_id: True)

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    call = {"id": "c0", "type": "function"}
    call["function"] = {"name": "web_search", "arguments": json.dumps({"query": "news"})}
    _, sent = _proxy(
        "llama_cpp",
        [
            {"role": "user", "content": "Search the news."},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c0", "name": "web_search", "content": "hits"},
            {"role": "assistant", "content": "Here is the news."},
            {"role": "user", "content": "What was my first message in this chat?"},
        ],
        thread_id = THREAD,
        enable_tools = False,
        **({"studio_tool_history": True} if marked else {}),
    )
    names = [tool["function"]["name"] for tool in sent.get("tools") or []]

    # Unmarked history is a client's tool contract, so nothing is added to it.
    assert names == (["search_conversation"] if marked else [])
    assert "studio_tool_history" not in sent


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_hosted_only_search_keeps_the_providers_search_beside_recall(monkeypatch, provider):
    monkeypatch.setattr(ri, "_thread_has_conversation_archive", lambda thread_id: bool(thread_id))

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    _, sent = _proxy(
        provider,
        [{"role": "user", "content": "Search the news."}],
        thread_id = THREAD,
        enable_tools = True,
        enabled_tools = ["web_search"],
    )
    tools = sent.get("tools") or []

    assert any(tool.get("type", "").startswith("web_search") for tool in tools)
    names = [tool.get("name") or (tool.get("function") or {}).get("name") for tool in tools]
    assert "search_conversation" in names


def test_kimis_hosted_search_keeps_recall_inline(monkeypatch):
    monkeypatch.setattr(ri, "_thread_has_conversation_archive", lambda thread_id: bool(thread_id))
    _, sent = _proxy(
        "kimi",
        [{"role": "user", "content": "Search the news."}],
        thread_id = THREAD,
        enable_tools = True,
        enabled_tools = ["web_search"],
    )
    # The hosted-search adapter's own request; it carries no function schemas.
    assert sent["thinking"] == {"type": "disabled"}
    assert "search_conversation" not in json.dumps(sent.get("tools") or [])


class _RecallingProvider(_Handler):
    """Calls search_conversation when offered, then repeats what it returned."""

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        offered = [t["function"]["name"] for t in body.get("tools") or []]
        found = [m["content"] for m in body["messages"] if m.get("role") == "tool"]
        if "search_conversation" in offered and not found:
            arguments = json.dumps({"query": "cardiology report phone number"})
            call = {"index": 0, "id": "c1", "type": "function"}
            call["function"] = {"name": "search_conversation", "arguments": arguments}
            delta, finish = {"tool_calls": [call]}, "tool_calls"
        else:
            delta, finish = {"content": str(found[-1]) if found else "no tool"}, "stop"
        chunks = [{"choices": [{"index": 0, "delta": delta}]}]
        chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        sse = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(sse)))
        self.end_headers()
        self.wfile.write(sse)


@pytest.mark.parametrize("disable_tools", [False, True])
def test_tools_off_recall_reaches_an_evicted_turn(archive_ready, monkeypatch, disable_tools):
    if disable_tools:
        monkeypatch.setattr("state.tool_policy._tool_policy", False)
    messages = _chat()
    _persist(THREAD, messages)
    ri._fit_external_context(messages, _payload(THREAD))

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    chunks, _ = _proxy(
        "openrouter",
        messages,
        handler = _RecallingProvider,
        thread_id = THREAD,
        enable_tools = False,
        context_overflow = "truncate_oldest",
        compaction_threshold = 3_000,
        context_window = 4_000,
    )
    reply = "".join(
        str(c["choices"][0].get("delta", {}).get("content") or "")
        for c in chunks
        if c.get("choices")
    )

    assert "055 794 3321" in reply


class _NoToolsProvider(_Handler):
    """Refuses any request carrying tools, as Ollama does for a model without tool support."""

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        if body.get("tools"):
            error = {"error": {"message": "a-model does not support tools", "code": 400}}
            raw = json.dumps(error).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
        else:
            prompt = json.dumps(body["messages"])
            text = "055 794 3321" if "055 794 3321" in prompt else "not in my prompt"
            chunks = [{"choices": [{"index": 0, "delta": {"content": text}}]}]
            chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            raw = (
                "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.mark.parametrize("provider", ["vllm", "ollama"])
def test_a_model_that_refuses_tools_falls_back_to_inline_recall(
    archive_ready, monkeypatch, provider
):
    messages = _chat()
    _persist(THREAD, messages)
    ri._fit_external_context(messages, _payload(THREAD))

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    chunks, sent = _proxy(
        provider,
        messages,
        handler = _NoToolsProvider,
        thread_id = THREAD,
        enable_tools = False,
        context_overflow = "truncate_oldest",
        compaction_threshold = 3_000,
        context_window = 4_000,
    )
    reply = "".join(
        str(c["choices"][0].get("delta", {}).get("content") or "")
        for c in chunks
        if c.get("choices")
    )

    assert not sent.get("tools")
    assert not [c for c in chunks if "error" in c]
    assert "055 794 3321" in reply


class _NoToolsSmallWindowProvider(_NoToolsProvider):
    """Refuses tools, then refuses the first tool-free prompt as too long."""

    def do_POST(self) -> None:  # noqa: N802
        if self.server.recorded and not getattr(self.server, "overflowed", False):  # type: ignore[attr-defined]
            length = int(self.headers.get("Content-Length") or 0)
            self.server.recorded.append(json.loads(self.rfile.read(length) or b"{}"))  # type: ignore[attr-defined]
            self.server.overflowed = True  # type: ignore[attr-defined]
            message = "This model's maximum context length is 2048 tokens. However, you requested 9000 tokens."
            raw = json.dumps({"error": {"message": message, "code": 400}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        super().do_POST()


def test_the_tool_free_resend_still_recovers_from_an_overflow(archive_ready, monkeypatch):
    messages = _chat()
    _persist(THREAD, messages)
    ri._fit_external_context(messages, _payload(THREAD))

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    chunks, sent = _proxy(
        "vllm",
        messages,
        handler = _NoToolsSmallWindowProvider,
        thread_id = THREAD,
        enable_tools = False,
        context_overflow = "truncate_oldest",
        compaction_threshold = 3_000,
        context_window = 4_000,
        compaction_mode = "rolling",
    )

    assert not sent.get("tools")
    assert not [c for c in chunks if "error" in c]


def test_kept_blocks_are_held_to_the_cap_at_their_cached_cost(monkeypatch):
    from core.inference import llama_cpp

    monkeypatch.setattr(llama_cpp, "_kept_recall_cap", lambda: 8_000)
    monkeypatch.setattr(ri, "_fresh_recall_floor", lambda: 750)
    assert not ri._recall_needs_compaction(12_000, 4_000, 19_000, True)
    assert ri._recall_needs_compaction(12_000, 7_500, 19_000, True)

    # The fit passes the cached cost, not the prompt's re-estimate (an image priced another way).
    def fit(messages, *, sticky_dropped, **kwargs):
        return messages[sticky_dropped:], {
            "fits": True,
            "dropped_messages": sticky_dropped,
            "prompt_tokens_after": 100,
        }

    monkeypatch.setattr(llama_cpp, "_fit_with_instruction_pins", fit)
    monkeypatch.setattr(
        llama_cpp, "_sticky_compaction_details", lambda *args, **kwargs: (4, False, False)
    )
    monkeypatch.setattr(ri, "_sent_recall", lambda *args: (12_000, False, 4_000))
    priced = []
    monkeypatch.setattr(ri, "_recall_needs_compaction", lambda *args: priced.append(args[1]))
    ri._fit_external_context(_chat(), _payload(THREAD))
    assert priced == [4_000]


def test_a_pass_that_overflows_past_a_remembered_cut_keeps_the_deeper_one(monkeypatch):
    from core.inference import llama_cpp

    calls = []

    def fit(messages, *, sticky_dropped, **kwargs):
        calls.append(sticky_dropped)
        # The first replay overflows on a large tool result and bites four turns deeper.
        dropped = sticky_dropped + 4 if len(calls) == 1 else sticky_dropped
        return messages[dropped:], {
            "fits": True,
            "dropped_messages": dropped,
            "prompt_tokens_after": 100,
        }

    monkeypatch.setattr(llama_cpp, "_fit_with_instruction_pins", fit)
    monkeypatch.setattr(
        llama_cpp, "_sticky_compaction_details", lambda *args, **kwargs: (8, False, False)
    )
    monkeypatch.setattr(ri, "_recall_needs_compaction", lambda *args: False)
    memory = {"sticky": 8, "cut": 10}

    ri._fit_external_context(_chat(), _payload(None), refits = memory)
    _, later, _ = ri._fit_external_context(_chat(), _payload(None), refits = memory)

    assert calls == [10, 14]
    assert later["dropped_messages"] == 14


@pytest.mark.parametrize("asks", [True, False])
def test_a_turn_with_no_text_to_search_looks_nothing_up(monkeypatch, asks):
    from core.inference import llama_cpp

    def resend(conversation, thread_id):
        return [
            {**conversation[0], "content": "[recalled] " + conversation[0]["content"]},
            *conversation[1:],
        ], 7

    monkeypatch.setattr(llama_cpp, "_sent_recall_blocks", resend)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    newest = [{"type": "text", "text": "And this one?"}, image] if asks else [image]
    chat = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": newest},
    ]

    assert ri._sent_recall(chat, "t", len) == (3, not asks, 7)


def test_a_checkpoint_refit_is_not_remembered_as_a_rolling_cut(monkeypatch):
    from core.inference import llama_cpp

    def fit(messages, *, sticky_dropped, **kwargs):
        dropped = sticky_dropped or 9
        return messages[dropped:], {
            "fits": True,
            "dropped_messages": dropped,
            "prompt_tokens_after": 100,
        }

    monkeypatch.setattr(llama_cpp, "_fit_with_instruction_pins", fit)
    monkeypatch.setattr(
        llama_cpp, "_sticky_compaction_details", lambda *args, **kwargs: (6, True, False)
    )
    monkeypatch.setattr(ri, "_recall_needs_compaction", lambda *args: True)
    memory: dict = {}

    _, truncation, _ = ri._fit_external_context(_chat(), _payload(THREAD), refits = memory)

    # Later passes replay the checkpoint from its own record, not this request's cut.
    assert truncation["dropped_messages"] == 9
    assert memory == {}
