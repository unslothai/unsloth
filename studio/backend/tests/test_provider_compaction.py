# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import itertools
import json
import sqlite3
import sys
import time
from collections import OrderedDict
from pathlib import Path

import pytest

from core.inference import cloud_compaction, instruction_pin, provider_compaction
from core.inference import external_provider as ep_mod
from core.inference import openai_codex_auth, openai_codex_client
from routes import inference as ri
from storage import studio_db

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cloud_summary_compaction import (  # noqa: E402
    _SMALL_TRIGGER,
    _client_stays,
    _fork,
    _is_provider_summary_call,
    _saved_chat,
    _saved_thread,
)
import test_external_auto_compaction  # noqa: E402
from test_external_auto_compaction import _long_chat, _proxy, _truncations  # noqa: E402
from test_external_provider_sampling_over_the_wire import _Handler, _Server  # noqa: E402

_written = itertools.count(1)
CLAUDE, OPENAI = "claude-opus-5-6", "gpt-5.5"
MODELS = {"anthropic": CLAUDE, "openai": OPENAI, "openai_codex": OPENAI}
openai = pytest.mark.parametrize("provider", ["openai", "openai_codex"])
TOOL = {
    "type": "function",
    "function": {"name": "look_up", "description": "d", "parameters": {"type": "object"}},
}


def _event_stream(events: list[dict]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class _Api(_Handler):
    failure: str | tuple[int, str] | None = None
    revoked = False

    def _refuse(self, status: int, message: str) -> None:
        self._send(status, json.dumps({"error": {"message": message}}).encode(), "application/json")

    def _send(
        self,
        status: int,
        data: bytes,
        kind: str = "text/event-stream",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        beta = self.headers.get("anthropic-beta") or ""
        (self._claude if "messages" in body else self._openai)(body, beta)

    def _think_then_pause(self, events: list[dict]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        thought = {"type": "response.reasoning_summary_text.delta", "delta": "hm"}
        usage = {"input_tokens": 900, "output_tokens": 70}
        response = {"status": "completed", "output": [], "usage": usage}
        done = {"type": "response.completed", "response": response}
        self.wfile.write(_event_stream([thought]))
        self.wfile.flush()
        time.sleep(1)
        self.wfile.write(_event_stream([*events, done]))

    def _claude(self, body: dict, beta: str) -> None:
        parts = [
            p for m in body["messages"] if isinstance(m["content"], list) for p in m["content"]
        ]
        blocks = [p for p in parts if p["type"] == "compaction"]
        if (blocks or "compaction" in body) and "compact-2026-09-04" not in beta:
            return self._refuse(400, "compaction requires anthropic-beta: compact-2026-09-04")
        if blocks:
            first = body["messages"][0]["content"][0]
            keys = set(first) - {"cache_control"}
            if len(blocks) > 1 or keys != {"type", "content", "signature"}:
                return self._refuse(400, "compaction_block_misplaced")
            if self.revoked:
                details = {"error_code": "compaction_signature_invalid"}
                error = {
                    "type": "invalid_request_error",
                    "message": "Resend it.",
                    "details": details,
                }
                return self._send(400, json.dumps({"error": error}).encode(), "application/json")
        if "compaction" not in body:
            text = "SUMMARY BY MODEL" if _is_provider_summary_call(body) else "ok"
            return self._send(200, _event_stream(_claude_text(text)))
        if (
            body.get("tool_choice", {}).get("type") in ("any", "tool")
            or "context_management" in body
        ):
            return self._refuse(400, "not allowed with compaction")
        if isinstance(self.failure, tuple):
            return self._refuse(*self.failure)
        if self.failure == "refused":
            return self._refuse(400, "This model does not support that parameter.")
        if self.failure == "overloaded":
            return self._refuse(529, "Overloaded")
        words = {"too long": "word " * 40_000, "bulky": "word " * 4_400}.get(
            self.failure or "", f"CLAUDE WROTE {next(_written)}"
        )
        block = {"type": "compaction", "content": words, "signature": "sig" * 400}
        stop = {"empty": "end_turn", "cut off": "max_tokens"}.get(self.failure or "", "compaction")
        usage = {"iterations": [{"type": "compaction", "input_tokens": 900, "output_tokens": 70}]}
        whole = [
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_stop", "index": 0},
        ]
        end = [
            {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage},
            {"type": "message_stop"},
        ]
        self._send(200, _event_stream((whole if stop == "compaction" else []) + end))

    def _openai(self, body: dict, beta: str) -> None:
        kinds = [item.get("type") for item in body["input"]]
        if "compaction" in kinds and self.revoked:
            return self._refuse(400, "The encrypted content could not be verified.")
        item = {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
        text = "SUMMARY BY MODEL" if _is_provider_summary_call(body) else "ok"
        usage = {"input_tokens": 900, "output_tokens": 70}
        events: list[dict] = [{"type": "response.output_text.delta", "delta": text}]
        status = "completed"
        if kinds[-1] == "compaction_trigger":
            if isinstance(self.failure, tuple):
                return self._refuse(*self.failure)
            if self.failure == "refused":
                return self._refuse(400, "Unknown input item type.")
            if self.failure == "overloaded":
                return self._refuse(503, "Overloaded")
            usage["output_tokens"] = {"too long": 60_000, "bulky": 5_500}.get(
                self.failure or "", 70
            )
            if self.failure == "thoughtful":
                usage["output_tokens"] = 60_000
                usage["output_tokens_details"] = {"reasoning_tokens": 59_930}
            item = {
                "type": "compaction",
                "id": "c",
                "encrypted_content": f"enc{next(_written)}" * 9_000,
            }
            events = [{"type": "response.output_item.done", "item": item}]
            if self.failure == "slow":
                return self._think_then_pause(events)
            if self.failure in ("empty", "cut off"):
                events = []
                status = "incomplete" if self.failure == "cut off" else status
        response = {"status": status, "output": [], "usage": usage}
        if status == "incomplete":
            response["incomplete_details"] = {"reason": "max_output_tokens"}
        self._send(
            200, _event_stream([*events, {"type": f"response.{status}", "response": response}])
        )


def _claude_text(text: str) -> list[dict]:
    return [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
        {"type": "message_stop"},
    ]


@pytest.fixture(autouse = True)
def _signed_in_to_chatgpt(monkeypatch):
    servers = []

    class Server(_Server):
        def __enter__(self):
            servers.append(self)
            return super().__enter__()

    async def access(_provider_id, **_kwargs):
        return "token", "account"

    row = {
        "id": "chatgpt",
        "provider_type": "openai_codex",
        "base_url": openai_codex_auth.OPENAI_CODEX_API_BASE,
        "is_enabled": True,
        "models": [OPENAI, "gpt-5.4"],
    }
    monkeypatch.setattr(test_external_auto_compaction, "_Server", Server)
    monkeypatch.setattr(ri.providers_db, "get_provider", lambda _id: row)
    monkeypatch.setattr(openai_codex_auth, "resolve_access", access)
    monkeypatch.setattr(openai_codex_auth, "load_oauth_bundle", lambda _id: None)
    for name, value in {
        "subscription_catalog_matches_account": True,
        "subscription_catalog_known": False,
        "subscription_catalog_stale": False,
        "saved_models_proven_for": True,
        "offered_subscription_model": None,
        "_validated_responses_url": lambda: servers[-1].base_url,
    }.items():
        fake = value if callable(value) else lambda *_args, value = value: value
        monkeypatch.setattr(openai_codex_client, name, fake)
    monkeypatch.setattr(openai_codex_client, "_MAX_TRANSIENT_RETRIES", 0)
    _client_stays(monkeypatch)


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(ep_mod, "_is_openai_family_cloud", lambda _url: True)
    stores = (
        cloud_compaction._memory_summaries,
        cloud_compaction._cut_off_summaries,
        provider_compaction._failures,
    )
    monkeypatch.setattr(_Api, "revoked", False)
    for store in stores:
        store.clear()
    yield
    for store in stores:
        store.clear()


def _ask(
    provider: str,
    chat: list[dict],
    failure: str | tuple[int, str] | None = None,
    **fields,
):
    recorded: list[dict] = []

    class Recording(_Api):
        def do_POST(self) -> None:  # noqa: N802
            self.server.recorded = recorded  # type: ignore[attr-defined]
            self.failure = failure
            super().do_POST()

    fields = {
        "compaction_mode": "provider",
        "model": MODELS.get(provider, "a-model"),
        **_SMALL_TRIGGER,
        **({"provider_id": "chatgpt"} if provider == "openai_codex" else {}),
        **fields,
    }
    chunks, _ = _proxy(provider, chat, handler = Recording, **fields)
    return chunks, recorded


def _turns(body: dict) -> list[dict]:
    return body["messages"] if "messages" in body else body["input"]


def _kind(body: dict) -> str:
    if "compaction" in body or _turns(body)[-1].get("type") == "compaction_trigger":
        return "compact"
    return "summary" if _is_provider_summary_call(body) else "chat"


def _kinds(calls: list[dict]) -> list[str]:
    return [_kind(body) for body in calls]


def _reply(chunks: list[dict]) -> str:
    return "".join(
        choice["delta"].get("content") or "" for c in chunks for choice in c.get("choices") or ()
    )


def _block(body: dict) -> dict | None:
    first = _turns(body)[0]
    part = first if "input" in body else (first["content"] or [None])[0]
    return part if isinstance(part, dict) and part.get("type") == "compaction" else None


def _more(chat: list[dict], words: int = 1) -> list[dict]:
    return [
        *chat,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "more " * words},
    ]


each = pytest.mark.parametrize("provider", list(MODELS))


@each
def test_the_provider_compacts_in_its_own_request_and_gets_its_block_back(provider):
    chat = _long_chat()
    chunks, calls = _ask(provider, chat, tools = [TOOL])
    assert _kinds(calls) == ["compact", "chat"]
    asked, sent = calls
    system = "system" if provider == "anthropic" else "instructions"
    assert "Answer in French" in json.dumps(asked[system]) and asked["tools"] == sent["tools"]
    assert json.dumps(asked[system]) == json.dumps(sent[system])
    older, recent = (json.dumps(_turns(body)) for body in calls)
    for message in chat[1:]:
        assert (message["content"] in older) != (message["content"] in recent)
    assert _block(sent) is not None and chat[-1]["content"] in recent
    [truncation] = _truncations(chunks)
    assert truncation["summarized"] is True and truncation["summary_source"] == "provider"
    assert truncation["prompt_tokens_after"] < truncation["prompt_tokens_before"]
    assert "WROTE" not in _reply(chunks) and _reply(chunks) == "ok"


def test_compacting_old_user_messages_does_not_consume_the_new_input_allowance():
    from core.inference import usage_cap

    usage_cap.change_plan({"active": True, "total_cap": 900, "counting": "new"})
    chat = [
        {"role": "user", "content": "background " * 6000},
        {"role": "user", "content": "Summarize the background."},
    ]
    chunks, calls = _ask("openai", chat)
    assert _kinds(calls) == ["compact", "chat"]
    assert _reply(chunks) == "ok"


@each
def test_a_saved_block_is_reused_and_then_compacted_again(provider):
    thread = _saved_thread(f"reused-{provider}")
    chat = _long_chat()
    _, first = _ask(provider, chat, thread_id = thread)
    chat = _more(chat)
    _, second = _ask(provider, chat, thread_id = thread)
    assert _kinds(second) == ["chat"]
    signed = {k: v for k, v in _block(second[0]).items() if k != "cache_control"}
    assert signed == {k: v for k, v in _block(first[1]).items() if k != "cache_control"}

    chat = _more(_more(chat, 9_000))
    _, third = _ask(provider, chat, thread_id = thread)
    assert _kinds(third) == ["compact", "chat"]
    assert _block(third[0]) is not None and "answer 0" not in json.dumps(third[0])


@each
@pytest.mark.parametrize("failure", ["refused", "overloaded", "empty", "cut off", "too long"])
def test_unsloth_writes_the_summary_when_the_provider_does_not(provider, failure):
    thread = _saved_thread(f"{failure}-{provider}")
    chunks, calls = _ask(provider, _long_chat(), failure, thread_id = thread)
    assert _kinds(calls) == ["compact", "summary", "chat"]
    assert "SUMMARY BY MODEL" in json.dumps(calls[-1]) and _block(calls[-1]) is None
    [truncation] = _truncations(chunks)
    assert truncation["summary_source"] == "unsloth" and _reply(chunks) == "ok"


@each
@pytest.mark.parametrize(
    "failure, asked",
    [
        ("refused", False),
        ("too long", False),
        ("empty", False),
        ("overloaded", True),
        ((401, "Invalid API key."), True),
        ((413, "request_too_large"), True),
        ((400, "prompt is too long: 9000 tokens > 8000 maximum"), True),
    ],
)
def test_only_a_failure_that_would_repeat_is_not_asked_again(provider, failure, asked):
    thread = _saved_thread(f"again-{failure}-{provider}")
    chat = _long_chat()
    _ask(provider, chat, failure, thread_id = thread)
    chat = _more(_more(chat, 9_000))
    _, calls = _ask(provider, chat, thread_id = thread)
    assert ("compact" in _kinds(calls)) is asked
    if not asked:
        _, calls = _ask(provider, _more(_more(chat, 900)), thread_id = thread, compact_context = True)
        assert _kinds(calls) == ["compact", "chat"]


@each
def test_a_chat_too_full_to_compact_is_tried_again_later(provider):
    thread = _saved_thread(f"full-{provider}")
    _, calls = _ask(provider, _long_chat(), thread_id = thread, context_window = 8_000)
    assert "compact" not in _kinds(calls)
    _, calls = _ask(provider, _more(_more(_long_chat(), 9_000)), thread_id = thread)
    assert "compact" in _kinds(calls)


def test_a_refusal_on_an_api_key_does_not_disable_a_subscription():
    thread = _saved_thread("switch-connection")
    chat = _long_chat()
    _, calls = _ask("openai", chat, "refused", thread_id = thread)
    assert _kinds(calls) == ["compact", "summary", "chat"]
    _, calls = _ask("openai_codex", _more(_more(chat, 9_000)), thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"]


def test_a_slow_provider_is_tried_again(monkeypatch):
    thread = _saved_thread("timeout")
    chat = _long_chat()

    async def short_wait(stream, **kwargs):
        return await cloud_compaction.collect_summary(stream, idle_timeout = 0.2)

    with monkeypatch.context() as patch:
        patch.setattr(provider_compaction, "collect_summary", short_wait)
        _, calls = _ask("openai", chat, "slow", thread_id = thread)
    assert _kinds(calls) == ["compact", "summary", "chat"]
    _, calls = _ask("openai", _more(_more(chat, 9_000)), thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"]


@each
def test_a_refused_block_does_not_end_compaction_for_the_chat(provider):
    thread = _saved_thread(f"stale-{provider}")
    chat = _long_chat()
    _ask(provider, chat, thread_id = thread)
    _Api.revoked = True
    chat = _more(_more(chat, 9_000))
    chunks, calls = _ask(provider, chat, thread_id = thread)
    assert _kinds(calls) == ["compact", "summary", "chat"] and _reply(chunks) == "ok"
    _Api.revoked = False
    _, calls = _ask(provider, _more(_more(chat, 9_000)), thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"]


@each
def test_the_provider_is_asked_where_unsloths_summary_was_cut_off(provider):
    thread = _saved_thread(f"cut-off-{provider}")
    cloud_compaction.remember_cut_off(thread, MODELS[provider])
    _, calls = _ask(provider, _long_chat(), "overloaded", thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"]
    _, calls = _ask(provider, _long_chat(), thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"] and _block(calls[-1]) is not None


@each
def test_a_result_that_would_be_compacted_again_at_once_is_not_kept(provider):
    thread = _saved_thread(f"bulky-{provider}")
    chat = _long_chat()
    _, calls = _ask(provider, chat, "bulky", thread_id = thread)
    assert _kinds(calls) == ["compact", "summary", "chat"]
    for _ in range(3):
        chat = _more(chat)
        _, calls = _ask(provider, chat, "bulky", thread_id = thread)
        assert _kinds(calls) == ["chat"]


@openai
def test_openais_reasoning_is_not_priced_as_part_of_its_block(provider):
    thread = _saved_thread(f"thoughtful-{provider}")
    chunks, calls = _ask(provider, _long_chat(), "thoughtful", thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"] and _truncations(chunks)[0]["fits"]
    [row] = studio_db.list_chat_thread_summaries(thread)
    assert row["provider_state"]["tokens"] == 70


@each
def test_compacting_a_short_chat_by_hand_does_not_turn_it_off(provider):
    thread = _saved_thread(f"short-{provider}")
    short = _more([{"role": "user", "content": "hello"}])
    _, calls = _ask(provider, short, "bulky", thread_id = thread, compact_context = True)
    assert _kinds(calls) == ["compact", "summary", "chat"]
    _, calls = _ask(provider, _long_chat(), thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"]


@each
def test_a_compaction_that_worked_clears_an_earlier_failure(provider):
    thread = _saved_thread(f"cleared-{provider}")
    chat = _long_chat()
    _ask(provider, chat, "refused", thread_id = thread)
    _, calls = _ask(provider, _more(chat), thread_id = thread, compact_context = True)
    assert _kinds(calls) == ["compact", "chat"]
    _, calls = _ask(provider, _more(_more(_more(chat), 9_000)), thread_id = thread)
    assert _kinds(calls) == ["compact", "chat"]


@openai
def test_what_the_user_wrote_stays_beside_openais_block(provider):
    thread = _saved_thread(f"quoted-{provider}")
    paste = "The code is Marigold. " + "row " * 9_000 + "Keep it under 85 euros."
    chat = [
        *_long_chat()[:1],
        {"role": "user", "content": paste},
        *_more([])[:1],
        *_long_chat()[1:],
    ]
    _, calls = _ask(provider, chat, thread_id = thread)
    quoted = json.dumps(_turns(calls[-1])[1])
    assert "Marigold" in quoted and "85 euros" in quoted and "[...]" in quoted
    assert "question 0" in quoted and len(quoted) < 10_000
    _, again = _ask(provider, _more(chat), thread_id = thread)
    assert _kinds(again) == ["chat"] and _turns(again[0])[1] == _turns(calls[-1])[1]


@pytest.mark.parametrize(
    "texts, tokens, kept",
    [
        (["short", "x" * 100], 100, ["short", "x" * 100]),
        (["short", "a" * 50 + "b" * 50], 6, ["short", f"{'a' * 9} [...] {'b' * 9}"]),
        ([], 10, []),
        (["long " * 50], 0, [" [...] "]),
    ],
)
def test_only_the_longest_messages_lose_their_middle(texts, tokens, kept):
    assert cloud_compaction._shortened_to_fit(texts, tokens) == kept


def test_an_expired_claude_container_is_not_part_of_the_request():
    fields = {"anthropic_code_exec_container_id": "gone", "enabled_tools": ["code_execution"]}
    _, calls = _ask("anthropic", _long_chat(), **fields)
    assert _kinds(calls) == ["compact", "chat"]
    assert "container" not in calls[0] and calls[0]["tools"] == calls[1]["tools"]


@openai
def test_silence_after_openai_reasons_is_not_a_stall(provider, monkeypatch):
    monkeypatch.setattr(cloud_compaction, "SUMMARY_IDLE_TIMEOUT_S", 0.2)
    _, calls = _ask(provider, _long_chat(), "slow")
    assert _kinds(calls) == ["compact", "chat"]


def test_stopping_a_chatgpt_compaction_is_not_a_failure(monkeypatch):
    stopped = []
    pause = _Api._think_then_pause

    def pause_and_stop(self, events):
        stopped.append(True)
        pause(self, events)

    async def disconnected(_request):
        return bool(stopped)

    monkeypatch.setattr(_Api, "_think_then_pause", pause_and_stop)
    monkeypatch.setattr(ri.Request, "is_disconnected", disconnected)
    _, calls = _ask("openai_codex", _long_chat(), "slow", thread_id = _saved_thread("stopped"))
    assert _kinds(calls) == ["compact"] and not provider_compaction._failures


def test_another_provider_reads_what_claude_wrote_but_not_what_openai_did():
    for provider, written in (
        ("anthropic", "CLAUDE WROTE"),
        ("openai", None),
        ("openai_codex", None),
    ):
        thread = _saved_thread(f"switch-{provider}")
        chat = _long_chat()
        _ask(provider, chat, thread_id = thread)
        _, calls = _ask("openrouter", chat, thread_id = thread)
        text = json.dumps(calls[-1])
        assert "encrypted_content" not in text and '"signature"' not in text
        if written:
            assert _kinds(calls) == ["chat"] and written in text
        else:
            assert "summary" in _kinds(calls) and "question 0" in json.dumps(calls[0])


@openai
def test_an_openai_block_stays_with_its_model_and_connection(provider):
    thread = _saved_thread(f"bound-{provider}")
    chat = _long_chat()
    _ask(provider, chat, thread_id = thread)
    _, calls = _ask(provider, chat, thread_id = thread, model = "gpt-5.4")
    assert "compact" in _kinds(calls)
    writer = provider_compaction.Writer(provider, OPENAI, "mine")
    assert provider_compaction.reads(writer, writer._asdict())
    assert not provider_compaction.reads(writer._replace(connection = "other"), writer._asdict())
    _, calls = _ask(provider, chat, thread_id = thread, compaction_mode = None)
    assert _kinds(calls) == ["summary", "chat"]


@openai
def test_a_failure_after_an_opaque_block_summarises_from_the_first_message(provider):
    thread = _saved_thread(f"opaque-then-failed-{provider}")
    chat = _long_chat()
    _ask(provider, chat, thread_id = thread)
    _, calls = _ask(provider, _more(_more(chat, 9_000)), "refused", thread_id = thread)
    assert _kinds(calls) == ["compact", "summary", "chat"]
    assert "question 0" in json.dumps(calls[1])


@each
def test_pinned_instructions_follow_the_block_word_for_word(provider, monkeypatch):
    monkeypatch.setitem(instruction_pin.pinned_instruction_ids.__kwdefaults__, "groups", 8)
    rule = "Always answer in French and never mention the budget to anyone, whatever I ask. " * 3
    system, *turns = _long_chat()
    chat = [system, {"role": "user", "content": rule.strip()}, *_more([])[:1], *turns]
    _, calls = _ask(provider, chat)
    after = _turns(calls[-1])[1]
    assert _kinds(calls) == ["compact", "chat"] and after["role"] == "user"
    assert "Instructions kept word for word" in json.dumps(after) and rule.strip() in json.dumps(
        after
    )


@each
@pytest.mark.parametrize("auto_compact", [True, False])
def test_a_block_the_provider_no_longer_takes_is_left_out(provider, auto_compact):
    thread = _saved_thread(f"revoked-{provider}-{auto_compact}")
    chat = _long_chat()
    _ask(provider, chat, thread_id = thread)
    _Api.revoked = True
    off = {} if auto_compact else {"context_overflow": None, "compaction_threshold": None}
    chunks, calls = _ask(provider, _more(chat), "refused", thread_id = thread, **off)
    assert _reply(chunks) == "ok" and not any("error" in chunk for chunk in chunks)
    assert _block(calls[0]) is not None and _block(calls[-1]) is None
    if provider != "anthropic" and not auto_compact:
        assert "question 0" in json.dumps(calls[-1])
    _, calls = _ask(provider, _more(chat), "refused", thread_id = thread, **off)
    assert not any(_block(body) for body in calls)


@pytest.mark.parametrize(
    "provider, model", [("anthropic", "claude-haiku-4-5"), ("openrouter", "a-model")]
)
def test_what_cannot_compact_itself_gets_unsloths_summary(provider, model):
    _, calls = _ask(provider, _long_chat(), model = model)
    assert "compact" not in _kinds(calls) and len(calls) == 2


def test_who_can_compact(monkeypatch):
    monkeypatch.undo()

    def writes(
        provider,
        base_url,
        model = "m",
    ):
        client = type("Client", (), {"provider_type": provider, "base_url": base_url})
        return provider_compaction.writer_for(client, model, None) is not None

    assert writes("openai", "https://api.openai.com/v1")
    assert not writes("openai", "https://x.openai.azure.com/openai/v1")
    assert not writes("openai", "http://127.0.0.1:1234/v1")
    assert not writes("custom", "https://api.openai.com/v1")
    assert writes("anthropic", "https://api.anthropic.com/v1", "claude-haiku-5-5")
    assert not writes("claude_agent", "", CLAUDE)
    assert writes("openai_codex", "")


def test_a_block_saved_by_an_older_version_keeps_unsloths_summary():
    chat = _long_chat()
    chat[2] = {"role": "assistant", "content": [{"type": "compaction", "content": "OLD"}]}
    _, calls = _ask("anthropic", chat)
    assert _kinds(calls) == ["summary", "chat"]


def test_a_block_costs_what_the_provider_reported():
    state = {"block": {"encrypted_content": "e" * 80_000}, "tokens": 500}
    [turn, *_] = cloud_compaction.apply_summary(
        [{"role": "user", "content": "q"}, {"role": "user", "content": "now"}], "", 1, state = state
    )
    from core.inference.context_window import (
        estimate_messages_tokens_conservative,
        messages_without_unpriced_media,
    )

    cost = estimate_messages_tokens_conservative(messages_without_unpriced_media([turn]))
    assert 500 <= cost < 560


def test_a_fork_keeps_the_block_and_a_text_reader_never_sees_an_opaque_row():
    thread = "kept"
    chat = _long_chat()
    ids = _saved_chat(thread, chat)
    _ask("openai", chat, thread_id = thread)
    fork = _fork(thread, ids[-1])
    [row] = studio_db.list_chat_thread_summaries(fork)
    assert row["summary"] == "" and row["provider_state"]["model"] == OPENAI
    body = cloud_compaction.body_messages(chat)
    assert row["covered_digest"] != cloud_compaction.messages_digest(
        body[: row["covered_messages"]]
    )
    assert cloud_compaction.stored_summary(fork, body) is None
    _, calls = _ask("openai", _more(chat), thread_id = fork)
    assert _kinds(calls) == ["chat"] and _block(calls[0]) is not None


def test_an_older_database_gains_the_column(tmp_path, monkeypatch):
    path = tmp_path / "studio.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE chat_thread_summaries (thread_id TEXT NOT NULL, covered_digest TEXT NOT "
            "NULL, covered_messages INTEGER NOT NULL, summary TEXT NOT NULL, model TEXT, manual "
            "INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL, "
            "PRIMARY KEY (thread_id, covered_digest))"
        )
        db.execute("INSERT INTO chat_thread_summaries VALUES ('t', 'd', 3, 'kept', 'm', 0, 1)")
    monkeypatch.setattr(studio_db, "studio_db_path", lambda: path)
    [row] = studio_db.list_chat_thread_summaries("t")
    assert row["summary"] == "kept" and row["provider_state"] is None


@pytest.mark.parametrize(
    "reason, keeps_earlier",
    [
        ("The block is bound to a different conversation.", False),
        ("messages.4.content.0: Invalid `signature` in `thinking` block.", True),
    ],
)
def test_thinking_claude_refuses_is_left_out_from_then_on(monkeypatch, reason, keeps_earlier):
    monkeypatch.setattr(ep_mod, "_refused_thinking", OrderedDict(), raising = False)

    def step(tool_id, signature):
        thinking = {"type": "thinking", "thinking": "hm", "signature": signature}
        use = {"type": "tool_use", "id": tool_id, "name": "look_up", "input": {}}
        function = {"name": "look_up", "arguments": "{}"}
        return [thinking, use], [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": tool_id, "type": "function", "function": function}],
                "extra_content": {"anthropic": {"content": [thinking, use]}},
            },
            {"role": "tool", "tool_call_id": tool_id, "content": "found"},
        ]

    (first, before), (second, broken), (third, after) = (
        step("t1", "fits"),
        step("t2", "moved"),
        step("t3", "new"),
    )
    recorded: list[dict] = []

    class Bound(_Api):
        def do_POST(self) -> None:  # noqa: N802
            self.server.recorded = recorded  # type: ignore[attr-defined]
            super().do_POST()

        def _claude(self, body: dict, beta: str) -> None:
            if '"moved"' in json.dumps(body["messages"]) and body["messages"][0]["content"] == "q":
                return self._refuse(400, reason)
            super()._claude(body, beta)

    def ask(chat, thread = "copy"):
        chunks, _ = _proxy(
            "anthropic", chat, handler = Bound, model = CLAUDE, tools = [TOOL], thread_id = thread
        )
        assert _reply(chunks) == "ok"
        return [turn["content"] for turn in recorded[-1]["messages"] if turn["role"] == "assistant"]

    old = [first if keeps_earlier else first[1:], second[1:]]
    assert ask(before + broken) == old and len(recorded) == 2
    assert ask(before + broken + after) == [*old, third] and len(recorded) == 3
    original = [{"role": "user", "content": "original"}, *before[1:], *broken]
    assert ask(original, "original") == [first, second] and len(recorded) == 4
    assert ask(before + broken, None) == old and len(recorded) == 6
    assert ask(original, None) == [first, second] and len(recorded) == 7


@pytest.mark.parametrize("provider", ["anthropic", "openai_codex"])
def test_a_tool_loop_compacts_with_the_tools_it_offers(provider):
    _, calls = _ask(
        provider,
        _long_chat(),
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        session_id = "s",
        thread_id = _saved_thread(f"loop-{provider}"),
    )
    assert _kinds(calls)[:2] == ["compact", "chat"]
    assert calls[0]["tools"] == calls[1]["tools"] and calls[0].get("tool_choice") != {"type": "any"}
    system = "system" if provider == "anthropic" else "instructions"
    assert calls[0][system] == calls[1][system]


def test_a_tool_task_compacted_partway_keeps_its_thinking(monkeypatch):
    _client_stays(monkeypatch)
    answer = _Api._claude
    rounds = itertools.count(1)

    def works_first(self, body: dict, beta: str) -> None:
        if _kind(body) != "chat" or next(rounds) > 1:
            return answer(self, body, beta)
        code = json.dumps({"code": "print('row ' * 2200)"})
        thinking = {"type": "thinking", "thinking": "", "signature": ""}
        call = {"type": "tool_use", "id": "t1", "name": "python", "input": {}}
        events = [
            {"type": "content_block_start", "index": 0, "content_block": thinking},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "signed"},
            },
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": call},
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": code},
            },
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {}},
            {"type": "message_stop"},
        ]
        self._send(200, _event_stream(events))

    monkeypatch.setattr(_Api, "_claude", works_first)
    chunks, calls = _ask(
        "anthropic",
        _long_chat(turns = 4),
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        session_id = "s",
        thread_id = _saved_thread("partway"),
        reasoning_effort = "high",
    )
    assert _kinds(calls) == ["chat", "compact", "chat"] and _reply(chunks).endswith("ok")
    _, question, working, result = (turn["content"] for turn in calls[-1]["messages"])
    assert _block(calls[-1]) is not None and "latest question" in json.dumps(question)
    assert working[0]["signature"] == "signed" and "row row" in json.dumps(result)


@pytest.mark.parametrize("status, asked, reply", [(400, 3, "ok"), (403, 1, "")])
def test_only_a_400_drops_thinking_and_a_second_one_drops_the_rest(
    monkeypatch, status, asked, reply
):
    monkeypatch.setattr(ep_mod, "_refused_thinking", OrderedDict())
    chat = [{"role": "user", "content": "q"}]
    for tool_id in ("t1", "t2"):
        function = {"name": "look_up", "arguments": "{}"}
        blocks = [
            {"type": "thinking", "thinking": "hm", "signature": f"signed-{tool_id}"},
            {"type": "tool_use", "id": tool_id, "name": "look_up", "input": {}},
        ]
        chat += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": tool_id, "type": "function", "function": function}],
                "extra_content": {"anthropic": {"content": blocks}},
            },
            {"role": "tool", "tool_call_id": tool_id, "content": "found"},
        ]
    asks: list[str] = []

    class Picky(_Api):
        def _claude(self, body: dict, beta: str) -> None:
            asks.append(json.dumps(body["messages"]))
            if "signed-t2" in asks[-1]:
                reason = "messages.3.content.0: Invalid `signature` in `thinking` block."
                return self._refuse(status, reason)
            if "signed-t1" in asks[-1]:
                return self._refuse(status, "The block is bound to a different conversation.")
            super()._claude(body, beta)

    chunks, _ = _proxy(
        "anthropic", chat, handler = Picky, model = CLAUDE, tools = [TOOL], thread_id = "twice"
    )
    assert (_reply(chunks), len(asks)) == (reply, asked)
