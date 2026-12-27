# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool rounds against a real local server that refuses invalid UTF-8 and unanswered calls (#27193)."""

import asyncio
import contextlib
import json
import sys

import httpx
import pytest

from core.inference.anthropic_compat import fold_tool_results_into_user
from core.inference.external_provider import ExternalProviderClient
from core.inference.steady_http import SteadyAsyncClient, transport_error_text
from core.inference.tool_loop_controller import ToolLoopController
from models.inference import AnthropicMessage, ChatMessage, ResponsesRequest
from routes.inference import (
    _build_external_messages,
    _coalesce_consecutive_user_turns,
    _strip_provider_synthetic_tool_history,
    close_open_tool_calls,
)
from utils.valid_unicode import valid_unicode


def _call(call_id, name = "terminal"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}


def _history_fault(messages):
    pending = []
    for message in messages:
        if message["role"] == "tool":
            if message["tool_call_id"] not in pending:
                return "a result without a call"
            pending.remove(message["tool_call_id"])
        elif pending:
            return "a call without a result"
        else:
            pending = [call["id"] for call in message.get("tool_calls") or []]
    return "a call without a result" if pending else None


class _Server:
    def __init__(
        self,
        keep = False,
        before_close_s = 0.0,
        reset = False,
    ):
        self.keep, self.before_close_s, self.reset = keep, before_close_s, reset
        self.connections = self.requests = 0
        self.bodies = []

    async def __aenter__(self):
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}/v1"
        return self

    async def __aexit__(self, *_):
        self.server.close()

    async def _serve(self, reader, writer):
        self.connections += 1
        served = False
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                size = int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0])
                raw = await reader.readexactly(size)
                self.requests += 1
                if served and not self.keep:
                    await asyncio.sleep(self.before_close_s)
                    if self.reset:
                        writer.transport.abort()
                    return
                served = True
                body = json.loads(raw.decode("utf-8"))
                self.bodies.append(body)
                fault = _history_fault(body["messages"])
                if fault:
                    out, status, kind = fault.encode(), b"400 Bad Request", b"text/plain"
                else:
                    chunk = {"choices": [{"index": 0, "delta": {"content": "ok"}}]}
                    out = b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n"
                    status, kind = b"200 OK", b"text/event-stream"
                writer.write(
                    b"HTTP/1.1 %s\r\nContent-Type: %s\r\nContent-Length: %d\r\n\r\n%s"
                    % (status, kind, len(out), out)
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()


async def _ask(url, messages):
    client = ExternalProviderClient("custom", url, "key")
    lines = [
        line
        async for line in client.stream_chat_completion(
            messages = messages, model = "m", temperature = 0.1, top_p = 1.0, max_tokens = 8
        )
    ]
    return next((line for line in lines if '"error"' in line), None)


_USER = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("reset", [False, True])
def test_a_dropped_idle_connection_is_opened_again(reset):
    async def run():
        async with _Server(reset = reset) as server:
            for _ in range(3):
                assert await _ask(server.url, _USER) is None
            assert (server.connections, len(server.bodies)) == (3, 3)

    asyncio.run(run())


def test_a_healthy_connection_is_kept():
    async def run():
        async with _Server(keep = True) as server:
            for _ in range(3):
                assert await _ask(server.url, _USER) is None
            assert (server.connections, server.requests) == (1, 3)

    asyncio.run(run())


def test_a_request_the_server_worked_on_is_not_sent_again(monkeypatch):
    monkeypatch.setattr("core.inference.steady_http._STALE_CONNECTION_S", 0.2)

    async def run():
        async with _Server(before_close_s = 0.6) as server:
            assert await _ask(server.url, _USER) is None
            assert "Error communicating with custom" in await _ask(server.url, _USER)
            assert server.requests == 2

    asyncio.run(run())


def test_only_streamed_chats_and_reads_are_sent_again():
    async def run(ask):
        async with _Server() as server, SteadyAsyncClient() as client:
            url, body = f"{server.url}/images/generations", {"messages": _USER}
            await client.post(url, json = body)
            with contextlib.suppress(httpx.RemoteProtocolError):
                await ask(client, url, body)
            return server.requests

    async def post(client, url, body):
        await client.post(url, json = body)

    async def get(client, url, body):
        await client.request("GET", url, json = body)

    async def stream(client, url, body):
        async with client.stream("POST", url, json = body):
            pass

    assert [asyncio.run(run(ask)) for ask in (post, get, stream)] == [2, 3, 3]


def test_a_slow_upload_does_not_count_as_work_of_the_server(monkeypatch):
    monkeypatch.setattr("core.inference.steady_http._STALE_CONNECTION_S", 0.2)

    async def upload():
        await asyncio.sleep(0.4)
        yield b"{}"

    class Body(httpx.AsyncByteStream):
        def __aiter__(self):
            return upload()

    async def run():
        async with _Server() as server, SteadyAsyncClient() as client:
            url = f"{server.url}/chat/completions"
            await client.post(url, json = {"messages": _USER})
            request = client.build_request("POST", url, headers = {"Content-Length": "2"})
            request.stream = Body()
            with contextlib.suppress(httpx.RemoteProtocolError):
                await client.send(request, stream = True)
            return server.requests

    assert asyncio.run(run()) == 3


def test_a_fresh_connection_that_drops_is_not_tried_again():
    async def run():
        seen = 0

        async def drop(reader, writer):
            nonlocal seen
            seen += 1
            await reader.readuntil(b"\r\n\r\n")
            writer.close()

        server = await asyncio.start_server(drop, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        assert "Error communicating with custom" in await _ask(url, _USER)
        assert seen == 1
        server.close()

    asyncio.run(run())


def test_a_client_closed_during_a_request_reports_the_connection():
    async def run():
        async with _Server(before_close_s = 0.6) as server:
            client = SteadyAsyncClient()
            url, body = f"{server.url}/chat/completions", {"messages": _USER}
            await client.post(url, json = body)
            request = client.build_request("POST", url, json = body)
            waiting = asyncio.create_task(client.send(request, stream = True))
            await asyncio.sleep(0.2)
            await client.aclose()
            with pytest.raises(httpx.HTTPError):
                await waiting

    asyncio.run(run())


def test_a_failure_before_anything_was_sent_is_not_tried_again():
    sends = 0

    def fail(request):
        nonlocal sends
        sends += 1
        raise httpx.ReadError("") if sends == 1 else AssertionError("sent again")

    async def run():
        async with SteadyAsyncClient(transport = httpx.MockTransport(fail)) as client:
            with pytest.raises(httpx.ReadError):
                await client.get("http://server.example/")

    asyncio.run(run())


def test_an_error_without_text_says_what_happened():
    assert transport_error_text(httpx.ReadError("")) == "the connection was closed (ReadError)"
    assert transport_error_text(httpx.ReadError("boom")) == "boom"


def test_lone_surrogates_reach_the_server_as_valid_utf8():
    async def run():
        async with _Server(keep = True) as server:
            text = "half \ud83d, pair \ud83d\ude00, Привет"
            assert await _ask(server.url, [{"role": "user", "content": text}]) is None
            assert server.bodies[0]["messages"][0]["content"] == "half \ufffd, pair 😀, Привет"

    asyncio.run(run())


def test_every_request_format_repairs_lone_surrogates():
    bad, good = "x\udcff", "x\ufffd"
    call = _call("c1", bad)
    assert ChatMessage(role = "user", content = bad).content == good
    assert ChatMessage(role = "user", content = [{"type": "text", "text": bad}]).content[0].text == good
    assert ChatMessage(role = "assistant", tool_calls = [call]).tool_calls == [_call("c1", good)]
    assert AnthropicMessage(role = "user", content = bad).content == good
    assert ResponsesRequest(input = bad).input == good
    assert valid_unicode({"a": [bad, 1, None]}) == {"a": [good, 1, None]}


def test_a_tool_result_is_repaired_before_it_enters_the_chat():
    tool = {"type": "function", "function": {"name": "terminal", "parameters": {}}}
    controller = ToolLoopController(tools = [tool])
    decision = controller.prepare_call(_call("c1"))
    completion = controller.record_result(decision, "out \udce0 end")
    assert completion.tool_message()["content"] == "out \ufffd end"
    json.dumps(completion.tool_end_event(), ensure_ascii = False).encode("utf-8")


_OPEN = [
    {"role": "user", "content": "list the files"},
    {"role": "assistant", "content": "", "tool_calls": [_call("a"), _call("b", "python")]},
    {"role": "tool", "tool_call_id": "a", "name": "terminal", "content": "x"},
    {"role": "user", "content": "go on"},
]


def test_a_chat_with_open_calls_is_accepted_again():
    history = [ChatMessage(**message) for message in _OPEN]
    built = _build_external_messages(history, False, provider_type = "custom")
    assert [m["role"] for m in built] == ["user", "assistant", "tool", "tool", "user"]
    assert built[3]["name"] == "python" and "interrupted" in built[3]["content"]

    async def run():
        async with _Server(keep = True) as server:
            assert await _ask(server.url, built) is None

    asyncio.run(run())


def test_local_models_get_the_same_history():
    kept = _strip_provider_synthetic_tool_history([dict(m) for m in _OPEN])
    assert [m.get("tool_call_id") for m in kept] == [None, None, "a", "b", None]
    # Some local templates pair results by position.
    second = [*_OPEN[:2], {**_OPEN[2], "tool_call_id": "b"}, _OPEN[3]]
    kept = _strip_provider_synthetic_tool_history([dict(m) for m in second])
    assert [m.get("tool_call_id") for m in kept] == [None, None, "a", "b", None]


def test_whole_histories_and_a_turn_nothing_follows_are_left_alone():
    whole = [*_OPEN[:3], {"role": "tool", "tool_call_id": "b", "content": "y"}, _OPEN[3]]
    assert close_open_tool_calls(whole) == whole
    assert close_open_tool_calls(_OPEN[:2]) == _OPEN[:2]
    assert close_open_tool_calls(_OPEN[:3]) == _OPEN[:3]


@pytest.mark.parametrize("bad_id", [["a"], {"id": "a"}, 7, "", None])
def test_calls_with_an_unusable_id_are_left_alone(bad_id):
    history = [_OPEN[0], {**_OPEN[1], "tool_calls": [_call(bad_id), None]}, _OPEN[3]]
    assert close_open_tool_calls(history) == history


def test_a_media_address_is_never_changed():
    part = {"type": "image_url", "image_url": {"url": "https://images.example/\ud800.png"}}
    message = {"role": "user", "content": [part, {"type": "text", "text": "x\ud800"}]}
    assert valid_unicode(message)["content"] == [part, {"type": "text", "text": "x\ufffd"}]


def test_an_id_used_again_in_a_later_turn_is_matched_per_turn():
    turn = [
        {"role": "assistant", "content": "", "tool_calls": [_call("call_0")]},
        {"role": "tool", "tool_call_id": "call_0", "content": "x"},
        {"role": "user", "content": "next"},
    ]
    kept = close_open_tool_calls([*turn, turn[0], turn[2], *turn])
    assert [m["role"] for m in kept[3:6]] == ["assistant", "tool", "user"]
    assert [m["content"] for m in kept if m["role"] == "tool"][::2] == ["x", "x"]
    assert _history_fault(kept) is None


def test_a_result_without_an_id_counts_as_an_answer():
    history = [_OPEN[0], _OPEN[1], {"role": "tool", "content": "x"}, _OPEN[3]]
    assert close_open_tool_calls(history) == history


@pytest.mark.parametrize("content", ["y", [{"type": "text", "text": "y"}]])
def test_results_folded_for_templates_without_a_tool_role_count_as_answers(content):
    whole = [*_OPEN[:3], {"role": "tool", "tool_call_id": "b", "content": content}, _OPEN[3]]
    folded = _coalesce_consecutive_user_turns(fold_tool_results_into_user(whole))
    assert _strip_provider_synthetic_tool_history(folded) == folded
    first = fold_tool_results_into_user(_strip_provider_synthetic_tool_history(list(_OPEN)))
    assert _strip_provider_synthetic_tool_history(first) == first
    assert json.dumps(first).count("interrupted") == 1


@pytest.mark.parametrize("typed", ['"C:\\dir"', '"two\nlines"'])
def test_typed_text_that_looks_like_a_folded_result_is_accepted(typed):
    text = f'{{"tool_response": {{"tool_call_id": {typed}}}}}'
    history = [{"role": "user", "content": text}, *_OPEN]
    assert [m["role"] for m in close_open_tool_calls(history)][-3:] == ["tool", "tool", "user"]


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows console code pages")
@pytest.mark.parametrize("oem, page", [(866, 866), (1251, 1251), (866, 65001), (866, 1251)])
@pytest.mark.parametrize("shell", ["cmd", "powershell", "python"])
def test_windows_console_output_reaches_the_server(oem, page, shell, tmp_path, monkeypatch):
    from core.inference import tools
    from utils import child_stdio

    # Codecs are cached by name, so each code page needs its own.
    monkeypatch.setattr(child_stdio, "CONSOLE_OUTPUT_CODEC", f"unsloth_console_test_{oem}")
    monkeypatch.setattr(child_stdio, "_registered", False)
    monkeypatch.setattr(child_stdio, "_oem_codec", lambda: f"cp{oem}")
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id: str(tmp_path))
    codec = "utf-8" if page == 65001 else f"cp{page}"
    (tmp_path / "ru.txt").write_bytes("Привет, мир\r\n".encode(codec))
    (tmp_path / "junk.bin").write_bytes(bytes(range(1, 256)) * 3)
    (tmp_path / "run.bat").write_bytes(
        f"@echo off\r\nchcp {page} >nul\r\ntype ru.txt\r\ntype junk.bin\r\n".encode()
    )
    expected = "Привет, мир"
    if shell == "python":
        code = "import os\nos.system('run.bat')\nprint('Привет, мир')\n"
        out = tools._python_exec(code, session_id = "s", disable_sandbox = True)
    elif shell == "powershell":
        (tmp_path / "run.ps1").write_text(
            f"[Console]::OutputEncoding = [Text.Encoding]::GetEncoding({page})\n"
            "[char]0x41F + 'x'\ncmd /c run.bat\n"
        )
        command = "powershell -NoProfile -ExecutionPolicy Bypass -File run.ps1"
        out = tools._bash_exec(command, session_id = "s", disable_sandbox = True)
        expected = "Пx"
    else:
        # The doubled slash keeps Git Bash from reading /c as a drive.
        out = tools._bash_exec("cmd //c run.bat", session_id = "s", disable_sandbox = True)
    if page in (oem, 65001):
        assert expected in out.split("\x01")[0]
    assert "\x01\x02\x03" in out

    async def run():
        async with _Server(keep = True) as server:
            history = [
                _OPEN[0],
                {"role": "assistant", "content": "", "tool_calls": [_call("a")]},
                {"role": "tool", "tool_call_id": "a", "content": out},
            ]
            assert await _ask(server.url, history) is None
            assert server.bodies[0]["messages"][2]["content"] == out

    asyncio.run(run())
