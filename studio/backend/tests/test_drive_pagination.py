# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import contextlib
import json
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import mcp_client, mcp_connectors
from core.inference.mcp_client import call_tool_sync
from core.inference.mcp_connectors import get_connector

DRIVE = get_connector("google-drive").url
TOKEN = "t" * 300
OAUTH = {"oauth_session": "s1", "oauth_scopes": "drive.readonly"}


def _page(ids, token = None):
    data = {"files": [{"id": i, "name": f"file {i}"} for i in ids]}
    if token:
        data["nextPageToken"] = token
    return SimpleNamespace(
        content = [SimpleNamespace(type = "text", text = json.dumps(data))],
        is_error = False,
        structured_content = data,
    )


@pytest.fixture
def drive(monkeypatch):
    calls, pages = [], []

    @contextlib.asynccontextmanager
    async def client(*args, **kwargs):
        yield object()

    async def call(_client, name, args, _check):
        calls.append(dict(args))
        page = pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return page

    async def granted(*args):
        return None

    monkeypatch.setattr(mcp_client, "_client", client)
    monkeypatch.setattr(mcp_client, "_call_tool_with_param_headers", call)
    monkeypatch.setattr(mcp_client, "_check_tool_grant", granted)
    monkeypatch.setattr(mcp_connectors, "_account", lambda: "acct")
    monkeypatch.setattr(mcp_connectors, "_drive_pages", deque(maxlen = 128), raising = False)

    def run(args, scope = "chat-1"):
        return call_tool_sync(
            DRIVE, None, "search_files", args, use_oauth = True, scope = scope, **OAUTH
        )

    return SimpleNamespace(calls = calls, pages = pages, run = run)


def _body(text):
    return json.loads(text.partition("\n")[2])


def test_next_page_token_comes_before_file_metadata():
    page = _page(["a", "b"], token = TOKEN)
    out = mcp_connectors.describe_search_page(
        DRIVE, "search_files", page.structured_content, page.content[0].text
    )
    head, _, body = out.partition("\n")
    assert head.startswith("Google Drive returned 2 files on this page.")
    assert next(iter(json.loads(body))) == "nextPageToken"
    assert body.index(TOKEN) < body.index('"files"')


def test_short_reference_resolves_only_in_its_own_scope(drive):
    drive.pages.append(_page(["a", "b"], token = TOKEN))
    ref = _body(drive.run({"query": "q", "pageSize": 2}))["nextPageToken"]
    assert ref.startswith("studio-page-") and len(ref) < 40

    drive.pages.append(_page(["c", "d"]))
    assert [
        f["id"] for f in _body(drive.run({"query": "q", "pageSize": 2, "pageToken": ref}))["files"]
    ] == ["c", "d"]
    assert drive.calls[-1]["pageToken"] == TOKEN

    for scope, args in (("chat-2", {"query": "q"}), ("chat-1", {"query": "other"})):
        out = drive.run({**args, "pageSize": 2, "pageToken": ref}, scope = scope)
        assert out.startswith("Error: This Drive page token is unavailable")
    assert len(drive.calls) == 2


def test_overlapping_relevance_page_is_refilled_once(drive):
    drive.pages.append(_page(["a", "b"], token = TOKEN))
    ref = _body(drive.run({"query": "q", "pageSize": 2}))["nextPageToken"]

    drive.pages += [_page(["b", "c"], token = TOKEN + "2"), _page(["b", "c", "d"], token = TOKEN + "3")]
    out = drive.run({"query": "q", "pageSize": 2, "pageToken": ref})
    assert [f["id"] for f in _body(out)["files"]] == ["c", "d"]
    assert [c["pageSize"] for c in drive.calls[1:]] == [2, 3]
    assert drive.calls[2]["pageToken"] == TOKEN


def test_original_google_token_still_passes_through(drive):
    drive.pages.append(_page(["x"]))
    drive.run({"query": "q", "pageToken": TOKEN})
    assert drive.calls[-1]["pageToken"] == TOKEN


def test_placeholder_token_in_same_batch_uses_previous_page(monkeypatch):
    from core.inference import tool_loop_controller as tlc
    from storage import mcp_servers_db

    name = "mcp__drv__search_files"
    spec = {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    monkeypatch.setattr(
        mcp_servers_db, "get_server_for_tool", lambda key: {"connector_id": "google-drive"}
    )
    page = _page(["a", "b"], token = "studio-page-abcdef1234")
    first_result = mcp_connectors.describe_search_page(
        DRIVE, "search_files", page.structured_content, page.content[0].text
    )

    def call(i, args):
        return {"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}

    controller = tlc.ToolLoopController(tools = [spec])
    controller.begin_batch()
    first = controller.prepare_call(call(1, {"query": "q"}))
    controller.record_result(first, first_result)
    second = controller.prepare_call(call(2, {"query": "q", "pageToken": "NEXT_PAGE_TOKEN"}))
    assert second.arguments["pageToken"] == "studio-page-abcdef1234"

    controller.begin_batch()
    third = controller.prepare_call(call(3, {"query": "q", "pageToken": "next_page_token"}))
    assert third.arguments["pageToken"] == "next_page_token"


def test_failed_refill_keeps_the_page_that_already_succeeded(drive):
    drive.pages.append(_page(["a", "b"], token = TOKEN))
    ref = _body(drive.run({"query": "q", "pageSize": 2}))["nextPageToken"]

    drive.pages += [_page(["b", "c"], token = TOKEN + "2"), ConnectionError("reset")]
    out = drive.run({"query": "q", "pageSize": 2, "pageToken": ref})
    assert not out.startswith("Error")
    assert [f["id"] for f in _body(out)["files"]] == ["c"]
    assert _body(out)["nextPageToken"].startswith("studio-page-")


def test_text_only_overlap_is_refilled(drive):
    def text_only(page):
        page.structured_content = None
        return page

    drive.pages.append(text_only(_page(["a", "b"], token = TOKEN)))
    ref = _body(drive.run({"query": "q", "pageSize": 1}))["nextPageToken"]

    drive.pages += [
        text_only(_page(["b"], token = TOKEN + "2")),
        text_only(_page(["b", "c"], token = TOKEN + "3")),
    ]
    out = drive.run({"query": "q", "pageSize": 1, "pageToken": ref})
    assert [f["id"] for f in _body(out)["files"]] == ["c"]
    assert [c["pageSize"] for c in drive.calls[1:]] == [1, 2]


def test_external_provider_loop_repairs_placeholder_in_one_batch(monkeypatch):
    import asyncio
    import threading

    from core.inference import studio_tool_loop as loop_mod
    from storage import mcp_servers_db

    name = "mcp__drv__search_files"
    spec = {
        "type": "function",
        "function": {
            "name": name,
            "description": "",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    page = _page(["a", "b"], token = "studio-page-abcdef1234")
    first_result = mcp_connectors.describe_search_page(
        DRIVE, "search_files", page.structured_content, page.content[0].text
    )
    executed = []

    def execute(tool, arguments, **kwargs):
        executed.append(dict(arguments))
        return first_result if len(executed) == 1 else "ok"

    monkeypatch.setattr(loop_mod, "execute_tool", execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda *a: False)
    monkeypatch.setattr(
        mcp_servers_db, "get_server_for_tool", lambda key: {"connector_id": "google-drive"}
    )

    def delta(index, args):
        call = {
            "index": index,
            "id": f"c{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return "data: " + json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]})

    finish = "data: " + json.dumps(
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
    )
    turns = [
        [
            delta(0, {"query": "q"}),
            delta(1, {"query": "q", "pageToken": "NEXT_PAGE_TOKEN"}),
            finish,
        ],
        ["data: [DONE]"],
    ]

    class Transport:
        heals_text_tool_calls = False

        def stream(self, **kwargs):
            lines = turns.pop(0) if turns else ["data: [DONE]"]

            async def gen():
                for line in lines:
                    yield line

            return gen()

    async def collect():
        agen = loop_mod.stream_with_studio_tools(
            Transport(),
            run = loop_mod.ToolLoopRun(
                messages = [{"role": "user", "content": "hi"}],
                session_id = "s1",
                thread_id = "t1",
                model = "m",
            ),
            policy = loop_mod.ToolLoopPolicy(
                tools = [spec],
                max_calls = 25,
                timeout = 300,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = threading.Event(),
        )
        async for _ in agen:
            pass

    asyncio.new_event_loop().run_until_complete(collect())
    assert [args.get("pageToken") for args in executed] == [None, "studio-page-abcdef1234"]
