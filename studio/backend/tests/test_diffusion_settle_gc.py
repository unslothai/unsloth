# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import asyncio
import gc
import sys
import types
from pathlib import Path

import core.inference.diffusion_gc_settle as settle
import pytest

BACKEND = Path(__file__).resolve().parents[1]


class _Log:
    def __init__(self):
        self.infos = []

    def info(self, msg, *args):
        self.infos.append(msg % args)


@pytest.fixture
def full_collections(monkeypatch):
    seen = []

    def cb(phase, info):
        if phase == "stop":
            seen.append(info["generation"])

    monkeypatch.delenv(settle.SETTLE_GC_ENV, raising = False)
    monkeypatch.setattr(settle, "_STATE", [False, False])
    monkeypatch.setattr(settle, "_SETTLED_GRAPHS", [None])
    monkeypatch.setattr(settle, "_BUSY", [])
    monkeypatch.setattr(settle, "_WORK", [0, 0.0])
    monkeypatch.setattr(settle, "FLUSH_DELAY_S", 0)
    gc.callbacks.append(cb)
    try:
        yield seen
    finally:
        gc.callbacks.remove(cb)


@pytest.fixture
def dynamo(monkeypatch):
    counters = {"stats": {"unique_graphs": 0}}
    monkeypatch.setitem(
        sys.modules, "torch._dynamo.utils", types.SimpleNamespace(counters = counters)
    )
    return counters["stats"]


class _Backend:
    def __init__(self):
        self.busy = False

    def check(self):
        return self.busy


def test_load_arms_and_the_idle_settle_collects_once(full_collections, dynamo):
    dynamo["unique_graphs"] = 3
    log = _Log()
    assert settle.arm_after_load(log) is True
    assert 2 not in full_collections
    assert settle.settle_if_idle() is True
    assert 2 in full_collections
    assert settle._SETTLED_GRAPHS == [3]
    assert any("full Python GC while idle" in line for line in log.infos)
    full_collections.clear()
    assert settle.settle_if_idle() is False
    assert 2 not in full_collections


def test_a_running_or_queued_generation_defers_the_collection(full_collections, dynamo):
    backend = _Backend()
    settle.register_busy(backend.check)
    settle.arm_after_load(_Log())
    backend.busy = True
    assert settle.settle_if_idle() is False
    assert 2 not in full_collections
    assert settle.armed()
    backend.busy = False
    assert settle.settle_if_idle() is True
    assert 2 in full_collections


def test_a_dead_backend_does_not_block(full_collections):
    backend = _Backend()
    backend.busy = True
    settle.register_busy(backend.check)
    del backend
    gc.collect()
    full_collections.clear()
    settle.arm_after_load(None)
    assert settle.settle_if_idle() is True


@pytest.mark.parametrize("value", ["0", "off", "false", "no", " OFF "])
def test_kill_switch_never_arms(full_collections, monkeypatch, value):
    monkeypatch.setenv(settle.SETTLE_GC_ENV, value)
    assert settle.arm_after_load(_Log()) is False
    assert settle.settle_if_idle() is False
    assert 2 not in full_collections


def test_gc_disabled_by_the_user_stays_disabled(full_collections):
    settle.arm_after_load(None)
    gc.disable()
    try:
        assert settle.settle_if_idle() is False
        assert not settle.armed()
    finally:
        gc.enable()
    assert 2 not in full_collections


def test_render_arms_only_after_a_new_graph(full_collections, dynamo):
    assert settle.arm_if_compiled(None) is False
    settle.arm_after_load(None)
    assert settle.settle_if_idle() is True
    assert settle.arm_if_compiled(None) is False
    dynamo["unique_graphs"] += 3
    assert settle.arm_if_compiled(None) is True
    full_collections.clear()
    assert settle.settle_if_idle() is True
    assert 2 in full_collections
    assert settle.arm_if_compiled(None) is False


def test_no_torch_loaded_counts_zero_graphs(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch._dynamo.utils", None)
    assert settle._dynamo_graph_count() == 0


def test_middleware_collects_after_the_response_is_delivered(full_collections):
    events = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    async def send(message):
        events.append(("send", message["type"], list(full_collections)))

    settle.arm_after_load(None)
    middleware = settle.HeapSettleMiddleware(app)
    asyncio.run(middleware({"type": "http"}, None, send))
    assert all(2 not in seen for _, _, seen in events)
    thread = next(
        (t for t in __import__("threading").enumerate() if t.name == "unsloth-gc-settle"), None
    )
    if thread is not None:
        thread.join(5)
    assert 2 in full_collections
    assert not settle.armed()


def test_a_request_queued_during_the_flush_delay_defers_the_collection(
    full_collections, monkeypatch
):
    backend = _Backend()
    settle.register_busy(backend.check)
    monkeypatch.setattr(settle, "FLUSH_DELAY_S", 0.2)
    settle.arm_after_load(None)
    thread = settle.schedule_settle()
    backend.busy = True
    thread.join(5)
    assert 2 not in full_collections
    assert settle.armed()
    backend.busy = False
    thread = settle.schedule_settle()
    thread.join(5)
    assert 2 in full_collections


def test_middleware_is_a_no_op_when_nothing_is_owed(full_collections):
    async def app(scope, receive, send):
        return None

    asyncio.run(settle.HeapSettleMiddleware(app)({"type": "http"}, None, None))
    assert settle.schedule_settle() is None
    assert 2 not in full_collections


def _calls(func: ast.FunctionDef) -> dict:
    out: dict = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else getattr(node.func, "id", None)
            )
            out.setdefault(name, []).append(node.lineno)
    return out


def _method(name: str) -> ast.FunctionDef:
    tree = ast.parse((BACKEND / "core/inference/diffusion.py").read_text(encoding = "utf-8"))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def test_no_collection_inside_load_or_generate():
    for name in ("load_pipeline", "generate"):
        calls = _calls(_method(name))
        assert "settle_if_idle" not in calls and "collect" not in calls, name
    assert _calls(_method("load_pipeline"))["arm_after_load"]
    generate = _calls(_method("generate"))
    assert generate["arm_if_compiled"]
    count_line = next(
        node.lineno
        for node in ast.walk(_method("generate"))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "__setattr__"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "generation_count"
    )
    assert count_line < min(generate["arm_if_compiled"])


def test_backend_registers_its_busy_check_and_the_app_mounts_the_middleware():
    tree = ast.parse((BACKEND / "core/inference/diffusion.py").read_text(encoding = "utf-8"))
    cls = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "DiffusionBackend"
    )
    init = _calls(
        next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    )
    assert "register_busy" in init
    main = (BACKEND / "main.py").read_text(encoding = "utf-8")
    assert "app.add_middleware(HeapSettleMiddleware)" in main


def _join_settle_thread():
    thread = next(
        (t for t in __import__("threading").enumerate() if t.name == "unsloth-gc-settle"), None
    )
    if thread is not None:
        thread.join(5)


def test_a_poll_during_response_encoding_does_not_collect_inside_the_request(
    full_collections, monkeypatch
):
    _join_settle_thread()
    monkeypatch.setattr(settle, "FLUSH_DELAY_S", 0.05)
    backend = _Backend()
    settle.register_busy(backend.check)
    settle.arm_after_load(None)
    sent = []

    async def app(scope, receive, send):
        if scope["method"] == "POST":
            await asyncio.sleep(0.3)
            sent.append(list(full_collections))
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def noop(message):
        return None

    async def main():
        middleware = settle.HeapSettleMiddleware(app)
        post = asyncio.create_task(
            middleware(
                {"type": "http", "method": "POST", "path": "/api/inference/images/generate"},
                None,
                noop,
            )
        )
        await asyncio.sleep(0.02)
        await middleware(
            {"type": "http", "method": "GET", "path": "/api/inference/images/generate-progress"},
            None,
            noop,
        )
        await post

    asyncio.run(main())
    assert sent == [[]]
    _join_settle_thread()
    assert 2 in full_collections


def test_back_to_back_requests_defer_the_collection_until_the_server_is_quiet(
    full_collections, monkeypatch
):
    _join_settle_thread()
    monkeypatch.setattr(settle, "FLUSH_DELAY_S", 0.15)
    settle.arm_after_load(None)
    starts = []

    async def app(scope, receive, send):
        starts.append(list(full_collections))
        await asyncio.sleep(0.12)
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def noop(message):
        return None

    async def main():
        middleware = settle.HeapSettleMiddleware(app)
        scope = {"type": "http", "method": "POST", "path": "/api/inference/images/generate"}
        for _ in range(3):
            await middleware(dict(scope), None, noop)
            await asyncio.sleep(0.05)
            assert 2 not in full_collections

    asyncio.run(main())
    assert starts == [[], [], []]
    _join_settle_thread()
    assert 2 in full_collections
    assert not settle.armed()


def test_an_exempt_path_stays_open_without_holding_the_settle(full_collections):
    _join_settle_thread()
    settle.register_work_exempt_path("/api/chat/watch")
    settle.arm_after_load(None)
    in_flight_during = []

    async def app(scope, receive, send):
        in_flight_during.append(settle.work_in_flight())
        await asyncio.sleep(0.3)
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def noop(message):
        return None

    async def main():
        middleware = settle.HeapSettleMiddleware(app)
        watch = asyncio.create_task(
            middleware(
                {"type": "http", "method": "POST", "path": "/api/chat/watch"},
                None,
                noop,
            )
        )
        await asyncio.sleep(0.05)
        # The watch stream is open, but it is a subscription: nothing is in flight,
        # so the owed collection runs instead of waiting for the stream to close.
        assert settle.work_in_flight() == 0
        thread = settle.schedule_settle()
        assert thread is not None
        thread.join(5)
        assert 2 in full_collections
        await watch

    asyncio.run(main())
    assert in_flight_during == [0]
    assert not settle.armed()


def test_an_unexempt_post_still_counts_as_work(full_collections):
    async def app(scope, receive, send):
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def noop(message):
        return None

    async def main():
        seen = []

        async def spy(scope, receive, send):
            seen.append(settle.work_in_flight())
            await app(scope, receive, send)

        await settle.HeapSettleMiddleware(spy)(
            {"type": "http", "method": "POST", "path": "/api/chat/watch/other"},
            None,
            noop,
        )
        assert seen == [1]
        assert settle.work_in_flight() == 0

    asyncio.run(main())


def test_an_exempt_path_under_a_root_path_stays_open_without_holding_the_settle(
    full_collections,
):
    _join_settle_thread()
    settle.register_work_exempt_path("/api/chat/watch")
    settle.arm_after_load(None)
    in_flight_during = []

    async def app(scope, receive, send):
        in_flight_during.append(settle.work_in_flight())
        await asyncio.sleep(0.3)
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def noop(message):
        return None

    async def main():
        middleware = settle.HeapSettleMiddleware(app)
        # Under `--root-path /hub`, uvicorn keeps the prefix in `path`; the exemption
        # must still apply, or the watch stream holds the settle for its whole life.
        watch = asyncio.create_task(
            middleware(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/hub/api/chat/watch",
                    "root_path": "/hub",
                },
                None,
                noop,
            )
        )
        await asyncio.sleep(0.05)
        assert settle.work_in_flight() == 0
        thread = settle.schedule_settle()
        assert thread is not None
        thread.join(5)
        assert 2 in full_collections
        await watch

    asyncio.run(main())
    assert in_flight_during == [0]
    assert not settle.armed()


def test_a_near_miss_path_under_a_root_path_still_counts_as_work(full_collections):
    settle.register_work_exempt_path("/api/chat/watch")

    async def app(scope, receive, send):
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def noop(message):
        return None

    async def main():
        seen = []

        async def spy(scope, receive, send):
            seen.append(settle.work_in_flight())
            await app(scope, receive, send)

        await settle.HeapSettleMiddleware(spy)(
            {
                "type": "http",
                "method": "POST",
                "path": "/hub/api/chat/watch/other",
                "root_path": "/hub",
            },
            None,
            noop,
        )
        assert seen == [1]
        assert settle.work_in_flight() == 0

    asyncio.run(main())


def test_main_registers_the_chat_watch_exemption():
    main = (BACKEND / "main.py").read_text(encoding = "utf-8")
    assert 'register_work_exempt_path("/api/chat/watch")' in main
