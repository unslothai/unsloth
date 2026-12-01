# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A diffusion load, and a render that compiled, owe CPython's full collection; it runs after a delivered response
while no generation is running or queued, never inside a render (CPU only, no torch)."""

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
    """Generations of the collections CPython runs while the test body does."""
    seen = []

    def cb(phase, info):
        if phase == "stop":
            seen.append(info["generation"])

    monkeypatch.delenv(settle.SETTLE_GC_ENV, raising = False)
    monkeypatch.setattr(settle, "_STATE", [False, False])
    monkeypatch.setattr(settle, "_SETTLED_GRAPHS", [None])
    monkeypatch.setattr(settle, "_BUSY", [])
    monkeypatch.setattr(settle, "FLUSH_DELAY_S", 0)
    gc.callbacks.append(cb)
    try:
        yield seen
    finally:
        gc.callbacks.remove(cb)


@pytest.fixture
def dynamo(monkeypatch):
    """A stand-in torch._dynamo.utils whose unique graph count the test advances."""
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
    assert 2 not in full_collections  # arming never collects
    assert settle.settle_if_idle() is True
    assert 2 in full_collections
    assert settle._SETTLED_GRAPHS == [3]
    assert any("full Python GC while idle" in line for line in log.infos)
    full_collections.clear()
    assert settle.settle_if_idle() is False  # once
    assert 2 not in full_collections


def test_a_running_or_queued_generation_defers_the_collection(full_collections, dynamo):
    backend = _Backend()
    settle.register_busy(backend.check)
    settle.arm_after_load(_Log())
    backend.busy = True
    assert settle.settle_if_idle() is False
    assert 2 not in full_collections
    assert settle.armed()  # still owed: the next delivered response retries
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
    # before any load settled: a render never arms
    assert settle.arm_if_compiled(None) is False
    settle.arm_after_load(None)
    assert settle.settle_if_idle() is True
    # a steady render: no graph built since the last collection
    assert settle.arm_if_compiled(None) is False
    # the first compiled render (or a background compile that finished, or a new shape)
    dynamo["unique_graphs"] += 3
    assert settle.arm_if_compiled(None) is True
    full_collections.clear()
    assert settle.settle_if_idle() is True
    assert 2 in full_collections
    # once per new graph
    assert settle.arm_if_compiled(None) is False


def test_no_torch_loaded_counts_zero_graphs(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch._dynamo.utils", None)
    assert settle._dynamo_graph_count() == 0


def test_middleware_collects_after_the_response_is_delivered(full_collections):
    """The collection starts only after the app sent its last body message, on a thread of its own."""
    events = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    async def send(message):
        events.append(("send", message["type"], list(full_collections)))

    settle.arm_after_load(None)
    middleware = settle.HeapSettleMiddleware(app)
    asyncio.run(middleware({"type": "http"}, None, send))
    assert all(
        2 not in seen for _, _, seen in events
    )  # nothing collected while the response was sent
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
    backend.busy = True  # the client's next request reached the queue before the delay ran out
    thread.join(5)
    assert 2 not in full_collections
    assert settle.armed()
    backend.busy = False
    thread = settle.schedule_settle()  # that request's delivered response retries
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
    """Both only arm; neither collects inline (the collection is the middleware's, after the response)."""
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
