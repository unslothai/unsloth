# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A /load replacing llama-server saves slot KV after the point of no return, before teardown (#9037)."""

from __future__ import annotations

import ast
from pathlib import Path

_ROUTES = Path(__file__).resolve().parents[1] / "routes" / "inference.py"
_SAVE = "await save_chat_kv_before_unload(counted = current_request_counted, **save_scope)"
_UNLOAD_SAVE = "await save_chat_kv_before_unload()"
_GUARD = "if replacing and llama_backend.is_loaded:"


def _load_model_impl_source() -> str:
    source = _ROUTES.read_text(encoding = "utf-8")
    start = source.index("async def _load_model_impl(")
    end = source.index("\nasync def ", start + 1)
    return source[start:end]


def test_both_teardowns_in_the_load_route_save_the_slot_kv_first():
    body = _load_model_impl_source()
    assert body.count(_SAVE) == 2, "one save per teardown: the GGUF relaunch and the standard load"
    assert body.count(_GUARD) == 2, "each save is guarded by the same replacement predicate"

    assert body.index("outgoing_account = _unload_account()") < body.index("**handoff_kwargs,")
    gguf = body.index(_SAVE)
    standard = body.index(_SAVE, gguf + 1)
    assert body.rindex("_set_preview_resident(None)", 0, gguf) > body.rindex(
        "_raise_if_scoped_load_cancelled()", 0, gguf
    )
    assert gguf < body.index("unsloth_backend.unload_model", gguf)
    assert gguf < body.index("await _run_gguf_load_attempt(", gguf)
    assert body.rindex("_set_preview_resident(None)", 0, standard) > gguf
    standard = body.index("_raise_if_scoped_load_cancelled()", standard)
    assert standard < body.index(
        "await _unload_llama_before_standard_load(llama_backend)", standard
    )


def test_both_load_paths_save_an_outgoing_mlx_model_before_its_teardown():
    body = _load_model_impl_source()
    gguf = body.index("mlx = True, counted = current_request_counted, **save_scope")
    standard = body.index("lambda cancelled: save_chat_kv_before_unload(", gguf)
    cancel_check = body.index("_raise_if_scoped_load_cancelled()", gguf)
    assert gguf < cancel_check < body.index("unsloth_backend.unload_model", gguf)
    assert body.rindex("if replacing and backend.active_model_name:", 0, standard) > gguf
    assert body.index("managed_remote_code_refused()", gguf) < standard
    assert standard < body.index("backend.load_model,", standard) < body.index("**teardown_kw")


def test_the_unload_route_keeps_its_own_save():
    source = _ROUTES.read_text(encoding = "utf-8")
    start = source.index("async def _unload_model_impl(")
    end = source.index("\nasync def ", start + 1)
    assert source[start:end].count(_UNLOAD_SAVE) == 1
    assert source.count(_SAVE) == 2


def test_each_save_is_awaited_under_its_guard():
    tree = ast.parse(_ROUTES.read_text(encoding = "utf-8"))
    impl = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_load_model_impl"
    )
    guarded = []
    for node in ast.walk(impl):
        if not isinstance(node, ast.If):
            continue
        if ast.unparse(node.test) != "replacing and llama_backend.is_loaded":
            continue
        awaited = [
            sub
            for sub in ast.walk(node)
            if isinstance(sub, ast.Await)
            and isinstance(sub.value, ast.Call)
            and getattr(sub.value.func, "id", None) == "save_chat_kv_before_unload"
        ]
        guarded.extend(awaited)
    assert len(guarded) == 2


def test_every_load_route_save_says_whether_the_load_request_is_itself_counted():
    tree = ast.parse(_ROUTES.read_text(encoding = "utf-8"))
    impl = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_load_model_impl"
    )
    calls = [
        node
        for node in ast.walk(impl)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "save_chat_kv_before_unload"
    ]
    assert len(calls) == 4
    for call in calls:
        counted = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}.get("counted")
        assert counted == "current_request_counted"
