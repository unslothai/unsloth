# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

# Locale default cp1252 cannot decode routes/inference.py.
_ROUTE_FILES = ("routes/inference.py", "routes/models.py")


def _async_call_sites(rel: str) -> list[str]:
    tree = ast.parse((_BACKEND / rel).read_text(encoding = "utf-8"))
    found = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.AsyncFunctionDef):
            continue
        for sub in ast.walk(fn):
            if not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)):
                continue
            if sub.func.id == "get_inference_backend":
                found.append(f"{rel}:{sub.lineno} in async {fn.name}")
    return found


def test_no_async_handler_builds_the_singleton_inline():
    offenders = [s for rel in _ROUTE_FILES for s in _async_call_sites(rel)]
    assert not offenders, "async handlers building the singleton inline:\n  " + "\n  ".join(
        offenders
    )


def test_the_offload_is_actually_present():
    total = 0
    for rel in _ROUTE_FILES:
        tree = ast.parse((_BACKEND / rel).read_text(encoding = "utf-8"))
        total += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_thread"
            and any(isinstance(a, ast.Name) and a.id == "get_inference_backend" for a in node.args)
        )
    # Lower the floor only when a site becomes a plain peek.
    assert total >= 13, f"expected the offloaded call sites to survive, found {total}"


def _sync_helpers_that_build_the_singleton(rel: str) -> set[str]:
    tree = ast.parse((_BACKEND / rel).read_text(encoding = "utf-8"))
    names = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        # Peek helper calls the getter only when a test patches it.
        if fn.name == "_peek_inference_backend":
            continue
        for sub in ast.walk(fn):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "get_inference_backend"
            ):
                names.add(fn.name)
    return names


_WORKERS_THAT_RUN_THEIR_CALLBACK = {
    "model_slots.in_slot": ("core/inference/model_slots.py", "fn", 1),
}


def _executed_calls(lam: ast.Lambda) -> list[ast.Call]:
    if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _nodes_in_scope([lam.body])):
        return []
    return _calls_run_in_scope([lam.body])


def _nodes_in_scope(roots: list[ast.AST]) -> list[ast.AST]:
    found, stack = [], list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.GeneratorExp):
            stack.append(node.generators[0].iter)
            continue
        if isinstance(node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        found.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return found


def _calls_run_in_scope(roots: list[ast.AST]) -> list[ast.Call]:
    """Nested lambdas, defs and genexps may run later, so they are skipped."""
    return [n for n in _nodes_in_scope(roots) if isinstance(n, ast.Call)]


def _calls_inside_offloaded_lambdas(fn: ast.AST) -> set[int]:
    inside = set()
    for node in ast.walk(fn):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_thread"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "asyncio"
            and node.args
        ):
            continue
        worker, *rest = node.args
        lambdas = [worker] if isinstance(worker, ast.Lambda) else []
        worker_name = (
            f"{worker.value.id}.{worker.attr}"
            if isinstance(worker, ast.Attribute) and isinstance(worker.value, ast.Name)
            else None
        )
        if worker_name in _WORKERS_THAT_RUN_THEIR_CALLBACK:
            _file, param, position = _WORKERS_THAT_RUN_THEIR_CALLBACK[worker_name]
            callback = [rest[position]] if len(rest) > position else []
            callback += [kw.value for kw in node.keywords if kw.arg == param]
            lambdas += [a for a in callback if isinstance(a, ast.Lambda)]
        for lam in lambdas:
            inside.update(id(n) for n in _executed_calls(lam))
    return inside


# Async helpers that hand this argument to a worker thread, never to the loop.
_ASYNC_HELPERS_THAT_OFFLOAD = {"model_slots.route": ("satisfies", 1)}


def _calls_inside_offloaded_callbacks(fn: ast.AST) -> set[int]:
    """Calls in a nested def that the handler only ever hands to a worker thread."""
    handed = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name == "asyncio.to_thread":
            values = node.args[:1]
        elif name in _ASYNC_HELPERS_THAT_OFFLOAD:
            param, position = _ASYNC_HELPERS_THAT_OFFLOAD[name]
            values = node.args[position : position + 1]
            values += [kw.value for kw in node.keywords if kw.arg == param]
        else:
            continue
        for value in values:
            branches = [value.body, value.orelse] if isinstance(value, ast.IfExp) else [value]
            handed.update(id(b) for b in branches if isinstance(b, ast.Name))
    inside = set()
    for nested in ast.walk(fn):
        if not isinstance(nested, ast.FunctionDef):
            continue
        uses = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Name) and n.id == nested.name and isinstance(n.ctx, ast.Load)
        ]
        if uses and all(id(n) in handed for n in uses):
            inside.update(id(n) for n in _calls_run_in_scope(nested.body))
    return inside


def test_no_async_handler_reaches_the_singleton_through_a_sync_helper():
    offenders = []
    for rel in _ROUTE_FILES:
        helpers = _sync_helpers_that_build_the_singleton(rel)
        if not helpers:
            continue
        tree = ast.parse((_BACKEND / rel).read_text(encoding = "utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.AsyncFunctionDef):
                continue
            off_loop = _calls_inside_offloaded_lambdas(fn) | _calls_inside_offloaded_callbacks(fn)
            for sub in ast.walk(fn):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id in helpers
                    and id(sub) not in off_loop
                ):
                    offenders.append(f"{rel}:{sub.lineno} async {fn.name} -> {sub.func.id}()")

    # Empty on purpose: add a name only with an offload or justification.
    known: set[str] = set()

    # llama_only=True never evaluates the getter: exempt by argument.
    def _is_llama_only(site: str) -> bool:
        rel, rest = site.split(":", 1)
        lineno = int(rest.split(" ", 1)[0])
        tree = ast.parse((_BACKEND / rel).read_text(encoding = "utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "_resolves_to_resident"
                and node.lineno == lineno
            ):
                return any(
                    kw.arg == "llama_only"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
        return False

    offenders = [o for o in offenders if not _is_llama_only(o)]
    new = [o for o in offenders if o.rsplit("-> ", 1)[-1].rstrip("()") not in known]
    assert not new, (
        "new async handlers reaching the singleton through a sync helper; "
        "offload at the call site rather than widening the baseline:\n  " + "\n  ".join(new)
    )


def test_the_offload_stays_at_the_call_site():
    orch = (_BACKEND / "core/inference/orchestrator.py").read_text(encoding = "utf-8")
    assert "async def get_inference_backend_async" not in orch, (
        "an async accessor in orchestrator.py bypasses callers that patch the "
        "route module's get_inference_backend"
    )


# Read-only sites must not import torch (UNSLOTH_STUDIO_DISABLE_TORCH_WARM).
_READ_ONLY_SITES = (
    ("routes/inference.py", "_monitor_active_model"),
    ("routes/inference.py", "get_status"),
    ("routes/models.py", "delete_finetuned_model"),
)


def test_read_only_endpoints_never_construct_the_singleton():
    offenders = []
    for rel, name in _READ_ONLY_SITES:
        tree = ast.parse((_BACKEND / rel).read_text(encoding = "utf-8"))
        fn = next(
            (
                node
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
            ),
            None,
        )
        assert fn is not None, f"{rel}:{name} moved; update this guard"
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id == "get_inference_backend":
                offenders.append(f"{rel}:{sub.lineno} {name}")
    assert not offenders, (
        "read-only paths construct the inference singleton, so a status poll or a "
        "metadata-only delete imports torch on a warm-disabled host:\n  " + "\n  ".join(offenders)
    )


def test_a_lambda_handed_to_to_thread_is_off_the_loop_but_an_inline_call_is_not():
    fn = ast.parse(
        "async def handler(model):\n"
        "    await asyncio.to_thread(slots.in_slot, None, lambda: helper(model))\n"
        "    await asyncio.to_thread(lambda: helper(model))\n"
        "    stored = lambda: helper(model)\n"
        "    helper(model)\n"
        "    (await asyncio.to_thread(identity, lambda: helper(model)))()\n"
        "    (await asyncio.to_thread(lambda: lambda: helper(model)))()\n"
        "    await asyncio.to_thread(model_slots.in_slot, None, lambda: helper(model))\n"
        "    await asyncio.to_thread(other.in_slot, None, lambda: helper(model))\n"
        "    (await asyncio.to_thread(lambda: (helper(model) for _ in range(1)))).__next__()\n"
        "    await dispatcher.to_thread(lambda: helper(model))\n"
        "    (await asyncio.to_thread(lambda: (yield helper(model)))).__next__()\n"
        "    await asyncio.to_thread(lambda: (x for x in helper(model)))\n"
    ).body[0]
    off_loop = _calls_inside_offloaded_lambdas(fn)
    calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "helper"
    ]
    assert sorted(n.lineno for n in calls if id(n) in off_loop) == [3, 8, 13]
    assert sorted(n.lineno for n in calls if id(n) not in off_loop) == [
        2,
        4,
        5,
        6,
        7,
        9,
        10,
        11,
        12,
    ]


def test_a_nested_def_is_off_the_loop_only_when_every_use_is_handed_to_a_thread():
    fn = ast.parse(
        "async def handler(model):\n"
        "    def offloaded(name):\n"
        "        return helper(name)\n"
        "    def routed(name):\n"
        "        return helper(name)\n"
        "    def also_called(name):\n"
        "        return helper(name)\n"
        "    def passed_on(name):\n"
        "        return helper(name)\n"
        "    def unused(name):\n"
        "        return helper(name)\n"
        "    await asyncio.to_thread(offloaded, model)\n"
        "    await model_slots.route(model, routed if model else other, True)\n"
        "    await asyncio.to_thread(also_called, model)\n"
        "    also_called(model)\n"
        "    await asyncio.to_thread(run, passed_on)\n"
    ).body[0]
    off_loop = _calls_inside_offloaded_callbacks(fn)
    lines = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and id(n) in off_loop and ast.unparse(n.func) == "helper"
    ]
    assert sorted(lines) == [3, 5]


@pytest.mark.parametrize("name", sorted(_ASYNC_HELPERS_THAT_OFFLOAD))
def test_each_listed_async_helper_runs_its_callback_in_a_thread(name):
    import asyncio
    import importlib
    import threading
    from types import SimpleNamespace
    from unittest import mock

    module_name, function = name.split(".")
    module = importlib.import_module(f"core.inference.{module_name}")
    param, position = _ASYNC_HELPERS_THAT_OFFLOAD[name]
    tree = ast.parse(Path(module.__file__).read_text(encoding = "utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == function)
    assert [a.arg for a in fn.args.args][position] == param, f"{name}'s callback moved"

    slot = SimpleNamespace(last_used = 0.0)
    threads = []

    def callback(_requested):
        threads.append(threading.current_thread())
        return False

    with (
        mock.patch.object(module, "slots", [slot]),
        mock.patch.object(module, "visible", lambda: [slot]),
        mock.patch.object(module, "in_slot", lambda _slot, run: run()),
    ):
        asyncio.run(getattr(module, function)("some/model", callback))
    assert threads and threading.main_thread() not in threads


@pytest.mark.parametrize("worker", sorted(_WORKERS_THAT_RUN_THEIR_CALLBACK))
def test_each_listed_worker_still_runs_the_callable_it_is_handed(worker):
    rel, param, position = _WORKERS_THAT_RUN_THEIR_CALLBACK[worker]
    tree = ast.parse((_BACKEND / rel).read_text(encoding = "utf-8"))
    module, name = worker.split(".")
    assert Path(rel).stem == module
    for route in _ROUTE_FILES:
        source = (_BACKEND / route).read_text(encoding = "utf-8")
        if f"{worker}(" in source or f"{worker}," in source:
            assert (
                f"from core.inference import {module}\n" in source
            ), f"{route} calls {worker} but does not import it from {rel}"
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert [a.arg for a in fn.args.args][position] == param, f"{worker}'s callback moved"
    contexts = {
        target.id
        for n in _nodes_in_scope(fn.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "copy_context"
        and isinstance(n.value.func.value, ast.Name)
        and n.value.func.value.id == "contextvars"
        for target in n.targets
        if isinstance(target, ast.Name)
    }
    runs = [
        n
        for n in _calls_run_in_scope(fn.body)
        if (
            (isinstance(n.func, ast.Name) and n.func.id == param)
            or (
                isinstance(n.func, ast.Attribute)
                and n.func.attr == "run"
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id in contexts
                and n.args[:1]
                and isinstance(n.args[0], ast.Name)
                and n.args[0].id == param
            )
        )
    ]
    assert runs, f"{worker} no longer runs its {param} argument; drop it from the list"
