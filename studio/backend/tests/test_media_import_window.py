# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load must not race the post-warm worker's diffusers / peft import (half-built modules)."""

from __future__ import annotations

import ast
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *args):
        self.lines.append(msg % args if args else msg)

    warning = info
    debug = info


@pytest.fixture
def warm(monkeypatch):
    from utils import torch_warmup

    monkeypatch.setattr(torch_warmup, "_dynamo_done", True)
    monkeypatch.setattr(torch_warmup, "_media_import_claimed", False)
    monkeypatch.setattr(torch_warmup, "_diffusers_prewarmed", False)
    monkeypatch.delenv(torch_warmup.DIFFUSERS_PREWARM_DISABLE_ENV_VAR, raising = False)
    monkeypatch.delenv(torch_warmup.DISABLE_ENV_VAR, raising = False)
    return torch_warmup


def test_the_load_waits_for_a_background_import_in_flight(warm):
    in_window = threading.Event()
    release = threading.Event()

    def _background():
        with warm.background_media_import() as window_open:
            assert window_open
            in_window.set()
            release.wait(10)

    bg = threading.Thread(target = _background)
    bg.start()
    assert in_window.wait(10)

    log = _Log()
    done = threading.Event()
    load = threading.Thread(target = lambda: (warm.close_dynamo_import_window(log), done.set()))
    load.start()
    try:
        assert not done.wait(0.5), "the load entered diffusers while a background import ran"
    finally:
        release.set()
    bg.join(10)
    assert done.wait(10)
    load.join(10)
    assert any("waiting for the background diffusers import" in line for line in log.lines)
    assert warm._media_import_claimed is True


def test_background_work_stands_down_once_a_load_claimed_the_window(warm):
    assert warm.close_dynamo_import_window(_Log()) is True
    with warm.background_media_import() as window_open:
        assert window_open is False


def test_background_work_runs_while_no_load_has_claimed_it(warm):
    with warm.background_media_import() as window_open:
        assert window_open is True


def test_a_load_path_reached_from_background_work_does_not_wait_on_itself(warm):
    """The window lock is not reentrant: a background probe reaching a load helper passes through."""
    result = []

    def _background():
        with warm.background_media_import() as window_open:
            assert window_open
            result.append(warm.close_dynamo_import_window(_Log()))

    t = threading.Thread(target = _background, daemon = True)
    t.start()
    t.join(5)
    assert not t.is_alive(), "background work deadlocked on its own window"
    assert result == [True]
    assert warm._media_import_claimed is False


def test_claiming_is_idempotent_and_cheap_once_claimed(warm):
    assert warm.claim_media_import_window() is True
    started = time.perf_counter()
    for _ in range(1000):
        assert warm.claim_media_import_window() is True
    assert time.perf_counter() - started < 1.0


def test_the_prewarm_skips_once_a_load_claimed_the_window(warm, monkeypatch):
    called = []
    monkeypatch.setattr(
        warm, "_a_local_model_would_load_through_diffusers", lambda: called.append(1) or True
    )
    warm.claim_media_import_window()
    assert warm.prewarm_diffusers_if_image_models_exist() is False
    assert called == []
    assert warm._diffusers_prewarmed is False


def test_the_prewarm_imports_inside_the_window(warm, monkeypatch):
    seen = {}

    def _gate():
        seen["locked"] = warm._media_import_lock.locked()
        return False  # stop before any real import

    monkeypatch.setattr(warm, "_a_local_model_would_load_through_diffusers", _gate)
    assert warm.prewarm_diffusers_if_image_models_exist() is False
    assert seen == {"locked": True}
    assert not warm._media_import_lock.locked()


def _function(name: str) -> ast.FunctionDef:
    tree = ast.parse((_BACKEND / "main.py").read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in main.py")


def _calls_inside_window(fn: ast.FunctionDef) -> set:
    names = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.With):
            continue
        if not any(
            isinstance(item.context_expr, ast.Call)
            and getattr(item.context_expr.func, "id", None) == "background_media_import"
            for item in node.items
        ):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                names.add(inner.func.id)
    return names


def test_the_post_warm_probes_import_inside_the_window():
    inside = _calls_inside_window(_function("_post_warm_background_work"))
    assert "_refresh_quantised_streaming_capability" in inside
    assert "_refresh_dense_quant_capability" in inside


# The measurement holds the window, a download plan holds the module: neither may need the other's.
_OFFERS_PROBE = """
import importlib, sys, threading
from types import SimpleNamespace
import torch, diffusers, main
from core.inference import diffusion_device, diffusion_transformer_quant, media_offers, video
from utils import lean_media_imports, torch_warmup as warm

H3 = "core.inference.diffusion_minimax_h3_image"
assert H3 not in sys.modules
warm._dynamo_done = True  # only the media window matters here
card = SimpleNamespace(
    device = "cuda", torch_device = "cuda", backend = "cuda", dtype = torch.bfloat16, ordinal = None,
    supports_default_torch_compile = True,
)
diffusion_device.resolve_diffusion_device_target = lambda *a, **k: card
main._probe_dense_quant_supported = lambda: True
main._probe_dense_quant_schemes = lambda: ["int8"]
main._quantised_streaming_capability = True
inside = lambda: warm._media_import_owner == threading.get_ident()
asked = []

class Asked:
    def find_spec(self, name, path = None, target = None):
        if name == H3:
            asked.append((threading.current_thread().name, inside()))

sys.meta_path.insert(0, Asked())

class Measured(Exception):
    pass

def snapshot(*args, **kwargs):
    raise Measured

main._get_cached_system_gpu_info = snapshot

def measure():
    try:
        main.get_system_info(current_subject = "owner", probe_media = True)
    except Measured:
        pass
    main._media_offers_thread.join()
"""

_ONE_THREAD = """
main._quantised_streaming_capability = None
measure()
assert main._media_offers, "no offers were worked out"
print("inside the window:", [name for name, held in asked if held], "after it:", len(asked))
print("window still open for the warm-ups:", not warm._media_import_claimed)
"""

_TWO_THREADS = """
both = threading.Barrier(2)
probe = main._refresh_dense_quant_capability
lean = lean_media_imports.install_lean_media_imports
met = []

def meet():
    if threading.current_thread().name not in met:
        met.append(threading.current_thread().name)
        both.wait(30)

def probe_in_the_window():
    assert inside()
    meet()
    return probe()

def lean_in_the_module_import():
    if threading.current_thread().name == "plan":
        meet()
    return lean()

main._refresh_dense_quant_capability = probe_in_the_window
lean_media_imports.install_lean_media_imports = lean_in_the_module_import
threads = [
    threading.Thread(target = measure, name = "measure", daemon = True),
    threading.Thread(target = importlib.import_module, args = (H3,), name = "plan", daemon = True),
]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(45)
print("met:", sorted(met), "stuck:", [t.name for t in threads if t.is_alive()])
print("offers:", bool(main._media_offers))
"""


@pytest.fixture
def offers(monkeypatch):
    import main

    for name in ("_dense_quant_capability", "_quantised_streaming_capability"):
        monkeypatch.setattr(main, name, True)
    monkeypatch.setattr(main, "_media_offers", None)
    monkeypatch.setattr(main, "_media_offers_thread", None)
    monkeypatch.setattr(main, "media_load_started", lambda: False)
    monkeypatch.setattr(main, "_probe_media_cards", dict)
    return main


def test_slow_offers_come_with_a_later_answer(offers, monkeypatch):
    """The first import of diffusers takes seconds, and the page waits for its hardware in the same answer."""
    release, started = threading.Event(), []

    def slow():
        started.append(threading.current_thread().name)
        release.wait(30)
        return [{"offers": ["full"]}]

    monkeypatch.setattr(offers, "_probe_media_offers", slow)
    monkeypatch.setattr(offers, "_MEDIA_OFFERS_JOIN_S", 0.05)
    for _ in range(2):
        offers._measure_media_offers_once()
        assert offers._current_media_offers() is None
    release.set()
    offers._media_offers_thread.join(30)
    assert started == ["media-offers"], "one measurement for every request"
    assert offers._current_media_offers() == [{"offers": ["full"]}]


def test_the_offers_wait_for_a_load_that_imports_diffusers(offers, monkeypatch):
    ready, asked = [False], []
    monkeypatch.setattr(offers, "media_load_started", lambda: True)
    monkeypatch.setattr(offers, "_media_stack_ready", lambda *_more: ready[0])
    monkeypatch.setattr(offers, "_probe_media_offers", lambda: asked.append(ready[0]) or [])

    def the_load_has_imported(_seconds):
        assert not asked
        ready[0] = True

    monkeypatch.setattr(offers.time, "sleep", the_load_has_imported)
    offers._media_offers_worker()
    assert asked == [True]


def _run_offers_probe(body: str) -> str:
    pytest.importorskip("diffusers")
    out = subprocess.run(
        [sys.executable, "-c", _OFFERS_PROBE + body],
        cwd = _BACKEND,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert out.returncode == 0, out.stdout + out.stderr[-3000:]
    return out.stdout


def test_the_measurement_and_a_download_plan_never_wait_for_each_other():
    out = _run_offers_probe(_TWO_THREADS)
    assert "met: ['measure', 'plan'] stuck: []" in out, out
    assert "offers: True" in out, out


def test_the_measurement_imports_the_h3_image_module_after_the_window():
    out = _run_offers_probe(_ONE_THREAD)
    assert "inside the window: [] after it: 1" in out, out
    assert "window still open for the warm-ups: True" in out, out


def _calls(node: ast.AST) -> set:
    return {
        getattr(n.func, "id", getattr(n.func, "attr", None))
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
    }


def test_only_the_h3_image_module_waits_for_the_window_while_it_is_imported():
    """Whoever imports such a module inside the window can wait forever: extend the tests above for a new one."""
    waits = {
        "background_media_import",
        "claim_media_import_window",
        "close_dynamo_import_window",
        "diffusers_import_window",
        "hold_media_import_window",
    }
    found = set()
    for folder in ("core", "routes", "utils"):
        for path in (_BACKEND / folder).rglob("*.py"):
            text = path.read_text(encoding = "utf-8")
            if not any(name in text for name in waits):
                continue
            body = ast.parse(text).body
            kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
            functions = {n.name: _calls(n) for n in body if isinstance(n, kinds)}
            waiting = set(waits)
            while more := {n for n, calls in functions.items() if calls & waiting} - waiting:
                waiting |= more
            at_import = set()
            for node in body:
                if isinstance(node, ast.ClassDef):
                    parts = [*node.bases, *node.decorator_list]
                    parts += [n for n in node.body if not isinstance(n, kinds)]
                else:
                    parts = node.decorator_list if isinstance(node, kinds) else [node]
                at_import |= set().union(*map(_calls, parts))
            if at_import & waiting:
                found.add(path.name)
    assert found == {"diffusion_minimax_h3_image.py"}


def test_close_dynamo_import_window_claims_the_media_window():
    """Every media load path calls it first (pinned by test_dynamo_import_window.py)."""
    src = ast.get_source_segment(
        (_BACKEND / "utils" / "torch_warmup.py").read_text(encoding = "utf-8"),
        next(
            node
            for node in ast.parse(
                (_BACKEND / "utils" / "torch_warmup.py").read_text(encoding = "utf-8")
            ).body
            if isinstance(node, ast.FunctionDef) and node.name == "close_dynamo_import_window"
        ),
    )
    assert "claim_media_import_window(" in src


# The background imports nothing, so diffusers appearing before release means no wait.
_H3_FIRST_IMPORT_PROBE = """
import sys, threading, time
from utils import torch_warmup as warm
warm._dynamo_done = True  # only the media window matters here
assert "diffusers" not in sys.modules, "diffusers was already imported"
held = threading.Event()
released = []

def background():
    with warm.background_media_import() as window_open:
        assert window_open
        held.set()
        time.sleep(1.5)
        released.append((time.perf_counter(), "diffusers" in sys.modules))

bg = threading.Thread(target = background)
bg.start()
assert held.wait(30)
import core.inference.diffusion_minimax_h3_image as h3i
imported = time.perf_counter()
bg.join(30)
at_release, diffusers_while_held = released[0]
print("diffusers imported while the window was held:", diffusers_while_held)
print("module import finished after the window was released:", imported >= at_release)
print("pipeline base:", h3i.MiniMaxH3ImagePipeline.__mro__[1].__name__)
print("window still open for the warm-ups:", not warm._media_import_claimed)
"""


def test_the_h3_image_module_waits_for_a_background_import_before_its_diffusers_import():
    pytest.importorskip("diffusers")
    out = subprocess.run(
        [sys.executable, "-c", _H3_FIRST_IMPORT_PROBE],
        cwd = _BACKEND,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert out.returncode == 0, out.stdout + out.stderr[-3000:]
    assert "diffusers imported while the window was held: False" in out.stdout, out.stdout
    assert "module import finished after the window was released: True" in out.stdout, out.stdout
    assert "pipeline base: DiffusionPipeline" in out.stdout, out.stdout
    assert "window still open for the warm-ups: True" in out.stdout, out.stdout


@pytest.mark.parametrize("name", ["_scheduler_bases", "_pipeline_base"])
def test_each_h3_image_import_time_diffusers_import_runs_in_the_window(name):
    tree = ast.parse(
        (_BACKEND / "core" / "inference" / "diffusion_minimax_h3_image.py").read_text(
            encoding = "utf-8"
        )
    )
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "diffusers_import_window" in _calls(fns["_diffusers_import_window"])

    def imports(node):
        return [
            n.lineno
            for n in ast.walk(node)
            if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "diffusers"
        ]

    guarded = [
        line
        for n in ast.walk(fns[name])
        if isinstance(n, ast.With) and "_diffusers_import_window" in _calls(n.items[0].context_expr)
        for line in imports(n)
    ]
    assert guarded and guarded == imports(fns[name])
