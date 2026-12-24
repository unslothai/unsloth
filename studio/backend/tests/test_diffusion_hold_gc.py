# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An image or video load and its first picture run without automatic full garbage collections, and give everything back."""

import ast
import gc
import sys
import threading
import weakref
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]

from core.inference import diffusion_gc_settle as settle  # noqa: E402

DEFAULT = (700, 10, 10)
HELD = (700, 10, settle.HOLD_THRESHOLD)


@pytest.fixture(autouse = True)
def _thresholds(monkeypatch):
    before, enabled = gc.get_threshold(), gc.isenabled()
    for name in (settle.SETTLE_GC_ENV, settle.HOLD_GC_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(settle, "_HOLD", [0, None, None])
    monkeypatch.setattr(settle, "_FIRST_RENDER", [False])
    monkeypatch.setattr(settle, "_FROZEN", [False])
    monkeypatch.setattr(settle, "_STATE", [False, False])
    monkeypatch.setattr(settle, "_BUSY", [])
    monkeypatch.setattr(settle, "schedule_settle", lambda: None)  # each test says when it is idle
    gc.enable()
    gc.set_threshold(*DEFAULT)
    yield
    gc.set_threshold(*before)
    if not enabled:
        gc.disable()


def _full_collections_while(build):
    full = []

    def note(phase, info):
        if phase == "start" and info["generation"] == 2:
            full.append(1)

    gc.callbacks.append(note)
    try:
        build()
    finally:
        gc.callbacks.remove(note)
    return len(full)


def _model_objects():
    # Python skips a full collection while the new objects are under a quarter of the old ones
    return [[i] for i in range(200_000 + len(gc.get_objects()))]


@pytest.mark.skipif(
    (3, 14) <= sys.version_info < (3, 14, 5),
    reason = "collects in increments, has no third threshold",
)
def test_a_load_builds_its_objects_without_a_full_collection():
    assert _full_collections_while(_model_objects) > 0
    young = gc.get_stats()[0]["collections"]
    assert _full_collections_while(settle.quiet_load(_model_objects)) == 0
    assert gc.get_stats()[0]["collections"] > young + 100  # the other generations go on
    _idle()


def _idle():
    """The idle collection takes what the held time left over and gives the threshold back."""
    assert gc.get_threshold() == HELD
    assert _full_collections_while(settle.settle_if_idle) == 1
    assert gc.get_threshold() == DEFAULT
    assert settle._HOLD == [0, None, None]


@pytest.mark.skipif(
    (3, 14) <= sys.version_info < (3, 14, 5),
    reason = "collects in increments, has no third threshold",
)
def test_no_collection_is_left_for_a_later_picture():
    def picture():
        return [[i] for i in range(100_000)]

    settle.quiet_load(_model_objects)()
    first = settle.quiet_first_render(picture)
    assert [_full_collections_while(first) for _ in range(3)] == [0, 0, 0]
    _idle()


def test_the_first_render_holds_again_after_an_idle_moment():
    seen = []
    render = settle.quiet_first_render(lambda: seen.append(gc.get_threshold()))
    render()
    settle.quiet_load(lambda: None)()
    _idle()
    render()
    _idle()
    render()
    assert seen == [DEFAULT, HELD, DEFAULT]


def test_a_running_load_or_picture_keeps_the_threshold():
    busy = [True]
    settle.register_busy(lambda: busy[0])
    settle.quiet_load(lambda: None)()
    assert settle.settle_if_idle() is False
    assert gc.get_threshold() == HELD
    busy[0] = False
    _idle()


def test_a_load_that_starts_during_the_idle_collection_keeps_its_hold():
    settle.quiet_load(lambda: None)()
    with settle.hold_full_gc():
        assert settle.settle_if_idle() is True
        assert gc.get_threshold() == HELD
    _idle()


def test_the_end_of_a_hold_asks_for_the_idle_collection(monkeypatch):
    asked = []
    monkeypatch.setattr(settle, "schedule_settle", lambda: asked.append(settle.armed()))
    settle.quiet_load(lambda: None)()
    assert asked == [True]


def test_the_request_that_starts_a_load_holds_too():
    seen = []
    settle.quiet_load_request(lambda: seen.append(gc.get_threshold()))()
    assert seen == [HELD]
    assert settle._FIRST_RENDER == [False]


def test_a_failed_load_and_a_failed_render_end_their_hold():
    def fails():
        assert gc.get_threshold() == HELD
        raise RuntimeError("stopped")

    for wrapped in (settle.quiet_load(fails), settle.quiet_first_render(fails)):
        with pytest.raises(RuntimeError):
            wrapped()
        _idle()


def test_overlapping_holds_end_with_the_last_one():
    inside, leave = threading.Event(), threading.Event()

    def other():
        with settle.hold_full_gc():
            inside.set()
            leave.wait(10)

    thread = threading.Thread(target = other)
    with settle.hold_full_gc():
        thread.start()
        assert inside.wait(10)
    assert not settle.armed()
    leave.set()
    thread.join()
    assert settle.armed()
    _idle()


@pytest.mark.parametrize("chosen", [(0, 10, 10), (700, 10, 5_000_000), (700, 10, 0)])
def test_a_threshold_chosen_on_purpose_is_kept(chosen):
    gc.set_threshold(*chosen)
    with settle.hold_full_gc():
        assert gc.get_threshold() == chosen
    assert gc.get_threshold() == chosen


def test_a_threshold_changed_meanwhile_is_kept():
    with settle.hold_full_gc():
        gc.set_threshold(5000, 7, 7)
    assert gc.get_threshold() == (5000, 7, 7)


def test_the_switch_turns_the_hold_off(monkeypatch):
    monkeypatch.setenv(settle.HOLD_GC_ENV, "0")
    with settle.hold_full_gc():
        assert gc.get_threshold() == DEFAULT
    monkeypatch.setattr(gc, "freeze", lambda: pytest.fail("frozen"))
    assert settle.freeze_imports() is False


def test_a_load_that_hangs_gives_the_threshold_back_after_the_limit(monkeypatch):
    monkeypatch.setattr(settle, "HOLD_LIMIT_S", 0.05)
    with settle.hold_full_gc():
        settle._HOLD[2].join(10)
        assert gc.get_threshold() == DEFAULT
    assert gc.get_threshold() == DEFAULT


def test_a_user_who_never_pauses_gets_the_threshold_back_after_the_limit(monkeypatch):
    monkeypatch.setattr(settle, "HOLD_LIMIT_S", 0.05)
    settle.quiet_load(lambda: None)()
    if settle._HOLD[2] is not None:
        settle._HOLD[2].join(10)
    assert gc.get_threshold() == DEFAULT


@pytest.mark.parametrize("how", ["load", "idle"])
def test_without_the_idle_collection_the_hold_ends_at_once(monkeypatch, how):
    monkeypatch.setenv(settle.SETTLE_GC_ENV, "0") if how == "load" else None
    settle.quiet_load(lambda: None)()
    if how == "idle":
        monkeypatch.setenv(settle.SETTLE_GC_ENV, "0")
        assert settle.settle_if_idle() is False
    assert gc.get_threshold() == DEFAULT


@pytest.mark.parametrize("stage", ["made", "started"])
def test_a_load_goes_on_without_the_hold_when_no_thread_can_end_it(monkeypatch, stage):
    class NoTimer:
        def __init__(self, *args):
            if stage == "made":
                raise RuntimeError("can't make a thread")

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(settle.threading, "Timer", NoTimer)
    seen = []
    settle.quiet_load(lambda: seen.append(gc.get_threshold()))()
    assert seen == [DEFAULT] and gc.get_threshold() == DEFAULT
    assert settle._HOLD == [0, None, None]


def test_the_limit_of_an_ended_hold_leaves_the_next_one_alone():
    with settle.hold_full_gc():
        first = settle._HOLD[2]
    with settle.hold_full_gc():
        first.function(*first.args)  # fired late
        assert gc.get_threshold() == HELD
    _idle()


def test_the_imports_freeze_once(monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "freeze", lambda: calls.append(1))
    assert [settle.freeze_imports(), settle.freeze_imports()] == [True, False]
    assert calls == [1]


class _Pipeline:
    """Holds its weights and itself, as a pipeline with hooks does: only a collection frees it."""

    def __init__(self):
        self.weights = bytearray(1 << 20)
        self.hook = self


@pytest.mark.parametrize("path", ["swap or unload", "failed load", "out of memory in the decode"])
def test_what_a_load_lets_go_of_is_freed_while_it_holds(monkeypatch, path):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion as engine
    from core.inference import diffusion_vae_oom
    from utils.hardware import hardware

    release = {
        "swap or unload": hardware.clear_gpu_cache,
        "failed load": engine._release_failed_load_memory,
        "out of memory in the decode": lambda: diffusion_vae_oom._release_cache(torch.zeros(1)),
    }[path]
    settle.freeze_imports()
    try:
        with settle.hold_full_gc():
            gone = weakref.ref(_Pipeline())
            assert gone() is not None
            release()
            assert gone() is None
    finally:
        gc.unfreeze()


@pytest.mark.parametrize("name", ["diffusion.py", "video.py", "mlx_diffusion_backend.py"])
def test_every_image_and_video_engine_is_covered(name):
    tree = ast.parse((BACKEND / "core" / "inference" / name).read_text(encoding = "utf-8"))
    marks = {
        node.name: {ast.unparse(d) for d in node.decorator_list}
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("begin_load", "_run_load", "generate")
        if node.decorator_list
    }
    assert "diffusion_gc_settle.quiet_load_request" in marks["begin_load"]
    assert "diffusion_gc_settle.quiet_load" in marks["_run_load"]
    assert "diffusion_gc_settle.quiet_first_render" in marks["generate"]


@pytest.mark.parametrize("name", ["diffusion.py", "video.py"])
def test_the_imports_freeze_before_a_model_is_built(name):
    tree = ast.parse((BACKEND / "core" / "inference" / name).read_text(encoding = "utf-8"))
    load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_pipeline"
    )
    assert "diffusion_gc_settle.freeze_imports()" in [ast.unparse(x) for x in load.body]


@pytest.mark.parametrize("engine", ["diffusion", "video", "mlx_diffusion_backend"])
def test_a_failed_load_does_not_put_the_idle_collection_off(engine):
    import importlib
    import types

    pytest.importorskip("torch")
    module = importlib.import_module(f"core.inference.{engine}")
    name = {"diffusion": "DiffusionBackend", "video": "VideoBackend"}.get(
        engine, "MlxDiffusionBackend"
    )
    backend = getattr(module, name)()
    assert backend._gc_settle_busy() is False
    backend._loading = types.SimpleNamespace(error = None)
    assert backend._gc_settle_busy() is True
    backend._loading.error = "no such file"
    assert backend._gc_settle_busy() is False
    with backend._generate_lock:
        assert backend._gc_settle_busy() is True
