# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import gc
import threading
import time
import weakref

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from core.inference import diffusion_multigpu as mg

from .test_diffusion_backend import _FakePipe, _FakePipeline, _unmeasured_torchao, fake_runtime  # noqa: F401

try:
    from ._whole_model_files import write_whole
except ImportError:
    from _whole_model_files import write_whole


class _Holder:
    def __init__(self):
        self.weight = torch.zeros(1024)
        original = self.describe
        # Mirrors diffusion_prompt_cache: a closure over the pipe's bound method, stored on the pipe.
        self.encode_prompt = lambda *a, **k: original(*a, **k)

    def describe(self):
        return "holder"


def _storage_ref(pipe):
    return StorageWeakRef(pipe.weight.untyped_storage())


def test_load_selection_decorator_holds_no_strong_reference_to_the_replaced_pipe():
    seen = {}

    class Backend:
        def __init__(self):
            self._state = type("State", (), {})()
            self._state.pipe = _Holder()

        @mg.with_load_selection
        def _run_load(self, **kwargs):
            ref = _storage_ref(self._state.pipe)
            pipe_ref = weakref.ref(self._state.pipe)
            self._state = None
            gc.collect()
            seen["storage_dead"] = ref.expired()
            seen["pipe_dead"] = pipe_ref() is None
            self._state = type("State", (), {})()
            self._state.pipe = _Holder()

    backend = Backend()
    backend._run_load(gpu_ordinal = None, repo_id = "x")
    assert seen == {"storage_dead": True, "pipe_dead": True}, seen
    assert backend._state.pipe is not None


def test_load_selection_still_records_the_one_card_note_on_the_new_pipe(monkeypatch):
    note = mg.OneCardNote(0, True, "test reason")
    monkeypatch.setattr(mg, "one_card_note", lambda ordinal, ordinals: (None, note))
    recorded = []
    monkeypatch.setattr(mg, "record_one_card_note", lambda pipe, n: recorded.append((pipe, n)))

    class Backend:
        _state = None

        @mg.with_load_selection
        def _run_load(self, *, keep):
            if not keep:
                self._state = type("State", (), {"pipe": _Holder()})()

    backend = Backend()
    backend._state = type("State", (), {"pipe": _Holder()})()
    kept = backend._state.pipe
    backend._run_load(keep = True)
    assert recorded == [], "an unchanged pipe must not be re-noted"
    backend._run_load(keep = False)
    assert (
        len(recorded) == 1 and recorded[0][0] is backend._state.pipe and recorded[0][0] is not kept
    )


def _wait_loaded(
    backend,
    repo,
    timeout = 60,
):
    deadline = time.time() + timeout
    while time.time() < deadline:
        loading = backend._loading
        if loading is not None and loading.error is not None:
            raise AssertionError(f"load failed: {loading.error}")
        # No local for the state: it would keep a replaced pipe alive.
        if loading is None and getattr(backend._state, "repo_id", None) == repo:
            return
        time.sleep(0.01)
    raise AssertionError(f"{repo} never loaded")


def _teardown_spy(monkeypatch, cls, method, refs):
    original = getattr(cls, method)
    seen = []

    def spy(self, *a, **k):
        out = original(self, *a, **k)
        if refs:
            gc.collect()
            seen.append(
                {
                    "thread": threading.current_thread().name,
                    "storage_dead": refs[0].expired(),
                    "pipe_dead": refs[1]() is None,
                }
            )
        return out

    monkeypatch.setattr(cls, method, spy)
    return seen


def test_image_replacement_load_frees_the_old_pipe_before_the_new_load(
    fake_runtime, tmp_path, monkeypatch
):
    from core.inference.diffusion import DiffusionBackend

    built = []

    def from_pretrained(cls, base, **kwargs):
        _FakePipeline.last = {"base": base, **kwargs}
        pipe = _FakePipe()
        holder = _Holder()
        pipe.weight, pipe.encode_prompt = holder.weight, holder.encode_prompt
        built.append(None if not refs else (refs[0].expired(), refs[1]() is None))
        return pipe

    monkeypatch.setattr(_FakePipeline, "from_pretrained", classmethod(from_pretrained))
    refs: list = []
    seen = _teardown_spy(monkeypatch, DiffusionBackend, "_unload_locked", refs)
    # The fake runtime has no Hub.
    monkeypatch.setattr(DiffusionBackend, "_prefetch_files", lambda self, *a, **k: None)

    dirs = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        write_whole(d / "model.gguf")
        dirs.append(str(d))
    backend = DiffusionBackend()
    kw = dict(gguf_filename = "model.gguf", base_repo = "base/repo", family_override = "z-image")
    backend.begin_load(dirs[0], local_files_only = True, **kw)
    _wait_loaded(backend, dirs[0])
    assert backend.generate(prompt = "a", steps = 2)["images"]
    refs[:] = [_storage_ref(backend._state.pipe), weakref.ref(backend._state.pipe)]
    seen.clear()

    backend.begin_load(dirs[1], local_files_only = True, **kw)
    _wait_loaded(backend, dirs[1])
    assert seen, "the replacement load never ran the teardown"
    assert seen[0]["thread"] != threading.main_thread().name
    assert seen[0]["storage_dead"] and seen[0]["pipe_dead"], seen
    assert built[-1] == (True, True), f"the old pipe was alive when the new one was built: {built}"
    backend.unload()
