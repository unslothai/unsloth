# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The in-process embedder loads and encodes on one thread, whichever thread asks. On Windows every
other thread that ran torch would leave its OpenMP workers behind (#25444)."""

import contextlib
import contextvars
import gc
import threading
import time
import weakref

import numpy as np
import pytest

from core.rag import embeddings


class _Model:
    def __init__(self, seen):
        self.seen = seen

    def encode(self, texts, **_kwargs):
        # The object, not get_ident(): the OS reuses the id of a thread that exited.
        self.seen.append(threading.current_thread())
        return np.zeros((len(texts), 2), dtype = np.float32)


@pytest.fixture
def loaded(monkeypatch):
    seen = []
    monkeypatch.setattr(embeddings, "_model", _Model(seen))
    monkeypatch.setattr(embeddings, "_name", "org/embedder")
    return seen


def _on_new_thread(fn):
    out = []
    thread = threading.Thread(target = lambda: out.append(fn()))
    thread.start()
    thread.join(timeout = 10)
    assert out, "the call did not finish"
    return out[0]


def test_encodes_from_short_lived_threads_share_one_thread(loaded):
    for _ in range(5):
        _on_new_thread(lambda: embeddings._st_encode(["x"], model_name = "org/embedder"))
    assert len(loaded) == 5
    assert len(set(loaded)) == 1
    assert threading.current_thread() not in loaded


def test_a_load_runs_on_the_encode_thread(loaded, monkeypatch):
    load_threads = []

    def fake_load(name):
        load_threads.append(threading.current_thread())
        return _Model(loaded)

    monkeypatch.setattr(embeddings, "_load", fake_load)
    _on_new_thread(lambda: embeddings._st_encode(["x"], model_name = "org/other"))
    assert load_threads == loaded


def test_a_loaded_model_is_returned_without_a_hop(loaded, monkeypatch):
    monkeypatch.setattr(embeddings, "_on_torch_thread", lambda *_a: pytest.fail("hopped"))
    assert embeddings._get("org/embedder") is embeddings._model


def test_the_caller_gets_its_context_and_its_exception():
    var = contextvars.ContextVar("account")
    var.set("a1")
    assert embeddings._on_torch_thread(var.get) == "a1"

    def boom():
        raise ValueError("encode failed")

    with pytest.raises(ValueError, match = "encode failed"):
        embeddings._on_torch_thread(boom)
    # The thread survives a failed job, and a nested call runs in place instead of waiting on itself.
    assert embeddings._on_torch_thread(lambda: embeddings._on_torch_thread(lambda: 7)) == 7


def test_an_idle_thread_does_not_keep_an_unloaded_model(loaded):
    embeddings._st_encode(["x"], model_name = "org/embedder")
    ref = weakref.ref(embeddings._model)
    embeddings._model = None
    # The caller can wake before the job's frame is gone. No second job here: it would hide a pinned one.
    deadline = time.monotonic() + 5
    while ref() is not None and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.01)
    assert ref() is None


def test_a_failed_encode_does_not_keep_an_unloaded_model(monkeypatch):
    class _Broken:
        def encode(self, _texts, **_kwargs):
            raise RuntimeError("encode failed")

    monkeypatch.setattr(embeddings, "_model", _Broken())
    monkeypatch.setattr(embeddings, "_name", "org/embedder")
    ref = weakref.ref(embeddings._model)
    # No collection: a cycle through the job's future would hold the model until one happens to run.
    gc.collect()
    gc.disable()
    try:
        with contextlib.suppress(RuntimeError):
            embeddings._st_encode(["x"], model_name = "org/embedder")
        embeddings._model = None
        deadline = time.monotonic() + 5
        while ref() is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ref() is None
    finally:
        gc.enable()
