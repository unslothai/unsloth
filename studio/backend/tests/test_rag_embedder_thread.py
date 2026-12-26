# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
        # Not get_ident(): the OS reuses the id of a thread that exited.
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
    assert embeddings._on_torch_thread(lambda: embeddings._on_torch_thread(lambda: 7)) == 7


def test_an_idle_thread_does_not_keep_an_unloaded_model(loaded):
    embeddings._st_encode(["x"], model_name = "org/embedder")
    ref = weakref.ref(embeddings._model)
    embeddings._model = None
    # No second job here: it would hide a pinned model.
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
    # gc stays off so it cannot hide a reference cycle.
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


def test_a_hung_encode_gives_up_and_the_model_is_used_again_once_it_answers(loaded, monkeypatch):
    release, busy, ran = threading.Event(), [], []

    def encode(texts, **_kwargs):
        ran.append(texts[0])
        busy.append(len(busy))
        assert len(busy) == 1, "two threads in one model"
        release.wait(30)
        busy.pop()
        return np.zeros((len(texts), 2), dtype = np.float32)

    monkeypatch.setattr(embeddings._model, "encode", encode)
    monkeypatch.setattr(embeddings.config, "EMBED_REQUEST_TIMEOUT_S", 2.0)
    monkeypatch.setattr(
        embeddings, "_switch_to_llama_fallback", lambda *_a: pytest.fail("changed the embedder")
    )
    backend = embeddings._SentenceTransformersBackend()
    try:
        for text in ("hangs", "waits behind it"):
            with pytest.raises(embeddings.EmbedderTimeoutError) as caught:
                backend.encode([text], model_name = "org/embedder")
            assert caught.value.stopped
        began = time.monotonic()
        with pytest.raises(embeddings.EmbedderTimeoutError):
            embeddings._on_torch_thread(lambda: ran.append("load"))
        assert time.monotonic() - began < 2.0, "the wait for one hang is paid once"
    finally:
        release.set()
    out = _on_new_thread(lambda: backend.encode(["next"], model_name = "org/embedder"))
    assert out.shape == (1, 2)
    assert ran == ["hangs", "next"]


def test_a_slow_encode_that_reaches_layers_is_not_cut_short(loaded, monkeypatch):
    def slow(texts, **_kwargs):
        for _ in range(15):
            time.sleep(0.1)
            embeddings._before_layer()
        return np.zeros((len(texts), 2), dtype = np.float32)

    monkeypatch.setattr(embeddings._model, "encode", slow)
    monkeypatch.setattr(embeddings.config, "EMBED_REQUEST_TIMEOUT_S", 0.7)
    assert len(embeddings._st_encode(["x"], model_name = "org/embedder")) == 1


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_each_layer_is_a_sign_of_life(monkeypatch, device):
    torch = pytest.importorskip("torch")

    class _Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device(device)
            self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    model = _Encoder()
    embeddings._let_forks_wait(model)
    monkeypatch.setattr(embeddings, "_alive_at", float("inf"))
    model.forward(torch.zeros(1))
    assert embeddings._alive_at < float("inf")


def test_an_encode_waits_for_a_load_ahead_of_it(loaded, monkeypatch):
    monkeypatch.setattr(embeddings.config, "EMBED_REQUEST_TIMEOUT_S", 0.2)
    loading = threading.Event()

    def load():
        loading.set()
        time.sleep(1.5)

    thread = threading.Thread(target = embeddings._on_torch_thread, args = (load,))
    thread.start()
    assert loading.wait(5)
    assert len(embeddings._st_encode(["x"], model_name = "org/embedder")) == 1
    thread.join(5)
