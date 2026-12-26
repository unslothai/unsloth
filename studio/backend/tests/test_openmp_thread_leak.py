# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Repeated calls from new threads must not add OS threads (#25444). Only Windows builds of torch leak here."""

import threading

import numpy as np
import pytest

psutil = pytest.importorskip("psutil")
torch = pytest.importorskip("torch")

_CALLS = 20
_POOL = 4


def _parallel_op():
    before = torch.get_num_threads()
    torch.set_num_threads(_POOL)
    try:
        torch.ones(2_000_000).sum()
    finally:
        torch.set_num_threads(before)


def _growth(call):
    """OS threads that ``_CALLS`` calls leave behind, after a first call that starts the long-lived ones."""
    call()
    before = psutil.Process().num_threads()
    for _ in range(_CALLS):
        call()
    return psutil.Process().num_threads() - before


def test_encodes_from_new_threads_leave_no_openmp_workers(monkeypatch):
    from core.rag import embeddings

    class _Model:
        def encode(self, texts, **_kwargs):
            _parallel_op()
            return np.zeros((len(texts), 2), dtype = np.float32)

    monkeypatch.setattr(embeddings, "_model", _Model())
    monkeypatch.setattr(embeddings, "_name", "org/embedder")

    def call():
        thread = threading.Thread(
            target = embeddings._st_encode, args = (["x"],), kwargs = {"model_name": "org/embedder"}
        )
        thread.start()
        thread.join()

    assert _growth(call) < _CALLS


def test_generations_leave_no_openmp_workers():
    from utils.torch_thread import generation_thread
    def call():
        thread = generation_thread(_parallel_op)
        thread.start()
        thread.join(timeout = 30)
        assert not thread.is_alive()

    assert _growth(call) < _CALLS


def test_a_reused_generation_thread_reports_like_a_thread(monkeypatch):
    from utils import torch_thread

    monkeypatch.setattr(torch_thread.sys, "platform", "win32")
    release, ran_on = threading.Event(), []

    def generate():
        ran_on.append(threading.current_thread())
        release.wait(10)

    first = torch_thread.generation_thread(generate)
    assert not first.is_alive()
    first.start()
    first.join(timeout = 0.01)
    assert first.is_alive()
    release.set()
    first.join(timeout = 10)
    assert not first.is_alive()
    second = torch_thread.generation_thread(generate)
    second.start()
    second.join(timeout = 10)
    assert ran_on[0] is ran_on[1]
