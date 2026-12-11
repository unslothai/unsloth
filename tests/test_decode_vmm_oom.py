# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Waking a decode cache after a memory-heavy training step: cuMemCreate cannot reuse torch's cached blocks."""

import importlib.util
import os

import pytest
import torch

_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_decode_vmm.py")


@pytest.fixture
def V():
    spec = importlib.util.spec_from_file_location("_u_decode_vmm_oom", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Lib:
    def __init__(
        self,
        creates,
        push = 0,
    ):
        self.creates = list(creates)
        self.push = push
        self.retained = 0

    def cuDevicePrimaryCtxRetain(self, *a):
        self.retained += 1
        return 0

    def cuDevicePrimaryCtxRelease_v2(self, *a):
        self.retained -= 1
        return 0

    def cuCtxPushCurrent_v2(self, *a):
        return self.push

    def cuCtxPopCurrent_v2(self, *a):
        return 0

    def cuMemCreate(self, *a):
        return self.creates.pop(0)

    def cuMemMap(self, *a):
        return 0

    def cuMemSetAccess(self, *a):
        return 0

    def cuMemUnmap(self, *a):
        return 0

    def cuMemRelease(self, *a):
        return 0


def _buffer(V, monkeypatch, creates):
    lib = _Lib(creates)
    emptied = []
    monkeypatch.setattr(V, "_lib", lambda: lib)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    buffer = V.VMMBuffer.__new__(V.VMMBuffer)
    buffer.index, buffer.size, buffer.ptr, buffer.handle = 0, 1 << 21, 1 << 40, None
    return buffer, emptied


def test_wake_releases_cached_blocks_and_retries(V, monkeypatch):
    buffer, emptied = _buffer(V, monkeypatch, [2, 0])
    buffer._map()
    assert buffer.awake and emptied == [1]


def test_wake_still_out_of_memory_raises_an_oom_error(V, monkeypatch):
    buffer, emptied = _buffer(V, monkeypatch, [2, 2])
    with pytest.raises(torch.cuda.OutOfMemoryError):
        buffer._map()
    assert not buffer.awake and emptied == [1]


def test_context_releases_the_primary_context_it_retains(V, monkeypatch):
    buffer, _ = _buffer(V, monkeypatch, [0])
    lib = V._lib()
    for _ in range(3):
        with V._Context(0):
            assert lib.retained == 1
    buffer._map()
    assert buffer.awake and lib.retained == 0


def test_context_push_failure_still_releases(V, monkeypatch):
    lib = _Lib([], push = 1)
    monkeypatch.setattr(V, "_lib", lambda: lib)
    with pytest.raises(RuntimeError):
        with V._Context(0):
            pass
    assert lib.retained == 0
