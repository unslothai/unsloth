# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The cached-pickle sha256 pass (``cached_weight_sha.file_sha256``) reads the next chunks on a thread while the
current one is hashed, so a cold 5 GB check runs at the slower of disk and sha256 speed instead of their sum; the
digest is unchanged and ``UNSLOTH_WEIGHT_SHA256_READ_AHEAD=0`` restores the serial pass."""

from __future__ import annotations

import hashlib
import threading
import types

import pytest

import core.inference.cached_weight_sha as cws


@pytest.fixture
def sha_store(monkeypatch, tmp_path):
    monkeypatch.setattr(cws, "_store_path", lambda: tmp_path / "weight_sha256.json")
    monkeypatch.setattr(cws, "_local", {})
    monkeypatch.setattr(cws, "_persisted", None)
    monkeypatch.setattr(cws, "_CHUNK", 4096)
    monkeypatch.delenv("UNSLOTH_WEIGHT_SHA256_READ_AHEAD", raising = False)
    return tmp_path


def test_sha256_matches_hashlib_at_chunk_boundaries(sha_store):
    import os
    for n in (0, 1, 4095, 4096, 4097, 3 * 4096 + 5, 9 * 4096):
        cws._local.clear()
        cws._persisted = None
        (sha_store / "weight_sha256.json").unlink(missing_ok = True)
        data = os.urandom(n)
        path = sha_store / f"f{n}.pt"
        path.write_bytes(data)
        assert cws.file_sha256(str(path)) == hashlib.sha256(data).hexdigest()


def _overlap_probe(monkeypatch, path) -> tuple:
    """Hashes ``path`` with every read and every hash update held for 20 ms; the peak number of those in flight at
    once is 2 only when a read runs while a chunk is being hashed (one thread doing both never gets past 1)."""
    import time

    lock = threading.Lock()
    active, peak = [0], [0]
    real_open = open

    def _held(fn, *a):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            time.sleep(0.02)
            return fn(*a)
        finally:
            with lock:
                active[0] -= 1

    class _File:
        def __init__(self, fh):
            self._fh = fh

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._fh.close()

        def read(self, *a):
            return _held(self._fh.read, *a)

        def readinto(self, buf):
            return _held(self._fh.readinto, buf)

    class _Digest:
        def __init__(self):
            self._d = hashlib.sha256()

        def update(self, data):
            return _held(self._d.update, data)

        def hexdigest(self):
            return self._d.hexdigest()

    monkeypatch.setattr(cws, "open", lambda *a, **k: _File(real_open(*a, **k)), raising = False)
    monkeypatch.setattr(cws, "hashlib", types.SimpleNamespace(sha256 = _Digest))
    return cws.file_sha256(str(path)), peak[0]


def test_sha256_reads_the_next_chunk_while_hashing(monkeypatch, sha_store):
    import os

    data = os.urandom(8 * 4096)
    path = sha_store / "w.pt"
    path.write_bytes(data)
    sha, peak = _overlap_probe(monkeypatch, path)
    assert sha == hashlib.sha256(data).hexdigest()
    assert (
        peak == 2
    )  # a read under way while a chunk is hashed: disk and hash time overlap, not add up


def test_sha256_read_ahead_kill_switch_is_the_serial_pass(monkeypatch, sha_store):
    import os

    monkeypatch.setenv("UNSLOTH_WEIGHT_SHA256_READ_AHEAD", "0")
    data = os.urandom(4 * 4096)
    path = sha_store / "s.pt"
    path.write_bytes(data)
    sha, peak = _overlap_probe(monkeypatch, path)
    assert sha == hashlib.sha256(data).hexdigest()
    assert peak == 1


def test_sha256_read_error_is_unverified(monkeypatch, sha_store):
    path = sha_store / "e.pt"
    path.write_bytes(b"x" * 20000)

    class _Broken:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            raise OSError("io error")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def readinto(self, buf):
            raise OSError("io error")

        def read(self, *a):
            raise OSError("io error")

        def close(self):
            pass

    monkeypatch.setattr(cws, "open", _Broken, raising = False)
    assert cws.file_sha256(str(path)) is None
    assert not cws._local
