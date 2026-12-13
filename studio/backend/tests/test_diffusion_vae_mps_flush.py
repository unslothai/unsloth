# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MPS VAE decode retry (CPU, an MPS fake): the cache flush before a fallback reaches the MPS allocator after a queue
drain, so the retry is planned against memory the failed decode no longer holds."""

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_device as D  # noqa: E402
from core.inference import diffusion_vae_oom as O  # noqa: E402


def test_retry_flush_drains_and_empties_mps(monkeypatch):
    calls = []
    monkeypatch.setattr(D, "mps_synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
    O.clear_partial_decode(
        types.SimpleNamespace(), types.SimpleNamespace(device = torch.device("mps"))
    )
    assert calls == ["sync", "empty"]
    calls.clear()
    O._empty_cache(torch.device("cpu"))
    assert calls == []


def test_failed_drain_still_flushes_mps(monkeypatch):
    """The drain allocates a one-element MPS tensor: under real exhaustion it can OOM, and the flush must still run."""
    calls = []

    def oom():
        calls.append("sync")
        raise getattr(torch, "OutOfMemoryError", RuntimeError)("MPS backend out of memory")

    monkeypatch.setattr(D, "mps_synchronize", oom)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("empty"))
    O.clear_partial_decode(
        types.SimpleNamespace(), types.SimpleNamespace(device = torch.device("mps"))
    )
    assert calls == ["sync", "empty"]
