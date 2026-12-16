# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The re-pin after the VAE decode returns the decode's cached activations first when free memory is short (#23945).

SDXL single-file on a 4 GB RTX 3050 Laptop (Windows, group offload): the decode streams 1567 MiB of resident UNet
groups, decodes, and the restore pins them back while the decode's activations still sit in the allocator cache. On
WDDM the re-pin's cudaMalloc spills into shared system memory instead of failing, so the allocator never frees its
cache and every render adds to host RAM. Fake memory numbers, CPU only.
"""

from __future__ import annotations

import types

import pytest
import torch

import core.inference.diffusion_memory as dm

_MIB = 1 << 20
_UNET_LEND = 1_567
# (lent MiB, learned decode peak MiB, bucket pixels, quadratic)
_LEND = (_UNET_LEND, 1_700, 1024 * 1024, False)
_ENV = "UNSLOTH_DIFFUSION_DECODE_REPIN_FREE_CACHE"


class _Card:
    """A 4 GB card: the release frees the lent groups, the decode fills the cache, the restore pins them back."""

    def __init__(
        self,
        monkeypatch,
        *,
        free_mib: int,
        decode_cache_mib: int,
        capture_idle: bool = True,
    ):
        self.free_mib = free_mib
        self.cache_mib = 0
        self.decode_cache_mib = decode_cache_mib
        self.flushes = 0
        self.flushed_before_repin: list[bool] = []
        self.repinned: list[int] = []
        card = self
        monkeypatch.setattr(dm, "is_rocm_torch", lambda _torch: False)
        monkeypatch.setattr(dm, "user_budget_reserve_bytes", lambda dev, total: 0)
        monkeypatch.setattr(dm, "_graph_held_cache_bytes", lambda index: 0)
        monkeypatch.setattr(dm, "_decode_usable_cache_bytes", lambda index: card.cache_mib * _MIB)
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda dev: (card.free_mib * _MIB, 4_096 * _MIB)
        )

        def empty_cache():
            card.free_mib += card.cache_mib
            card.cache_mib = 0

        monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
        import core.inference.diffusion_cuda_graph as graph

        def run_if_capture_idle(fn):
            if not capture_idle:
                return False
            card.flushes += 1
            fn()
            return True

        monkeypatch.setattr(graph, "run_if_capture_idle", run_if_capture_idle)
        monkeypatch.setattr(graph, "empty_cache_synced", lambda torch = None: empty_cache())

        def release(pipe, need, logger, **kw):
            card.free_mib += need

            def restore(strict = False):
                card.flushed_before_repin.append(card.cache_mib == 0)
                card.repinned.append(need)
                card.free_mib -= need

            restore.released_mib = need
            restore.encoders_only = False
            restore.parts = [("unet", frozenset({1, 2}))]
            return restore

        monkeypatch.setattr(dm, "release_resident_groups", release)

    def pipe(self):
        return types.SimpleNamespace(components = {}, **{dm.DECODE_LEND_ATTR: _LEND})

    def render(self, pipe):
        restore = dm.release_for_decode(pipe, width = 1024, height = 1024, device = "cuda:0")
        # the decode's activations stay cached after it returns
        take = min(self.decode_cache_mib, self.free_mib)
        self.free_mib -= take
        self.cache_mib += take
        if restore is not None:
            restore()
        return restore


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(_ENV, raising = False)
    monkeypatch.delenv(dm.DECODE_LEND_KEEP_STREAMED_ENV, raising = False)


def test_kill_switch_name():
    assert dm.DECODE_REPIN_FREE_CACHE_ENV == _ENV


def test_each_render_re_pins_into_freed_cache_not_on_top_of_it(monkeypatch):
    card = _Card(monkeypatch, free_mib = 300, decode_cache_mib = 1_700)
    pipe = card.pipe()
    for _ in range(4):
        assert card.render(pipe) is not None
    # the UNet lend re-pins after every decode (not an encoder lend), each time with the cache handed back first
    assert card.repinned == [card.repinned[0]] * 4
    assert card.flushed_before_repin == [True] * 4
    assert card.free_mib >= 0


def test_restore_keeps_the_release_metadata(monkeypatch):
    card = _Card(monkeypatch, free_mib = 300, decode_cache_mib = 1_700)
    restore = dm.release_for_decode(card.pipe(), width = 1024, height = 1024, device = "cuda:0")
    assert restore.released_mib == card.free_mib - 300
    assert restore.encoders_only is False
    assert restore.parts == [("unet", frozenset({1, 2}))]


def test_no_flush_when_the_re_pin_fits_beside_the_cache(monkeypatch):
    card = _Card(monkeypatch, free_mib = 300, decode_cache_mib = 400)
    pipe = card.pipe()
    restore = dm.release_for_decode(pipe, width = 1024, height = 1024, device = "cuda:0")
    flushes = card.flushes  # the release's own empty_cache goes through torch.cuda directly
    card.free_mib = restore.released_mib + dm._DECODE_SLACK_MIB + 100
    card.cache_mib = 400
    restore()
    assert card.flushes == flushes
    assert card.flushed_before_repin == [False]


def test_no_flush_for_a_small_cache(monkeypatch):
    card = _Card(monkeypatch, free_mib = 300, decode_cache_mib = 0)
    restore = dm.release_for_decode(card.pipe(), width = 1024, height = 1024, device = "cuda:0")
    card.free_mib = 0
    card.cache_mib = dm._REPIN_FREE_CACHE_MIN_MIB - 1
    restore()
    assert card.flushes == 0


def test_kill_switch_re_pins_on_top_of_the_cache(monkeypatch):
    monkeypatch.setenv(_ENV, "0")
    card = _Card(monkeypatch, free_mib = 300, decode_cache_mib = 1_700)
    card.render(card.pipe())
    assert card.flushes == 0
    assert card.flushed_before_repin == [False]


def test_a_recording_cuda_graph_skips_the_flush_but_still_re_pins(monkeypatch):
    card = _Card(monkeypatch, free_mib = 300, decode_cache_mib = 1_700, capture_idle = False)
    card.render(card.pipe())
    assert card.flushed_before_repin == [False]
    assert len(card.repinned) == 1


def test_an_unreadable_card_still_re_pins(monkeypatch):
    card = _Card(monkeypatch, free_mib = 300, decode_cache_mib = 1_700)
    restore = dm.release_for_decode(card.pipe(), width = 1024, height = 1024, device = "cuda:0")

    def broken(dev):
        raise RuntimeError("no device")

    monkeypatch.setattr(torch.cuda, "mem_get_info", broken)
    restore()
    assert len(card.repinned) == 1


def test_a_restore_that_re_pins_nothing_does_not_flush(monkeypatch):
    card = _Card(monkeypatch, free_mib = 0, decode_cache_mib = 0)
    calls = []

    def restore():
        calls.append(1)

    restore.released_mib = 0
    card.cache_mib = 2_000
    dm._free_decode_cache_before_repin(restore, torch.device("cuda", 0), None)()
    assert calls == [1] and card.flushes == 0
