# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A decode lend the VAE decode calls back on every render of its planned size (``release_for_decode``).

Qwen-Image-2.1-Turbo int8 on a 24 GB RX 7900 XTX: the first server (no learned phases) keeps 2992 MiB of the 8917 MiB
text encoders resident and lends nothing; every later server reads the learned decode phase, keeps all 8917 MiB
resident and lends 5555 MiB to the decode. Each decode then streamed the lend out and re-pinned it after, about 2 s of
host-to-device copy per image. Fake memory numbers, CPU only.
"""

from __future__ import annotations

import types

import pytest
import torch

import core.inference.diffusion_memory as dm

_MIB = 1 << 20
_ENCODERS = 8_917
# (lent MiB, learned decode peak MiB, bucket pixels, quadratic)
_LEND = (5_555, 3_950, 1024 * 1024, False)
_KEEP_ENV = "UNSLOTH_DIFFUSION_DECODE_LEND_KEEP_STREAMED"


class _Card:
    """Free memory follows what the fake release streamed out and what its restore pinned back."""

    def __init__(
        self,
        monkeypatch,
        *,
        rocm: bool,
        free_mib: int,
        encoders_only: bool = True,
    ):
        self.free_mib = free_mib
        self.released: list[int] = []
        self.repinned: list[int] = []
        monkeypatch.setattr(dm, "is_rocm_torch", lambda _torch: rocm)
        monkeypatch.setattr(dm, "user_budget_reserve_bytes", lambda dev, total: 0)
        monkeypatch.setattr(dm, "_graph_held_cache_bytes", lambda index: 0)
        monkeypatch.setattr(dm, "_decode_usable_cache_bytes", lambda index: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda dev: (self.free_mib * _MIB, 24_560 * _MIB)
        )
        self.group = types.SimpleNamespace(
            _unsloth_resident = True, _unsloth_resident_bytes = _ENCODERS * _MIB
        )
        encoder = types.SimpleNamespace(_unsloth_resident_room = _ENCODERS)
        groups = {id(encoder): [self.group]}
        monkeypatch.setattr(dm, "_offload_groups", lambda m: groups.get(id(m), []))
        card = self

        def release(pipe, need, logger, **kw):
            card.released.append(need)
            card.free_mib += need

            def restore():
                card.repinned.append(need)
                card.free_mib -= need

            restore.released_mib = need
            restore.encoders_only = encoders_only
            return restore

        monkeypatch.setattr(dm, "release_resident_groups", release)
        self.components = {
            "transformer": types.SimpleNamespace(_unsloth_resident_room = 6_949),
            "text_encoder": encoder,
        }

    def pipe(self, lend):
        return types.SimpleNamespace(components = self.components, **{dm.DECODE_LEND_ATTR: lend})

    def render(
        self,
        pipe,
        width = 1024,
        height = 1024,
    ):
        """One request's decode: release, decode, then the restore the generate path runs after it."""
        restore = dm.release_for_decode(pipe, width = width, height = height, device = "cuda:0")
        if restore is not None:
            restore()


def test_kill_switch_name():
    assert dm.DECODE_LEND_KEEP_STREAMED_ENV == _KEEP_ENV


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(_KEEP_ENV, raising = False)
    monkeypatch.delenv(dm.ROCM_DECODE_FULL_LEND_ENV, raising = False)


@pytest.mark.parametrize("rocm", [True, False])
def test_first_process_without_a_lend_streams_nothing(monkeypatch, rocm):
    card = _Card(monkeypatch, rocm = rocm, free_mib = 3_000)
    pipe = card.pipe(None)  # empty store: no learned phases, no lend
    for _ in range(6):
        card.render(pipe)
    assert card.released == [] and card.repinned == []


@pytest.mark.parametrize("rocm", [True, False])
def test_second_process_stops_streaming_a_lend_every_planned_decode_calls_back(monkeypatch, rocm):
    card = _Card(monkeypatch, rocm = rocm, free_mib = 3_000)
    pipe = card.pipe(_LEND)  # learned peak persisted: the lend
    for _ in range(6):
        card.render(pipe)
    # two decodes in a row call it back, then it stays streamed: no stream / re-pin round trip on the other four
    assert len(card.released) == 2
    assert len(card.repinned) == 1
    assert getattr(pipe, dm.DECODE_LEND_ATTR) == _LEND
    if rocm:
        assert card.released == [_LEND[0]] * 2  # the full-lend floor


def test_kill_switch_re_pins_after_every_decode(monkeypatch):
    monkeypatch.setenv(_KEEP_ENV, "0")
    card = _Card(monkeypatch, rocm = True, free_mib = 3_000)
    pipe = card.pipe(_LEND)
    for _ in range(6):
        card.render(pipe)
    assert len(card.released) == 6 and len(card.repinned) == 6
    assert getattr(pipe, dm.DECODE_LEND_ATTR) == _LEND


def test_a_decode_that_fits_resets_the_count(monkeypatch):
    card = _Card(monkeypatch, rocm = True, free_mib = 3_000)
    pipe = card.pipe(_LEND)
    for free in (3_000, 9_000, 3_000, 9_000, 3_000):
        card.free_mib = free
        card.render(pipe)
    assert len(card.released) == 3 and len(card.repinned) == 3
    assert getattr(pipe, dm.DECODE_LEND_ATTR) == _LEND


def test_oversized_requests_always_re_pin(monkeypatch):
    card = _Card(monkeypatch, rocm = True, free_mib = 3_000)
    pipe = card.pipe(_LEND)
    for _ in range(4):
        card.render(pipe, width = 2048, height = 2048)
    assert len(card.released) == 4 and len(card.repinned) == 4
    assert getattr(pipe, dm.DECODE_LEND_ATTR) == _LEND


def test_an_oversized_request_after_the_lend_stays_streamed_still_releases(monkeypatch):
    card = _Card(monkeypatch, rocm = False, free_mib = 3_000)
    pipe = card.pipe(_LEND)
    for _ in range(3):
        card.render(pipe)
    assert len(card.released) == 2 and len(card.repinned) == 1
    card.render(pipe, width = 2048, height = 2048)
    assert len(card.released) == 3 and len(card.repinned) == 2


def test_a_release_reaching_the_denoiser_always_re_pins(monkeypatch):
    card = _Card(monkeypatch, rocm = False, free_mib = 3_000, encoders_only = False)
    pipe = card.pipe(_LEND)
    for _ in range(4):
        card.render(pipe)
    assert len(card.released) == 4 and len(card.repinned) == 4


@pytest.mark.parametrize("total_mib,free_mib", [(15_360, 1_200), (24_560, 3_000)])
@pytest.mark.parametrize("rocm", [True, False])
def test_every_decode_has_at_least_the_room_the_re_pinning_lend_gave(
    monkeypatch, total_mib, free_mib, rocm
):
    """T4 16 GB and 24 GB: keeping the called-back groups streamed never leaves a decode less free memory."""

    def decode_room(env):
        if env is None:
            monkeypatch.delenv(_KEEP_ENV, raising = False)
        else:
            monkeypatch.setenv(_KEEP_ENV, env)
        card = _Card(monkeypatch, rocm = rocm, free_mib = free_mib)
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda dev: (card.free_mib * _MIB, total_mib * _MIB)
        )
        pipe = card.pipe(_LEND)
        rooms = []
        for _ in range(6):
            restore = dm.release_for_decode(pipe, width = 1024, height = 1024, device = "cuda:0")
            rooms.append(card.free_mib)  # what the decode runs with
            if restore is not None:
                restore()
        return rooms

    old, new = decode_room("0"), decode_room(None)
    assert all(n >= o for n, o in zip(new, old)), (old, new)


@pytest.mark.parametrize("keep", [None, "0"])
def test_only_groups_recalled_twice_stay_streamed(monkeypatch, keep):
    """Eight 512 MiB encoder groups, a 512 MiB lend: the first decode calls back group 7, the second (a bigger
    shortfall) groups 4-7. Only group 7 was called back twice, so groups 4-6 re-pin; real release + restore."""
    import core.inference.diffusion_cuda_graph as cg

    if keep is not None:
        monkeypatch.setenv(_KEEP_ENV, keep)

    class Group:
        _unsloth_resident = True
        _unsloth_resident_bytes = 512 * _MIB

        def offload_(self):
            pass

    def repin(module, room_mib, device, logger, only):
        for g in module.groups:
            if id(g) in only:
                g._unsloth_resident = True
        return len(only) * 512

    enc = types.SimpleNamespace(
        _unsloth_resident_room = 4096,
        _unsloth_resident_device = "cuda:0",
        groups = [Group() for _ in range(8)],
    )
    lend = (512, 3950, 1024 * 1024, False)
    pipe = types.SimpleNamespace(components = {"text_encoder": enc}, text_encoder = enc)
    setattr(pipe, dm.DECODE_LEND_ATTR, lend)
    monkeypatch.setattr(dm, "_offload_groups", lambda m: getattr(m, "groups", None))
    monkeypatch.setattr(dm, "_keep_groups_resident", repin)
    monkeypatch.setattr(dm, "user_budget_reserve_bytes", lambda *a: 0)
    monkeypatch.setattr(dm, "_decode_usable_cache_bytes", lambda dev: 0)
    monkeypatch.setattr(dm, "is_rocm_torch", lambda t: False)
    monkeypatch.setattr(cg, "synchronize_outside_capture", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def streamed():
        return [i for i, g in enumerate(enc.groups) if not g._unsloth_resident]

    left = []
    for short in (512, 2048, -1000):
        free = dm.decode_need_mib(lend, width = 1024, height = 1024) + dm._DECODE_SLACK_MIB - short
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda dev, f = free: (f * _MIB, 24_560 * _MIB)
        )
        restore = dm.release_for_decode(pipe, width = 1024, height = 1024, device = "cuda:0")
        if restore is not None:
            restore()
        left.append(streamed())
    if keep == "0":
        assert left == [[], [], []]
    else:
        assert left == [[], [7], [7]]
