# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Page-locked buffers on Linux: a 24 GB encoder in shared 4 KiB pages takes seconds to set up, lock and free."""

import mmap
import os
import sys
import types

import numpy as np
import pytest
import torch

from core.inference import diffusion_memory as dm
from utils import host_memory

MIB = 1 << 20


@pytest.fixture
def driver(monkeypatch):
    """The driver calls answer 0; the mappings below are real ones."""
    calls = types.SimpleNamespace(cudaHostRegister = lambda *_a: 0, cudaHostUnregister = lambda *_a: 0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: calls)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda *_a: True)
    monkeypatch.setattr(host_memory, "_meminfo_mib", lambda _key: 1 << 20)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PRIVATE_PIN_PAGES", raising = False)


def _flags(address: int) -> list:
    """The kernel's own flags of the mapping that holds this address."""
    inside = False
    for line in open("/proc/self/smaps", encoding = "utf-8"):
        head = line.split(maxsplit = 1)[0]
        if "-" in head and not head.endswith(":"):
            start, end = (int(x, 16) for x in head.split("-"))
            inside = start <= address < end
        elif inside and head == "VmFlags:":
            return line.split()[1:]
    return []


linux = pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or not os.path.exists("/sys/kernel/mm/transparent_hugepage/enabled"),
    reason = "needs Linux with large pages",
)


@linux
def test_a_slab_asks_for_large_pages_and_stays_out_of_forked_children(driver):
    slab = dm.registered_pinned_empty(32 * MIB)
    flags = _flags(slab.data_ptr() + 16 * MIB)
    assert "hg" in flags, "the slab uses 4 KiB pages"
    assert "dc" in flags, "a fork would copy the locked pages"
    assert not slab.any()
    src = torch.randint(-128, 127, (9 * MIB,), dtype = torch.int8)
    copy = dm.registered_host_copy(src)
    assert "hg" in _flags(copy.data_ptr() + 4 * MIB) and torch.equal(copy, src)


@linux
@pytest.mark.parametrize(
    "why", ["RAM full of files", "RAM almost full", "RAM unknown", "old kernel"]
)
def test_no_large_pages_where_the_search_for_them_can_stall(driver, monkeypatch, why):
    if why == "old kernel":
        monkeypatch.setattr(mmap, "MADV_HUGEPAGE", 9999)  # the kernel answers EINVAL
    else:
        free = {"RAM full of files": 63, "RAM almost full": 32 + 4095}.get(why)
        monkeypatch.setattr(host_memory, "_meminfo_mib", lambda _key: free)
    for size in (32 * MIB, 256 << 10):
        slab = dm.registered_pinned_empty(size)
        flags = _flags(slab.data_ptr() + size // 2)
        assert "hg" not in flags and "sh" not in flags and "dc" in flags
        assert not slab.any()


@linux
def test_many_small_pieces_stop_asking_before_the_ram_is_full(driver, monkeypatch):
    """A text encoder is locked in hundreds of pieces: each one alone is small beside the free RAM."""
    free = [4096 + 5 * 24]
    monkeypatch.setattr(host_memory, "_meminfo_mib", lambda _key: free[0])
    asked = []
    for _ in range(12):
        slab = dm.registered_pinned_empty(24 * MIB)
        asked.append("hg" in _flags(slab.data_ptr() + 12 * MIB))
        free[0] -= 24
    assert asked == [True] * 5 + [False] * 7


@linux
def test_the_switch_restores_shared_pages(driver, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PRIVATE_PIN_PAGES", "0")
    slab = dm.registered_pinned_empty(32 * MIB)
    flags = _flags(slab.data_ptr() + 16 * MIB)
    assert "hg" not in flags and "sh" in flags


@pytest.mark.parametrize("attribute", ["MADV_HUGEPAGE", "MADV_DONTFORK", None])
def test_every_system_gets_a_buffer(driver, monkeypatch, attribute):
    """macOS and Windows have no such advice."""
    if attribute:
        monkeypatch.delattr(mmap, attribute, raising = False)
    holder = dm._RegisteredHostBuffer(16 * MIB)
    view = torch.from_numpy(np.asarray(holder))
    view.fill_(5)
    assert int(view[-1]) == 5


@linux
@pytest.mark.parametrize("private", ["1", "0"])
def test_locked_weights_never_count_as_the_servers_ordinary_ram(driver, monkeypatch, private):
    """LTX-2.5 keeps less of its encoder in RAM beside a server that looks full of ordinary memory."""
    from core.inference import video_ltx25

    monkeypatch.setenv("UNSLOTH_DIFFUSION_PRIVATE_PIN_PAGES", private)
    before = video_ltx25._server_anon_mib()
    slab = dm.registered_pinned_empty(256 * MIB)
    assert abs(video_ltx25._server_anon_mib() - before) < 64
    del slab
    assert abs(video_ltx25._server_anon_mib() - before) < 64


def _held_mib() -> int:
    rows = [ln.split() for ln in open("/proc/self/status", encoding = "utf-8")]
    return sum(int(r[1]) for r in rows if r[0] in ("RssAnon:", "RssShmem:")) >> 10


@linux
def test_five_loads_a_refused_lock_and_a_stop_give_the_ram_back(driver, monkeypatch):
    before = _held_mib()
    for _ in range(5):
        slabs = [dm.registered_pinned_empty(20 * MIB + 4096 * i) for i in range(8)]
        assert _held_mib() - before > 128
        del slabs
    assert _held_mib() - before < 32

    def stopped(buf):
        buf.zero_()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        dm.registered_pinned_empty(128 * MIB, stopped)
    torch.cuda.cudart().cudaHostRegister = lambda *_a: 2
    monkeypatch.setattr(dm, "consume_cuda_error", lambda: None)
    assert dm.registered_pinned_empty(128 * MIB) is None
    assert _held_mib() - before < 32
