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
@pytest.mark.parametrize("why", ["RAM full of files", "RAM unknown", "old kernel"])
def test_no_large_pages_where_the_search_for_them_can_stall(driver, monkeypatch, why):
    if why == "old kernel":
        monkeypatch.setattr(mmap, "MADV_HUGEPAGE", 9999)  # the kernel answers EINVAL
    else:
        free = 63 if why == "RAM full of files" else None
        monkeypatch.setattr(host_memory, "_meminfo_mib", lambda _key: free)
    slab = dm.registered_pinned_empty(32 * MIB)
    flags = _flags(slab.data_ptr() + 16 * MIB)
    assert "hg" not in flags and "sh" not in flags and "dc" in flags
    assert not slab.any()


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
