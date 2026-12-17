# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A background pin on a RAM-short Linux host drops each checkpoint page it copied from the page cache, so the pins'
growth evicts copied pages instead of the sources it has not read yet (which it would then re-read from disk)."""

import ctypes
import ctypes.util
import mmap
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

import core.inference.diffusion_memory as dm
import core.inference.diffusion_offload_prefetch as pf

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "page-cache drop is Linux-only"
)

_ENV = "UNSLOTH_DIFFUSION_PIN_DROP_PAGES"
_MIB = 1 << 20
_FOLIO = 2 * _MIB  # largest page-cache folio a filesystem may use here (PMD size)


def _mincore_pages(path: str, ranges = None) -> int:
    """Pages of ``path`` (or of the given (offset, length) ranges) resident in the page cache, from a fresh mapping."""
    import numpy as np

    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno = True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    size = os.path.getsize(path)
    page = mmap.PAGESIZE
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), size, access = mmap.ACCESS_READ)
    try:
        view = np.frombuffer(mm, dtype = np.uint8)
        addr = view.ctypes.data
        npages = -(-size // page)
        vec = (ctypes.c_ubyte * npages)()
        assert libc.mincore(ctypes.c_void_p(addr), size, vec) == 0
        flags = [vec[i] & 1 for i in range(npages)]
        del view
    finally:
        mm.close()
    if ranges is None:
        return sum(flags)
    total = 0
    for off, n in ranges:
        lo = -(-off // page)
        hi = (off + n) // page
        total += sum(flags[lo:hi])
    return total


def _fs_drops_pages(directory) -> bool:
    """tmpfs / some overlays keep pages through FADV_DONTNEED: the real page-cache check needs a disk filesystem."""
    probe = os.path.join(str(directory), "probe.bin")
    with open(probe, "wb") as fh:
        fh.write(os.urandom(4 * _MIB))
        fh.flush()
        os.fsync(fh.fileno())
    fd = os.open(probe, os.O_RDONLY)
    try:
        os.read(fd, 4 * _MIB)
        os.posix_fadvise(fd, 0, 4 * _MIB, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    try:
        return _mincore_pages(probe) == 0
    finally:
        os.unlink(probe)


def _checkpoint(
    tmp_path,
    n = 6,
    rows = 2048,
    cols = 1024,
):
    """A safetensors file of ``n`` int8 weights (2 MiB each) read back as mmap views, one fake offload group each."""
    g = torch.Generator().manual_seed(0)
    tensors = {
        f"blocks.{i}.weight": torch.randint(-128, 127, (rows, cols), dtype = torch.int8, generator = g)
        for i in range(n)
    }
    path = str(tmp_path / "model.safetensors")
    st.save_file(tensors, path)
    with open(path, "rb+") as fh:
        os.fsync(fh.fileno())
    state = st.load_file(path)
    from core.inference.video_minimax_h3_te import _file_mappings

    real = os.path.realpath(path)
    maps = [m for m in _file_mappings() if os.path.realpath(m[3]) == real]
    ptr = state["blocks.0.weight"].data_ptr()
    if not any(lo <= ptr < hi for lo, hi, _o, _p in maps):
        pytest.skip("this safetensors build does not return mmap views")
    groups = []
    for key in sorted(state):
        weight = torch.nn.Parameter(state[key], requires_grad = False)
        groups.append(types.SimpleNamespace(cpu_param_dict = {weight: weight.data}))
    # file offsets of each tensor's bytes (header length + data offset)
    import json
    import struct

    with open(path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hlen))
    spans = [
        (
            8 + hlen + header[k]["data_offsets"][0],
            header[k]["data_offsets"][1] - header[k]["data_offsets"][0],
        )
        for k in sorted(state)
    ]
    return path, tensors, groups, spans


@pytest.fixture
def fake_pins(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: getattr(self, "_fake_pin", False))

    def pin_memory(self):
        out = self.clone()
        out._fake_pin = True
        return out

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)


def _pin(groups):
    pinner = dm._GroupPinner(torch.nn.Module(), groups, torch.device("cpu"))
    pinner._run()
    return pinner


def test_ram_short_pin_drops_each_copied_checkpoint_page(tmp_path, monkeypatch, fake_pins):
    monkeypatch.setenv(_ENV, "1")
    path, tensors, groups, spans = _checkpoint(tmp_path)
    total = sum(n for _o, n in spans)
    for group in groups:  # every source read once (cached), as the load's fingerprint check does
        for src in group.cpu_param_dict.values():
            src.to(torch.int32).sum()
    real_check = _fs_drops_pages(tmp_path)
    if real_check:
        assert _mincore_pages(path, spans) * mmap.PAGESIZE >= total * 0.9
    pinner = _pin(groups)
    assert pinner.pinned == total
    if real_check:
        # every page off the file's two end folios (the header's and the tail's, at most 2 MiB each) left the cache
        size = os.path.getsize(path)
        assert _mincore_pages(path, [(_FOLIO, size - 2 * _FOLIO)]) == 0
        assert _mincore_pages(path) * mmap.PAGESIZE <= 2 * _FOLIO + mmap.PAGESIZE
    # whole pages of every copied source were advised (inward rounding loses at most one page per tensor end)
    assert getattr(pinner, "dropped", 0) >= total - 2 * mmap.PAGESIZE * len(spans)
    # the pinned copies hold the checkpoint bytes; a later read of a source faults the same bytes back
    for (key, ref), group in zip(sorted(tensors.items()), groups):
        ((tensor, pinned),) = group.cpu_param_dict.items()
        assert getattr(pinned, "_fake_pin", False)
        assert torch.equal(pinned, ref)
        assert torch.equal(tensor.data, ref)


def test_kill_switch_keeps_the_pages_cached(tmp_path, monkeypatch, fake_pins):
    monkeypatch.setenv(_ENV, "0")
    path, tensors, groups, spans = _checkpoint(tmp_path)
    for group in groups:
        for src in group.cpu_param_dict.values():
            src.to(torch.int32).sum()
    real_check = _fs_drops_pages(tmp_path)
    pinner = _pin(groups)
    assert pinner.pinned == sum(n for _o, n in spans)
    assert getattr(pinner, "dropped", 0) == 0
    if real_check:
        assert _mincore_pages(path, spans) * mmap.PAGESIZE >= sum(n for _o, n in spans) * 0.9


def test_a_host_with_room_keeps_the_cache(tmp_path, monkeypatch, fake_pins):
    monkeypatch.delenv(_ENV, raising = False)
    path, tensors, groups, spans = _checkpoint(tmp_path)
    total = sum(n for _o, n in spans)
    # room for the pins and the cached sources beside them
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 3 * total // _MIB + 64)
    assert getattr(_pin(groups), "dropped", 0) == 0


def test_a_ram_short_host_drops_by_default(tmp_path, monkeypatch, fake_pins):
    monkeypatch.delenv(_ENV, raising = False)
    path, tensors, groups, spans = _checkpoint(tmp_path)
    total = sum(n for _o, n in spans)
    # the pins fit, the cached sources do not fit beside them
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: total // _MIB + 1)
    assert getattr(_pin(groups), "dropped", 0) >= total - 2 * mmap.PAGESIZE * len(spans)


def test_gate():
    gib = 1 << 30
    env = _ENV
    old = os.environ.pop(env, None)
    try:
        # LTX-2.5 hosted int8 DiT on a 52 GB L4 host: 22.6 GiB to pin, ~29 GiB pin budget
        assert pf.pin_drop_pages_wanted(int(22.6 * gib), 29 * 1024)
        # the same pin on a 128 GB host keeps the cache for the next load
        assert not pf.pin_drop_pages_wanted(int(22.6 * gib), 81 * 1024)
        assert not pf.pin_drop_pages_wanted(int(22.6 * gib), None)
        assert not pf.pin_drop_pages_wanted(0, 1)
        os.environ[env] = "0"
        assert not pf.pin_drop_pages_wanted(int(22.6 * gib), 29 * 1024)
        os.environ[env] = "1"
        assert pf.pin_drop_pages_wanted(1, None)
    finally:
        os.environ.pop(env, None)
        if old is not None:
            os.environ[env] = old
