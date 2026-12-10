# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Host weights mapped MAP_PRIVATE from a checkpoint move to a read-only MAP_SHARED view (ROCm turns copies to the
card from private pages into anonymous memory, which an enforcing cgroup kills for); dirty pages never move."""

import os
import sys

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux /proc mappings")


def _mapping_perms(ptr: int) -> str:
    with open("/proc/self/maps") as fh:
        for line in fh:
            lo, _, hi = line.split()[0].partition("-")
            if int(lo, 16) <= ptr < int(hi, 16):
                return line.split()[1]
    return ""


def _checkpoint(tmp_path, n = 1 << 20):
    data = np.arange(n, dtype = np.float32)
    path = tmp_path / "w.bin"
    data.tofile(path)
    return path, data


class _Net(torch.nn.Module):
    def __init__(self, weight, buf):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad = False)
        self.register_buffer("table", buf)


_PR_GET_DUMPABLE, _PR_SET_DUMPABLE = 3, 4


def _prctl(*args):
    import ctypes
    return ctypes.CDLL(None, use_errno = True).prctl(*args, 0, 0, 0)


@pytest.fixture(autouse = True)
def dumpable():
    """Pin the worker dumpable: a tool-execution test run earlier in it clears PR_SET_DUMPABLE (tools.py hardening),
    after which /proc/self/pagemap is unreadable and the per-page tests below would silently take the fallback."""
    before = _prctl(_PR_GET_DUMPABLE)
    _prctl(_PR_SET_DUMPABLE, 1)
    yield
    _prctl(_PR_SET_DUMPABLE, before)


@pytest.fixture
def forced(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "1")
    with open("/proc/self/pagemap", "rb"):
        pass  # the per-page path must be the one under test


def test_safetensors_style_private_storage_moves_to_shared_view(tmp_path, forced):
    from core.inference.rocm_shared_mapping import share_mapped_weights

    path, data = _checkpoint(tmp_path)
    storage = torch.UntypedStorage.from_file(str(path), False, data.nbytes)  # what safe_open maps
    whole = torch.tensor([], dtype = torch.float32).set_(storage)
    net = _Net(whole[1024:].view(1023, 1024)[:, :512], whole[:1024].clone())
    assert _mapping_perms(net.weight.data_ptr())[3] == "p"
    moved, nbytes = share_mapped_weights([net])
    assert moved == 1  # the cloned buffer is anonymous memory: not a mapping, left alone
    perms = _mapping_perms(net.weight.data_ptr())
    assert perms.startswith("r") and perms[1] == "-" and perms[3] == "s"
    assert net.weight.stride() == (1024, 1) and net.weight.shape == (1023, 512)
    assert isinstance(net.weight, torch.nn.Parameter) and not net.weight.requires_grad
    ref = torch.from_numpy(data[1024:].reshape(1023, 1024)[:, :512].copy())
    assert torch.equal(net.weight.detach(), ref)
    assert nbytes == 1023 * 512 * 4


def test_gguf_style_copy_on_write_memmap_moves(tmp_path, forced):
    from core.inference.rocm_shared_mapping import share_mapped_weights

    path, data = _checkpoint(tmp_path)
    mapped = torch.from_numpy(
        np.memmap(path, dtype = np.float32, mode = "c")
    )  # Studio's GGUF reader mode
    net = _Net(mapped[:4096], mapped[4096:8192])
    moved, _ = share_mapped_weights([net])
    assert moved == 2
    assert _mapping_perms(net.table.data_ptr())[3] == "s"
    assert torch.equal(net.table, torch.from_numpy(data[4096:8192].copy()))


def test_written_pages_keep_their_private_view(tmp_path, forced):
    from core.inference.rocm_shared_mapping import share_mapped_weights

    path, _ = _checkpoint(tmp_path)
    mapped = torch.from_numpy(np.memmap(path, dtype = np.float32, mode = "c"))
    edited = mapped[:4096]
    edited[7] = -1.0  # a broken copy-on-write page no longer matches the file
    clean = mapped[1 << 18 : (1 << 18) + 4096]
    net = _Net(edited, clean)
    moved, _ = share_mapped_weights([net])
    assert moved == 1
    assert _mapping_perms(net.weight.data_ptr())[3] == "p"
    assert float(net.weight[7]) == -1.0
    assert _mapping_perms(net.table.data_ptr())[3] == "s"


def test_off_switch_and_cuda_torch_leave_weights_alone(tmp_path, monkeypatch):
    from core.inference import rocm_shared_mapping as rsm

    path, _ = _checkpoint(tmp_path)
    mapped = torch.from_numpy(np.memmap(path, dtype = np.float32, mode = "c"))
    net = _Net(mapped[:4096], mapped[4096:8192])
    monkeypatch.setenv("UNSLOTH_ROCM_SHARED_MAPPING", "0")
    assert rsm.share_mapped_weights([net]) == (0, 0)
    monkeypatch.delenv("UNSLOTH_ROCM_SHARED_MAPPING")

    class _CudaTorch:
        __version__ = "2.11.0+cu130"

        class version:
            hip = None

    assert not rsm.shared_mapping_wanted(_CudaTorch)

    class _RocmTorch:
        __version__ = "2.11.0+rocm7.13.0"

        class version:
            hip = "7.13"

    assert rsm.shared_mapping_wanted(_RocmTorch)
    assert _mapping_perms(net.weight.data_ptr())[3] == "p"


def test_apply_memory_plan_shares_before_any_hook(monkeypatch):
    from core.inference import diffusion_memory as dm
    from core.inference import rocm_shared_mapping as rsm

    calls = []
    monkeypatch.setattr(
        rsm, "share_pipeline_mapped_weights", lambda pipe, logger = None: calls.append(pipe)
    )

    class _Stop(Exception):
        pass

    def _no_saver(*_a, **_k):
        raise _Stop()

    monkeypatch.setattr(dm, "_enable_vae_saver", _no_saver)
    plan = type("P", (), {"vae_tiling": True, "vae_slicing": False, "offload_policy": "none"})()
    pipe = object()
    with pytest.raises(_Stop):
        dm.apply_memory_plan(pipe, plan, device = "cpu")
    assert calls == [pipe]


def test_swapped_out_anonymous_page_is_not_clean(tmp_path):
    from core.inference import rocm_shared_mapping as rsm

    page = os.sysconf("SC_PAGE_SIZE")
    entries = np.zeros(4, dtype = np.uint64)
    entries[0] = rsm._PAGEMAP_PRESENT | rsm._PAGEMAP_FILE_OR_SHARED  # clean resident file page
    path = tmp_path / "pagemap"
    entries.tofile(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rsm._pages_clean(fd, 0, 2 * page)  # second entry: never faulted in
        entries[1] = rsm._PAGEMAP_SWAPPED  # a written copy-on-write page, swapped out
        entries.tofile(path)
        assert not rsm._pages_clean(fd, 0, 2 * page)
    finally:
        os.close(fd)


def test_lora_merged_layers_keep_their_private_view(tmp_path, forced):
    from core.inference import diffusion_lora_quant_merge as qm
    from core.inference.rocm_shared_mapping import share_pipeline_mapped_weights

    path, _ = _checkpoint(tmp_path)
    mapped = torch.from_numpy(np.memmap(path, dtype = np.float32, mode = "c"))
    merged = _Net(mapped[:4096], mapped[4096:8192])
    other = _Net(mapped[1 << 18 : (1 << 18) + 4096], mapped[(1 << 18) + 4096 : (1 << 18) + 8192])
    root = torch.nn.ModuleDict({"merged": merged, "other": other})
    pipe = type("Pipe", (), {"components": {"transformer": root}})()
    setattr(
        pipe,
        qm._MERGED_ATTR,
        {"layers": [type("E", (), {"module": merged})()], "weights": {}, "device": "cpu"},
    )
    moved, _ = share_pipeline_mapped_weights(pipe)
    assert moved == 2
    assert _mapping_perms(merged.weight.data_ptr())[3] == "p"  # a later re-merge writes it in place
    assert _mapping_perms(other.weight.data_ptr())[3] == "s"


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason = "root reads a 0400 pagemap anyway"
)
def test_non_dumpable_process_falls_back_to_per_mapping_check(tmp_path, forced):
    from core.inference.rocm_shared_mapping import share_mapped_weights

    path, data = _checkpoint(tmp_path)
    mapped = torch.from_numpy(np.memmap(path, dtype = np.float32, mode = "c"))
    clean = _Net(mapped[:4096], mapped[4096:8192])
    dirty_path = tmp_path / "dirty.bin"
    data.tofile(dirty_path)
    written = torch.from_numpy(np.memmap(dirty_path, dtype = np.float32, mode = "c"))
    written[7] = -1.0  # one anonymous page keeps every tensor of this mapping private
    edited = _Net(written[:4096], written[1 << 18 : (1 << 18) + 4096])
    _prctl(_PR_SET_DUMPABLE, 0)  # what tools.py does before the first tool call
    with pytest.raises(PermissionError):
        open("/proc/self/pagemap", "rb")
    moved, _ = share_mapped_weights([clean, edited])
    assert moved == 2
    assert _mapping_perms(clean.weight.data_ptr())[3] == "s"
    assert _mapping_perms(clean.table.data_ptr())[3] == "s"
    assert _mapping_perms(edited.weight.data_ptr())[3] == "p"
    assert _mapping_perms(edited.table.data_ptr())[3] == "p"
    assert float(edited.weight[7]) == -1.0
    assert torch.equal(clean.table, torch.from_numpy(data[4096:8192].copy()))


def test_dirty_ranges_match_by_overlap_not_start(tmp_path):
    from core.inference.rocm_shared_mapping import _dirty_ranges, _overlaps

    smaps = tmp_path / "smaps"
    smaps.write_text(
        "1000-3000 r--p 00000000 08:01 7 /w.bin\nAnonymous:             0 kB\nSwap:                  0 kB\n"
        "3000-5000 r--p 00002000 08:01 7 /w.bin\nAnonymous:             4 kB\nVmFlags: rd mr mw me\n"
        "6000-7000 rw-p 00000000 00:00 0\nSwap:                  8 kB\n"
    )
    dirty = _dirty_ranges(str(smaps))
    assert dirty == [(0x3000, 0x5000), (0x6000, 0x7000)]
    # A tensor read from /proc/self/maps as one mapping 1000-5000 before it split still sees the dirty half.
    assert _overlaps(dirty, 0x1000, 0x5000)
    assert not _overlaps(dirty, 0x1000, 0x3000)
    assert not _overlaps(dirty, 0x5000, 0x6000)
    assert _dirty_ranges(str(tmp_path / "missing")) is None
