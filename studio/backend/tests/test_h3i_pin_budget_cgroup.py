# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Host RAM at load under a memory limit: the MiniMax-H3-Image plan reads the container, not the host, and the
streaming-group pinner unmaps the checkpoint pages its pinned copies replaced. CPU only."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

import core.inference.diffusion_memory as mem
import core.inference.diffusion_minimax_h3_image as h3
import core.inference.diffusion_offload_prefetch as pf

_GB = 10**9


def _psutil_available(monkeypatch, nbytes: int) -> None:
    import psutil
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available = nbytes, total = nbytes * 2)
    )


def test_h3_image_host_reading_is_the_container_not_the_host(monkeypatch):
    from utils import host_memory

    # RTX 5080 box: 84 GiB free on the host, a 50.7 GiB container holding 12.5 GiB of it.
    _psutil_available(monkeypatch, 88 * _GB)
    monkeypatch.setattr(host_memory, "credited_cgroup_headroom_mib", lambda: 30 * 1024)
    monkeypatch.delenv(h3.HOST_BUDGET_ENV, raising = False)
    assert h3._host_available_gb() == pytest.approx(30 * 2**30 / _GB)
    assert h3.device_budgets("cpu")[1] == pytest.approx(30 * 2**30 / _GB)


def test_h3_image_host_reading_without_a_limit_is_unchanged(monkeypatch):
    from utils import host_memory

    _psutil_available(monkeypatch, 88 * _GB)
    monkeypatch.setattr(host_memory, "credited_cgroup_headroom_mib", lambda: None)
    assert h3._host_available_gb() == pytest.approx(88.0)


def test_h3_image_host_budget_env_still_wins(monkeypatch):
    from utils import host_memory

    monkeypatch.setattr(host_memory, "credited_cgroup_headroom_mib", lambda: 1024)
    monkeypatch.setenv(h3.HOST_BUDGET_ENV, "120")
    assert h3.device_budgets("cpu")[1] == 120.0


def test_pin_budget_never_reads_more_than_the_limit_it_was_given(monkeypatch):
    from utils import host_memory

    # A looser ancestor level (or the live host) reports more headroom than the container limit allows.
    monkeypatch.setattr(mem, "_cgroup_memory_limit_mib", lambda: 32_768)
    monkeypatch.setattr(mem, "_system_memory_mib", lambda: (524_288, 400_000))
    monkeypatch.setattr(mem, "_available_system_memory_mib", lambda: 20_000)
    monkeypatch.setattr(host_memory, "credited_cgroup_headroom_mib", lambda: 1_000_000)
    monkeypatch.setattr(mem.sys, "platform", "linux")
    assert mem._pin_budget_mib() == 32_768 - max(4096, int(32_768 * 0.15))


def test_pin_budget_without_a_limit_ignores_the_live_cgroup(monkeypatch):
    from utils import host_memory

    monkeypatch.setattr(mem, "_cgroup_memory_limit_mib", lambda: None)
    monkeypatch.setattr(mem, "_system_memory_mib", lambda: (65_536, 30_000))
    monkeypatch.setattr(mem, "_available_system_memory_mib", lambda: 30_000)
    monkeypatch.setattr(host_memory, "credited_cgroup_headroom_mib", lambda: 1_000_000)
    monkeypatch.setattr(mem.sys, "platform", "linux")
    assert mem._pin_budget_mib() == 30_000 - int(65_536 * 0.15)


def test_pin_budget_credits_mapped_cache_under_a_limit(monkeypatch):
    from utils import host_memory

    monkeypatch.setattr(mem, "_cgroup_memory_limit_mib", lambda: 51_917)
    monkeypatch.setattr(mem, "_system_memory_mib", lambda: (128_000, 90_000))
    monkeypatch.setattr(mem, "_available_system_memory_mib", lambda: 20_000)
    monkeypatch.setattr(host_memory, "credited_cgroup_headroom_mib", lambda: 36_000)
    monkeypatch.setattr(mem.sys, "platform", "linux")
    assert mem._pin_budget_mib() == 36_000 - int(51_917 * 0.15)


linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "madvise / smaps")


def _mapped_module(
    tmp_path,
    n: int = 3,
    numel: int = 1 << 20,
):
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "ckpt.safetensors"
    data = {f"w{i}": torch.full((numel,), float(i + 1)) for i in range(n)}
    save_file(data, str(path))
    module = torch.nn.Module()
    with safe_open(str(path), framework = "pt", device = "cpu") as fh:
        for name in data:
            module.register_parameter(
                name, torch.nn.Parameter(fh.get_tensor(name), requires_grad = False)
            )
    for p in module.parameters():
        float(p.sum())  # fault every page in
    return str(path), module, data


def _mapped_rss_kib(path: str) -> int:
    total, inside = 0, False
    with open("/proc/self/smaps", encoding = "utf-8", errors = "surrogateescape") as fh:
        for line in fh:
            head = line.split(None, 5)
            if head and "-" in head[0] and not head[0].endswith(":"):
                inside = len(head) >= 6 and head[5].rstrip("\n") == path
            elif inside and head and head[0] == "Rss:":
                total += int(head[1])
    return total


def _safetensors_mmaps() -> bool:
    import safetensors
    major, minor = (int(x) for x in safetensors.__version__.split(".")[:2])
    return (major, minor) >= (0, 4)


@linux_only
def test_release_unmaps_the_checkpoint_pages_a_pin_replaced(tmp_path):
    if not _safetensors_mmaps():
        pytest.skip("safetensors copies instead of mapping")
    path, module, data = _mapped_module(tmp_path)
    if _mapped_rss_kib(path) < 1024:
        pytest.skip("this safetensors build does not map tensors")
    release = pf.mapped_source_releaser()
    assert release is not None
    sources = pf._cpu_leaves(module)
    # what a pin does: the module now points at new host copies; something else still holds the views
    for p in module.parameters():
        p.data = p.data.clone()
    assert release(module, sources) is None  # queued: the madvise runs on the worker
    freed = release.finish()
    assert freed >= 3 * (4 << 20) - 3 * 2 * 4096
    assert _mapped_rss_kib(path) <= 3 * 2 * 4
    for i, src in enumerate(sources):
        assert torch.equal(src, data[f"w{i}"])  # a later read faults the same bytes back
    for i, p in enumerate(module.parameters()):
        assert torch.equal(p, data[f"w{i}"])


@linux_only
def test_release_keeps_pages_the_module_still_points_at(tmp_path):
    path, module, data = _mapped_module(tmp_path)
    before = _mapped_rss_kib(path)
    if before < 1024:
        pytest.skip("this safetensors build does not map tensors")
    release = pf.mapped_source_releaser()
    assert release is not None
    release(module, pf._cpu_leaves(module))
    assert release.finish() == 0
    assert _mapped_rss_kib(path) == before


@linux_only
def test_release_never_drops_written_private_pages(tmp_path):
    path, module, _data = _mapped_module(tmp_path)
    if _mapped_rss_kib(path) < 1024:
        pytest.skip("this safetensors build does not map tensors")
    sources = pf._cpu_leaves(module)
    sources[0].fill_(7.0)  # copy-on-write: those pages are anonymous now
    release = pf.mapped_source_releaser()
    for p in module.parameters():
        p.data = p.data.clone()
    if release is not None:
        release(module, sources)
        release.finish()
    assert bool((sources[0] == 7.0).all())


@linux_only
def test_release_skips_anonymous_sources_without_reading_smaps(monkeypatch):
    import core.inference.video_minimax_h3_te as te

    module = torch.nn.Module()
    module.register_parameter(
        "w", torch.nn.Parameter(torch.full((1 << 20,), 3.0), requires_grad = False)
    )
    sources = pf._cpu_leaves(module)
    module.w.data = module.w.data.clone()
    calls = []
    monkeypatch.setattr(te, "_clean_file_mappings", lambda *a, **k: calls.append(1) or [])
    release = pf.mapped_source_releaser()
    if release is None:
        pytest.skip("no file mappings in this process")
    release(module, sources)
    assert release.finish() == 0
    assert calls == []  # an anonymous source never pays for the smaps read
    assert bool((sources[0] == 3.0).all())


def test_release_is_off_under_the_kill_switch(monkeypatch):
    monkeypatch.setenv(pf.PIN_RELEASE_MAPPED_ENV, "0")
    assert pf.mapped_source_releaser() is None


@pytest.mark.parametrize(
    "need_gb, budget_gib, reserve_gb, expected",
    [
        (
            24.39,
            27.6,
            0.0,
            True,
        ),  # RTX 5080 container: the mapped source cannot sit beside the pins
        (
            24.39,
            140.0,
            0.0,
            False,
        ),  # large host: the kernel never needs those pages back, the load keeps its speed
        (14.79, 40.0, 0.0, False),  # the DiT on the 5080 left room for its source
        (7.32, 8.2, 0.0, True),  # a split encoder pin at the budget's edge
        (10.0, 30.0, 13.0, True),  # the reserve the caller keeps counts against the room
        (10.0, None, 0.0, True),  # unknown budget: release
    ],
)
def test_release_only_where_the_host_cannot_hold_the_mapped_source(
    monkeypatch, need_gb, budget_gib, reserve_gb, expected
):
    monkeypatch.delenv(pf.PIN_RELEASE_MAPPED_ENV, raising = False)
    budget = None if budget_gib is None else int(budget_gib * 1024)
    assert (
        pf.pin_release_mapped_needed(int(need_gb * 1e9), budget, int(reserve_gb * 1e9)) is expected
    )


def test_release_can_be_forced_on_a_large_host(monkeypatch):
    monkeypatch.setenv(pf.PIN_RELEASE_MAPPED_ENV, "1")
    assert pf.pin_release_mapped_needed(int(1e9), 1 << 20) is True


def _smaps_entry(lo: int, hi: int, perms: str, path: str, anon_kb: int, swap_kb: int) -> str:
    return (
        f"{lo:x}-{hi:x} {perms} 00000000 08:01 1234 {path}\n"
        "Size: 8 kB\nRss: 8 kB\n"
        f"Anonymous: {anon_kb} kB\nLazyFree: 0 kB\nAnonHugePages: 0 kB\n"
        f"Swap: {swap_kb} kB\nSwapPss: {swap_kb} kB\nLocked: 0 kB\n"
        "VmFlags: rd mr mw me\n"
    )


def test_clean_mappings_exclude_written_pages_even_when_swapped_out(tmp_path):
    import core.inference.video_minimax_h3_te as te

    smaps = tmp_path / "smaps"
    smaps.write_text(
        _smaps_entry(0x1000, 0x3000, "rw-p", "/m/clean.safetensors", 0, 0)
        # a copy-on-write edit that was swapped out: Anonymous reads 0, the edit lives only in swap
        + _smaps_entry(0x4000, 0x6000, "rw-p", "/m/edited_swapped.safetensors", 0, 8)
        + _smaps_entry(0x7000, 0x9000, "rw-p", "/m/edited.safetensors", 4, 0)
        # mprotect'ed read-only after an edit: still private anonymous pages
        + _smaps_entry(0xA000, 0xC000, "r--p", "/m/edited_ro.safetensors", 4, 0)
        + _smaps_entry(0xD000, 0xF000, "r--p", "/m/ro.safetensors", 0, 0)
        + _smaps_entry(0x10000, 0x12000, "r--s", "/m/shared_ro.bin", 0, 0)
        + _smaps_entry(0x13000, 0x15000, "rw-s", "/m/shared_rw.bin", 0, 0)
    )
    names = [m[3] for m in te._clean_file_mappings(str(smaps))]
    assert names == ["/m/clean.safetensors", "/m/ro.safetensors", "/m/shared_ro.bin"]


@linux_only
def test_no_release_outlives_the_load_so_later_writes_survive(tmp_path):
    """A LoRA merge or in-place edit after the load writes copy-on-write pages; no queued madvise may reach them."""
    path, module, data = _mapped_module(tmp_path)
    if _mapped_rss_kib(path) < 1024:
        pytest.skip("this safetensors build does not map tensors")
    release = pf.mapped_source_releaser()
    assert release is not None
    sources = pf._cpu_leaves(module)
    for p in module.parameters():
        p.data = p.data.clone()
    release(module, sources)
    release.finish()
    assert release._pool is None and not release._futures
    sources[0].fill_(5.0)  # written after the release: anonymous now
    import time

    time.sleep(0.2)
    assert bool((sources[0] == 5.0).all())
    # a second release over the same, now written, mapping leaves the edit alone
    again = pf.mapped_source_releaser()
    again(module, sources)
    again.finish()
    assert bool((sources[0] == 5.0).all())
    # a dtype or device conversion of a released source reads the file's bytes back
    assert torch.equal(sources[1].to(torch.float16).float(), data["w1"])
