# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3: the streamed conditioner's file ranges are read into the page cache after the denoiser pin. CPU only."""

from __future__ import annotations

import mmap
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import core.inference.video_minimax_h3_te as te

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "reads /proc/self/maps"
)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (te.H3_TE_PREFETCH_ENV, te.H3_TE_RESIDENT_ENV):
        monkeypatch.delenv(name, raising = False)


@pytest.fixture
def mapped(tmp_path):
    """Three float32 tensors on a read-only file mapping, like safetensors' mmap'd host copies."""
    path = tmp_path / "w.bin"
    data = torch.arange(3 * 4096, dtype = torch.float32)
    path.write_bytes(data.numpy().tobytes())
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access = mmap.ACCESS_COPY)
    flat = torch.frombuffer(mm, dtype = torch.float32)
    tensors = [flat[i * 4096 : (i + 1) * 4096] for i in range(3)]
    yield str(path), tensors
    del flat, tensors
    fh.close()


def test_file_ranges_resolve_and_merge(mapped):
    assert Path(te.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])
    path, tensors = mapped
    ranges = te._host_file_ranges(tensors, te._file_mappings())
    assert ranges == [(path, 0, 3 * 4096 * 4)]  # adjacent, so one range
    ranges = te._host_file_ranges([tensors[2], tensors[0]], te._file_mappings())
    assert ranges == [(path, 2 * 16384, 16384), (path, 0, 16384)]  # copy order kept, not file order


def test_anonymous_tensors_have_no_range():
    assert te._host_file_ranges([torch.zeros(1024)], te._file_mappings()) == []


def test_reads_after_the_pinner_and_stops_on_budget(mapped, monkeypatch):
    path, _ = mapped
    events = []
    gate = threading.Event()

    class Pinner:
        def join(self, timeout = None):
            events.append("join")
            gate.wait(5)
            events.append("pinned")
            return True

    import os

    def preadv(fd, bufs, pos):
        events.append(("read", pos))
        return os.pread(fd, len(bufs[0]), pos).__len__()

    monkeypatch.setattr(os, "preadv", preadv)
    monkeypatch.setattr(te, "_TE_PREFETCH_CHUNK", 8192)
    p = te._TEPrefetch([(path, 0, 49152)], after = Pinner(), budget = 3 * 8192).start()
    threading.Event().wait(0.2)
    assert events == ["join"]  # nothing read while the slab fill runs
    gate.set()
    p._thread.join(5)
    assert events[1] == "pinned"
    assert [e[1] for e in events[2:]] == [0, 0, 8192, 8192, 16384, 16384]  # each chunk read twice
    assert p.read == 3 * 8192


def test_reads_everything_without_budget(mapped):
    path, _ = mapped
    p = te._TEPrefetch([(path, 0, 49152)]).start()
    p._thread.join(5)
    assert p.read == 49152


def test_stop_ends_it_before_the_pinner_finishes(mapped):
    path, _ = mapped
    gate = threading.Event()
    p = te._TEPrefetch([(path, 0, 49152)], after = SimpleNamespace(join = lambda: gate.wait(5))).start()
    p._stop.set()
    gate.set()
    p.stop()
    assert p.read == 0 and not p._thread.is_alive()


def _text_encoder(tensors):
    group = SimpleNamespace(modules = [], parameters = tensors, buffers = [], cpu_param_dict = {})
    model = torch.nn.Module()
    return SimpleNamespace(model = model), [group]


@pytest.mark.parametrize("env", [(te.H3_TE_PREFETCH_ENV, "0"), (te.H3_TE_RESIDENT_ENV, "0")])
def test_kill_switches_start_nothing(mapped, monkeypatch, env):
    _, tensors = mapped
    enc, groups = _text_encoder(tensors)
    monkeypatch.setattr(
        te,
        "_streamed_host_tensors",
        lambda target, groups_ = None: [(groups[0], t, t) for t in tensors],
    )
    monkeypatch.setenv(*env)
    assert te.start_h3_te_prefetch(enc) is None
    assert getattr(enc.model, te._TE_PREFETCH_ATTR, None) is None


def test_starts_by_default_and_the_resident_copy_stops_it(mapped, monkeypatch):
    path, tensors = mapped
    enc, groups = _text_encoder(tensors)
    entries = [(groups[0], t, t) for t in tensors]
    monkeypatch.setattr(te, "_streamed_host_tensors", lambda target, groups_ = None: list(entries))
    import core.inference.diffusion_small_host as sh

    monkeypatch.setattr(sh, "host_ram_mib", lambda: (53 * 1024, 40 * 1024))
    monkeypatch.setattr(te, "_H3_TE_RESIDENT_MIN_MIB", 0)
    gate = threading.Event()
    p = te.start_h3_te_prefetch(enc, after = SimpleNamespace(join = lambda: gate.wait(5)))
    assert p is not None and getattr(enc.model, te._TE_PREFETCH_ATTR) is p
    assert p.ranges == [(path, 0, 49152)]
    te.keep_h3_te_resident(enc, groups = groups, host_ram = (53 * 1024, 40 * 1024, None))
    gate.set()
    p._thread.join(5)
    assert getattr(enc.model, te._TE_PREFETCH_ATTR, None) is None
    assert p.read == 0  # stopped while still waiting on the pinner


def test_no_room_starts_nothing(mapped, monkeypatch):
    _, tensors = mapped
    enc, groups = _text_encoder(tensors)
    monkeypatch.setattr(
        te,
        "_streamed_host_tensors",
        lambda target, groups_ = None: [(groups[0], t, t) for t in tensors],
    )
    import core.inference.diffusion_small_host as sh

    monkeypatch.setattr(
        sh, "host_ram_mib", lambda: (53 * 1024, sh.encoder_resident_keep_mib(53 * 1024) + 10)
    )
    assert te.start_h3_te_prefetch(enc) is None


def test_load_starts_it_after_placement_before_the_races():
    src = (Path(te.__file__).parent / "video.py").read_text()
    start = src.index("start_h3_te_prefetch(")
    assert src.rfind('if te_streamed == "stream_lazy":', 0, start) > src.rfind(
        "pin_deferred_block_groups(", 0, start
    )
    assert "after = block_pinner" in src[start : start + 200]
    assert (
        start
        < src.index("# Speed layer applied here after offload")
        < src.index("keep_h3_te_resident(getattr(pipe")
    )


def _smaps_rss_kib(path):
    rss, inside = 0, False
    for line in open("/proc/self/smaps"):
        head = line.split()
        if head and "-" in head[0] and len(head) >= 5 and ":" not in head[0]:
            inside = line.rstrip().endswith(path)
        elif inside and line.startswith("Rss:"):
            rss += int(head[1])
    return rss


@pytest.fixture
def ro_mapped(tmp_path):
    import warnings

    path = tmp_path / "ro.bin"
    data = torch.arange(64 * 4096, dtype = torch.float32)  # 1 MiB, page aligned
    path.write_bytes(data.numpy().tobytes())
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access = mmap.ACCESS_READ)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # read-only buffer
        flat = torch.frombuffer(mm, dtype = torch.float32)
    yield str(path), flat, data
    del flat
    fh.close()


def test_release_drops_the_mapped_pages_and_keeps_the_data(ro_mapped):
    path, flat, data = ro_mapped
    assert torch.equal(flat.clone(), data)  # faults every page in
    assert _smaps_rss_kib(path) >= 1024
    release = te._mapped_page_release(te._clean_file_mappings())
    assert release is not None
    release(flat)
    assert _smaps_rss_kib(path) == 0
    assert torch.equal(flat.clone(), data)  # re-faulted from the page cache


def test_release_never_touches_anonymous_or_writable_memory(mapped):
    _, tensors = mapped  # ACCESS_COPY: a private writable mapping
    tensors[0].fill_(7.0)  # a private copy-on-write change MADV_DONTNEED would discard
    anon = torch.full((1 << 18,), 3.0)
    release = te._mapped_page_release(te._clean_file_mappings())
    release(tensors[0])
    release(anon)
    assert bool((tensors[0] == 7.0).all()) and bool((anon == 3.0).all())


@pytest.mark.parametrize("started", [True, False])
def test_resident_copy_releases_mapped_pages_only_after_a_read_ahead(mapped, monkeypatch, started):
    _, tensors = mapped
    enc, groups = _text_encoder(tensors)
    entries = [(groups[0], t, t) for t in tensors]
    monkeypatch.setattr(te, "_streamed_host_tensors", lambda target, groups_ = None: list(entries))
    seen = {}

    def fake_copy(
        chosen,
        undo = None,
        release_mapped = False,
    ):
        seen["release"] = release_mapped
        return 0

    monkeypatch.setattr(te, "_copy_host_tensors_", fake_copy)
    if started:
        setattr(enc.model, te._TE_PREFETCH_ATTR, SimpleNamespace(stop = lambda: None))
    te.keep_h3_te_resident(enc, groups = groups, host_ram = (53 * 1024, 40 * 1024, None))
    assert seen["release"] is started


def test_release_covers_an_unwritten_private_mapping_like_safetensors(tmp_path):
    path = tmp_path / "st.bin"
    data = torch.arange(64 * 4096, dtype = torch.float32)
    path.write_bytes(data.numpy().tobytes())
    flat = torch.from_file(str(path), shared = False, size = data.numel(), dtype = torch.float32)  # rw-p
    assert torch.equal(flat.clone(), data)
    assert any(m[3] == str(path) for m in te._clean_file_mappings())
    te._mapped_page_release(te._clean_file_mappings())(flat)
    assert _smaps_rss_kib(str(path)) == 0
    assert torch.equal(flat.clone(), data)
    flat[0] = -1.0  # now it holds a private page: no longer clean, never released
    assert not any(m[3] == str(path) for m in te._clean_file_mappings())
