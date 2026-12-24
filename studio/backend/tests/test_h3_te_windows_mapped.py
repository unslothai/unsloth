# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows: the streamed MiniMax-H3 conditioner stays on its file when free RAM can hold it, and the file is read ahead.
Host readings are those of a 128 GB PC. On Windows the read-ahead tests make the real system call."""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.inference.diffusion_small_host as sh  # noqa: E402
import core.inference.video_minimax_h3_te as te  # noqa: E402
from test_video_h3_te_resident import SPECS, _fake_encoder, _mmap_tensors  # noqa: E402

TOTAL, AVAILABLE, COMMIT = 130_750, 88_032, 36_934
WINDOWS = sys.platform == "win32"


@pytest.fixture(autouse = True)
def _pc(monkeypatch):
    for name in (
        te.H3_TE_RESIDENT_ENV,
        te.H3_TE_PREFETCH_ENV,
        "UNSLOTH_H3_TE_WINDOWS_MAPPED",
        sh.HOST_RAM_LIMIT_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(te, "_H3_TE_RESIDENT_MIN_MIB", 1)
    monkeypatch.setattr(sh, "host_ram_mib", lambda: (TOTAL, AVAILABLE))
    monkeypatch.setattr(sh, "host_commit_mib", lambda: COMMIT)


@pytest.fixture
def encoder(tmp_path, monkeypatch):
    model, groups = _fake_encoder(_mmap_tensors(tmp_path, SPECS)[1])
    monkeypatch.setattr("core.inference.diffusion_memory._offload_groups", lambda _m: groups)
    return model, groups


def _hosts(groups):
    return [next(iter(g.cpu_param_dict.values())).data_ptr() for g in groups]


def test_neither_the_load_nor_a_clip_copies_what_free_ram_holds(encoder):
    model, groups = encoder
    before = _hosts(groups)
    assert te.keep_h3_te_resident(model) == 0
    assert te.top_up_h3_te_resident(model) == 0  # what H3Residency.fit calls before a clip
    assert _hosts(groups) == before


@pytest.mark.parametrize("case", ["linux", "short RAM", "switch"])
def test_every_other_host_copies_as_before(encoder, monkeypatch, case):
    model, groups = encoder
    available = sh.encoder_resident_keep_mib(TOTAL) + 2 if case == "short RAM" else AVAILABLE
    commit = None if case == "linux" else COMMIT
    if case == "switch":
        monkeypatch.setenv("UNSLOTH_H3_TE_WINDOWS_MAPPED", "0")
    before = _hosts(groups)
    copied = te.keep_h3_te_resident(model, host_ram = (TOTAL, available, commit))
    assert copied == (2 if case == "short RAM" else 3)
    assert sum(a != b for a, b in zip(before, _hosts(groups))) == copied


def test_a_share_copied_at_the_load_is_still_topped_up(encoder):
    model, groups = encoder
    short = sh.encoder_resident_keep_mib(TOTAL) + 2
    assert te.keep_h3_te_resident(model, host_ram = (TOTAL, short, COMMIT)) == 2
    before = _hosts(groups)
    assert te.top_up_h3_te_resident(model) == 1
    assert sum(a != b for a, b in zip(before, _hosts(groups))) == 1


def test_the_weights_read_from_the_file_are_the_same(tmp_path, monkeypatch):
    pytest.importorskip("diffusers")
    from diffusers.hooks import apply_group_offloading
    from safetensors.torch import load_file, save_file

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.Linear(1024, 512))
    path = tmp_path / "m.safetensors"
    save_file(model.state_dict(), str(path))
    model.load_state_dict(load_file(str(path)), assign = True)
    x = torch.randn(3, 512)
    ref = model(x)
    cpu = torch.device("cpu")
    apply_group_offloading(model, onload_device = cpu, offload_device = cpu, offload_type = "leaf_level")
    before = [p.data_ptr() for p in model.parameters()]
    assert te.keep_h3_te_resident(SimpleNamespace(model = model)) == 0
    assert [p.data_ptr() for p in model.parameters()] == before
    assert torch.equal(model(x), ref)


class _Kernel32:
    """Records what PrefetchVirtualMemory is asked for; on Windows it asks the system too."""

    def __init__(self, ok = 1):
        self.spans = []
        real = ctypes.WinDLL("kernel32", use_last_error = True) if WINDOWS else None

        def prefetch(process, count, ranges, flags):
            entry = ranges._obj
            self.spans.append((entry.address, entry.nbytes))
            if real is None or not ok:
                return ok
            call = real.PrefetchVirtualMemory
            call.argtypes = prefetch.argtypes
            return call(process, count, ranges, flags)

        def current_process():
            return ctypes.c_void_p(-1).value

        self.PrefetchVirtualMemory = prefetch
        self.GetCurrentProcess = current_process


@pytest.fixture
def kernel32(monkeypatch):
    fake = _Kernel32()
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: fake, raising = False)
    if not WINDOWS:
        monkeypatch.setattr(ctypes, "get_last_error", lambda: 87, raising = False)
    return fake


def _logger(lines):
    say = lambda m, *a: lines.append(m % a)  # noqa: E731
    return SimpleNamespace(info = say, warning = say)


def test_the_file_is_read_ahead_after_the_pins_and_the_load_lets_it_finish(
    encoder, monkeypatch, kernel32
):
    model, groups = encoder
    monkeypatch.setattr(te, "_TE_PREFETCH_CHUNK", 1 << 20)
    pinned, lines = threading.Event(), []
    reader = te.start_h3_te_prefetch(
        model, after = SimpleNamespace(join = lambda: pinned.wait(10)), logger = _logger(lines)
    )
    assert te.keep_h3_te_resident(model) == 0
    assert kernel32.spans == []
    pinned.set()
    reader._thread.join(10)
    assert sorted(kernel32.spans) == sorted((ptr, 1 << 20) for ptr in _hosts(groups))
    assert reader.read == 3 << 20 and reader.hold is None
    assert "3 MiB of the conditioner read ahead" in lines[-1]


def test_an_unload_ends_the_reading_and_lets_go_of_the_file(encoder, monkeypatch, kernel32):
    model, _groups = encoder
    pinned = threading.Event()
    reader = te.start_h3_te_prefetch(model, after = SimpleNamespace(join = lambda: pinned.wait(10)))
    model.model = None
    gc.collect()
    assert reader._stop.is_set()
    pinned.set()
    reader._thread.join(10)
    assert kernel32.spans == [] and reader.hold is None


def test_the_reading_ends_when_the_load_copies_after_all(encoder, kernel32):
    model, _groups = encoder
    pinned = threading.Event()
    reader = te.start_h3_te_prefetch(model, after = SimpleNamespace(join = pinned.wait))
    threading.Timer(0.2, pinned.set).start()
    short = sh.encoder_resident_keep_mib(TOTAL) + 2
    assert te.keep_h3_te_resident(model, host_ram = (TOTAL, short, COMMIT)) == 2
    assert not reader._thread.is_alive() and kernel32.spans == []


def test_a_refused_call_only_warns(encoder, monkeypatch):
    fake, lines = _Kernel32(ok = 0), []
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: fake, raising = False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 87, raising = False)
    te.start_h3_te_prefetch(encoder[0], logger = _logger(lines))._thread.join(10)
    assert len(fake.spans) == 1
    assert any("PrefetchVirtualMemory: Windows error 87" in line for line in lines)


def test_no_windows_reading_where_the_copy_reads_the_file(encoder, monkeypatch, kernel32):
    monkeypatch.setenv("UNSLOTH_H3_TE_WINDOWS_MAPPED", "0")
    reader = te.start_h3_te_prefetch(encoder[0])
    if reader is not None:  # Linux: the same file through /proc/self/maps
        reader._thread.join(10)
        assert all(path for path, _at, _n in reader.ranges)
    assert kernel32.spans == []
