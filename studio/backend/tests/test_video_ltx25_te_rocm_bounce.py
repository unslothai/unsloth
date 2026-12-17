# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On ROCm the LTX-2.5 encoder worker reads file-mapped host weights into a small anonymous buffer before each copy to
the card: a copy straight from file-backed pages stalls under host memory pressure (RX 9060 XT, 15 GiB host: the worker
hung or died with SIGSEGV). Copies stay bit-identical; anonymous, pinned and CUDA sources keep the plain copy, and so
does a host that holds the encoder above the floor; ``UNSLOTH_LTX25_TE_ROCM_BOUNCE=0`` turns it off, ``=1`` forces it. The card is modelled by the CPU (the routing is what is under test)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from core.inference import video_ltx25_te_worker as worker


@pytest.fixture
def mapped(tmp_path):
    """A float32 / bf16 / int8 tensor each, views of a read-only file mapping (as the shared-mapping loader leaves them)."""
    gen = torch.Generator().manual_seed(0)
    tensors = {
        "f32": torch.randn(37, 129, generator = gen),
        "bf16": torch.randn(300, 77, generator = gen).to(torch.bfloat16),
        "i8": torch.randint(-128, 127, (1001,), generator = gen, dtype = torch.int8),
    }
    blob = b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in tensors.values())
    path = tmp_path / "weights.bin"
    path.write_bytes(blob)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch: a read-only numpy array; nothing here writes it
        base = torch.from_numpy(np.memmap(path, dtype = np.uint8, mode = "r"))
    views, offset = {}, 0
    for name, t in tensors.items():
        n = t.numel() * t.element_size()
        views[name] = base[offset : offset + n].view(t.dtype).view(t.shape)
        offset += n
    return tensors, views


def _rocm(monkeypatch, on = True):
    # What ``_run_encode`` decides per encode (a ROCm card on a short host).
    monkeypatch.setitem(worker._BOUNCE, "on", on)
    # A small buffer, so every tensor crosses several chunks.
    monkeypatch.setattr(worker, "_BOUNCE_BYTES", 1000)


def _module(views):
    m = torch.nn.Module()
    for name, t in views.items():
        m.register_buffer(name, t)
    return m


def test_mapped_weights_go_through_the_buffer_bit_exact(monkeypatch, mapped):
    _rocm(monkeypatch)
    plain, views = mapped
    module = _module(views)
    worker._BOUNCED["bytes"] = 0
    onload = worker._Onload("cpu")
    onload.add([module])
    total = sum(t.numel() * t.element_size() for t in plain.values())
    assert worker._BOUNCED["bytes"] == total
    for name, t in plain.items():
        moved = getattr(module, name)
        assert moved.data_ptr() != views[name].data_ptr()
        assert moved.dtype == t.dtype and moved.shape == t.shape and moved.is_contiguous()
        assert torch.equal(moved.view(torch.uint8), t.view(torch.uint8))
    onload.restore()
    assert all(getattr(module, n) is views[n] for n in views)


def test_anonymous_and_non_rocm_sources_keep_the_plain_copy(monkeypatch, mapped):
    _, views = mapped
    seen = []
    real = worker._to_device
    monkeypatch.setattr(worker, "_to_device", lambda t, d: seen.append(t) or real(t, d))
    # Anonymous memory on ROCm: no buffer.
    _rocm(monkeypatch)
    worker._BOUNCED["bytes"] = 0
    owned = {n: t.clone() for n, t in views.items()}
    worker._Onload("cpu").add([_module(owned)])
    assert worker._BOUNCED["bytes"] == 0 and len(seen) == len(owned)
    # Mapped memory when the encode decided against the buffer (CUDA, a roomy host, the kill switch).
    _rocm(monkeypatch, on = False)
    seen.clear()
    worker._Onload("cpu").add([_module(views)])
    assert worker._BOUNCED["bytes"] == 0 and len(seen) == len(views)


def test_wanted_only_on_rocm_cuda_devices_and_the_kill_switch(monkeypatch):
    import core.inference.rocm_bf16 as rocm_bf16

    monkeypatch.delenv(worker.ROCM_BOUNCE_ENV, raising = False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: True)
    assert worker._rocm_bounce_wanted("cuda") is True
    assert worker._rocm_bounce_wanted("cuda:1") is True
    assert worker._rocm_bounce_wanted("cpu") is False
    monkeypatch.setenv(worker.ROCM_BOUNCE_ENV, "0")
    assert worker._rocm_bounce_wanted("cuda") is False
    monkeypatch.delenv(worker.ROCM_BOUNCE_ENV)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: False)
    assert worker._rocm_bounce_wanted("cuda") is False


def test_file_backed_spans_read_proc_maps(tmp_path):
    maps = tmp_path / "maps"
    maps.write_text(
        "7f0000000000-7f0000100000 r--s 00000000 103:02 4242 /data/blob\n"
        "7f0000100000-7f0000200000 rw-p 00000000 00:00 0 \n"
        "7f0000300000-7f0000400000 r--p 00001000 103:02 77 /usr/lib/libx.so\n"
        "7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]\n"
    )
    spans = worker._file_backed_spans(str(maps))
    assert spans == [(0x7F0000000000, 0x7F0000100000), (0x7F0000300000, 0x7F0000400000)]
    assert worker._in_spans(spans, 0x7F0000000010)
    assert not worker._in_spans(spans, 0x7F0000100010)
    assert not worker._in_spans(spans, 0x7F0000400000)
    assert worker._file_backed_spans(str(tmp_path / "missing")) == []


def test_short_hosts_only_and_the_env_override(monkeypatch):
    model = torch.nn.Linear(64, 64)
    need = sum(p.numel() * p.element_size() for p in model.parameters())
    # Shared-mapped weights are not "owned" (``_owned_tensors`` skips them), but the onload still copies them.
    monkeypatch.setattr(worker, "_owned_tensors", lambda model: [])
    reserve = 1 << 20
    headroom = {"available": 0}
    monkeypatch.setattr(
        worker, "_host_headroom", lambda floor_only: (headroom["available"], reserve)
    )
    monkeypatch.delenv(worker.ROCM_BOUNCE_ENV, raising = False)
    monkeypatch.setattr(worker, "_rocm_bounce_wanted", lambda device: True)
    # Room for the encoder once above the floor is not enough: MemAvailable counts its own cached file pages
    # (RX 9060 XT after a CPU encode: the direct copy stalled again).
    headroom["available"] = reserve + need * 3 // 2
    assert worker._bounce_for_encode(model, "cuda") is True
    # Room for it twice: the direct copy (R9700, 121 GB host).
    headroom["available"] = reserve + need * 2
    assert worker._bounce_for_encode(model, "cuda") is False
    monkeypatch.setenv(worker.ROCM_BOUNCE_ENV, "1")
    assert worker._bounce_for_encode(model, "cuda") is True
    monkeypatch.setattr(worker, "_rocm_bounce_wanted", lambda device: False)
    assert worker._bounce_for_encode(model, "cuda") is False
