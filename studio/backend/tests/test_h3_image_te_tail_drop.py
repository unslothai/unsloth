# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""H3-Image per-prompt mapped encoder: layers past the cacheable head hand their file pages back after use."""

from __future__ import annotations

import mmap
import os
import sys
import types

import pytest
import torch

import core.inference.diffusion_minimax_h3_image as h3i

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "posix_fadvise / smaps: Linux only"
)

LAYERS = 6
TAIL_DROP_ENV = "UNSLOTH_H3_IMAGE_TE_TAIL_DROP"
# literals, so the behaviour tests run (and fail) on a tree without the drop
MARGIN_GB = getattr(h3i, "TE_PAGE_KEEP_MARGIN_GB", 2.0)
ROWS = (
    4096  # 4096 x 1024 bf16 = 8 MiB per layer: whole large folios (up to 2 MiB) inside every tensor
)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(TAIL_DROP_ENV, raising = False)


class _Layer(torch.nn.Module):
    def forward(self, x):
        return x + self.w.float().sum()


def _mapped_encoder(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    tmp_path.mkdir(parents = True, exist_ok = True)
    path = tmp_path / "te.safetensors"
    save_file(
        {f"layers.{i}.w": torch.randn(ROWS, 1024).to(torch.bfloat16) for i in range(LAYERS)},
        str(path),
    )
    # a downloaded checkpoint is clean: dirty or writeback pages are never dropped
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    layers = torch.nn.ModuleList(_Layer() for _ in range(LAYERS))
    with safe_open(str(path), framework = "pt", device = "cpu") as fh:
        for i, layer in enumerate(layers):
            layer.register_buffer("w", fh.get_tensor(f"layers.{i}.w"))
    language_model = torch.nn.Module()
    language_model.layers = layers
    model = torch.nn.Module()
    model.language_model = language_model
    encoder = torch.nn.Module()
    encoder.model = model
    assert (
        h3i.file_mapped_bytes(encoder)[0] == LAYERS * ROWS * 1024 * 2
    )  # the real tier: every layer is file pages
    return encoder, str(path)


def _plan(keep_layers: int, *, te_mapped: bool = True):
    layer = ROWS * 1024 * 2
    need = 30.0
    return types.SimpleNamespace(
        placement = h3i.PLACE_STREAM,
        parked = False,
        vae_parked = False,
        te_resident_layers = 0,
        te_mapped = te_mapped,
        te_kept_on_host = False,
        host_gb = need + MARGIN_GB + (keep_layers * layer + layer // 2) / 1e9,
        host_need_gb = need,
    )


def _record(monkeypatch):
    calls = []
    real = os.posix_fadvise

    def spy(fd, offset, length, advice):
        calls.append((os.readlink(f"/proc/self/fd/{fd}"), offset, length, advice))
        return real(fd, offset, length, advice)

    monkeypatch.setattr(os, "posix_fadvise", spy)
    return calls


def _place(
    encoder,
    plan,
    per_prompt = True,
):
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [])
    h3i._place_text_encoder(pipe, encoder, plan, "cpu", per_prompt = per_prompt)
    return pipe


def _run(encoder):
    x = torch.zeros(4)
    for layer in encoder.model.language_model.layers:
        x = layer(x)
    return x


def _merge(spans):
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _file_ranges(path):
    """(offset, length) of each layer's tensor in the file, from the safetensors header."""
    import json
    import struct

    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    base = 8 + n
    return {
        int(k.split(".")[1]): (
            base + v["data_offsets"][0],
            v["data_offsets"][1] - v["data_offsets"][0],
        )
        for k, v in header.items()
        if k != "__metadata__"
    }


def test_keep_bytes_follow_the_mapped_plan():
    # the Dec 17 Vast RTX 3060 load: 12.4 GB card, 44.36 GB host, int8 DiT + int8 encoder, mapped tier
    plan = h3i.plan_placement(
        vram_gb = 12.37, host_gb = 44.36, dit_gb = 21.9, te_gb = 27.2, inflight = 2, te_mapped = True
    )
    assert plan.te_mapped and not plan.te_kept_on_host
    keep = h3i.te_page_keep_bytes(plan)
    expected = (plan.host_gb - plan.host_need_gb - h3i.TE_PAGE_KEEP_MARGIN_GB) * 1e9
    assert keep == int(expected)
    # most of the ~24 GB of int8 layers can stay cached; today none does
    assert 12e9 < keep < 24e9
    kept = h3i.plan_placement(
        vram_gb = 12.37, host_gb = 64.0, dit_gb = 21.9, te_gb = 27.2, inflight = 2, te_mapped = True
    )
    assert kept.te_kept_on_host and h3i.te_page_keep_bytes(kept) is None


def test_tail_layers_advise_their_own_file_pages_and_keep_values(tmp_path, monkeypatch):
    encoder, path = _mapped_encoder(tmp_path)
    reference = _run(encoder)
    calls = _record(monkeypatch)
    _place(encoder, _plan(keep_layers = 3))
    out = _run(encoder)
    assert torch.equal(out, reference)
    assert calls and all(c[0] == os.path.realpath(path) for c in calls)
    assert all(c[3] == os.POSIX_FADV_DONTNEED for c in calls)
    ranges = _file_ranges(path)
    page = mmap.PAGESIZE
    advised = _merge([(c[1], c[1] + c[2]) for c in calls])
    expected = []
    for i in range(3, LAYERS):
        off, length = ranges[i]
        # every page the tensor touches (the mapping starts at file offset 0)
        lo = off // page * page
        hi = -(-(off + length) // page) * page
        expected.append((lo, hi))
    # exactly the tail layers' pages: nothing of the kept head past the one page layer 3 shares with layer 2
    assert advised == _merge(expected)
    # values survive the drop: the next pass faults the pages back in from the file
    assert torch.equal(_run(encoder), reference)


def _cached_fraction(path, offset, length):
    """Share of the whole pages inside [offset, offset + length) that sit in the page cache (mincore faults nothing)."""
    import ctypes

    from core.inference.diffusion_fast_load import _mincore

    page = mmap.PAGESIZE
    lo = -(-offset // page) * page
    hi = (offset + length) // page * page
    with open(path, "rb") as fh:
        mapped = mmap.mmap(fh.fileno(), 0, access = mmap.ACCESS_COPY)
    try:
        anchor = ctypes.c_char.from_buffer(mapped, lo)
        try:
            vector = (ctypes.c_ubyte * ((hi - lo) // page))()
            if _mincore()(ctypes.addressof(anchor), ctypes.c_size_t(hi - lo), vector) != 0:
                pytest.skip("mincore(2) is not callable here, so page residency cannot be read")
            bits = [b & 1 for b in vector]
        finally:
            del anchor
    finally:
        mapped.close()
    return sum(bits) / max(1, len(bits))


def test_tail_pages_leave_the_page_cache_head_stays(tmp_path):
    control, _ = _mapped_encoder(tmp_path / "control")
    del control
    control_path = str(tmp_path / "control" / "te.safetensors")
    with open(control_path, "rb") as fh:
        fh.read()
    size = os.path.getsize(control_path)
    if _cached_fraction(control_path, 0, size) < 1.0:
        pytest.skip(
            "tmp_path filesystem (e.g. tmpfs quirks, FUSE) does not keep a read file in the page cache"
        )
    fd = os.open(control_path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    if _cached_fraction(control_path, 0, size) > 0.0:
        pytest.skip("tmp_path filesystem ignores POSIX_FADV_DONTNEED, so no drop can be observed")
    encoder, path = _mapped_encoder(tmp_path)
    with open(path, "rb") as fh:
        fh.read()  # every page cached, as after a prompt
    ranges = _file_ranges(path)
    _place(encoder, _plan(keep_layers = 3))
    _run(encoder)
    for i in range(3):
        assert _cached_fraction(path, *ranges[i]) == 1.0
    # a large folio across a kept neighbour's boundary may stay; the bulk of every tail layer goes
    for i in range(3, LAYERS):
        assert _cached_fraction(path, *ranges[i]) < 0.3


def test_kill_switch_kept_tier_and_a_fitting_encoder_leave_pages_alone(tmp_path, monkeypatch):
    encoder, _path = _mapped_encoder(tmp_path)
    calls = _record(monkeypatch)
    monkeypatch.setenv(TAIL_DROP_ENV, "0")
    _place(encoder, _plan(keep_layers = 1))
    _run(encoder)
    monkeypatch.delenv(TAIL_DROP_ENV)
    encoder, _path = _mapped_encoder(tmp_path / "kept")
    _place(encoder, _plan(keep_layers = 1, te_mapped = False))
    _run(encoder)
    encoder, _path = _mapped_encoder(tmp_path / "fits")
    _place(encoder, _plan(keep_layers = LAYERS))
    _run(encoder)
    encoder, _path = _mapped_encoder(tmp_path / "pinned")
    _place(encoder, _plan(keep_layers = 1), per_prompt = False)
    _run(encoder)
    assert calls == []
