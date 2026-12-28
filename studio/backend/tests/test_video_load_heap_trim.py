# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A video load gives the heap it freed back to the OS, as an image load does since #16934."""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
import types

import core.inference.diffusion_memory as dm
import core.inference.video as video_mod
import core.inference.video_minimax_h3_te as te
import pytest
import torch
from core.inference.video import VideoBackend
from test_video_backend import _load_gguf, _load_h3_modular, fake_runtime  # noqa: F401


linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "a video load trims on Linux only"
)


@pytest.fixture
def events(monkeypatch):
    seen = []
    monkeypatch.delenv(dm.LOAD_HEAP_TRIM_ENV, raising = False)
    monkeypatch.setattr(dm, "_resolve_host_memory_reclaimer", lambda: lambda: seen.append("trim"))
    for name in ("start_background_pins", "finish_background_pins"):
        real = getattr(video_mod, name)

        def spy(
            *args,
            _name = name,
            _real = real,
            **kwargs,
        ):
            seen.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(video_mod, name, spy)
    return seen


class _Pinner:
    def __init__(
        self,
        *,
        pinned = 1 << 30,
        alive = False,
    ):
        self.pinned, self.alive, self.late = pinned, alive, False

    def start(self):
        pass

    def join(self, _timeout = None):
        return not self.alive


@linux_only
def test_a_load_trims_before_its_background_pins_read_the_free_ram(fake_runtime, events, tmp_path):
    _load_gguf(VideoBackend(), tmp_path)
    assert events.count("trim") == 1
    assert events.index("trim") < events.index("start_background_pins")


@linux_only
def test_a_minimax_h3_load_trims_at_its_end(fake_runtime, events):
    _load_h3_modular(VideoBackend())
    assert events[-1:] == ["trim"]


@linux_only
def test_the_first_clip_trims_what_the_background_pins_freed(fake_runtime, events, tmp_path):
    backend = VideoBackend()
    _load_gguf(backend, tmp_path)
    setattr(backend._state.pipe, dm._PENDING_PINS_ATTR, [_Pinner()])
    clip = dict(prompt = "x", width = 768, height = 512, num_frames = 9, steps = 2)
    events.clear()
    backend.generate(**clip)
    assert events[:2] == ["finish_background_pins", "trim"]
    events.clear()
    backend.generate(**clip)
    assert "trim" not in events


@linux_only
def test_one_trim_per_finished_set_of_pins(events):
    first, late = _Pinner(), _Pinner(alive = True)
    pipe = types.SimpleNamespace(**{dm._PENDING_PINS_ATTR: [first, late]})
    assert dm.trim_host_heap_after_pins(pipe) is True
    assert dm.trim_host_heap_after_pins(pipe) is False
    late.alive = False  # a second expert pins beside the first clip
    assert dm.trim_host_heap_after_pins(pipe) is True
    assert dm.trim_host_heap_after_pins(pipe) is False
    assert events == ["trim", "trim"]


@pytest.mark.parametrize("pins", [None, [], [_Pinner(pinned = 0)], [object()]])
def test_nothing_pinned_is_nothing_to_trim(events, pins):
    pipe = types.SimpleNamespace(**{dm._PENDING_PINS_ATTR: pins})
    assert dm.trim_host_heap_after_pins(pipe) is False
    assert dm.trim_host_heap_after_pins(None) is False
    assert events == []


def test_minimax_h3_sizes_its_encoder_copy_after_a_trim():
    """keep_h3_te_resident reads the free RAM: the VAEs' pageable sources must be back at the OS by then."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(VideoBackend._load_h3_modular_pipeline)))
    calls = sorted(
        (node.lineno, node.func.id)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id
        in ("install_pinned_swap", "trim_host_heap_after_video_load", "keep_h3_te_resident")
    )
    assert [name for _line, name in calls] == [
        "install_pinned_swap",
        "trim_host_heap_after_video_load",
        "keep_h3_te_resident",
        "trim_host_heap_after_video_load",
    ]


# RTX 5070 with 31 GB: 12 GB available once the freed heap is back, and a first clip took 4.56 GiB.
PC_TOTAL, PC_AVAILABLE, PC_CLIP, H3_ENCODER = 31_998, 11_999, 4_670, 24_401


def _copied(
    monkeypatch,
    freed,
    available,
    target = None,
):
    """MiB copied with ``available`` MiB free after a trim that returned ``freed``."""
    entries = [(None, None, torch.empty(64 << 20, dtype = torch.uint8, device = "meta"))] * (
        H3_ENCODER // 64
    )
    monkeypatch.setattr(te, "_streamed_host_tensors", lambda *_a: entries)
    monkeypatch.setattr(
        te, "_copy_host_tensors_", lambda chosen, **_k: sum(e[2].numel() for e in chosen)
    )
    encoder = types.SimpleNamespace(model = target or types.SimpleNamespace())
    return te.keep_h3_te_resident(
        encoder, host_ram = (PC_TOTAL, available, None), freed_heap_mib = freed
    )


def test_the_encoder_copy_leaves_the_room_a_clip_takes(monkeypatch):
    left = PC_AVAILABLE - _copied(monkeypatch, 5_000, PC_AVAILABLE)
    assert left - PC_CLIP >= 3_072


@pytest.mark.parametrize("on_main", [6_000, 6_800, 7_500, 9_300, 12_000, 20_000, 33_000])
@pytest.mark.parametrize("freed", [0, 300, 1_500, 2_560, 6_100])
def test_no_pc_keeps_less_of_the_encoder_than_without_the_trim(monkeypatch, on_main, freed):
    before = _copied(monkeypatch, None, on_main)
    after = _copied(monkeypatch, freed, on_main + freed)
    assert after >= before
    if not freed:
        assert after == before


def test_a_later_top_up_keeps_the_same_room(monkeypatch):
    target = types.SimpleNamespace()
    first = _copied(monkeypatch, 5_000, PC_AVAILABLE, target)
    assert _copied(monkeypatch, None, PC_AVAILABLE, target) == first


@pytest.mark.parametrize("case", ["switch", "win32", "darwin", "musl"])
def test_nothing_is_trimmed_or_counted_elsewhere(monkeypatch, events, case):
    monkeypatch.setattr(dm, "_rss_anon_mib", iter([9_000, 9_000, 4_000, 4_000]).__next__)
    monkeypatch.setattr(dm.sys, "platform", "linux" if case in ("switch", "musl") else case)
    if case == "switch":
        monkeypatch.setenv(dm.LOAD_HEAP_TRIM_ENV, "0")
    if case == "musl":
        monkeypatch.setattr(dm, "_resolve_host_memory_reclaimer", lambda: None)
    assert dm.trim_host_heap_after_video_load() == 0
    assert events == []


def test_a_trim_reports_what_it_returned(monkeypatch, events):
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.setattr(dm, "_rss_anon_mib", iter([9_000, 9_000, 4_000, 4_000]).__next__)
    assert dm.trim_host_heap_after_video_load() == 5_000
    assert events == ["trim"]
