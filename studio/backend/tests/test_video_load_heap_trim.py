# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A video load gives the heap it freed back to the OS, as an image load does since #16934."""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import core.inference.diffusion_memory as dm
import core.inference.video as video_mod
import pytest
from core.inference.video import VideoBackend
from test_video_backend import _load_gguf, _load_h3_modular, fake_runtime  # noqa: F401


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


def test_a_load_trims_before_its_background_pins_read_the_free_ram(fake_runtime, events, tmp_path):
    _load_gguf(VideoBackend(), tmp_path)
    assert events.count("trim") == 1
    assert events.index("trim") < events.index("start_background_pins")


def test_a_minimax_h3_load_trims_at_its_end(fake_runtime, events):
    _load_h3_modular(VideoBackend())
    assert events[-1:] == ["trim"]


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
        in ("install_pinned_swap", "trim_host_heap_after_load", "keep_h3_te_resident")
    )
    assert [name for _line, name in calls] == [
        "install_pinned_swap",
        "trim_host_heap_after_load",
        "keep_h3_te_resident",
        "trim_host_heap_after_load",
    ]


# RTX 5070 with 31 GB: 12 GB available once the freed heap is back, and a first clip took 4.56 GiB.
PC_TOTAL, PC_AVAILABLE, PC_CLIP, H3_ENCODER = 31_998, 11_999, 4_670, 24_401


@pytest.mark.parametrize("trims, floor_mib", [(True, 3_072), (False, 0)])
def test_the_encoder_copy_leaves_the_room_a_clip_takes(monkeypatch, trims, floor_mib):
    import core.inference.video_minimax_h3_te as te
    from core.inference.diffusion_small_host import encoder_resident_share_mib, host_reserve_mib

    monkeypatch.setattr(dm, "load_heap_trim_available", lambda: trims)
    share, _why = encoder_resident_share_mib(
        H3_ENCODER,
        host_total_mib = PC_TOTAL,
        host_available_mib = PC_AVAILABLE,
        runtime_mib = te._h3_te_runtime_mib(),
    )
    left = PC_AVAILABLE - share
    assert left - PC_CLIP >= floor_mib
    # Without the trim the copy keeps its old size.
    assert trims or left == host_reserve_mib(PC_TOTAL) + 2_560


def test_the_encoder_copy_asks_for_that_room():
    import core.inference.video_minimax_h3_te as te
    assert "runtime_mib = _h3_te_runtime_mib()" in inspect.getsource(te.keep_h3_te_resident)


def test_the_switch_that_stops_the_trim_keeps_the_old_room(monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.delenv(dm.LOAD_HEAP_TRIM_ENV, raising = False)
    assert dm.load_heap_trim_available() is True
    monkeypatch.setenv(dm.LOAD_HEAP_TRIM_ENV, "0")
    assert dm.load_heap_trim_available() is False
    monkeypatch.delenv(dm.LOAD_HEAP_TRIM_ENV)
    monkeypatch.setattr(dm.sys, "platform", "win32")
    assert dm.load_heap_trim_available() is False
