# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""T4 native INT8 layers run one fixed CUTLASS tile from the first image; no shape races and no image waits (fakes)."""

from __future__ import annotations

import contextlib

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_REAL = (
    (128, 256, 64, 64, 64, 64, 2, 1),
    (256, 128, 64, 64, 64, 64, 2, 1),
    (128, 128, 64, 64, 64, 64, 2, 1),
    (64, 128, 64, 32, 64, 64, 2, 1),
    (128, 256, 64, 64, 64, 64, 2, 4),
    (128, 128, 64, 64, 64, 64, 2, 4),
    (64, 64, 64, 32, 32, 64, 2, 1),
)
_SHAPES = ((3840, 3840), (10240, 3840), (4096, 4096), (27648, 3072), (5120, 1536))


class _Wq:
    is_cuda = True
    device = torch.device("cuda", 0)

    def __init__(self, n, k):
        self.shape = (n, k)


def _want(probed):
    """Tile index per race point, from the module's own candidate lists."""
    return {
        m: next(_REAL.index(d) for d in want if _REAL.index(d) in probed)
        for m, want in zip((512, 4096), cut._NATIVE_SETTLED_TILES)
    }


@pytest.fixture
def t4(monkeypatch):
    for name in (
        cut.CUTLASS_ENV,
        defer.DEFER_ENV,
        defer.MAX_RENDERS_ENV,
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_NATIVE_SETTLED",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    state = {"probed": tuple(range(len(_REAL))), "cap": (7, 5), "raced": []}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: state["cap"])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(cut, "tiles", lambda fam: _REAL)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: state["probed"])
    monkeypatch.setattr(cut, "has_kernel", lambda *a, **k: True)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: None)
    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a, **k: self if a and isinstance(a[0], torch.device) else to(self, *a, **k),
    )

    def race(
        index,
        w,
        ws,
        bias,
        xs_dt,
        today,
        m,
        epilogue = cut.EPI_TORCHAO,
    ):
        state["raced"].append((tuple(w.shape), m))
        return {"tile": 3, "us": {}}

    monkeypatch.setattr(cut, "race", race)

    def clear():
        defer._reset_for_tests()
        for d in (cut._NATIVE_PLAN, cut._NATIVE_RACES, cut._NATIVE_DEFERRED, cut._NATIVE_INLINE):
            d.clear()

    clear()
    yield state
    clear()


def _image(*weights):
    with defer.allow():
        defer.render_begin()
        for w in weights:
            cut.native_prepare_or_defer(w, torch.float16, False)
        defer.render_end()


def test_the_first_image_already_runs_the_fixed_tile(t4):
    weights = [_Wq(n, k) for n, k in _SHAPES]
    _image(*weights)
    want = _want(t4["probed"])
    assert [cut._NATIVE_PLAN.get((0, n, k)) for n, k in _SHAPES] == [want] * len(_SHAPES)
    assert t4["raced"] == [] and not cut._NATIVE_DEFERRED


def test_a_back_to_back_client_never_waits(t4):
    weights = [_Wq(n, k) for n, k in _SHAPES]
    for _ in range(6):
        _image(*weights)
    st = defer.status()
    assert st["waits"] == 0 and st["shapes"] == 0 and st["pending_units"] == 0
    assert t4["raced"] == []


def test_a_video_load_takes_it_too(t4):
    cut.native_prepare_or_defer(
        _Wq(4096, 4096), torch.float16, False
    )  # not armed: main raced inline here
    assert cut._NATIVE_PLAN[(0, 4096, 4096)] == _want(t4["probed"]) and t4["raced"] == []


def test_a_stored_race_result_of_an_older_version_is_not_used(t4, monkeypatch):
    monkeypatch.setattr(cut, "_native_cache_get", lambda *a, **k: {512: None, 4096: None})
    _image(_Wq(4096, 4096))
    assert cut._NATIVE_PLAN[(0, 4096, 4096)] == _want(t4["probed"])


def test_without_a_usable_tile_the_shapes_race_as_before(t4):
    listed = {d for want in cut._NATIVE_SETTLED_TILES for d in want}
    t4["probed"] = tuple(i for i, d in enumerate(_REAL) if d not in listed)
    _image(_Wq(4096, 4096))
    assert (0, 4096, 4096) in cut._NATIVE_DEFERRED or t4["raced"]


@pytest.mark.parametrize("name,value", [("settled", "0"), ("force", "force")])
def test_the_switches_bring_the_race_back(t4, monkeypatch, name, value):
    if name == "settled":
        monkeypatch.setenv(cut.NATIVE_SETTLED_ENV, value)
    else:
        monkeypatch.setattr(cut, "mode", lambda: "force")
    assert cut.native_settled(0) is None


def test_other_cards_keep_their_path(t4):
    t4["cap"] = (8, 9)
    _image(_Wq(4096, 4096))
    assert cut._NATIVE_PLAN[(0, 4096, 4096)] == {}


def test_layers_with_bias_or_float32_scales_are_left_alone(t4):
    with defer.allow():
        cut.native_prepare_or_defer(_Wq(4096, 4096), torch.float32, False)
        cut.native_prepare_or_defer(_Wq(4096, 2048), torch.float16, True)
    assert not cut._NATIVE_PLAN and t4["raced"] == []


def test_a_compiled_load_does_not_time_shapes_at_idle(t4, monkeypatch):
    from contextlib import nullcontext

    import core.inference.diffusion_cuda_graph as graph

    monkeypatch.setattr(graph, "hold_device_off_capture", lambda card: nullcontext(True))
    key = (0, 4096, 4096)
    cut._NATIVE_DEFERRED[key] = 0
    assert cut._traced_defer_unit(key) == 0
    assert t4["raced"] == [] and not cut._NATIVE_DEFERRED and not cut._NATIVE_PLAN
