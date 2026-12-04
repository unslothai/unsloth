# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Compiled-or-eager verdict per denoiser call shape, on the CUDA graph layer's fake torch (CPU only).

A fake clock stands in for the GPU: an eager forward costs ``eager_ms``, a compiled forward or a replay of its graph
``compiled_ms``. The eager side is what a render runs while the background compile is pending (force_eager)."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from core.inference import diffusion_bg_compile as bgc  # noqa: E402
from core.inference import diffusion_compile_verdict as cv  # noqa: E402
from core.inference import diffusion_cuda_graph as cg  # noqa: E402
from test_diffusion_cuda_graph import _FakeDiT, _FakeGraph, _build_stub_torch, _t  # noqa: E402

CLOCK = {"now": 0.0}


class _Event:
    def __init__(self, enable_timing = False):
        self.t = None
        self.done = True

    def record(self, stream = None):
        self.t = CLOCK["now"]

    def query(self):
        return self.done

    def elapsed_time(self, end):
        return end.t - self.t


class _CompiledDiT(_FakeDiT):
    """A DiT whose blocks run compiled code unless force_eager routes them eager (the compile guard's contract)."""

    def __init__(self, eager_ms, compiled_ms):
        super().__init__()
        self.eager_ms, self.compiled_ms = eager_ms, compiled_ms
        self._unsloth_compile_guard = types.SimpleNamespace(error = None, restores = [lambda: None])
        self.paths: list = []

    def forward(
        self,
        hidden_states,
        timestep = None,
        return_dict = True,
    ):
        eager = bgc.eager_forced()
        self.paths.append("eager" if eager else "compiled")
        CLOCK["now"] += self.eager_ms if eager else self.compiled_ms
        return super().forward(hidden_states, timestep, return_dict)

    def parameters(self):
        return iter(())


@pytest.fixture
def stub(monkeypatch):
    torch = _build_stub_torch()
    torch.cuda.Event = _Event
    monkeypatch.setitem(sys.modules, "torch", torch)
    CLOCK["now"] = 0.0
    cg._POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    cg._CAPTURE_STREAMS.clear()
    monkeypatch.delenv(cv.ENV, raising = False)
    monkeypatch.delenv(cv.CACHE_ENV, raising = False)
    monkeypatch.setattr(cv, "_TABLES", {})
    # an eager verdict retires pools: a leftover count makes later tests flush once more
    monkeypatch.setattr(cg, "_RETIRED_POOLS", [0, 0])
    yield torch
    cg._POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    cg._CAPTURE_STREAMS.clear()


def _replays_cost(torch, module):
    """Replays of the captured graph cost what the compiled forward did."""

    class _Graph(_FakeGraph):
        def __init__(self):
            if torch._records["graph_error"] is not None:
                raise torch._records["graph_error"]
            super().__init__()

        def replay(self):
            CLOCK["now"] += module.compiled_ms
            super().replay()

    torch.cuda.CUDAGraph = _Graph


def _step(handle):
    return handle(_t((1, 16)), timestep = _t((1,)), return_dict = False)


def _render(
    handle,
    steps,
    *,
    pending = False,
):
    """One render: the boundary hooks Studio calls around the denoise, ``steps`` denoiser calls in between."""
    cg.note_render_steps([handle], steps)
    if pending:
        with bgc.force_eager():
            for _ in range(steps):
                _step(handle)
    else:
        for _ in range(steps):
            _step(handle)
    cg.seal_lengths([handle])


def _load(torch, eager_ms, compiled_ms, **kwargs):
    module = _CompiledDiT(eager_ms, compiled_ms)
    _replays_cost(torch, module)
    handle = cg.GraphedForward(module, **kwargs).enable()
    return module, handle


def test_compiled_slower_than_eager_goes_eager_from_the_next_render(stub):
    """Z-Image-Turbo on an A100: compiled 337 ms, eager 294 ms. The shape runs eager after the first compiled render
    and its graph is freed; that render itself stays compiled (no switch mid-render)."""
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)  # the render a pending background compile leaves eager
    assert module.paths == ["eager"] * 9
    _render(handle, 9)  # compile live: three real warm-ups, the recording, then replays (timed)
    assert handle.stats["replays"] == 6 and handle.stats["captures"] == 1
    assert module.paths[9:] and "eager" not in module.paths[9:]
    (state,) = handle._cverdict.values()
    assert state["verdict"] == "eager"
    assert (state["eager_ms"], state["compiled_ms"]) == (294.0, 337.0)
    assert handle.cache == {}  # the graph only this shape replayed is gone
    module.paths.clear()
    replays, captures = handle.stats["replays"], handle.stats["captures"]
    _render(handle, 9)
    assert module.paths == ["eager"] * 9
    assert handle.stats["replays"] == replays and handle.stats["captures"] == captures
    assert handle.stats["compile_eager"] == 9
    assert cg.stats([handle])["compile_verdicts"] == [
        {"verdict": "eager", "eager_ms": 294.0, "compiled_ms": 337.0, "source": "measured"}
    ]


def test_compiled_faster_keeps_its_graph(stub):
    module, handle = _load(stub, 294.0, 250.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    (state,) = handle._cverdict.values()
    assert state["verdict"] == "compiled"
    assert len(handle.cache) == 1
    replays = handle.stats["replays"]
    _render(handle, 9)
    assert handle.stats["replays"] == replays + 9 and handle.stats["compile_eager"] == 0


@pytest.mark.parametrize(
    "compiled_ms, verdict",
    [
        (382.0, "compiled"),
        (385.0, "compiled"),
        (386.0, "compiled"),
        (388.0, "compiled"),
        (390.0, "eager"),
    ],
)
def test_eager_must_win_by_more_than_the_margin(stub, compiled_ms, verdict):
    """A tie keeps today's compiled path: FLUX.2 klein-base measured 171.5 eager vs 171.3 compiled (A100) and 105.1 vs
    104.8 (RTX PRO 6000), inside the A/A band; only an eager step faster by more than MARGIN replaces it."""
    _, handle = _load(stub, 385.0, compiled_ms)
    _render(handle, 6, pending = True)
    _render(handle, 6)
    (state,) = handle._cverdict.values()
    assert state["verdict"] == verdict


def test_no_verdict_mid_render_and_none_without_eager_timings(stub):
    module, handle = _load(stub, 294.0, 337.0)
    cg.note_render_steps([handle], 9)
    for _ in range(9):
        _step(handle)  # compiled from the start (inline compile): nothing to compare with
    cg.seal_lengths([handle])
    (state,) = handle._cverdict.values()
    assert state["verdict"] is None and len(handle.cache) == 1
    _render(handle, 9)
    assert "eager" not in module.paths


def test_unfinished_timings_wait_for_a_later_boundary(stub):
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 6, pending = True)
    cg.note_render_steps([handle], 6)
    for _ in range(6):
        _step(handle)
    (state,) = handle._cverdict.values()
    state["compiled"][-1][1].done = False  # the device has not reached this event yet
    cg.seal_lengths([handle])
    assert state["verdict"] is None and len(handle.cache) == 1
    state["compiled"][-1][1].done = True
    cg.note_render_steps([handle], 6)
    assert state["verdict"] == "eager" and handle.cache == {}


def test_a_failed_capture_times_the_compiled_call_itself(stub):
    """Z-Image's capture failed on some VMs: the compiled call that runs instead is the compiled side."""
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    stub._records["graph_error"] = RuntimeError(
        "operation failed due to a previous error during capture"
    )
    _render(handle, 9)
    assert handle.poisoned
    (state,) = handle._cverdict.values()
    assert state["verdict"] == "eager"
    module.paths.clear()
    _render(handle, 4)
    assert module.paths == ["eager"] * 4


def test_kill_switch_keeps_todays_path(stub, monkeypatch):
    monkeypatch.setenv(cv.ENV, "0")
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    _render(handle, 9)
    assert handle._cverdict == {} and handle.stats["compile_eager"] == 0
    assert module.paths[9:] == ["compiled"] * len(module.paths[9:])


def test_offloaded_and_uncompiled_denoisers_get_no_verdict(stub):
    plain = _FakeDiT()
    handle = cg.GraphedForward(plain).enable()
    with bgc.force_eager():
        _step(handle)
    _step(handle)
    assert handle._cverdict == {}
    module = _CompiledDiT(294.0, 337.0)
    module._unsloth_compile_guard.error = (
        "InductorError: lowering failed"  # the compile fell back to eager
    )
    handle = cg.GraphedForward(module).enable()
    with bgc.force_eager():
        _step(handle)
    assert handle._cverdict == {}


@pytest.fixture
def persisted(stub, monkeypatch, tmp_path):
    path = tmp_path / "diffusion_compile_verdict.json"
    monkeypatch.setattr(cv, "_cache_file", lambda: path)
    monkeypatch.setattr(
        cv, "_fingerprint", lambda card: {"gpu_name": "A100", "card": card, "torch": "2.13"}
    )
    monkeypatch.setattr(cv, "card_of", lambda module: "cuda:0")
    monkeypatch.setattr(cv, "module_signature", lambda module: "ZImageTransformer2DModel:sig")
    return path


def test_verdict_persists_and_the_next_load_records_no_graph_for_an_eager_shape(persisted):
    stub = sys.modules["torch"]
    _, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    data = json.loads(persisted.read_text())
    (entry,) = data.values()
    (shapes,) = entry["modules"].values()
    (record,) = shapes.values()
    assert record["verdict"] == "eager" and record["compiled_ms"] == 337.0

    cv._TABLES.clear()  # a new process reads the file
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9)  # the compile is live from the first render: no eager render this load
    assert module.paths == ["eager"] * 9
    assert handle.stats["captures"] == 0 and handle.cache == {}
    (state,) = handle._cverdict.values()
    assert state["source"] == "cached"


def test_a_persisted_verdict_from_another_card_is_a_miss(persisted, monkeypatch):
    stub = sys.modules["torch"]
    _, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    cv._TABLES.clear()
    monkeypatch.setattr(cv, "_fingerprint", lambda card: {"gpu_name": "RTX PRO 6000", "card": card})
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9)
    assert "eager" not in module.paths and handle.stats["captures"] == 1


def test_keep_compiled_margin():
    assert cv.keep_compiled(294.0, 250.0)
    assert not cv.keep_compiled(287.5, 326.2)  # Z-Image-Turbo, A100: eager 12% faster
    assert cv.keep_compiled(229.0, 228.5)  # ties stay compiled (FLUX.2 klein-base)
    assert cv.keep_compiled(171.5, 171.3)
    assert cv.keep_compiled(
        171.3, 172.9
    )  # eager under 1% faster: inside the A/A band, still compiled
    assert cv.keep_compiled(171.3, 169.5)  # Z-Image-Turbo, RTX PRO 6000: compiled 1% faster stays


def test_shape_text_is_stable_and_object_free(stub):
    key = cg.graph_key(((_t((1, 16)),), {"timestep": _t((1,)), "return_dict": False}))
    assert cv.shape_text(key) == cv.shape_text(
        cg.graph_key(((_t((1, 16)),), {"timestep": _t((1,)), "return_dict": False}))
    )
    assert cv.shape_text(key) != cv.shape_text(
        cg.graph_key(((_t((2, 16)),), {"timestep": _t((1,)), "return_dict": False}))
    )


@pytest.mark.parametrize("route", ["step_cache", "forced_eager"])
def test_an_eager_verdict_routes_every_unrecorded_call_eager(stub, route):
    """Z-Image-Turbo on an A100 got an eager verdict (287.5 vs 326.2 ms) and lost its graph, but its renders kept the
    compiled step (329 ms, bytes equal to compiled, compile_eager 0): calls that bypass the recording (a step cache
    belt, a forced-eager context) ran the plain call, which is the compiled one. Each such call of
    an eager-verdict shape now runs the eager step."""
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    (state,) = handle._cverdict.values()
    assert state["verdict"] == "eager"
    module.paths.clear()
    before = handle.stats["compile_eager"]
    if route == "step_cache":
        module._unsloth_step_cache = object()
        _render(handle, 3)
    else:
        token = cg._FORCED_EAGER.set(True)
        try:
            _render(handle, 3)
        finally:
            cg._FORCED_EAGER.reset(token)
    assert module.paths == ["eager"] * 3
    assert handle.stats["compile_eager"] == before + 3


def test_a_compiled_verdict_leaves_unrecorded_calls_compiled(stub):
    module, handle = _load(stub, 294.0, 250.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    module.paths.clear()
    module._unsloth_step_cache = object()
    _render(handle, 3)
    assert module.paths == ["compiled"] * 3 and handle.stats["compile_eager"] == 0


@pytest.mark.parametrize("image_rows, path", [(1, "eager"), (2, "compiled")])
def test_a_new_prompt_length_takes_the_verdict_of_its_image_latent(stub, image_rows, path):
    """Z-Image-Turbo keys its calls on the prompt length too: a length first seen after the first render is never
    recorded nor timed eager, so it had no verdict and ran the compiled step (A100: 329 ms against 289 ms eager). It now
    takes the eager verdict of the timed shapes at the same image latent; another latent keeps today's path."""
    module, handle = _load(stub, 294.0, 337.0)
    handle.length_varies = True
    _render(handle, 9, pending = True)
    _render(handle, 9)
    assert [s["verdict"] for s in handle._cverdict.values()] == ["eager"]
    module.paths.clear()
    cg.note_render_steps([handle], 3)
    for _ in range(3):
        handle(_t((image_rows, 16)), timestep = _t((2,)), return_dict = False)
    cg.seal_lengths([handle])
    assert set(module.paths) == {
        path
    }  # another latent records its own graph (warm-ups, capture): never eager


def test_an_undecided_shape_times_the_real_compiled_step(stub):
    """A shape that inherits its latent's eager route must still time the compiled step on its compiled side: timing the
    inherited eager step there measured a tie (A100 Z-Image: 288.1 vs 287.7 ms) and gave those prompt lengths a
    compiled verdict, sending them back to the slower compiled step."""
    module, handle = _load(stub, 294.0, 337.0)
    handle.length_varies = True
    _render(handle, 9, pending = True)
    _render(handle, 9)
    assert [s["verdict"] for s in handle._cverdict.values()] == ["eager"]

    def dict_steps(n, pending = False):
        cg.note_render_steps([handle], n)
        ctx = bgc.force_eager() if pending else contextlib.nullcontext()
        with ctx:
            for _ in range(n):
                handle(_t((1, 16)), timestep = _t((1,)), return_dict = True)
        cg.seal_lengths([handle])

    dict_steps(
        4
    )  # a second shape's compiled timings come first: the compiled step, not the inherited eager one
    dict_steps(4, pending = True)  # then its eager timings (a forced-eager render)
    dict_steps(1)  # the boundary that judges it
    verdicts = sorted((s["verdict"], s["compiled_ms"]) for s in handle._cverdict.values())
    assert verdicts == [("eager", 337.0), ("eager", 337.0)]
