# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    monkeypatch.setattr(cg, "_RETIRED_POOLS", [0, 0])
    yield torch
    cg._POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    cg._CAPTURE_STREAMS.clear()


def _replays_cost(torch, module):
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
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    assert module.paths == ["eager"] * 9
    _render(handle, 9)
    assert handle.stats["replays"] == 6 and handle.stats["captures"] == 1
    assert module.paths[9:] and "eager" not in module.paths[9:]
    (state,) = handle._cverdict.values()
    assert state["verdict"] == "eager"
    assert (state["eager_ms"], state["compiled_ms"]) == (294.0, 337.0)
    assert handle.cache == {}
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
    _, handle = _load(stub, 385.0, compiled_ms)
    _render(handle, 6, pending = True)
    _render(handle, 6)
    (state,) = handle._cverdict.values()
    assert state["verdict"] == verdict


def test_no_verdict_mid_render_and_none_without_eager_timings(stub):
    module, handle = _load(stub, 294.0, 337.0)
    cg.note_render_steps([handle], 9)
    for _ in range(9):
        _step(handle)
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
    state["compiled"][-1][1].done = False
    cg.seal_lengths([handle])
    assert state["verdict"] is None and len(handle.cache) == 1
    state["compiled"][-1][1].done = True
    cg.note_render_steps([handle], 6)
    assert state["verdict"] == "eager" and handle.cache == {}


def test_a_failed_capture_times_the_compiled_call_itself(stub):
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
    module._unsloth_compile_guard.error = "InductorError: lowering failed"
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

    cv._TABLES.clear()
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9)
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
    assert not cv.keep_compiled(287.5, 326.2)
    assert cv.keep_compiled(229.0, 228.5)
    assert cv.keep_compiled(171.5, 171.3)
    assert cv.keep_compiled(171.3, 172.9)
    assert cv.keep_compiled(171.3, 169.5)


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
    """Real bug: calls that bypass the recording (step cache, forced eager) ran the compiled plain call on an eager shape."""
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
    assert set(module.paths) == {path}


def test_an_undecided_shape_times_the_real_compiled_step(stub):
    """Real bug: the compiled side must time the real compiled step; an inherited eager one measured a tie."""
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

    dict_steps(4)
    dict_steps(4, pending = True)
    dict_steps(1)
    verdicts = sorted((s["verdict"], s["compiled_ms"]) for s in handle._cverdict.values())
    assert verdicts == [("eager", 337.0), ("eager", 337.0)]


def test_signature_tells_quantised_weight_layouts_apart():
    """Real bug: dense, torchao and native INT8 / FP8 loads of one DiT shared a persisted verdict."""
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_native_quant as nq

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(64, 64, bias = False)
            self.b = torch.nn.Linear(64, 64, bias = False)

    def make():
        torch.manual_seed(0)
        return _Net().to(torch.bfloat16)

    sigs = {"dense": cv.module_signature(make())}
    assert sigs["dense"] == cv.module_signature(make())
    for scheme, act in ((nq.NATIVE_INT8, False), (nq.NATIVE_INT8, True), (nq.NATIVE_FP8, False)):
        net = make()
        assert (
            nq.apply_native_weight_quant(
                net, scheme, filter_fn = lambda m, n: isinstance(m, torch.nn.Linear), act_int8 = act
            )
            == 2
        )
        sigs[f"native-{scheme}-{act}"] = cv.module_signature(net)
    try:
        from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig, quantize_
    except Exception:  # noqa: BLE001
        pass
    else:
        for name, config in (
            ("ao-int8", Int8WeightOnlyConfig()),
            ("ao-fp8", Float8WeightOnlyConfig()),
        ):
            net = make()
            try:
                quantize_(net, config)
            except Exception:  # noqa: BLE001 - this torchao cannot quantise on CPU
                continue
            sigs[name] = cv.module_signature(net)
    assert None not in sigs.values()
    assert len(set(sigs.values())) == len(sigs), sigs


def test_a_reset_onto_a_new_weight_layout_measures_again(stub, monkeypatch):
    """Real bug: a reset onto new weights (an adapter load) kept the verdict timed on the old layout."""
    sig = {"v": "dense"}
    monkeypatch.setattr(cv, "module_signature", lambda module: sig["v"])
    monkeypatch.setattr(cv, "card_of", lambda module: "cuda:0")
    monkeypatch.setattr(cv, "lookup", lambda *a, **k: None)
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    assert [s["verdict"] for s in handle._cverdict.values()] == ["eager"]
    handle.reset()  # same layout (a scale-only change): the verdict stands
    assert [s["verdict"] for s in handle._cverdict.values()] == ["eager"]
    sig["v"] = "with-adapter"
    module.compiled_ms = 200.0
    handle.reset()
    assert handle._cverdict == {}
    module.paths.clear()
    _render(handle, 9)
    assert "compiled" in module.paths


def test_the_kill_switch_also_stops_a_learned_eager_verdict_on_bypasses(stub, monkeypatch):
    """Real bug: turning the verdict off left step-cache bypasses on the learned eager route."""
    module, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    assert [s["verdict"] for s in handle._cverdict.values()] == ["eager"]
    monkeypatch.setenv(cv.ENV, "0")
    module.paths.clear()
    module._unsloth_step_cache = object()
    _render(handle, 3)
    assert module.paths == ["compiled"] * 3


def test_a_cold_bypass_takes_the_persisted_verdict(persisted):
    """Real bug: a step-cache bypass before the first recorded call ignored the eager verdict a past load stored."""
    stub = sys.modules["torch"]
    _, handle = _load(stub, 294.0, 337.0)
    _render(handle, 9, pending = True)
    _render(handle, 9)
    cv._TABLES.clear()
    module, handle = _load(stub, 294.0, 337.0)
    module._unsloth_step_cache = object()
    _render(handle, 3)
    assert module.paths == ["eager"] * 3
    assert handle.stats["compile_eager"] == 3
    del module._unsloth_step_cache
    module.paths.clear()
    _render(handle, 3)
    assert module.paths == ["eager"] * 3 and handle.stats["captures"] == 0


def test_a_cold_bypass_without_a_stored_verdict_stays_compiled(persisted):
    stub = sys.modules["torch"]
    module, handle = _load(stub, 294.0, 337.0)
    module._unsloth_step_cache = object()
    _render(handle, 3)
    assert module.paths == ["compiled"] * 3 and handle.stats["compile_eager"] == 0
