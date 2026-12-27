# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""sm75 native race baseline: compiled native_mm where it serves, else eager. CPU only: card, probe, race stubbed."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_gemm as g8
from core.inference import diffusion_native_quant as nq


class _Wq:
    is_cuda = True
    device = torch.device("cpu")

    def __init__(self, n, k):
        self.shape = (n, k)


@pytest.fixture
def env(monkeypatch):
    for env_ in (cut.CUTLASS_ENV, cut.CUTLASS_LIB_ENV, cut.SUSTAINED_ENV):
        monkeypatch.delenv(env_, raising = False)
    monkeypatch.setattr(cut, "_NATIVE_PLAN", {})
    monkeypatch.setattr(cut, "_NATIVE_RACES", {})
    table: dict = {}
    raced: list = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2, 3))
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "T4|ck")
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: {k_: dict(v) for k_, v in table.items()})
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: (table.clear(), table.update(t)))

    def fake_race(
        index,
        w,
        ws,
        bias,
        xs_dt,
        today,
        m,
        epilogue = cut.EPI_TORCHAO,
    ):
        a = torch.zeros(m, w.shape[1], dtype = torch.int8)
        xs = torch.ones(m, dtype = xs_dt)
        out = today(a, w, xs, ws, bias)
        raced.append((w.shape, m, tuple(out.shape), out.dtype))
        return {"tile": 2, "us": {}}

    monkeypatch.setattr(cut, "race", fake_race)
    return table, raced


def _served(monkeypatch, compiled):
    calls: list = []

    def mm(xq, x_scale, weight_q, w_scale):
        calls.append((tuple(xq.shape), tuple(x_scale.shape)))
        return torch.zeros(xq.shape[0], weight_q.shape[0], dtype = torch.float16)

    monkeypatch.setattr(nq, "served_native_mm_ready", lambda index: compiled)
    monkeypatch.setattr(nq, "served_native_mm", lambda index: mm if compiled else None)
    return calls


def _weight(n = 64, k = 32):
    w = torch.zeros(n, k, dtype = torch.int8)
    return w


def test_every_native_point_is_raced(env, monkeypatch):
    _table, raced = env
    _served(monkeypatch, False)
    monkeypatch.setattr(
        cut, "reference_native", lambda a, w, xs, ws, out: torch.zeros(a.shape[0], w.shape[0])
    )
    cut.native_prepare(_Wq(64, 32), torch.float16, False)
    assert [m for _s, m, _o, _d in raced] == list(cut._NATIVE_RACE_M)
    assert cut._NATIVE_PLAN[(None, 64, 32)] == {m: 2 for m in cut._NATIVE_RACE_M}


def test_the_race_times_the_compiled_path_where_it_serves(env, monkeypatch):
    table, raced = env
    calls = _served(monkeypatch, True)

    def eager(*_a):
        raise AssertionError("the eager epilogue does not serve a compiled load")

    monkeypatch.setattr(cut, "reference_native", eager)
    cut.native_prepare(_Wq(64, 32), torch.float16, False)
    assert calls == [((m, 32), (m, 1)) for m in cut._NATIVE_RACE_M]
    assert all(o == (m, 64) and d == torch.float16 for _s, m, o, d in raced)
    assert all(r["today"] == "compiled" for r in cut._NATIVE_RACES[(None, 64, 32)].values())
    assert list(table) == ["T4|ck|native|auto|vs-compiled"]


def test_an_eager_load_races_the_eager_epilogue(env, monkeypatch):
    table, raced = env
    calls = _served(monkeypatch, False)
    seen: list = []

    def eager(a, w, xs, ws, out):
        seen.append(a.shape[0])
        return torch.zeros(a.shape[0], w.shape[0], dtype = out)

    monkeypatch.setattr(cut, "reference_native", eager)
    cut.native_prepare(_Wq(64, 32), torch.float16, False)
    assert calls == [] and seen == list(cut._NATIVE_RACE_M)
    assert list(table) == ["T4|ck|native|auto|vs-eager"]


def test_a_verdict_against_the_eager_epilogue_never_serves_a_compiled_load(env, monkeypatch):
    table, raced = env
    _served(monkeypatch, False)
    monkeypatch.setattr(
        cut,
        "reference_native",
        lambda a, w, xs, ws, out: torch.zeros(a.shape[0], w.shape[0], dtype = out),
    )
    cut.native_prepare(_Wq(64, 32), torch.float16, False)
    assert len(raced) == len(cut._NATIVE_RACE_M)
    monkeypatch.setattr(cut, "_NATIVE_PLAN", {})
    del raced[:]
    _served(monkeypatch, True)
    cut.native_prepare(_Wq(64, 32), torch.float16, False)
    assert len(raced) == len(cut._NATIVE_RACE_M)
    assert len(table) == 2
    monkeypatch.setattr(cut, "_NATIVE_PLAN", {})
    del raced[:]
    cut.native_prepare(_Wq(64, 32), torch.float16, False)
    assert raced == [] and cut._NATIVE_PLAN[(None, 64, 32)] == {m: 2 for m in cut._NATIVE_RACE_M}


def test_native_mm_is_the_native_epilogue_bit_for_bit():
    g = torch.Generator().manual_seed(0)
    a = torch.randint(-127, 128, (40, 64), generator = g, dtype = torch.int8)
    w = torch.randint(-127, 128, (48, 64), generator = g, dtype = torch.int8)
    xs = torch.rand(40, generator = g) * 0.02 + 1e-4
    ws = torch.rand(48, generator = g) * 0.002 + 1e-5
    _cpu_int_mm_or_skip()
    want = cut.reference_native(a, w, xs, ws, torch.float16)
    got = cut.native_mm(a, xs.reshape(-1, 1), w, ws)
    assert got.dtype == torch.float16 and torch.equal(got, want)


def test_served_native_mm_needs_a_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not nq.served_native_mm_ready(0)
    assert nq.served_native_mm(0) is None
    assert cut.native_served_kind(0) == "eager"


def _cpu_int_mm_or_skip():
    try:
        torch._int_mm(torch.zeros(32, 8, dtype = torch.int8), torch.zeros(8, 8, dtype = torch.int8))
    except RuntimeError as exc:
        pytest.skip(f"this CPU build has no int8 _int_mm: {exc}")


def test_a_forced_eager_render_races_the_eager_epilogue(monkeypatch):
    from core.inference import diffusion_bg_compile as bg

    monkeypatch.setattr(nq, "served_native_mm_ready", lambda index: True)
    assert cut.native_served_kind(0) == "compiled"
    with bg.force_eager():
        assert cut.native_served_kind(0) == "eager"
        assert cut._native_today(0)[0] == "eager"
