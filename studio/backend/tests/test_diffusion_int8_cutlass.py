# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for the prebuilt CUTLASS int8 GEMM (``diffusion_int8_cutlass``) and its dispatch in ``diffusion_int8_gemm``.
The loader, gates, reference, plan dispatch and build generator run anywhere; the kernel tests need NVIDIA CUDA and
the built library (``UNSLOTH_DIFFUSION_INT8_CUTLASS_LIB`` or the ``unsloth-studio-i8gemm`` wheel)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_BUILD = Path(__file__).resolve().parents[2] / "native_kernels" / "int8_gemm" / "build.py"
# read before the autouse fixture clears it, for the GPU tests at the bottom
_REAL_LIB = os.environ.get(cut.CUTLASS_LIB_ENV)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (cut.CUTLASS_ENV, cut.CUTLASS_LIB_ENV, g8.INT8_GEMM_ENV):
        monkeypatch.delenv(env, raising = False)
    cut.library.cache_clear()
    cut.tiles.cache_clear()
    cut._PROBED.clear()
    cut._LOAD_ERROR[0] = None
    g8._CUT_PLAN.clear()
    g8._CUT_FAMILY.clear()
    g8._CUT_RACES.clear()
    g8._CUT_DONE.clear()
    yield
    monkeypatch.undo()
    cut.library.cache_clear()
    cut.tiles.cache_clear()
    cut._PROBED.clear()
    g8._CUT_PLAN.clear()
    g8._CUT_FAMILY.clear()


@pytest.mark.parametrize(
    "cap, fam",
    [
        ((7, 5), 75),
        ((8, 0), 80),
        ((8, 6), 80),
        ((8, 7), 80),
        ((8, 9), 80),
        ((9, 0), None),
        ((10, 0), None),
        ((12, 0), None),
        ((7, 0), None),
        (None, None),
    ],
)
def test_family_covers_turing_ampere_ada_only(cap, fam):
    assert cut.family(cap) == fam


@pytest.mark.parametrize(
    "raw, want", [("0", "off"), ("off", "off"), ("1", "force"), ("", "auto"), ("auto", "auto")]
)
def test_mode(monkeypatch, raw, want):
    monkeypatch.setenv(cut.CUTLASS_ENV, raw)
    assert cut.mode() == want


def test_missing_or_broken_library_keeps_todays_path(monkeypatch, tmp_path):
    bad = tmp_path / "libunsloth_i8gemm.so"
    bad.write_bytes(b"not an ELF")
    monkeypatch.setenv(cut.CUTLASS_LIB_ENV, str(bad))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert cut.library() is None
    assert cut.load_error() and str(bad) in cut.load_error()
    assert cut.tiles(80) == ()
    assert not g8.cutlass_wanted((8, 9))


def test_kill_switch_never_loads(monkeypatch):
    monkeypatch.setenv(cut.CUTLASS_ENV, "0")
    calls = []
    monkeypatch.setattr(cut, "_candidate_paths", lambda: calls.append(1) or [])
    assert cut.library() is None
    assert calls == []
    assert not g8.cutlass_wanted((8, 0))


def test_rocm_never_loads(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.4", raising = False)
    monkeypatch.setattr(cut, "_candidate_paths", lambda: pytest.fail("probed on ROCm"))
    assert cut.library() is None


def test_wheel_package_is_found_without_importing_it(monkeypatch, tmp_path):
    pkg = tmp_path / cut.WHEEL_MODULE
    (pkg / "lib").mkdir(parents = True)
    (pkg / "__init__.py").write_text("raise RuntimeError('must not be imported')\n")
    lib = pkg / "lib" / cut.LIB_NAMES[0]
    lib.write_bytes(b"x")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    assert cut._candidate_paths() == [str(lib)]
    assert cut.WHEEL_MODULE not in sys.modules


def test_explicit_path_wins(monkeypatch, tmp_path):
    monkeypatch.setenv(cut.CUTLASS_LIB_ENV, str(tmp_path / "x.so"))
    assert cut._candidate_paths() == [str(tmp_path / "x.so")]


def test_cutlass_wanted_for_turing_ampere_ada_only(monkeypatch):
    monkeypatch.setattr(cut, "library", lambda: object())
    assert g8.cutlass_wanted((8, 9)) and g8.cutlass_wanted((8, 6)) and g8.cutlass_wanted((8, 0))
    assert g8.cutlass_wanted((7, 5))
    assert (
        not g8.cutlass_wanted((9, 0))
        and not g8.cutlass_wanted((12, 0))
        and not g8.cutlass_wanted((10, 0))
    )
    monkeypatch.setenv(g8.INT8_GEMM_ENV, "0")
    assert not g8.cutlass_wanted((8, 9))


def _operands(
    m,
    n,
    k,
    xs_dt,
    ws_dt,
    bias,
    seed = 0,
    out = torch.bfloat16,
):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8)
    w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8)
    xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(xs_dt)
    ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).to(ws_dt)
    b = (torch.randn(n, generator = g) * 0.1).to(out) if bias else None
    return a, w, xs, ws, b


def _cpu_int_mm_ok():
    try:
        torch._int_mm(torch.ones(17, 16, dtype = torch.int8), torch.ones(16, 8, dtype = torch.int8))
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _cpu_int_mm_ok(), reason = "torch._int_mm needs CPU support")
@pytest.mark.parametrize("xs_dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ws_dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("m", [3, 33])
def test_generic_reference_is_studios_bf16_reference(xs_dt, ws_dt, bias, m):
    a, w, xs, ws, b = _operands(m, 48, 64, xs_dt, ws_dt, bias)
    got = cut.reference(a, w, xs, ws, b, torch.bfloat16)
    want = g8.reference(a, w, xs, ws, b)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(not _cpu_int_mm_ok(), reason = "torch._int_mm needs CPU support")
@pytest.mark.parametrize("ws_dt", [torch.float16, torch.bfloat16, torch.float32])
def test_fp16_reference_is_the_fused_paths_torchao_epilogue(ws_dt):
    from core.inference.diffusion_int8_fused import _torchao_epilogue

    a, w, xs, ws, b = _operands(40, 32, 64, torch.float16, ws_dt, True, out = torch.float16)
    xs = xs * 0.01
    c = torch._int_mm(a, w.t())
    want = _torchao_epilogue(c, xs, ws, b, torch.float16)
    got = cut.reference(a, w, xs, ws, b, torch.float16)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(not _cpu_int_mm_ok(), reason = "torch._int_mm needs CPU support")
def test_op_body_runs_the_race_winner_then_falls_back(monkeypatch):
    a, w, xs, ws, b = _operands(1100, 64, 64, torch.bfloat16, torch.bfloat16, False)
    key = g8._cut_key(64, 64, xs.dtype, ws.dtype, False)
    g8._CUT_PLAN[None] = {key: {512: None, 4096: 3}}
    g8._CUT_FAMILY[None] = 80
    monkeypatch.setattr(cut, "eligible", lambda *a_: True)
    calls = []

    def fake_launch(a_, w_, xs_, ws_, b_, fam, tile, out):
        calls.append((fam, tile, a_.shape[0]))
        return torch.zeros(a_.shape[0], w_.shape[0], dtype = out)

    monkeypatch.setattr(cut, "launch", fake_launch)
    y = g8._run(a, w, xs, ws, b)
    assert calls == [(80, 3, 1100)] and not y.any()
    # small M lost its race: today's path
    small = a[:200]
    y = g8._run(small, w, xs[:200], ws, b)
    assert len(calls) == 1
    assert torch.equal(
        y.view(torch.int16), g8.reference(small, w, xs[:200], ws, b).view(torch.int16)
    )

    def broken(*a_):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(cut, "launch", broken)
    y = g8._run(a, w, xs, ws, b)
    assert None not in g8._CUT_PLAN  # dropped on this card
    assert torch.equal(y.view(torch.int16), g8.reference(a, w, xs, ws, b).view(torch.int16))


def test_fused_needs_the_large_m_win():
    key = g8._cut_key(64, 128, torch.bfloat16, torch.float32, True)
    g8._CUT_PLAN[0] = {key: {512: 2, 4096: None}}
    assert not g8._cutlass_fused(0, 64, 128, torch.bfloat16, torch.float32, True)
    g8._CUT_PLAN[0] = {key: {512: None, 4096: 1}}
    assert g8._cutlass_fused(0, 64, 128, torch.bfloat16, torch.float32, True)
    assert not g8._cutlass_fused(
        0, 64, 128, torch.bfloat16, torch.float32, False
    )  # bias is part of the key
    assert not g8._cutlass_fused(1, 64, 128, torch.bfloat16, torch.float32, True)  # per card


def test_race_margin_keeps_todays_path_on_a_tie(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 9))
    monkeypatch.setattr(cut, "probed_tiles", lambda i: (0, 1))
    monkeypatch.setattr(cut, "has_kernel", lambda *a: True)
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    results = {}

    def fake_time(
        fns,
        rounds = 3,
        reps = 3,
        warm = 1,
    ):
        return {k: results[k] for k in fns}

    monkeypatch.setattr(cut, "time_us", fake_time)
    w = torch.zeros(64, 64, dtype = torch.int8)
    ws = torch.ones(64, dtype = torch.bfloat16)
    results.update({0: 100.0, 1: 99.0, "today": 100.0})
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, 64)
    assert r["tile"] is None  # 1% faster is inside the margin
    results.update({0: 90.0, 1: 97.0, "today": 100.0})
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, 64)
    assert r["tile"] == 0


def _burst_vs_sustained(monkeypatch, today_sustained = 100.0):
    """Short interleaved timings say tile 0 wins by 20%; run back to back it is 25% slower (L4 at its power cap).
    ``today_sustained``: today's path back to back (100 = the clock it ran at in the short timings)."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 9))
    monkeypatch.setattr(cut, "probed_tiles", lambda i: (0, 1))
    monkeypatch.setattr(cut, "has_kernel", lambda *a: True)
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(
        cut, "time_us", lambda fns, **k: {n: {0: 80.0, 1: 95.0, "today": 100.0}[n] for n in fns}
    )
    sustained = []

    def fake_sustained(fns, **k):
        sustained.append(sorted(map(str, fns)))
        return {n: {0: 125.0, 1: 110.0, "today": today_sustained}[n] for n in fns}

    monkeypatch.setattr(cut, "time_sustained_us", fake_sustained)
    w = torch.zeros(64, 64, dtype = torch.int8)
    ws = torch.ones(64, dtype = torch.bfloat16)
    return w, ws, sustained


def test_the_huge_race_is_decided_on_sustained_timings(monkeypatch):
    w, ws, sustained = _burst_vs_sustained(monkeypatch)
    # small operands stand in for the race's: the decision logic is what is under test
    monkeypatch.setattr(cut, "_HUGE_M", 64)
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, 64)
    assert r["tile"] is None and sustained == [["0", "1", "today"]]


def test_smaller_races_and_the_kill_switch_keep_short_timings(monkeypatch):
    w, ws, sustained = _burst_vs_sustained(monkeypatch)
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, 64)
    assert r["tile"] == 0 and not sustained  # below _HUGE_M
    monkeypatch.setattr(cut, "_HUGE_M", 64)
    monkeypatch.setenv(cut.SUSTAINED_ENV, "0")
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, 64)
    assert r["tile"] == 0 and not sustained


def test_the_4096_row_race_is_decided_on_sustained_timings_when_the_clock_moves(monkeypatch):
    """1024x1024 images run at about 4096 rows: on a card whose clock follows the load (today's own path 12% off its
    short timing back to back), the race must not pick a tile whose short-burst win turns into a loss."""
    w, ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = 88.0)
    monkeypatch.delenv(cut.SUSTAINED_ENV, raising = False)
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert r["tile"] is None and sustained == [["0", "1", "today"]]
    assert r["sustained"] is True and r["clock_drift"] == pytest.approx(-0.12)
    assert r["short_us"]["0"] == 80.0


def test_the_4096_row_race_keeps_short_timings_on_a_steady_clock(monkeypatch):
    """A100: today's path runs back to back as fast as in the short timings, so the short ranking decides (the
    sustained one dropped a tile that is faster in the denoiser)."""
    w, ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = 102.0)
    monkeypatch.delenv(cut.SUSTAINED_ENV, raising = False)
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert r["tile"] == 0 and r["sustained"] is False and sustained


def test_the_huge_race_stays_sustained_on_a_steady_clock(monkeypatch):
    w, ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = 101.0)
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, cut._RACE_M_HUGE)
    assert r["tile"] is None and r["sustained"] is True


def test_sustained_huge_restores_short_timings_below_the_huge_race(monkeypatch):
    w, ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = 88.0)
    monkeypatch.setenv(cut.SUSTAINED_ENV, "huge")
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert r["tile"] == 0 and not sustained
    assert cut.sustained_for(cut._RACE_M_HUGE) and not cut.sustained_for(max(cut._RACE_M))
    monkeypatch.setenv(cut.SUSTAINED_ENV, "0")
    assert not cut.sustained_for(cut._RACE_M_HUGE)
    monkeypatch.delenv(cut.SUSTAINED_ENV)
    assert cut.sustained_for(cut._LARGE_M) and not cut.sustained_for(min(cut._RACE_M))


def _load_build():
    spec = importlib.util.spec_from_file_location("i8gemm_build", _BUILD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_generator_instantiates_every_variant_per_tile():
    b = _load_build()
    for name, fam in b.FAMILIES.items():
        n_var = len(b.variants(fam))
        native = len(fam["out"]) if fam.get("native") else 0
        assert n_var == len(fam["out"]) * len(fam["xs"]) * len(fam["ws"]) * 2 + native
        kernel = (
            "return &ui8s::FusedGemm<" if fam.get("kind") == "sm100" else "return &ui8::FusedGemm<"
        )
        for i in range(len(fam["tiles"])):
            src = b.tile_tu(name, fam, i)
            assert src.count(kernel) == n_var
            assert f"ui8_{name}_t{i}(" in src
    api = b.api_tu()
    for sym in ("ui8_abi_version", "ui8_num_tiles", "ui8_tile_info", "ui8_has_kernel", "ui8_gemm"):
        assert f"UI8_API int {sym}(" in api
    assert f"return {cut.ABI_VERSION};" in api  # loader and library agree on the ABI
    assert "int epilogue" in api
    assert b.FAMILIES["sm75"].get("native") and not b.FAMILIES["sm80"].get("native")
    assert any(e == cut.EPI_NATIVE for *_, e in b.variants(b.FAMILIES["sm75"]))


def test_python_kinds_match_the_library_kinds():
    b = _load_build()
    assert cut._kind(torch.float32) == b.KIND["float"]
    assert cut._kind(torch.bfloat16) == b.KIND["cutlass::bfloat16_t"]
    assert cut._kind(torch.float16) == b.KIND["cutlass::half_t"]
    assert set(b.FAMILY_ID) == set(b.FAMILIES) and set(b.FAMILY_ID.values()) == {75, 80, 100}
    assert cut.family((7, 5)) == b.FAMILY_ID["sm75"] and cut.family((8, 9)) == b.FAMILY_ID["sm80"]
    # sm_100 routes live in diffusion_int8_sm100, not here.
    assert cut.family((10, 0)) is None


@pytest.mark.skipif(not _cpu_int_mm_ok(), reason = "torch._int_mm needs CPU support")
def test_native_reference_is_the_native_linears_epilogue():
    a, w, _xs, _ws, _ = _operands(40, 32, 64, torch.float32, torch.float32, False)
    xs = torch.rand(40, 1) * 1e-3 + 1e-6
    ws = torch.rand(32) * 1e-3 + 1e-6
    acc = torch._int_mm(a, w.t())
    want = (
        torch.mul(acc, xs).mul_(ws).to(torch.float16)
    )  # NativeWeightOnlyLinear._int_mm_rows, no bias
    got = cut.reference_native(a, w, xs, ws, torch.float16)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_native_plan_needs_fp16_no_bias_and_a_won_race(monkeypatch):
    w = torch.zeros(64, 64, dtype = torch.int8)
    cut._NATIVE_PLAN.clear()
    cut.native_prepare(w, torch.float16, False)  # CPU weight: nothing raced
    cut.native_prepare(w, torch.bfloat16, False)
    assert cut._NATIVE_PLAN == {}
    cut._NATIVE_PLAN[(None, 64, 64)] = {512: None, 4096: 2}
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    xs = torch.ones(2000, 1)
    assert cut.native_tile(torch.zeros(2000, 64, dtype = torch.int8), w, xs, torch.ones(64)) == 2
    assert (
        cut.native_tile(torch.zeros(100, 64, dtype = torch.int8), w, xs[:100], torch.ones(64)) is None
    )
    assert (
        cut.native_tile(torch.zeros(2000, 64, dtype = torch.int8), w, xs.half(), torch.ones(64))
        is None
    )
    cut._NATIVE_PLAN.clear()


# ------------------------------------------------------------------------------------------------- GPU (needs the lib)

_GPU = pytest.mark.skipif(
    not (torch.cuda.is_available() and _REAL_LIB),
    reason = "needs CUDA and UNSLOTH_DIFFUSION_INT8_CUTLASS_LIB",
)


@pytest.fixture
def real_lib(monkeypatch):
    monkeypatch.setenv(cut.CUTLASS_LIB_ENV, _REAL_LIB)
    cut.library.cache_clear()
    cut.tiles.cache_clear()
    cut._PROBED.clear()


@_GPU
def test_library_probe_and_bit_exact_launch(real_lib):
    cap = torch.cuda.get_device_capability(0)
    fam = cut.family(cap)
    if fam is None:
        pytest.skip("arch outside the library")
    assert cut.library() is not None, cut.load_error()
    ok = cut.probed_tiles(0)
    assert ok, "no tile passed the bit-exact probe"
    out = cut.out_dtype_for(fam)
    for xs_dt, ws_dt in cut._scale_dtypes(fam):
        for bias in (False, True):
            a, w, xs, ws, b = _operands(1031, 528, 1040, xs_dt, ws_dt, bias, out = out)
            if fam == 75:
                xs = xs * 0.01
            a, w, xs, ws = a.cuda(), w.cuda(), xs.cuda(), ws.cuda()
            b = b.cuda() if b is not None else None
            ref = cut.reference(a, w, xs, ws, b, out)
            for tile in ok:
                y = cut.launch(a, w, xs, ws, b, fam, tile, out)
                assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), (
                    tile,
                    xs_dt,
                    ws_dt,
                    bias,
                )
    if fam == 75:  # the native W8A8 Linear's epilogue
        a, w, _x, _w, _ = _operands(1031, 528, 1040, torch.float32, torch.float32, False, out = out)
        a, w = a.cuda(), w.cuda()
        xs = (torch.rand(1031) * 1e-4 + 1e-6).cuda()
        ws = (torch.rand(528) * 1e-3 + 1e-6).cuda()
        ref = cut.reference_native(a, w, xs, ws, out)
        for tile in ok:
            y = cut.launch(a, w, xs, ws, None, fam, tile, out, cut.EPI_NATIVE)
            assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), tile


@_GPU
def test_launch_records_into_a_cuda_graph(real_lib):
    fam = cut.family(torch.cuda.get_device_capability(0))
    if fam is None or not cut.probed_tiles(0):
        pytest.skip("no probed tile")
    out = cut.out_dtype_for(fam)
    xs_dt, ws_dt = cut._scale_dtypes(fam)[0]
    a, w, xs, ws, _ = _operands(256, 256, 256, xs_dt, ws_dt, False, out = out)
    a, w, xs, ws = a.cuda(), w.cuda(), (xs * 0.01).cuda(), ws.cuda()
    tile = cut.probed_tiles(0)[0]
    cut.launch(a, w, xs, ws, None, fam, tile, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = cut.launch(a, w, xs, ws, None, fam, tile, out)
    a.copy_(torch.randint(-127, 128, a.shape, dtype = torch.int8, device = "cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        y.view(torch.int16), cut.reference(a, w, xs, ws, None, out).view(torch.int16)
    )


def test_a_later_load_plans_only_its_new_shapes(monkeypatch):
    class _W:
        def __init__(self, n, k):
            self.qdata = torch.zeros(n, k, dtype = torch.int8)
            self.scale = torch.ones(n, 1, dtype = torch.bfloat16)

    def _rec(n, k):
        return (torch.nn.Linear(k, n, bias = False), ("v2", None, None, _W(n, k)))

    a, b = _rec(64, 32), _rec(128, 64)
    key_a = g8._cut_key(64, 32, torch.float32, torch.bfloat16, False)
    key_b = g8._cut_key(128, 64, torch.float32, torch.bfloat16, False)
    table = {
        "ck": {
            repr(key_a): {"512": 1, "4096": 1, "16384": 1},
            repr(key_b): {"512": 2, "4096": 2, "16384": None},
        }
    }
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2))
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "ck")
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: table)
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: None)
    monkeypatch.setattr(g8, "_xs_dtype", lambda *a_: torch.float32)
    races = []
    monkeypatch.setattr(cut, "race", lambda *a_, **k_: races.append(a_) or {"tile": None})

    assert set(g8._cutlass_plan(0, [a], True)) == {key_a}
    assert set(g8._cutlass_plan(0, [a, b], True)) == {key_a, key_b}
    assert g8._CUT_PLAN[0][key_b] == {512: 2, 4096: 2, 16384: None} and not races


def _huge_plan(monkeypatch, entry, rows):
    a, w, xs, ws, b = _operands(rows, 64, 64, torch.bfloat16, torch.bfloat16, False)
    key = g8._cut_key(64, 64, xs.dtype, ws.dtype, False)
    g8._CUT_PLAN[None] = {key: dict(entry)}
    g8._CUT_FAMILY[None] = 80
    monkeypatch.setattr(cut, "eligible", lambda *a_: True)
    calls = []

    def fake_launch(a_, w_, xs_, ws_, b_, fam, tile, out):
        calls.append((tile, a_.shape[0]))
        return torch.zeros(a_.shape[0], w_.shape[0], dtype = out)

    monkeypatch.setattr(cut, "launch", fake_launch)
    return (a, w, xs, ws, b), calls


def test_video_token_counts_take_the_huge_race_winner(monkeypatch):
    # A100, H3 960x544x124 (19318 rows): the 4096-row winner (unswizzled) is 20-55% slower than today's path there
    (a, w, xs, ws, b), calls = _huge_plan(monkeypatch, {512: None, 4096: 3, 16384: 5}, 9000)
    g8._run(a, w, xs, ws, b)
    g8._run(a[:1100], w, xs[:1100], ws, b)
    assert calls == [(5, 9000), (3, 1100)]


def test_a_lost_huge_race_keeps_todays_path_at_video_token_counts(monkeypatch):
    (a, w, xs, ws, b), calls = _huge_plan(monkeypatch, {512: None, 4096: 3, 16384: None}, 9000)
    y = g8._run(a, w, xs, ws, b)
    assert not calls
    assert torch.equal(y.view(torch.int16), g8.reference(a, w, xs, ws, b).view(torch.int16))
    g8._run(a[:1100], w, xs[:1100], ws, b)
    assert calls == [(3, 1100)]


def test_huge_race_kill_switch_restores_the_4096_winner(monkeypatch):
    monkeypatch.setenv(cut.HUGE_RACE_ENV, "0")
    assert cut.race_points() == cut._RACE_M
    (a, w, xs, ws, b), calls = _huge_plan(monkeypatch, {512: None, 4096: 3}, 9000)
    g8._run(a, w, xs, ws, b)
    assert calls == [(3, 9000)]


def test_a_huge_only_win_still_routes_through_the_op():
    key = g8._cut_key(64, 128, torch.bfloat16, torch.float32, True)
    g8._CUT_PLAN[0] = {key: {512: None, 4096: None, 16384: 2}}
    assert g8._cutlass_fused(0, 64, 128, torch.bfloat16, torch.float32, True)
    g8._CUT_PLAN[0] = {key: {512: 1, 4096: None, 16384: None}}
    assert not g8._cutlass_fused(0, 64, 128, torch.bfloat16, torch.float32, True)


def _plan_env(monkeypatch, fits):
    class _W:
        def __init__(self, n, k):
            self.qdata = torch.zeros(n, k, dtype = torch.int8)
            self.scale = torch.ones(n, 1, dtype = torch.bfloat16)

    rec = (torch.nn.Linear(32, 64, bias = False), ("v2", None, None, _W(64, 32)))
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2))
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "ck")
    # a cache from before the huge race point re-races
    key = g8._cut_key(64, 32, torch.float32, torch.bfloat16, False)
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: {"ck": {repr(key): {"512": 1, "4096": 1}}})
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: None)
    monkeypatch.setattr(g8, "_xs_dtype", lambda *a_: torch.float32)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a_: fits)
    # the race operands stay on the CPU here (fake race below)
    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a_, **k_: self
        if a_ and isinstance(a_[0], torch.device)
        else to(self, *a_, **k_),
    )
    raced = []

    def fake_race(index, w, ws, bias, xs_dt, today, m, *a_, **k_):
        raced.append(m)
        return {"tile": {512: None, 4096: 1, 16384: 2}[m], "us": {}}

    monkeypatch.setattr(cut, "race", fake_race)
    return rec, key, raced


def test_the_plan_races_video_token_counts(monkeypatch):
    rec, key, raced = _plan_env(monkeypatch, True)
    g8._cutlass_plan(0, [rec], True)
    assert raced == [512, 4096, 16384]
    assert g8._CUT_PLAN[0][key] == {512: None, 4096: 1, 16384: 2}


def test_no_room_for_the_huge_race_keeps_todays_path_there(monkeypatch):
    rec, key, raced = _plan_env(monkeypatch, False)
    g8._cutlass_plan(0, [rec], True)
    assert raced == [512, 4096]
    assert g8._CUT_PLAN[0][key] == {512: None, 4096: 1, 16384: None}


def test_a_huge_race_skipped_for_memory_is_raced_again_on_a_later_load(monkeypatch):
    """No room for the 16384-row race is not a lost race: the next load (memory back) races that point alone."""
    rec, key, raced = _plan_env(monkeypatch, False)
    table = {"ck": {}}
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: {k_: dict(v) for k_, v in table.items()})
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: table.update(t))
    g8._cutlass_plan(0, [rec], True)
    assert raced == [512, 4096]
    assert g8._CUT_PLAN[0][key] == {512: None, 4096: 1, 16384: None}
    # a fresh process with the room back
    g8._CUT_PLAN.clear()
    g8._CUT_DONE.clear()
    g8._CUT_RACES.clear()
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a_: True)
    del raced[:]
    g8._cutlass_plan(0, [rec], True)
    assert raced == [16384]
    assert g8._CUT_PLAN[0][key] == {512: None, 4096: 1, 16384: 2}
    # the completed race is what the next load reads
    g8._CUT_PLAN.clear()
    g8._CUT_DONE.clear()
    del raced[:]
    g8._cutlass_plan(0, [rec], True)
    assert not raced and g8._CUT_PLAN[0][key] == {512: None, 4096: 1, 16384: 2}


def test_a_lost_huge_race_is_still_read_from_the_cache(monkeypatch):
    rec, key, raced = _plan_env(monkeypatch, True)
    table = {"ck": {repr(key): {"512": None, "4096": 1, "16384": None}}}
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: table)
    g8._cutlass_plan(0, [rec], True)
    assert not raced and g8._CUT_PLAN[0][key] == {512: None, 4096: 1, 16384: None}


def test_the_kernel_sources_do_not_shadow_the_kernels_package():
    # CI and Studio put studio/ on sys.path, where a studio/kernels folder imports as the HF ``kernels`` package.
    studio = Path(__file__).resolve().parents[2]
    assert _BUILD.is_file() and not (studio / "kernels").exists()


def test_race_cache_key_tracks_the_sustained_timing_mode(monkeypatch):
    """A plan raced with sustained timing is not reused after it is switched off, and the other way round."""
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA L4")
    monkeypatch.setattr(cut, "library_path", lambda: None)
    monkeypatch.delenv(cut.SUSTAINED_ENV, raising = False)
    default = g8._cut_cache_key(0)
    monkeypatch.setenv(cut.SUSTAINED_ENV, "0")
    off = g8._cut_cache_key(0)
    assert default and off and default != off
    monkeypatch.setenv(cut.SUSTAINED_ENV, "1")
    assert g8._cut_cache_key(0) == default
    monkeypatch.setenv(cut.SUSTAINED_ENV, "huge")
    huge = g8._cut_cache_key(0)
    assert huge and huge not in (default, off)


def _paired_race_env(
    monkeypatch,
    sustained: dict,
    pairs: dict,
    short: dict | None = None,
):
    """Short and sustained timings as given; ``pairs``: each candidate followed by one call of today's path (the
    (today, today) pair under "today"). Returns the list of name sets each kind of timing saw."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 9))
    monkeypatch.setattr(cut, "probed_tiles", lambda i: (0, 1))
    monkeypatch.setattr(cut, "has_kernel", lambda *a: True)
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    short = short or {0: 80.0, 1: 95.0, "today": 100.0}
    monkeypatch.setattr(cut, "time_us", lambda fns, **k: {n: short[n] for n in fns})
    seen = {"sustained": [], "paired": []}
    calls = []

    def fake_sustained(fns, **k):
        # a pair's lambda calls the candidate then today's path: tell the two kinds apart by what one call runs
        calls.clear()
        next(iter(fns.values()))()
        kind = "paired" if len(calls) == 2 else "sustained"
        seen[kind].append(sorted(map(str, fns)))
        return {n: (pairs if kind == "paired" else sustained)[n] for n in fns}

    monkeypatch.setattr(cut, "time_sustained_us", fake_sustained)
    monkeypatch.setattr(cut, "launch", lambda *a, **k: calls.append("cut"))
    w = torch.zeros(64, 64, dtype = torch.int8)
    ws = torch.ones(64, dtype = torch.bfloat16)
    return w, ws, seen, (lambda *a: calls.append("today"))


def test_paired_cost_is_the_pair_minus_one_call_of_todays_path(monkeypatch):
    monkeypatch.setattr(
        cut, "time_sustained_us", lambda fns, **k: {"today": 200.0, 0: 230.0, 1: 180.0}
    )
    got = cut.paired_cost_us({"today": lambda: None, 0: lambda: None, 1: lambda: None}, "today")
    assert got == {"today": 100.0, 0: 130.0, 1: 80.0}


def test_paired_timing_frees_the_candidate_output_before_todays_path(monkeypatch):
    import gc
    import weakref

    seen = {"live": []}
    last = {}

    def cand():
        out = torch.empty(4)
        last["ref"] = weakref.ref(out)
        return out

    def today():
        gc.collect()
        ref = last.pop("ref", None)
        if ref is not None:
            seen["live"].append(ref() is not None)
        return torch.empty(4)

    def run_each(fns, **_k):
        for fn in fns.values():
            fn()
        return {name: 1.0 for name in fns}

    monkeypatch.setattr(cut, "time_sustained_us", run_each)
    cut.paired_cost_us({"today": today, 0: cand}, "today")
    assert seen["live"] == [False]


def test_a_sustained_winner_that_slows_the_shared_clock_keeps_todays_path(monkeypatch):
    """R9 (RTX 6000 Ada, 300 W): tile 0 is 10% faster than the Triton path timed alone, back to back, but a pair of
    (tile 0, today's path) takes longer than two calls of today's path: in the step it lowers the clock of what runs
    around it more than it saves. The video slot must keep today's path."""
    w, ws, seen, today = _paired_race_env(
        monkeypatch,
        sustained = {0: 90.0, 1: 99.0, "today": 100.0},
        pairs = {0: 215.0, "today": 200.0},
    )
    r = cut.race(0, w, ws, None, torch.bfloat16, today, cut._RACE_M_HUGE)
    assert r["tile"] is None and r["paired_veto"] == 0
    assert r["paired_us"] == {"today": 100.0, "0": 115.0}
    assert seen["paired"] == [["0", "today"]]  # only the sustained winners are paired


def test_a_winner_that_also_wins_paired_is_kept(monkeypatch):
    """A100 (400 W, clock about 1290 MHz on every tile): the CUTLASS tile wins alone and in the pair."""
    w, ws, seen, today = _paired_race_env(
        monkeypatch,
        sustained = {0: 92.0, 1: 95.0, "today": 100.0},
        pairs = {0: 191.0, 1: 197.0, "today": 200.0},
    )
    r = cut.race(0, w, ws, None, torch.bfloat16, today, cut._RACE_M_HUGE)
    assert r["tile"] == 0 and "paired_veto" not in r and seen["paired"] == [["0", "1", "today"]]


def test_paired_timing_can_hand_the_slot_to_another_winner(monkeypatch):
    w, ws, seen, today = _paired_race_env(
        monkeypatch,
        sustained = {0: 90.0, 1: 95.0, "today": 100.0},
        pairs = {0: 205.0, 1: 194.0, "today": 200.0},
    )
    r = cut.race(0, w, ws, None, torch.bfloat16, today, cut._RACE_M_HUGE)
    assert r["tile"] == 1 and r["paired_veto"] == 0


def test_no_sustained_winner_runs_no_paired_timing(monkeypatch):
    w, ws, seen, today = _paired_race_env(
        monkeypatch,
        sustained = {0: 125.0, 1: 110.0, "today": 100.0},
        pairs = {},
    )
    r = cut.race(0, w, ws, None, torch.bfloat16, today, cut._RACE_M_HUGE)
    assert r["tile"] is None and not seen["paired"] and "paired_us" not in r


def test_a_race_decided_on_short_timings_is_not_paired(monkeypatch):
    """A steady clock (today's path back to back within 5% of its short timing) keeps the 4096-row race on short
    timings (#18149) and its winners: on A100 a pair check there dropped or swapped real 4096-row wins."""
    w, ws, seen, today = _paired_race_env(
        monkeypatch,
        sustained = {0: 90.0, 1: 99.0, "today": 101.0},
        pairs = {0: 230.0, 1: 240.0, "today": 200.0},
    )
    r = cut.race(0, w, ws, None, torch.bfloat16, today, max(cut._RACE_M))
    assert r["tile"] == 0 and r["sustained"] is False and not seen["paired"]


def test_a_4096_row_race_on_a_moving_clock_keeps_its_sustained_winner(monkeypatch):
    """Image row counts are not paired: on L4 (clock moving, so the 4096-row race is sustained) the pair check vetoed
    FLUX.2 klein 4B and Qwen-Image-2.1 winners and the arm with the most vetoes ran slowest."""
    w, ws, seen, today = _paired_race_env(
        monkeypatch,
        sustained = {0: 80.0, 1: 85.0, "today": 88.0},
        pairs = {0: 190.0, 1: 186.0, "today": 176.0},
    )
    r = cut.race(0, w, ws, None, torch.bfloat16, today, max(cut._RACE_M))
    assert r["sustained"] is True and r["tile"] == 0 and not seen["paired"]
    assert not cut.paired_for(4608) and cut.paired_for(cut._RACE_M_HUGE)


def test_paired_kill_switch_keeps_the_sustained_winner(monkeypatch):
    w, ws, seen, today = _paired_race_env(
        monkeypatch,
        sustained = {0: 90.0, 1: 99.0, "today": 100.0},
        pairs = {0: 215.0, "today": 200.0},
    )
    monkeypatch.setenv(cut.PAIRED_ENV, "0")
    r = cut.race(0, w, ws, None, torch.bfloat16, today, cut._RACE_M_HUGE)
    assert r["tile"] == 0 and not seen["paired"]


def test_race_cache_key_tracks_the_paired_check(monkeypatch):
    """Verdicts raced before the pair check (R9's 313 CUTLASS Linears on H3 video) are raced again, and a plan
    raced with the check off is not reused once it is on."""
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA L4")
    monkeypatch.setattr(cut, "library_path", lambda: None)
    monkeypatch.delenv(cut.PAIRED_ENV, raising = False)
    default = g8._cut_cache_key(0)
    monkeypatch.setenv(cut.PAIRED_ENV, "0")
    off = g8._cut_cache_key(0)
    assert default and off and default != off and "paired=True" in default


def _clock_card(
    monkeypatch,
    table,
    key = "ck",
):
    monkeypatch.setattr(cut, "_CLOCK_STABLE", {})
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: key)
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: {k_: v for k_, v in table.items()})
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: table.clear() or table.update(t))


def _large_weight():
    n = k = 3072  # FLUX.2 klein's hidden size: at the clock check's weight floor
    return torch.zeros(n, k, dtype = torch.int8), torch.ones(n, dtype = torch.bfloat16)


def test_a_clock_stable_card_times_sustained_once(monkeypatch):
    """r32-neon8#1: the sustained timings (2 s a point) decide nothing on a card whose clock holds (A100: short
    timings decide); the first large race checks the clock, later races below _HUGE_M on that card skip them."""
    _w, _ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = 101.0)
    table: dict = {}
    _clock_card(monkeypatch, table)
    w, ws = _large_weight()
    first = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert first["tile"] == 0 and first["sustained"] is False and len(sustained) == 1
    assert table["ck|clock"] == {"stable": True, "drift": 0.01, "m": 4096, "nk": 3072 * 3072}
    second = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, 4224)
    assert second["tile"] == 0 and second["clock"] == "stable" and len(sustained) == 1
    # the 16384-row race keeps its sustained timings on every card
    huge = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, cut._RACE_M_HUGE)
    assert huge["sustained"] is True and len(sustained) == 2
    # a new process reads the stored verdict: no sustained timing below _HUGE_M at all
    monkeypatch.setattr(cut, "_CLOCK_STABLE", {})
    third = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert third["clock"] == "stable" and len(sustained) == 2


@pytest.mark.parametrize("today_sustained", [88.0, 96.5])
def test_a_moving_clock_keeps_sustained_timings_on_every_race(monkeypatch, today_sustained):
    """L4 at 72 W (12% drift) and a card in between (3.5%, inside _CLOCK_DRIFT but over half of it): every race
    still times sustained and decides as before."""
    _w, _ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = today_sustained)
    table: dict = {}
    _clock_card(monkeypatch, table)
    w, ws = _large_weight()
    want = None if today_sustained == 88.0 else 0
    for m in (4096, 4224, 4096):
        r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, m)
        assert r["tile"] == want and "clock" not in r
    assert len(sustained) == 3 and table["ck|clock"]["stable"] is False


def test_a_small_weight_never_decides_the_clock(monkeypatch):
    w, ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = 100.0)
    table: dict = {}
    _clock_card(monkeypatch, table)
    for _ in range(2):
        cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert len(sustained) == 2 and "ck|clock" not in table


def test_the_clock_verdict_is_per_card_and_power_limit(monkeypatch):
    """Keyed by the race cache key (card name, capability, power limit, driver, toolchain, race sources)."""
    _w, _ws, sustained = _burst_vs_sustained(monkeypatch, today_sustained = 88.0)
    table = {"ck|clock": {"stable": True}}
    _clock_card(monkeypatch, table, key = "other-card-or-power-limit")
    w, ws = _large_weight()
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert r["tile"] is None and r["sustained"] is True and len(sustained) == 1
    _clock_card(monkeypatch, table, key = "ck")
    r = cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, max(cut._RACE_M))
    assert r["clock"] == "stable" and len(sustained) == 1
