# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Routing of the B200 (sm_100) int8 kernels; the ``_GPU`` tests at the bottom need a B200 and the library."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_convrot_quant as cq  # noqa: E402
from core.inference import diffusion_int8_cutlass as cut  # noqa: E402
from core.inference import diffusion_int8_gemm as g8  # noqa: E402
from core.inference import diffusion_int8_sm100 as sm100  # noqa: E402

_TILE_IDS = sm100.tile_ids  # cached original: tests monkeypatch sm100.tile_ids
_ROTQ_FN = sm100._rotq_fn
_NATIVE = Path(__file__).resolve().parents[2] / "native_kernels" / "int8_gemm"
_BUILD = _NATIVE / "build.py"


def _load_build(path = _BUILD, name = "i8gemm_build_sm100"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (sm100.SM100_ENV, cut.CUTLASS_ENV, cut.CUTLASS_LIB_ENV, g8.INT8_GEMM_ENV):
        monkeypatch.delenv(env, raising = False)
    _TILE_IDS.cache_clear()
    _ROTQ_FN.cache_clear()
    sm100._GEMM_OK.clear()
    sm100._ROTQ_OK.clear()
    g8._SM100_CARDS.clear()
    saved = dict(cq._H16_DEVICE), dict(cq._SWIGLU_DEVICE)
    # sm100_arm rebinds these globals; monkeypatch restores them at teardown
    monkeypatch.setattr(cq, "_ROTQ_HANDLE", cq._ROTQ_HANDLE)
    monkeypatch.setattr(cq, "_SWIGLU_HANDLE", cq._SWIGLU_HANDLE)
    yield
    _TILE_IDS.cache_clear()
    _ROTQ_FN.cache_clear()
    sm100._GEMM_OK.clear()
    sm100._ROTQ_OK.clear()
    g8._SM100_CARDS.clear()
    cq._H16_DEVICE.clear()
    cq._H16_DEVICE.update(saved[0])
    cq._SWIGLU_DEVICE.clear()
    cq._SWIGLU_DEVICE.update(saved[1])


_ALL_TILES = {t[6] for t in sm100._TILE_RULES}


def _fake_library(monkeypatch, tiles = None):
    tiles = sorted(_ALL_TILES) if tiles is None else tiles
    monkeypatch.setattr(sm100, "tile_ids", lambda: {t: i for i, t in enumerate(tiles)})


@pytest.mark.parametrize(
    "cap, ok",
    [
        ((10, 0), True),
        ((10, 3), False),
        ((12, 0), False),
        ((12, 1), False),
        ((9, 0), False),
        ((8, 9), False),
        ((8, 0), False),
        ((7, 5), False),
        (None, False),
    ],  # fmt: skip
)
def test_only_b200_takes_the_sm100_kernels(cap, ok):
    assert sm100.arch_ok(cap) is ok


def test_switches(monkeypatch):
    _fake_library(monkeypatch)
    assert sm100.wanted((10, 0))
    monkeypatch.setenv(sm100.SM100_ENV, "0")
    assert sm100.mode() == "off" and not sm100.wanted((10, 0))
    monkeypatch.setenv(sm100.SM100_ENV, "1")
    assert sm100.mode() == "force" and sm100.wanted((10, 0))
    monkeypatch.delenv(sm100.SM100_ENV)
    monkeypatch.setenv(g8.INT8_GEMM_ENV, "0")
    assert not sm100.wanted((10, 0))
    monkeypatch.delenv(g8.INT8_GEMM_ENV)
    monkeypatch.setenv(cut.CUTLASS_ENV, "0")
    assert not sm100.wanted((10, 0))


def test_no_family_100_in_the_library_keeps_mains_path(monkeypatch):
    monkeypatch.setattr(sm100, "tile_ids", lambda: {})
    assert not sm100.wanted((10, 0))
    assert sm100.tile_for(4176, 3072, 3072) is None


class Flux3Transformer2DModel(torch.nn.Module):
    pass


class QwenImage21Transformer2DModel(torch.nn.Module):
    pass


def test_measured_families_only(monkeypatch):
    assert sm100.family_ok(Flux3Transformer2DModel())
    assert not sm100.family_ok(QwenImage21Transformer2DModel())
    monkeypatch.setenv(sm100.SM100_ENV, "1")
    assert sm100.family_ok(QwenImage21Transformer2DModel())
    for name in (
        "MiniMaxH3ImageTransformer2DModel",
        "MiniMaxH3Transformer3DModel",
        "LTX2VideoTransformer3DModel",
    ):
        assert name in sm100.FAMILIES


@pytest.mark.parametrize(
    "m, n, k, tile",
    [
        (4176, 3072, 3072, sm100.T256x128),
        (4176, 9216, 3072, sm100.T256x256),
        (4176, 18432, 3072, sm100.T256x256),
        (4176, 3072, 9216, sm100.T256x256),
        (4160, 21504, 5376, sm100.T256x256),
        (4160, 5376, 7168, sm100.T256x256),
        (4160, 28672, 5376, sm100.T256x256),
        (4160, 5376, 14336, sm100.T256x256),
        (3456, 4096, 4096, sm100.T256x128),
        (3456, 16384, 4096, sm100.T256x256),
        (3456, 4096, 16384, sm100.T128x256),
        (1037, 2048, 2048, sm100.T128x64),
        (1037, 8192, 2048, sm100.T128x128),
        (1037, 2048, 8192, sm100.T128x128),
        (77, 3072, 3072, sm100.T128x64),
        (1, 512, 1024, sm100.T128x64),
    ],
)
def test_static_tile_table(monkeypatch, m, n, k, tile):
    _fake_library(monkeypatch)
    ids = sm100.tile_ids()
    assert sm100.tile_for(m, n, k) == ids[tile]


def test_every_table_tile_is_built():
    b = _load_build()
    built = {tuple(t[:6]) for t in b.FAMILIES["sm100"]["tiles"]}
    assert _ALL_TILES <= built
    assert b.FAMILIES["sm100"]["gencode"] == ("100a",)  # tcgen05: B200 SASS only
    assert b.FAMILY_ID["sm100"] == sm100.FAMILY


def test_build_generator_sm100_family():
    b = _load_build()
    fam = b.FAMILIES["sm100"]
    n_var = len(b.variants(fam))
    assert n_var == 8 and not fam.get("native")
    for i in range(len(fam["tiles"])):
        src = b.tile_tu("sm100", fam, i)
        assert src.count("return &ui8s::FusedGemm<") == n_var
        assert '#include "i8gemm_sm100.cuh"' in src and "i8gemm_impl.cuh" not in src
    api = b.api_tu()
    assert "UI8_API int ui8_rotq(" in api and "return ui8_sm100_rotq(" in api
    for header in ("i8gemm_sm100.cuh", "i8rotq_impl.cuh"):
        assert (_NATIVE / header).is_file()


def test_build_without_sm100_still_exports_ui8_rotq():
    b = _load_build(name = "i8gemm_build_sm100_off")
    del b.FAMILIES["sm100"]
    api = b.api_tu()
    assert (
        "UI8_API int ui8_rotq(" in api
        and "ui8_sm100_rotq" not in api
        and "return ui8::kNoKernel;" in api
    )


def test_sm75_sm80_sources_are_unchanged_from_main():
    """Families 75 / 80 and ``i8gemm_impl.cuh`` match origin/main."""
    try:
        base = subprocess.run(
            [
                "git",
                "-C",
                str(_NATIVE),
                "show",
                "origin/main:studio/native_kernels/int8_gemm/build.py",
            ],
            capture_output = True,
            text = True,
            check = True,
        ).stdout
    except Exception:  # noqa: BLE001
        pytest.skip(
            reason = "needs origin/main fetched: the sm75 / sm80 byte-identity check diffs against it"
        )
    path = Path(__file__).with_name("_base_i8gemm_build.py")
    try:
        path.write_text(base)
        old = _load_build(path, "i8gemm_build_base")
    finally:
        path.unlink(missing_ok = True)
    new = _load_build(name = "i8gemm_build_head")
    for name in ("sm75", "sm80"):
        assert old.FAMILIES[name] == new.FAMILIES[name]
        for i in range(len(old.FAMILIES[name]["tiles"])):
            assert old.tile_tu(name, old.FAMILIES[name], i) == new.tile_tu(
                name, new.FAMILIES[name], i
            )
    assert (_NATIVE / "i8gemm_impl.cuh").read_text() == subprocess.run(
        [
            "git",
            "-C",
            str(_NATIVE),
            "show",
            "origin/main:studio/native_kernels/int8_gemm/i8gemm_impl.cuh",
        ],
        capture_output = True,
        text = True,
        check = True,
    ).stdout


def _cap(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)


def test_route_arms_a_b200_card_for_a_measured_denoiser(monkeypatch):
    _cap(monkeypatch, (10, 0))
    _fake_library(monkeypatch)
    monkeypatch.setattr(sm100, "gemm_ok", lambda index: True)
    assert g8._sm100_route(0, Flux3Transformer2DModel())
    assert 0 in g8._SM100_CARDS


def test_route_keeps_qwen_image_21_on_mains_path(monkeypatch):
    _cap(monkeypatch, (10, 0))
    _fake_library(monkeypatch)
    monkeypatch.setattr(sm100, "gemm_ok", lambda index: True)
    g8._SM100_CARDS.add(0)
    cq._H16_DEVICE[0] = cq._SM100_ROTQ
    cq._SWIGLU_DEVICE[0] = True
    assert not g8._sm100_route(0, QwenImage21Transformer2DModel())
    assert 0 not in g8._SM100_CARDS
    assert (
        0 not in cq._H16_DEVICE and 0 not in cq._SWIGLU_DEVICE
    )  # a stale arming from an earlier FLUX.3 load is cleared


def test_route_never_probes_off_b200(monkeypatch):
    calls = []
    monkeypatch.setattr(sm100, "gemm_ok", lambda index: calls.append(index) or True)
    _fake_library(monkeypatch)
    for cap in ((8, 0), (8, 9), (12, 0), (10, 3), (7, 5)):
        _cap(monkeypatch, cap)
        assert not g8._sm100_route(0, Flux3Transformer2DModel())
    assert not calls and not g8._SM100_CARDS


def test_failed_probe_keeps_mains_path(monkeypatch):
    _cap(monkeypatch, (10, 0))
    _fake_library(monkeypatch)
    monkeypatch.setattr(sm100, "gemm_ok", lambda index: False)
    assert not g8._sm100_route(0, Flux3Transformer2DModel())
    assert not g8._SM100_CARDS


def test_out_of_memory_probe_is_not_a_verdict(monkeypatch):
    _cap(monkeypatch, (10, 0))
    _fake_library(monkeypatch)

    def oom_probe(index, family, tile, pairs):
        cut._PROBE_OOMS[0] += 1
        return False

    monkeypatch.setattr(cut, "_probe_tile", oom_probe)
    assert not sm100.gemm_ok(0) and 0 not in sm100._GEMM_OK
    monkeypatch.setattr(cut, "_probe_tile", lambda index, family, tile, pairs: True)
    assert sm100.gemm_ok(0) and sm100._GEMM_OK[0] is True

    def oom_rotq(index, swiglu):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(sm100, "rotq_wanted", lambda cap: True)
    monkeypatch.setattr(sm100, "_rotq_probe", oom_rotq)
    assert sm100.rotq_ok(0) == (False, False) and 0 not in sm100._ROTQ_OK


class _Rows:
    """A bf16 CUDA-looking [M, K] view (never launched)."""

    def __init__(
        self,
        row_stride,
        k = 512,
    ):
        self.shape = (4, k)
        self.dtype = torch.bfloat16
        self.is_cuda = True
        self._row = row_stride

    def dim(self):
        return 2

    def stride(self, i):
        return 1 if i == -1 else self._row

    def data_ptr(self):
        return 4096


def test_rotation_refuses_overlapping_rows():
    assert sm100.rotq_supported(_Rows(512))
    assert not sm100.rotq_supported(_Rows(0))  # an expanded row: the kernel refuses ldx < K
    assert not sm100.rotq_supported(_Rows(256))


class _Dev:
    index = 0


class _T:
    """Just enough of a CUDA tensor for ``_run``'s routing (never computed)."""

    def __init__(self):
        self.device = _Dev()
        self.shape = (8, 16)

    def stride(self, i):
        return 1


def test_gemm_op_routes_to_the_sm100_kernel(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(sm100, "gemm", lambda *a: sentinel)
    g8._SM100_CARDS.add(0)
    assert g8._run(_T(), _T(), _T(), _T(), None) is sentinel


def test_gemm_op_falls_back_to_the_stock_epilogue(monkeypatch):
    stock = object()
    monkeypatch.setattr(sm100, "gemm", lambda *a: None)
    monkeypatch.setattr(g8, "reference", lambda *a: stock)
    monkeypatch.setattr(g8, "_cutlass_tile", lambda *a, **k: None)
    monkeypatch.setattr(g8, "tile_for", lambda *a: None)
    g8._SM100_CARDS.add(0)
    assert g8._run(_T(), _T(), _T(), _T(), None) is stock
    assert 0 in g8._SM100_CARDS


def test_failed_launch_retires_the_card(monkeypatch):
    stock = object()

    def boom(*a):
        raise RuntimeError("ui8_gemm tile 2: launch failed")

    monkeypatch.setattr(sm100, "gemm", boom)
    monkeypatch.setattr(g8, "reference", lambda *a: stock)
    monkeypatch.setattr(g8, "_cutlass_tile", lambda *a, **k: None)
    monkeypatch.setattr(g8, "tile_for", lambda *a: None)
    g8._SM100_CARDS.add(0)
    assert g8._run(_T(), _T(), _T(), _T(), None) is stock
    assert 0 not in g8._SM100_CARDS


def test_oom_is_raised_not_retired(monkeypatch):
    def oom(*a):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(sm100, "gemm", oom)
    g8._SM100_CARDS.add(0)
    with pytest.raises(torch.OutOfMemoryError):
        g8._run(_T(), _T(), _T(), _T(), None)
    assert 0 in g8._SM100_CARDS


def test_unarmed_card_never_reaches_the_kernel():
    x = torch.zeros(4, 16, dtype = torch.int8)
    assert sm100.gemm(x, x, torch.ones(4), torch.ones(4), None) is None


def test_rotation_dispatch_on_an_armed_card(monkeypatch):
    x = torch.zeros(4, 512, dtype = torch.bfloat16)
    got = []
    monkeypatch.setattr(sm100, "rotq_supported", lambda x2d, v2d = None: True)
    monkeypatch.setattr(sm100, "rotq", lambda x2d, kind, v2d = None: got.append(kind) or ("q", "s"))
    cq._H16_DEVICE[x.device.index] = cq._SM100_ROTQ
    assert cq._h16_launch(x, "v2") == ("q", "s") and got == ["v2"]


def test_rotation_falls_back_to_stock_when_the_kernel_does_not_cover_the_call(monkeypatch):
    x = torch.zeros(4, 512, dtype = torch.bfloat16)
    monkeypatch.setattr(sm100, "rotq_supported", lambda x2d, v2d = None: False)
    monkeypatch.setattr(cq, "rotquant_reference", lambda *a: ("stock", "scale"))
    cq._H16_DEVICE[x.device.index] = cq._SM100_ROTQ
    assert cq._h16_launch(x, "v1") == ("stock", "scale")


@pytest.mark.parametrize("arm", ["_arm_producer", "_arm_situ", "_arm_gelu"])
def test_producer_variants_stay_off_on_an_sm100_card(monkeypatch, arm):
    called = []
    for probe in ("_producer_probe", "_situ_probe", "_gelu_probe"):
        if hasattr(cq, probe):
            monkeypatch.setattr(cq, probe, lambda *a, **k: called.append(1) or True)
    cq._H16_DEVICE[0] = cq._SM100_ROTQ
    assert getattr(cq, arm)(0) is False
    assert not called


def test_sm100_arm_honours_the_rotation_switches(monkeypatch):
    monkeypatch.setattr(sm100, "rotq_ok", lambda index: (True, True))
    monkeypatch.setattr(cq, "_rotq_op", lambda: "op")
    monkeypatch.setattr(cq, "_swiglu_op", lambda: "swiglu_op")
    assert cq.sm100_arm(0)
    assert cq._H16_DEVICE[0] == cq._SM100_ROTQ and cq._SWIGLU_DEVICE[0] is True
    cq.sm100_disarm(0)
    monkeypatch.setenv(cq.INT8_ROTQUANT_H16_ENV, "0")
    assert not cq.sm100_arm(0) and 0 not in cq._H16_DEVICE
    monkeypatch.delenv(cq.INT8_ROTQUANT_H16_ENV)
    monkeypatch.setenv(cq.INT8_ROTQUANT_SWIGLU_ENV, "0")
    assert cq.sm100_arm(0) and cq._SWIGLU_DEVICE[0] is False


def test_failed_rotation_probe_arms_nothing(monkeypatch):
    monkeypatch.setattr(sm100, "rotq_ok", lambda index: (False, False))
    cq._H16_DEVICE[0] = cq._SM100_ROTQ
    assert not cq.sm100_arm(0)
    assert 0 not in cq._H16_DEVICE


def test_disarm_leaves_other_rotation_kernels_alone():
    cq._H16_DEVICE[0] = "tf32x3"
    cq._SWIGLU_DEVICE[0] = True
    cq.sm100_disarm(0)
    assert cq._H16_DEVICE[0] == "tf32x3" and cq._SWIGLU_DEVICE[0] is True


def test_rotq_kinds():
    assert sm100._kind("v1") == 0
    assert sm100._kind("v2") in (1, 2)
    assert sm100._kind("native") is None


import os  # noqa: E402

_REAL_LIB = os.environ.get(cut.CUTLASS_LIB_ENV)
_GPU = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and _REAL_LIB
        and tuple(torch.cuda.get_device_capability(0)) == (10, 0)
    ),
    reason = "needs a B200 and UNSLOTH_DIFFUSION_INT8_CUTLASS_LIB with family 100",
)


@pytest.fixture
def real_lib(monkeypatch):
    monkeypatch.setenv(cut.CUTLASS_LIB_ENV, _REAL_LIB)
    cut.library.cache_clear()
    cut.tiles.cache_clear()
    _TILE_IDS.cache_clear()
    _ROTQ_FN.cache_clear()
    yield
    cut.library.cache_clear()
    cut.tiles.cache_clear()


def _int8_operands(
    m,
    n,
    k,
    xs_dt,
    ws_dt,
    bias,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).cuda()
    w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).cuda()
    xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(xs_dt).cuda()
    ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).to(ws_dt).cuda()
    b = (torch.randn(n, generator = g) * 0.1).to(torch.bfloat16).cuda() if bias else None
    return a, w, xs, ws, b


@_GPU
@pytest.mark.parametrize(
    "m, n, k", [(4176, 3072, 3072), (333, 520, 1040), (17, 1024, 3072), (2050, 9216, 256)]
)
def test_gemm_is_bit_exact_with_the_stock_epilogue(real_lib, m, n, k):
    assert sm100.gemm_ok(0)
    for xs_dt in (torch.bfloat16, torch.float32):
        for ws_dt in (torch.bfloat16, torch.float32):
            for bias in (False, True):
                a, w, xs, ws, b = _int8_operands(m, n, k, xs_dt, ws_dt, bias)
                got = sm100.gemm(a, w, xs, ws, b)
                assert got is not None
                assert torch.equal(
                    got.view(torch.int16), g8.reference(a, w, xs, ws, b).view(torch.int16)
                )


@_GPU
def test_gemm_declines_what_it_does_not_cover(real_lib):
    assert sm100.gemm_ok(0)
    a, w, xs, ws, _ = _int8_operands(64, 520, 1040, torch.float32, torch.float32, False)
    assert sm100.gemm(a[:, :1032], w[:, :1032], xs, ws, None) is None
    assert sm100.gemm(a, w, xs.half(), ws, None) is None


@_GPU
def test_gemm_and_rotation_record_into_a_cuda_graph(real_lib):
    assert sm100.gemm_ok(0) and sm100.rotq_ok(0)[0]
    a, w, xs, ws, b = _int8_operands(300, 512, 1024, torch.float32, torch.bfloat16, True)
    x = torch.randn(300, 1024, device = "cuda", dtype = torch.bfloat16)
    ref = g8.reference(a, w, xs, ws, b)
    rq = sm100.rotq(x, "v2")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sm100.gemm(a, w, xs, ws, b)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sm100.gemm(a, w, xs, ws, b)
        q, sc = sm100.rotq(x, "v2")
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref) and torch.equal(q, rq[0]) and torch.equal(sc, rq[1])


@_GPU
@pytest.mark.parametrize("kind", ["v1", "v2"])
@pytest.mark.parametrize("swiglu", [False, True])
def test_rotation_is_within_the_rotq_h16_tolerance(real_lib, kind, swiglu):
    g = torch.Generator().manual_seed(5)
    for m, k in ((4176, 3072), (77, 9216), (5, 16384), (257, 5376)):
        x = cq._probe_input(m, k, g).cuda()
        v = cq._probe_input(m, k, g).cuda() if swiglu else None
        q, s = sm100.rotq(x, kind, v)
        rq, rs = cq.rotquant_reference(x, 256, kind, v)
        assert cq.codes_close(q, s, rq, rs), (m, k)
        assert float((q == rq).float().mean()) > 0.999


@_GPU
def test_compiled_swap_matches_eager_and_engages(real_lib, monkeypatch):
    """Swapped Linear under torch.compile: both kernels run, equal to eager, and within the stock int8 error."""
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    from core.inference.diffusion_convrot import _install_rotation

    monkeypatch.setenv(sm100.SM100_ENV, "1")  # this test model is not a measured denoiser class

    def make():
        torch.manual_seed(0)
        m = torch.nn.Sequential(
            torch.nn.Linear(1024, 2048, bias = True), torch.nn.Linear(2048, 512, bias = False)
        )
        m = m.cuda().to(torch.bfloat16)
        quantize_(m, Int8DynamicActivationInt8WeightConfig(set_inductor_config = False))
        for lin in m:
            _install_rotation(lin, 256)
        return m

    stock, head = make(), make()
    x = torch.randn(4, 300, 1024, device = "cuda", dtype = torch.bfloat16)
    with torch.inference_mode():
        ref = stock(x)
        assert g8.install(head) == 2
        c0 = sm100.call_counts()
        eager = head(x)
        c1 = sm100.call_counts()
        assert c1["gemm"] - c0["gemm"] == 2 and c1["rotq"] - c0["rotq"] == 2
        compiled = torch.compile(head)(x)
    torch._dynamo.reset()
    assert torch.equal(compiled, eager)
    err = float((eager.float() - ref.float()).norm() / ref.float().norm())
    assert err < 0.02, err
    monkeypatch.setenv(sm100.SM100_ENV, "0")
    off = make()
    with torch.inference_mode():
        g8.install(off)
        c0 = sm100.call_counts()
        y = off(x)
    assert sm100.call_counts() == c0 and torch.equal(y, ref)


def test_deferred_install_on_b200_probes_at_load_and_defers_the_swap(monkeypatch):
    """On B200 the probes run at load and the swap is deferred to the first forward, like every armed arch."""
    from core.inference import diffusion_int8_fused as fused

    _cap(monkeypatch, (10, 0))
    _fake_library(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(fused, "resident_cuda_device", lambda t: None)
    monkeypatch.setattr(g8, "candidates", lambda t, rotated_only = False: 6)
    probed, deferred = [], []
    monkeypatch.setattr(sm100, "gemm_ok", lambda index: probed.append(("gemm", index)) or True)
    monkeypatch.setattr(
        sm100, "rotq_ok", lambda index: probed.append(("rotq", index)) or (True, True)
    )
    monkeypatch.setattr(fused, "run_on_first_call", lambda t, key, fn: deferred.append(key))
    assert g8.install(Flux3Transformer2DModel()) == 6
    assert deferred == ["int8_gemm"] and probed == [("gemm", 0), ("rotq", 0)]
    probed.clear()
    deferred.clear()
    assert g8.install(QwenImage21Transformer2DModel()) == 0
    assert deferred == [] and probed == []
