# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from core.inference import diffusion_rocm_triton_conv3d as R  # noqa: E402

try:  # imported before any fixture fakes a ROCm card (diffusers' import probes the device)
    from diffusers.models.autoencoders import autoencoder_kl_wan as _WAN
except Exception:  # noqa: BLE001
    _WAN = None

BACKEND = Path(__file__).resolve().parents[1]
PKG = BACKEND / "core" / "inference" / "rocm_triton_conv3d"
GiB = 1 << 30


class _Kernels:
    def __init__(self, fail = None):
        self.calls = 0
        self.fail = fail
        try:
            from core.inference.rocm_triton_conv3d import conv3d as real

            real._is_amd_wave32 = lambda: True
            self._resolve_route, self._out_dhw = real._resolve_route, real._out_dhw
            self.direct_only = getattr(real, "direct_only", None)
        except Exception:  # noqa: BLE001 - no Triton on this host: a fixed route
            self._resolve_route = lambda *a, **k: types.SimpleNamespace(name = "GENERAL")
            self._out_dhw = lambda D, H, W, T, Rr, S, st, p, d: tuple(
                (n + 2 * pp - dd * (k - 1) - 1) // s + 1
                for n, k, s, pp, dd in zip((D, H, W), (T, Rr, S), st, p, d)
            )

    def conv3d(self, x, w, b, stride, padding, dilation):
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return F.conv3d(x, w, b, stride, padding, dilation) + 0  # same math, separate tensor


@pytest.fixture
def gpu(monkeypatch):
    for k in (R.ENABLE_ENV, R.LEGACY_ENABLE_ENV, R.WINOGRAD_ENV):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setenv(R.SELFCHECK_ENV, "0")
    monkeypatch.setenv(R.PREBUILD_ENV, "0")  # inline compile; the prebuild gate has its own tests
    monkeypatch.setattr(torch.version, "hip", "7.13.0-fake", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a, **_k: types.SimpleNamespace(gcnArchName = "gfx1151:xnack-"),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (64 * GiB, 128 * GiB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a: 0)
    monkeypatch.setattr(R, "_on_gpu", lambda t: True)
    kernels = _Kernels()
    monkeypatch.setitem(R._STATE, "mod", kernels)
    R._DEVICE_OK.clear()
    R._FAILED.clear()
    R.reset_counts()
    yield kernels
    R._DEVICE_OK.clear()
    R._FAILED.clear()
    R.reset_counts()


def _vae(padding_mode = "zeros", groups = 1):
    vae = torch.nn.Module()
    vae.conv = torch.nn.Conv3d(8, 8, 3, padding = 1, padding_mode = padding_mode, groups = groups).to(
        torch.bfloat16
    )
    vae.pw = torch.nn.Conv3d(8, 4, 1).to(torch.bfloat16)
    vae.conv2d = torch.nn.Conv2d(8, 8, 3).to(torch.bfloat16)
    vae.requires_grad_(True)  # diffusers' default: inference weights still carry requires_grad
    return vae


def _x(shape = (1, 8, 3, 6, 6)):
    return torch.randn(shape).to(torch.bfloat16)


def test_default_on_for_gfx1151_and_measured_vaes_only(gpu, monkeypatch):
    assert R.DEFAULT_ON_ARCHES == ("gfx1151",)
    assert R.arch_enabled("gfx1151") and R.arch_enabled("gfx1151:xnack-")
    assert not R.arch_enabled("gfx1100") and not R.arch_enabled("gfx942")
    assert R.install(_vae()) == 0  # env unset: an unmeasured VAE class stays on MIOpen
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    assert R.install(_vae()) == 2
    monkeypatch.setenv(R.ENABLE_ENV, "0")
    R._DEVICE_OK.clear()
    assert R.install(_vae()) == 0


def test_ltx2_vae_is_default_on_with_its_own_kill_switch(gpu, monkeypatch):
    assert R.DEFAULT_ON_VAES == ("AutoencoderKLWan", "AutoencoderKLLTX2Video")
    ltx = type("AutoencoderKLLTX2Video", (torch.nn.Module,), {})
    wan = type("AutoencoderKLWan", (torch.nn.Module,), {})

    def vae(cls):
        v = cls()
        v.conv = torch.nn.Conv3d(8, 8, 3, padding = 1)
        return v

    assert R.install(vae(ltx)) == 1 and R.install(vae(wan)) == 1
    monkeypatch.setenv(R.VAE_KILL_ENVS["AutoencoderKLLTX2Video"], "0")
    assert R.install(vae(ltx)) == 0 and R.install(vae(wan)) == 1
    monkeypatch.delenv(R.VAE_KILL_ENVS["AutoencoderKLLTX2Video"])
    monkeypatch.setenv(R.ENABLE_ENV, "0")
    assert R.install(vae(ltx)) == 0


def test_env_on_routes_any_vae_class(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    assert R.install(_vae()) == 2


@pytest.mark.parametrize("env", [R.ENABLE_ENV, R.LEGACY_ENABLE_ENV])
def test_env_routes_and_matches_stock(gpu, monkeypatch, env):
    monkeypatch.setenv(env, "1")
    vae = _vae()
    assert R.install(vae) == 2
    assert R.install(vae) == 0
    x = _x()
    with torch.no_grad():
        y = vae.conv(x)
        ref = F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)
    assert torch.equal(y, ref)
    assert gpu.calls == 1 and R.COUNTS["routed"] == 1
    assert R.uninstall(vae) == 2 and "_conv_forward" not in vae.conv.__dict__


@pytest.mark.parametrize(
    "hip, arch, routed",
    [(None, "gfx1151", 0), ("7.13", "gfx942", 0), ("7.13", "gfx1201", 0), ("7.13", "gfx1100", 2)],
)
def test_gate_rocm_gfx11_only(gpu, monkeypatch, hip, arch, routed):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    if hip is None:
        monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a, **_k: types.SimpleNamespace(gcnArchName = arch),
    )
    assert R.install(_vae()) == routed


def test_stock_when_autograd_records_or_dtype_or_compiling(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    vae = _vae()
    R.install(vae)
    vae.conv(_x())  # grad enabled + weight requires grad: no Triton backward, so MIOpen
    with torch.no_grad():
        vae.float().conv(_x().float())
        vae.bfloat16()
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        vae.conv(_x())
    assert gpu.calls == 0 and R.COUNTS["routed"] == 0


def test_non_zero_padding_mode_and_groups_are_never_wrapped(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    assert R.install(_vae(padding_mode = "reflect")) == 1  # only the 1x1x1
    assert R.install(_vae(groups = 2)) == 1


def test_launch_failure_falls_back_and_is_not_retried(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    gpu.fail = RuntimeError("triton compile failed")
    vae = _vae()
    R.install(vae)
    x = _x()
    with torch.no_grad():
        ref = F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)
        assert torch.equal(vae.conv(x), ref)
        assert torch.equal(vae.conv(x), ref)
    assert gpu.calls == 1  # the failing shape is cached
    assert R.COUNTS["fallback_error"] == 2 and R.COUNTS["routed"] == 0


def test_out_of_memory_is_reraised(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    gpu.fail = torch.OutOfMemoryError("HIP out of memory")
    vae = _vae()
    R.install(vae)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        vae.conv(_x())


def test_low_free_memory_keeps_miopen(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    monkeypatch.setattr(R, "MEM_CHECK_MIN_BYTES", 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (256 << 20, 128 * GiB))
    vae = _vae()
    R.install(vae)
    with torch.no_grad():
        vae.conv(_x())
    assert gpu.calls == 0 and R.COUNTS["fallback_memory"] == 1
    # reserved-but-unallocated allocator blocks are not counted as free
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 16 * GiB)
    with torch.no_grad():
        vae.conv(_x())
    assert gpu.calls == 0 and R.COUNTS["fallback_memory"] == 2
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (64 * GiB, 128 * GiB))
    with torch.no_grad():
        vae.conv(_x())
    assert gpu.calls == 1 and R.COUNTS["routed"] == 1


def test_small_calls_skip_the_driver_memory_query(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    monkeypatch.setattr(R, "MEM_CHECK_MIN_BYTES", 1 << 40)

    def boom(*_a):
        raise AssertionError("mem_get_info called for a small call")

    monkeypatch.setattr(torch.cuda, "mem_get_info", boom)
    vae = _vae()
    R.install(vae)
    with torch.no_grad():
        vae.conv(_x())
    assert gpu.calls == 1


def test_graph_capture_stays_on_miopen(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    vae = _vae()
    R.install(vae)
    x = _x()
    with torch.no_grad():
        y = vae.conv(x)
        ref = F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)
    assert gpu.calls == 0 and torch.equal(y, ref)


def test_old_triton_keeps_miopen(monkeypatch):
    fake = types.SimpleNamespace(__version__ = "3.4.0")
    monkeypatch.setitem(sys.modules, "triton", fake)
    assert not R._triton_ok()
    fake.__version__ = "3.6.0"
    assert R._triton_ok()
    fake.__version__ = "not-a-version"
    assert not R._triton_ok()


_WAN_720P = ((1, 384, 4, 176, 320), (384, 384, 3, 3, 3), 2, (1, 1, 1), (0, 1, 1), (1, 1, 1))


def test_without_winograd_a_3x3x3_runs_the_direct_kernel(monkeypatch):
    pytest.importorskip("triton")
    from core.inference.rocm_triton_conv3d import conv3d as real

    k = _Kernels()
    monkeypatch.setattr(real, "ALLOW_WINOGRAD", False)
    route, extra, _ = R.plan(k, *_WAN_720P)
    assert route.name == "CBLOCKED_NCDHW"  # Winograd-eligible shape, direct kernel by default
    y, pack, wpack = 384 * 2 * 176 * 320 * 2, 384 * 4 * 176 * 320 * 2, 384 * 27 * 384 * 2
    assert (
        extra == y + pack + wpack
    )  # output (OD = 2) + NCDHWc input pack + weight pack, no Winograd temporaries
    monkeypatch.setattr(real, "ALLOW_WINOGRAD", True)
    assert R.plan(k, *_WAN_720P)[0].name.startswith("WINOGRAD_HW")


def test_winograd_is_on_unless_switched_off(gpu, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    assert R.install(_vae()) == 2 and gpu.ALLOW_WINOGRAD is True
    monkeypatch.setenv(R.WINOGRAD_ENV, "0")
    assert R.install(_vae()) == 2 and gpu.ALLOW_WINOGRAD is False
    monkeypatch.delenv(R.WINOGRAD_ENV)
    monkeypatch.setenv(R.ENABLE_ENV, "0")  # the kill switch of the whole router
    R._DEVICE_OK.clear()
    assert R.install(_vae()) == 0


def test_selfcheck_bound_and_coverage(monkeypatch):
    monkeypatch.setenv(R.SELFCHECK_ENV, "1")
    assert R.SELFCHECK_REL_L2 <= 1e-2
    seen = []

    class _Stub:
        ALLOW_WINOGRAD = False
        noise = 0.0

        def conv3d(self, x, w, b, stride, padding, dilation):
            seen.append((tuple(w.shape[2:]), tuple(stride)))
            y = F.conv3d(x.float(), w.float(), b.float(), stride = stride, padding = padding)
            return (y * (1 + self.noise)).to(x.dtype)

    def _forget():
        for k in [k for k in R._STATE if isinstance(k, tuple) and k[0] == "selfcheck"]:
            R._STATE.pop(k)
        R._STATE.pop("selfcheck_error", None)

    stub = _Stub()
    _forget()
    assert R._selfcheck(torch, stub, "cpu", torch.bfloat16)  # bf16 output rounding only
    assert ((3, 3, 3), (1, 2, 2)) in seen and ((3, 1, 1), (2, 1, 1)) in seen
    stub.noise = 0.02
    stub.ALLOW_WINOGRAD = True  # separate cache entry
    assert not R._selfcheck(torch, stub, "cpu", torch.bfloat16)
    assert "rel L2" in R._STATE["selfcheck_error"]
    _forget()


def test_kernels_keep_spatial_sizes_out_of_the_compile_key():
    pytest.importorskip("triton")
    from core.inference.rocm_triton_conv3d import conv3d_1x1x1, conv3d_3x3x3, conv3d_general
    from core.inference.rocm_triton_conv3d import conv3d_winograd_hw_f4x3 as wino

    sizes = {"N", "D", "H", "W_in", "OD", "P", "Q", "M_total"}
    for kern, names in (
        (wino._winograd_hw_f4x3_input_transform_kernel, "D H W_in T_hw tile_W T_v row0"),
        (wino._winograd_hw_f4x3_batched_gemm_kernel, "T_hw T_v T_out"),
        (wino._winograd_hw_f4x3_output_transform_kernel, "OD P Q T_hw tile_W T_out row0"),
    ):
        params = {p.name: p for p in kern.params}
        for name in names.split():
            assert not params[name].is_constexpr and params[name].do_not_specialize, name
    for kern in (
        conv3d_1x1x1._conv3d_1x1x1_kernel,
        conv3d_general._conv3d_general_kernel,
        conv3d_3x3x3._conv3d_3x3x3_cblocked_kernel,
    ):
        params = {p.name: p for p in kern.params}
        for name in sizes:
            assert not params[name].is_constexpr, (kern.fn.__name__, name)
            assert params[name].do_not_specialize, (kern.fn.__name__, name)
        for name in ("C", "K_out", "BLOCK_M", "BLOCK_N", "BLOCK_K"):
            assert params[name].is_constexpr, (kern.fn.__name__, name)


@pytest.mark.parametrize(
    "shape, getter, cache",
    [
        ((320, 320, 3, 1, 1), "get_or_make_weight_pack_3d", "_PACK_CACHE_3D_GENERAL"),
        ((64, 64, 1, 1, 1), "get_or_make_weight_pack_3d", "_PACK_CACHE_3D_GENERAL"),
        ((64, 64, 3, 3, 3), "get_or_make_weight_pack_3d", "_PACK_CACHE_3D_GENERAL"),
        ((16, 3, 3, 1, 1), "get_or_make_weight_pack_3d", "_PACK_CACHE_3D_GENERAL"),
        ((64, 1, 3, 3, 3), "get_or_make_weight_pack_3x3x3", "_PACK_CACHE_3D_3X3X3"),
        ((64, 64, 3, 3, 3), "get_or_make_weight_pack_3x3x3", "_PACK_CACHE_3D_3X3X3"),
        ((64, 64, 3, 3, 3), "get_or_make_winograd_hw_filter_f4x3", "_PACK_CACHE_3D_WINOGRAD_HW"),
    ],
)
def test_pack_cache_never_pins_the_source_weight(shape, getter, cache):
    # A pack viewing the weight keeps it alive through _base; caching it would block the finalizer.
    import gc
    import weakref

    pytest.importorskip("triton")  # _prepack imports the kernel modules
    from core.inference.rocm_triton_conv3d import _prepack as P

    P.clear_conv3d_weight_pack_caches()
    cache = getattr(P, cache)
    conv = torch.nn.Conv3d(shape[1], shape[0], shape[2:], bias = False)
    with torch.no_grad():
        pack = getattr(P, getter)(conv.weight)[0]
        again = getattr(P, getter)(conv.weight)[0]
    torch.testing.assert_close(pack, again)
    if pack.untyped_storage().data_ptr() != conv.weight.untyped_storage().data_ptr():
        assert len(cache) == 1
    ref = weakref.ref(conv.weight)
    del conv, pack, again
    gc.collect()
    assert ref() is None
    assert len(cache) == 0
    P.clear_conv3d_weight_pack_caches()


@pytest.mark.parametrize("same_parameter", [True, False])
def test_recycled_conv3d_pack_address(monkeypatch, same_parameter):
    import gc
    import weakref

    pytest.importorskip("triton")
    from core.inference.rocm_triton_conv3d import _prepack as pack

    monkeypatch.setattr(pack, "_PACK_CACHE_3D_3X3X3", pack._LRUPackCache())
    shape = (8, 8, 3, 3, 3)
    slot = bytearray(8 * 8 * 27 * 4)

    def view():
        return torch.frombuffer(slot, dtype = torch.float32).view(shape)

    a = torch.nn.Parameter(view(), requires_grad = False)
    a.data.fill_(1)
    previous = weakref.ref(a.untyped_storage())
    first = pack.get_or_make_weight_pack_3x3x3(a)[0]
    ptr, version = a.data_ptr(), a._version
    a.data = torch.zeros_like(a)
    gc.collect()
    assert previous() is None
    b = a if same_parameter else torch.nn.Parameter(torch.empty_like(a), requires_grad = False)
    b.data = view()
    b.data.fill_(5)
    assert (b.data_ptr(), b._version) == (ptr, version)
    got = pack.get_or_make_weight_pack_3x3x3(b)[0]
    assert not torch.equal(got, first)
    assert torch.equal(got, pack.prepack_oidhw_to_3x3x3(b)[0])
    assert pack.get_or_make_weight_pack_3x3x3(b)[0] is got
    b.add_(1)
    assert pack.get_or_make_weight_pack_3x3x3(b)[0] is not got


def test_memory_estimate_counts_one_strip_of_winograd_buffers(monkeypatch):
    pytest.importorskip("triton")
    from core.inference.rocm_triton_conv3d import _utils as real_utils
    from core.inference.rocm_triton_conv3d import conv3d as real

    monkeypatch.setattr(real, "ALLOW_WINOGRAD", True)
    k = _Kernels()
    # Wan 2.2 decoder, 720p, 384 channels, 4 frames with cache
    route, extra, _biggest = R.plan(k, *_WAN_720P)
    assert route.name == "WINOGRAD_HW"
    whole = 36 * (4 + 2) * 44 * 80 * 384 * 2  # V + M of the frame in one piece: 0.5 GiB
    rows = real_utils.winograd_strip_rows(384, 4, 2, 384, 44, 80)
    assert 1 <= rows < 44 and whole * rows // 44 <= real_utils.WINOGRAD_STRIP_BYTES
    out, filters = 384 * 2 * 176 * 320 * 2, 3 * 36 * 384 * 384 * (2 + 4)
    assert extra == whole * rows // 44 + out + filters


def test_winograd_filters_stay_only_for_the_clip_that_uses_them_again(gpu, monkeypatch):
    pytest.importorskip("triton")
    from core.inference.rocm_triton_conv3d import _prepack as P
    from core.inference.rocm_triton_conv3d import conv3d as real

    for name in R.DEFAULT_ON_VAES:
        R.install(type(name, (torch.nn.Module,), {})())
        assert gpu.KEEP_WINOGRAD_FILTERS is (name == "AutoencoderKLWan")

    P.clear_conv3d_weight_pack_caches()
    cache = P._PACK_CACHE_3D_WINOGRAD_HW
    monkeypatch.setattr(real, "_validate_conv_devices", lambda *a, **k: None)
    monkeypatch.setattr(real, "_launch_winograd_hw_f4x3", lambda *a: None)
    w = torch.nn.Parameter(torch.randn(8, 8, 3, 3, 3), requires_grad = False)
    x = torch.randn(1, 8, 3, 8, 8)
    monkeypatch.setattr(real, "KEEP_WINOGRAD_FILTERS", False)
    real.conv3d_winograd_hw_f4x3(x, w)
    assert len(cache) == 0
    monkeypatch.setattr(real, "KEEP_WINOGRAD_FILTERS", True)
    finalizers = []
    monkeypatch.setattr(P.weakref, "finalize", lambda *a: finalizers.append(a))
    for _clip in range(3):
        with R.hold_builds(False):
            real.conv3d_winograd_hw_f4x3(x, w)
            assert len(cache) == 1
        assert len(cache) == 0
    assert len(finalizers) == 1  # one per weight, not one per clip
    P.clear_conv3d_weight_pack_caches()


def test_winograd_that_is_not_ready_runs_the_direct_kernel(gpu, monkeypatch):
    """Cold, short of memory or failed: this call takes the direct kernel, not the slower MIOpen."""
    pytest.importorskip("triton")
    from core.inference.rocm_triton_conv3d import conv3d as real

    monkeypatch.setattr(real, "ALLOW_WINOGRAD", True)
    monkeypatch.setattr(real, "WINOGRAD_MIN_TILES", 1)
    conv = torch.nn.Conv3d(160, 96, 3, padding = (0, 1, 1), dtype = torch.bfloat16).requires_grad_(
        False
    )
    x = _x((1, 160, 4, 8, 8))
    ran = []

    def run(x, w, b, stride, padding, dilation):
        name = R._route_name(real, tuple(x.shape), tuple(w.shape), stride, padding, dilation).name
        ran.append(name)
        if name.startswith("WINOGRAD") and fail:
            raise RuntimeError("compile failed")
        return F.conv3d(x, w, b, stride, padding, dilation)

    gpu.conv3d = run
    forward = R._make_conv_forward(conv, conv._conv_forward, None)
    fail = False
    want = forward(x, conv.weight, conv.bias)
    assert ran == ["WINOGRAD_HW"]
    fail = True
    assert torch.equal(forward(x, conv.weight, conv.bias), want)
    assert torch.equal(
        forward(x, conv.weight, conv.bias), want
    )  # the failed route is not tried again
    assert ran[1:] == ["WINOGRAD_HW", "CBLOCKED_NCDHW", "CBLOCKED_NCDHW"]
    assert R.COUNTS["routed"] == 3 and not R.COUNTS["fallback_error"]
    assert (
        real._resolve_route(3, 3, 3, _O3, _O3, 1, 160, 4, 8, 8, 96, "ncdhw", padding = (0, 1, 1)).name
        == "WINOGRAD_HW"
    )


def test_a_picture_convolution_takes_winograd_or_stays_as_it_is(gpu, monkeypatch):
    pytest.importorskip("triton")
    from core.inference.rocm_triton_conv3d import conv3d as real

    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setattr(real, "WINOGRAD_MIN_TILES", 4)
    vae = torch.nn.Module()
    vae.up = torch.nn.Conv2d(160, 96, 3, padding = 1, dtype = torch.bfloat16)
    vae.down = torch.nn.Conv2d(160, 160, 3, stride = 2, dtype = torch.bfloat16)
    vae.narrow = torch.nn.Conv2d(32, 32, 3, dtype = torch.bfloat16)
    vae.point = torch.nn.Conv2d(160, 160, 1, dtype = torch.bfloat16)
    with monkeypatch.context() as only_env:  # a picture VAE the env switched on keeps its own
        only_env.setattr(R, "DEFAULT_ON_VAES", ())
        only_env.setenv(R.ENABLE_ENV, "1")
        assert R.install(vae) == 0
    assert R.install(vae) == 1 and "_conv_forward" in vae.up.__dict__
    shapes = []

    def planes(x, w, b, padding):
        shapes.append((tuple(x.shape), w is vae.up.weight, padding))
        return F.conv3d(x, w.unsqueeze(2), b, padding = padding)

    monkeypatch.setattr(gpu, "conv2d_planes", planes, raising = False)
    frames, small = _x((3, 160, 8, 12)), _x((3, 160, 4, 4))
    monkeypatch.setattr(real, "ALLOW_WINOGRAD", True)
    with torch.no_grad():
        want = F.conv2d(frames, vae.up.weight, vae.up.bias, padding = 1)
        assert torch.allclose(vae.up(frames).float(), want.float(), atol = 1e-2)
        assert shapes == [((3, 160, 1, 8, 12), True, (0, 1, 1))] and R.COUNTS["routed"] == 1
        vae.up(small)  # too few tiles
        monkeypatch.setattr(real, "ALLOW_WINOGRAD", False)
        assert torch.equal(vae.up(frames), want)
    assert len(shapes) == 1 and sum(R.COUNTS.values()) == 1
    assert R.uninstall(vae) == 1 and "_conv_forward" not in vae.up.__dict__


def test_int32_index_overflow_stays_on_miopen(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    vae = _vae()
    R.install(vae)
    monkeypatch.setattr(
        R, "plan", lambda *a, **k: (types.SimpleNamespace(name = "GENERAL"), 0, 2**31)
    )
    with torch.no_grad():
        vae.conv(_x())
    assert gpu.calls == 0 and R.COUNTS["fallback_shape"] == 1


def test_wan_causal_conv_reaches_the_router(gpu, monkeypatch):
    if _WAN is None:
        pytest.skip("diffusers without AutoencoderKLWan")
    W = _WAN
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    vae = torch.nn.Module()
    vae.c = W.WanCausalConv3d(8, 8, 3, padding = 1).to(torch.bfloat16)
    assert R.install(vae) == 1
    x = _x()
    with torch.no_grad():
        y = vae.c(x)
        ref = F.conv3d(F.pad(x, vae.c._padding), vae.c.weight, vae.c.bias)
    assert torch.equal(y, ref) and gpu.calls == 1


def test_install_wired_into_apply_speed_optims_on_rocm_only():
    src = (BACKEND / "core" / "inference" / "diffusion_speed.py").read_text(encoding = "utf-8")
    i = src.index("diffusion_rocm_triton_conv3d.install(")
    assert 'getattr(target, "backend", None) == "rocm"' in src[i - 400 : i]


def test_every_vendored_file_carries_both_licenses():
    files = sorted(PKG.glob("*.py"))
    assert len(files) >= 12
    for f in files:
        head = f.read_text(encoding = "utf-8")[:4000]
        assert head.startswith("# SPDX-License-Identifier: AGPL-3.0-only\n"), f.name
        assert "# SPDX-License-Identifier: MIT" in head, f.name
        assert (
            "MIT License" in head and "Permission is hereby granted, free of charge" in head
        ), f.name
        assert "Advanced Micro Devices, Inc. All rights reserved." in head, f.name
        assert "ROCm/aiter" in head and "9e5e03626fa119f2429fa1c1578d5a715a6c2401" in head, f.name


def test_vendored_package_needs_no_aiter():
    for f in PKG.glob("*.py"):
        for line in f.read_text(encoding = "utf-8").splitlines():
            s = line.strip()
            if s.startswith(("import ", "from ")):
                assert "aiter" not in s, (f.name, s)


_INTERP = r"""
import contextlib, os, sys
os.environ["TRITON_INTERPRET"] = "1"
import torch, torch.nn.functional as F
import importlib.util
# The interpreter splats a scalar comparison (`n < N`) with its integer operand's dtype; Triton 3.9 then rejects it as
# a load mask (3.8 tolerated it). Compiled kernels are unaffected. The shared probe-gated fix splats it as bool.
_spec = importlib.util.spec_from_file_location("_triton_interpret_splat", sys.argv[2])
_splat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_splat)
_splat.fix_scalar_splat_dtype()
assert _splat.splat_keeps_the_result_dtype()
sys.path.insert(0, sys.argv[1])
assert "aiter" not in sys.modules
from core.inference.rocm_triton_conv3d import _config, _utils, conv3d as C
_config.get_arch = lambda: "gfx1151"
C._validate_conv_devices = lambda *a, **k: None
C._is_amd_wave32 = lambda: True
torch.cuda.device = lambda d: contextlib.nullcontext()
torch.manual_seed(0)
seen = set()
for (wino, N, c, D, H, W, K, k, s, p) in [
    (False, 1, 32, 2, 6, 7, 48, (1, 1, 1), 1, 0),
    (False, 1, 8, 3, 6, 6, 16, (3, 3, 3), 1, 1),
    (False, 1, 64, 3, 6, 6, 64, (3, 3, 3), 1, (0, 1, 1)),
    (False, 1, 64, 3, 9, 9, 64, (3, 3, 3), (1, 2, 2), (0, 1, 1)),
    (False, 1, 32, 5, 6, 6, 32, (3, 1, 1), (2, 1, 1), (1, 0, 0)),
    (False, 1, 160, 3, 28, 28, 96, (3, 3, 3), 1, (1, 1, 1)),
    (False, 1, 160, 2, 20, 12, 96, (3, 3, 3), 1, (1, 1, 1)),
    (True, 1, 160, 4, 28, 28, 96, (3, 3, 3), 1, (0, 1, 1)),
    (True, 2, 160, 4, 18, 21, 96, (3, 3, 3), 1, (0, 1, 1)),
    (True, 1, 160, 4, 10, 70, 96, (3, 3, 3), 1, (0, 1, 1)),
    (True, 2, 160, 1, 28, 28, 96, (1, 3, 3), 1, (0, 1, 1)),
    (False, 1, 16, 3, 8, 8, 16, (1, 3, 3), (1, 2, 2), 0),
]:
    C.ALLOW_WINOGRAD, C.WINOGRAD_MIN_TILES = wino, 30
    # Two tile rows per strip (the last strip has one), so every strip offset is used.
    _utils.WINOGRAD_STRIP_BYTES = 36 * -(-W // 4) * (D * -(-c // 64) * 64 + D * K) * 2 * 2
    x = torch.randn(N, c, D, H, W, dtype = torch.float16)
    w = (torch.randn(K, c, *k) * 0.05).half()
    b = torch.randn(K).half()
    st, pd, dl = C._normalize_conv3d_params(s, p, 1)
    seen.add((wino, C._resolve_route(*k, st, dl, N, c, D, H, W, K, "ncdhw", padding = pd).name))
    y = C.conv3d(x, w, b, s, p, 1)
    if wino and k[0] == 1:  # what a Conv2d hands over
        assert torch.equal(C.conv2d_planes(x, w.squeeze(2), b, pd), y)
    ref = F.conv3d(x.float(), w.float(), b.float(), stride = s, padding = p)
    rel = float((y.float() - ref).norm() / ref.norm())
    assert y.dtype == x.dtype and y.shape == ref.shape and rel < 1e-2, (k, rel)
    if wino:  # points 0, +-1, +-2 give 3.0e-3 here
        print("winograd", (D, H, W), "%.2e" % rel)
        assert rel < 2.2e-3, rel
assert seen == {
    (False, "ONE_X_ONE_X_ONE"), (False, "GENERAL"), (False, "CBLOCKED_NCDHW"), (True, "WINOGRAD_HW")
}, seen
print("INTERP_OK")
"""


_SPLAT_FIX = BACKEND.parent.parent / "tests" / "_shared" / "triton_interpret_splat.py"


def test_vendored_kernels_match_conv3d_under_triton_interpreter():
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k}
    r = subprocess.run(
        [sys.executable, "-c", _INTERP, str(BACKEND), str(_SPLAT_FIX)],
        capture_output = True,
        text = True,
        timeout = 900,
        env = env,
    )
    assert r.returncode == 0 and "INTERP_OK" in r.stdout, (r.stdout + r.stderr)[-3000:]


# (weight, input at _conv_forward) of each distinct Wan 2.2 TI2V-5B decoder conv at 480p and 720p.
WAN_480 = [
    ([48, 48, 1, 1, 1], [1, 48, 3, 30, 52]),
    ([1024, 48, 3, 3, 3], [1, 48, 3, 32, 54]),
    ([1024, 1024, 3, 3, 3], [1, 1024, 3, 32, 54]),
    ([1024, 1024, 3, 3, 3], [1, 1024, 3, 62, 106]),
    ([512, 1024, 1, 1, 1], [1, 1024, 1, 120, 208]),
    ([512, 1024, 3, 3, 3], [1, 1024, 3, 122, 210]),
    ([512, 512, 3, 3, 3], [1, 512, 3, 122, 210]),
    ([256, 512, 1, 1, 1], [1, 512, 1, 240, 416]),
    ([256, 512, 3, 3, 3], [1, 512, 3, 242, 418]),
    ([256, 256, 3, 3, 3], [1, 256, 3, 242, 418]),
    ([12, 256, 3, 3, 3], [1, 256, 3, 242, 418]),
    ([2048, 1024, 3, 1, 1], [1, 1024, 3, 30, 52]),
    ([1024, 1024, 3, 3, 3], [1, 1024, 4, 62, 106]),
    ([2048, 1024, 3, 1, 1], [1, 1024, 4, 60, 104]),
    ([512, 1024, 1, 1, 1], [1, 1024, 4, 120, 208]),
    ([512, 1024, 3, 3, 3], [1, 1024, 6, 122, 210]),
    ([512, 512, 3, 3, 3], [1, 512, 6, 122, 210]),
    ([256, 512, 1, 1, 1], [1, 512, 4, 240, 416]),
    ([256, 512, 3, 3, 3], [1, 512, 6, 242, 418]),
    ([256, 256, 3, 3, 3], [1, 256, 6, 242, 418]),
    ([12, 256, 3, 3, 3], [1, 256, 6, 242, 418]),
]
WAN_720 = [
    ([48, 48, 1, 1, 1], [1, 48, 3, 44, 80]),
    ([1024, 48, 3, 3, 3], [1, 48, 3, 46, 82]),
    ([1024, 1024, 3, 3, 3], [1, 1024, 3, 46, 82]),
    ([1024, 1024, 3, 3, 3], [1, 1024, 3, 90, 162]),
    ([512, 1024, 1, 1, 1], [1, 1024, 1, 176, 320]),
    ([512, 1024, 3, 3, 3], [1, 1024, 3, 178, 322]),
    ([512, 512, 3, 3, 3], [1, 512, 3, 178, 322]),
    ([256, 512, 1, 1, 1], [1, 512, 1, 352, 640]),
    ([256, 512, 3, 3, 3], [1, 512, 3, 354, 642]),
    ([256, 256, 3, 3, 3], [1, 256, 3, 354, 642]),
    ([12, 256, 3, 3, 3], [1, 256, 3, 354, 642]),
    ([2048, 1024, 3, 1, 1], [1, 1024, 3, 44, 80]),
    ([1024, 1024, 3, 3, 3], [1, 1024, 4, 90, 162]),
    ([2048, 1024, 3, 1, 1], [1, 1024, 4, 88, 160]),
    ([512, 1024, 1, 1, 1], [1, 1024, 4, 176, 320]),
    ([512, 1024, 3, 3, 3], [1, 1024, 6, 178, 322]),
    ([512, 512, 3, 3, 3], [1, 512, 6, 178, 322]),
    ([256, 512, 1, 1, 1], [1, 512, 4, 352, 640]),
    ([256, 512, 3, 3, 3], [1, 512, 6, 354, 642]),
    ([256, 256, 3, 3, 3], [1, 256, 6, 354, 642]),
    ([12, 256, 3, 3, 3], [1, 256, 6, 354, 642]),
]
_Z3 = (0, 0, 0)
_O3 = (1, 1, 1)


@pytest.fixture
def cold(gpu, monkeypatch, tmp_path):
    cfg = pytest.importorskip("core.inference.rocm_triton_conv3d._config")
    monkeypatch.setattr(cfg, "get_arch", lambda: "gfx1151")
    monkeypatch.delenv(R.PREBUILD_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_VAE_PREBUILD", raising = False)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setattr(R, "KICK_DEBOUNCE_S", 3600.0)  # the timer never fires: tests call _kick
    kicks: list = []

    def spawn(
        job,
        logger,
        target = None,
        timeout = None,
        on_exit = None,
    ):
        kicks.append(job)
        return True

    from core.inference import diffusion_vae_prebuild as VP

    monkeypatch.setattr(VP, "_spawn", spawn)
    for d in (R._READY, R._VKEYS, R._PENDING, R._ATTEMPTS, getattr(R, "_REFUSED", set())):
        d.clear()
    R._PB.clear()
    for k in [k for k in R._STATE if isinstance(k, tuple)]:
        R._STATE.pop(k)
    gpu.kicks = kicks
    yield gpu
    R.cancel_pending()
    for d in (R._READY, R._VKEYS, R._PENDING, R._ATTEMPTS, getattr(R, "_REFUSED", set())):
        d.clear()
    R._PB.clear()


def _keys(shapes, dtype = torch.bfloat16):
    mod = R._kernels()
    return {R._variant_key(mod, x, w, _O3, _Z3, _O3, dtype, True, True) for w, x in shapes}


def _wan_decoder():
    vae = torch.nn.Module()
    vae.decoder = torch.nn.ModuleList()
    for w in sorted({tuple(w) for w, _x in WAN_480}):
        vae.decoder.append(torch.nn.Conv3d(w[1], w[0], w[2:], device = "meta", dtype = torch.bfloat16))
    return vae


def test_tiny_inputs_compile_what_a_real_480p_and_720p_decode_loads(cold, monkeypatch):
    """Spatial sizes are runtime ints, so tiny inputs plus tuned literal shapes cover both resolutions."""
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    vae = _wan_decoder()
    assert R.install(vae) == len(vae.decoder)
    assert R.prebuild(vae) > 0
    job = cold.kicks[-1]
    built = {s["key"] for s in job["specs"]}
    assert _keys(WAN_480) <= built and _keys(WAN_720) <= built
    assert job["selfcheck"] == ["bfloat16"] and job["owner"] == "video"
    tiny = [s for s in job["specs"] if s["x"][3] * s["x"][4] <= 100]
    assert (
        len(tiny) >= len(vae.decoder) and len(job["specs"]) - len(tiny) <= 8
    )  # only literal shapes are big
    assert _keys(WAN_720) - _keys(WAN_480)  # 720p hits tuned literal configs


def test_the_load_builds_the_winograd_variants_of_both_resolutions(cold, monkeypatch):
    from core.inference.rocm_triton_conv3d import conv3d as real

    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setitem(R._STATE, "mod", real)
    monkeypatch.setattr(real, "_is_amd_wave32", lambda: True)
    monkeypatch.setattr(real, "ALLOW_WINOGRAD", False)
    vae = _wan_decoder()
    assert R.install(vae) == len(vae.decoder) and real.ALLOW_WINOGRAD
    R.prebuild(vae)
    job = cold.kicks[-1]
    built = {s["key"] for s in job["specs"]}
    needed = {k for k in _keys(WAN_480) | _keys(WAN_720) if "WINOGRAD" in k}
    assert job["winograd"] and len(needed) >= 5
    assert needed <= built
    with real.direct_only():
        direct = _keys([(w, x) for w, x in WAN_480])
    assert {
        k for k in direct if "CBLOCKED" in k
    } <= built  # the first clips have the direct kernels to fall back on


def test_the_load_builds_the_picture_convolutions_too(cold, monkeypatch):
    from core.inference.rocm_triton_conv3d import conv3d as real

    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setitem(R._STATE, "mod", real)
    monkeypatch.setattr(real, "_is_amd_wave32", lambda: True)
    vae = torch.nn.Module()
    vae.decoder = torch.nn.Conv2d(1024, 1024, 3, padding = 1, device = "meta", dtype = torch.bfloat16)
    assert R.install(vae) == 1 and R.prebuild(vae) == 1
    (spec,) = cold.kicks[-1]["specs"]
    assert spec["w"] == [1024, 1024, 1, 3, 3] and spec["padding"] == [0, 1, 1]
    real_call = R._variant_key(
        real, (4, 1024, 1, 176, 320), spec["w"], _O3, (0, 1, 1), _O3, torch.bfloat16, True, True
    )
    assert spec["key"] == real_call and "WINOGRAD" in real_call


def _triton_int_class(v: int):
    jit = pytest.importorskip("triton.runtime.jit")
    if not hasattr(jit, "native_specialize_impl"):
        # Triton < 3.6; the conv3d kernels themselves require >= 3.6 too
        pytest.skip("triton.runtime.jit.native_specialize_impl needs Triton >= 3.6")
    from triton.backends.compiler import BaseBackend

    return jit.native_specialize_impl(BaseBackend, int(v), False, True, True)


def test_a_shrunk_prebuild_input_keeps_the_pack_volume_specialisation(cold):
    """A tiny input must specialise D*H*W as the real one does, or the manifest's binary is never found."""
    pytest.importorskip("triton")
    mod = R._kernels()
    w = (128, 128, 3, 3, 3)
    seen = 0
    for d, h, wd in ((1, 1, 3), (1, 1, 1), (1, 2, 2), (2, 2, 4), (1, 4, 4), (3, 5, 7), (2, 4, 8)):
        x = (1, 128, d, h, wd)
        vk = R._variant_key(mod, x, w, _O3, _O3, _O3, torch.bfloat16, False, True)
        if not vk.startswith('["CBLOCKED_NCDHW"'):
            continue
        seen += 1
        spec = R._spec(x, w, _O3, _O3, _O3, torch.bfloat16, False, True, 0)
        tiny = R._shrink(mod, spec, vk)["x"]
        real_m, tiny_m = d * h * wd, tiny[2] * tiny[3] * tiny[4]
        assert _triton_int_class(tiny_m) == _triton_int_class(real_m), (x, tiny)
    assert seen >= 5


def test_cold_call_runs_miopen_and_queues_the_variant(cold):
    vae = _vae()
    R._STATE["mod"].calls = 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(R, "DEFAULT_ON_VAES", ("Module",))
        assert R.install(vae) == 2
    x = _x((1, 8, 3, 6, 6))
    with torch.no_grad():
        y = vae.conv(x)
        y2 = vae.conv(x)
    assert torch.equal(y, F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)) and torch.equal(
        y, y2
    )
    assert cold.calls == 0 and R.COUNTS["fallback_cold"] == 2 and R.COUNTS["routed"] == 0
    assert any(k.startswith("selfcheck|") for k in R._PENDING)
    R._kick()
    assert len(cold.kicks) == 1 and cold.kicks[0]["selfcheck"] == ["bfloat16"]
    R._child_exit(0)  # the child died before writing anything: still MIOpen, no compile here
    with torch.no_grad():
        vae.conv(x)
    assert cold.calls == 0


def test_a_low_memory_skip_is_rearmed_by_the_next_cold_call(cold, monkeypatch):
    vae = _vae()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(R, "DEFAULT_ON_VAES", ("Module",))
        assert R.install(vae) == 2
    x = _x((1, 8, 3, 6, 6))
    with torch.no_grad():
        vae.conv(x)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "mem_get_info", lambda *_a: (1 << 20, 128 * GiB))
        assert R._kick() is False
    assert R._PENDING and R._PB.get("timer") is None and not cold.kicks
    with torch.no_grad():
        vae.conv(x)  # same variant, still cold: it must re-arm the prebuild
    assert R._PB.get("timer") is not None
    assert R._kick() is True and len(cold.kicks) == 1


def test_manifest_listed_variant_routes_and_matches(cold, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    vae = _vae()
    R.install(vae)
    x = _x((1, 8, 3, 6, 6))
    with torch.no_grad():
        vae.conv(x)
        vae.conv(x)  # self-check passes in this test (SELFCHECK_ENV=0): queues the variant
    R._kick()
    path = R._manifest_path()
    sk = R._sc_key(R._kernels(), torch.bfloat16)
    R._merge_manifest(path, selfcheck = {sk: True})
    R._child_exit(0)
    with torch.no_grad():
        vae.conv(x)
    R._kick()
    vk = next(s["key"] for s in cold.kicks[-1]["specs"] if s["w"] == [8, 8, 3, 3, 3])
    assert cold.calls == 0
    R._merge_manifest(path, keys = (vk,))
    R._child_exit(0)
    with torch.no_grad():
        y = vae.conv(x)
    assert cold.calls == 1 and R.COUNTS["routed"] == 1
    assert torch.equal(y, F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1))


def _cold_variant(cold, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setattr(R, "_child_device", lambda _t, _i: torch.device("cpu"))
    vae = _vae()
    R.install(vae)
    R._merge_manifest(R._manifest_path(), selfcheck = {R._sc_key(R._kernels(), torch.bfloat16): True})
    return vae


def test_an_out_of_memory_skip_never_exhausts_the_variant(cold, monkeypatch):
    vae = _cold_variant(cold, monkeypatch)
    x = _x((1, 8, 3, 6, 6))
    for attempt in range(MAX := R.MAX_ATTEMPTS + 2):
        with torch.no_grad():
            vae.conv(x)
        assert R._kick() is True, f"attempt {attempt + 1}/{MAX} was never handed to a child"
        job = cold.kicks[-1]
        assert job["specs"], job
        cold.fail = torch.OutOfMemoryError("HIP out of memory")
        R._prebuild_child(job)
        cold.fail = None
        R._child_exit(0)
    assert not R._read_manifest(R._manifest_path()).get("keys")


def test_a_self_check_out_of_memory_never_exhausts_the_self_check(cold, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setattr(R, "_child_device", lambda _t, _i: torch.device("cpu"))
    in_child = [False]
    real = R._selfcheck

    def selfcheck(*a, **k):
        if in_child[0]:
            raise torch.OutOfMemoryError("HIP out of memory")
        return real(*a, **k)

    monkeypatch.setattr(R, "_selfcheck", selfcheck)
    vae = _vae()
    R.install(vae)
    x = _x((1, 8, 3, 6, 6))
    for attempt in range(MAX := R.MAX_ATTEMPTS + 2):
        with torch.no_grad():
            vae.conv(x)
        assert R._kick() is True, f"attempt {attempt + 1}/{MAX} was never handed to a child"
        job = cold.kicks[-1]
        assert job["selfcheck"] == ["bfloat16"], job
        in_child[0] = True
        try:
            R._prebuild_child(job)
            exitcode = 0
        except Exception:
            exitcode = 1
        in_child[0] = False
        R._child_exit(exitcode)
    assert not R._read_manifest(R._manifest_path()).get("selfcheck")


def test_unload_restores_the_attempt_budget(cold, monkeypatch):
    vae = _cold_variant(cold, monkeypatch)
    x = _x((1, 8, 3, 6, 6))
    for _ in range(R.MAX_ATTEMPTS):
        with torch.no_grad():
            vae.conv(x)
        assert R._kick() is True
        R._child_exit(-11)
    with torch.no_grad():
        vae.conv(x)
    assert not any(not k.startswith("selfcheck|") for k in R._PENDING)
    R.cancel_pending()
    with torch.no_grad():
        vae.conv(x)
    assert R._kick() is True and cold.kicks[-1]["specs"]


def test_a_variant_built_on_one_gfx_target_is_not_ready_on_another(cold, monkeypatch):
    archs = {0: "gfx1151:xnack-", 1: "gfx1100"}
    current = [0]
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i = None, *_a: types.SimpleNamespace(
            gcnArchName = archs[current[0] if i is None else int(i)]
        ),
    )
    monkeypatch.setattr(R, "_child_device", lambda _t, _i: torch.device("cpu"))
    vae = _vae()
    R.install(vae)
    x = _x((1, 8, 3, 6, 6))
    for _ in range(2):
        with torch.no_grad():
            vae.conv(x)
        assert R._kick() is True
        R._prebuild_child(cold.kicks[-1])
        R._child_exit(0)
    with torch.no_grad():
        vae.conv(x)
    routed = R.COUNTS["routed"]
    assert routed == 1
    current[0] = 1
    R._DEVICE_OK.clear()
    R._VKEYS.clear()  # CPU stand-ins share an index; real cards key calls apart.
    with torch.no_grad():
        vae.conv(x)
    assert R.COUNTS["routed"] == routed, "card 1 ran a variant only card 0's target has"


def test_failed_child_selfcheck_keeps_miopen(cold, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    vae = _vae()
    R.install(vae)
    keys = [f"torch.bfloat16|{winograd}|gfx1151" for winograd in (True, False)]
    R._merge_manifest(R._manifest_path(), selfcheck = dict.fromkeys(keys, False))
    with torch.no_grad():
        vae.conv(_x())
        vae.conv(_x())
    assert cold.calls == 0 and not R._PENDING


def test_a_failed_winograd_check_leaves_the_direct_kernels(cold, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    vae = _vae()
    assert R.install(vae) == 2 and cold.ALLOW_WINOGRAD
    path = R._manifest_path()
    R._merge_manifest(path, selfcheck = {"torch.bfloat16|True|gfx1151": False})
    assert R.prebuild(vae) > 0 and not cold.ALLOW_WINOGRAD
    job = cold.kicks[-1]
    assert job["selfcheck"] == ["bfloat16"] and not job["winograd"]
    keys = [s["key"] for s in job["specs"]]
    R._merge_manifest(path, keys = keys, selfcheck = {"torch.bfloat16|False|gfx1151": True})
    R._refresh(force = True)
    with torch.no_grad():
        vae.conv(_x())
    assert cold.calls == 1


def test_a_failed_winograd_check_in_this_process_leaves_the_direct_kernels(gpu, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setattr(R, "_selfcheck", lambda _t, mod, _d, _y: not mod.ALLOW_WINOGRAD)
    vae = _vae()
    R.install(vae)
    with torch.no_grad():
        vae.conv(_x())
        assert gpu.calls == 0
        vae.conv(_x())
    assert gpu.calls == 1


def test_child_compiles_specs_and_writes_the_manifest(cold, monkeypatch):
    monkeypatch.setattr(R, "_child_device", lambda _t, _i: torch.device("cpu"))
    mod = R._kernels()
    path = R._manifest_path()
    good = R._spec(
        (1, 8, 3, 6, 6), (8, 8, 3, 3, 3), _O3, (1, 1, 1), _O3, torch.bfloat16, True, True, 0
    )
    good["key"] = R._variant_key(
        mod, good["x"], good["w"], _O3, (1, 1, 1), _O3, torch.bfloat16, True, True
    )
    stale = dict(good, key = "not this call's variant")
    R._prebuild_child(
        {
            "device": 0,
            "manifest": path,
            "winograd": False,
            "selfcheck": ["bfloat16"],
            "specs": [good, stale],
        }
    )
    data = R._read_manifest(path)
    assert data["keys"] == [good["key"]] and data["selfcheck"] == {
        R._sc_key(mod, torch.bfloat16): True
    }
    assert mod.calls == 1  # the stale spec never launched


def test_opt_out_compiles_inline_as_before(cold, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    for env in (R.PREBUILD_ENV, "UNSLOTH_DIFFUSION_VAE_PREBUILD"):
        monkeypatch.setenv(env, "0")
        vae = _vae()
        R.install(vae)
        before = cold.calls
        with torch.no_grad():
            vae.conv(_x())
        assert cold.calls == before + 1 and R.prebuild(vae) == 0
        monkeypatch.delenv(env)


def test_video_load_kicks_the_router_prebuild_and_unload_cancels(cold, monkeypatch):
    from core.inference import diffusion_vae_prebuild as VP

    seen = []
    monkeypatch.setattr(R, "prebuild", lambda vae, logger = None: seen.append(vae) or 3)
    pipe = types.SimpleNamespace(vae = object())
    assert VP.maybe_kick_video(pipe) is True and seen == [pipe.vae]
    R._PENDING["k"] = {"device": 0}
    R._arm_timer()
    VP.cancel_all("video")
    assert not R._PENDING and R._PB.get("timer") is None


def test_no_child_runs_beside_a_clip_that_only_just_fits(cold, monkeypatch):
    from core.inference import diffusion_vae_prebuild as VP

    armed, emptied, stopped = [], [], []
    monkeypatch.setattr(R, "_arm_timer", lambda: armed.append(1))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    monkeypatch.setattr(VP, "cancel_all", lambda owner = None: stopped.append(owner) or 1)
    spec = {"device": 0, "x": [1]}
    R._PENDING["k"] = dict(spec)
    with R.hold_builds(True):
        assert R._kick() is False and not cold.kicks and "k" in R._PENDING
    # Built after the clip, once its cache is given back.
    assert (len(armed), len(emptied), stopped) == (1, 1, [])
    assert R._kick() is True and len(cold.kicks) == 1
    # The next clip ends the child that is still building.
    with R.hold_builds(True):
        assert stopped == ["video"]
    assert len(armed) == 1
    R._PB["live"] = False
    R._PENDING["k2"] = dict(spec)
    with R.hold_builds(False):
        assert R._kick() is True


def test_a_child_that_starts_as_a_tight_clip_begins_is_ended(cold, monkeypatch):
    from core.inference import diffusion_vae_prebuild as VP

    stopped = []
    monkeypatch.setattr(VP, "cancel_all", lambda owner = None: stopped.append(owner) or 0)
    hold = R.hold_builds(True)

    def spawn(*_args, **_kw):
        hold.__enter__()  # finds no child yet: this one is not registered
        stopped.clear()
        return True

    monkeypatch.setattr(VP, "_spawn", spawn)
    R._PENDING["k"] = {"device": 0, "x": [1]}
    assert R._kick() is True
    assert stopped == ["video"]
    hold.__exit__(None, None, None)


def test_a_failed_clip_ends_the_hold(cold):
    with pytest.raises(RuntimeError), R.hold_builds(True):
        raise RuntimeError("stopped")
    assert not R._PB.get("held")


_LTX_CONV_IN = ((1024, 128, 3, 3, 3), (1, 1, 1), (0, 1, 1), (1, 1, 1))
_WAN_PREPACK_LITERAL = (1, 128, 123, 136, 240)
_HIP_700 = "Triton Error [HIP]:  Code: 700, Messsage: an illegal memory access was encountered"


def _vendored():
    pytest.importorskip("triton")
    cfg = pytest.importorskip("core.inference.rocm_triton_conv3d._config")
    from core.inference.rocm_triton_conv3d import _utils, conv3d as real

    return cfg, _utils, real


@pytest.mark.parametrize(
    "x, w, stride, padding, ok",
    [
        (_WAN_PREPACK_LITERAL, _LTX_CONV_IN[0], (1, 1, 1), (0, 1, 1), False),
        (
            (1, 128, 123, 136, 240),
            (48, 128, 3, 3, 3),
            (1, 1, 1),
            (0, 1, 1),
            True,
        ),
        (
            (1, 1024, 1, 1300, 1700),
            (512, 1024, 1, 1, 1),
            (1, 1, 1),
            (0, 0, 0),
            False,
        ),
        ((1, 32, 2, 8, 8), (1024, 32, 7, 1, 1), (1, 1, 1), (3, 0, 0), True),
        (
            (2, 600, 1, 1300, 1400),
            (8, 600, 1, 3, 3),
            (1, 1, 1),
            (0, 1, 1),
            False,
        ),
        (
            (1, 65, 3, 1, 1),
            (650000, 65, 3, 3, 3),
            (1, 1, 1),
            (0, 1, 1),
            False,
        ),
    ],
)
def test_launch_guard_refuses_any_int32_index_overflow_before_allocating(
    monkeypatch, x, w, stride, padding, ok
):
    cfg, U, real = _vendored()
    monkeypatch.setattr(cfg, "get_arch", lambda: "gfx1151")
    monkeypatch.setattr(real, "_is_amd_wave32", lambda: True)
    monkeypatch.setattr(real, "_validate_conv_devices", lambda *a, **k: None)
    launched = []
    for name in (
        "_launch_1x1x1_3d",
        "_launch_general_3d",
        "_launch_3x3x3_cblocked",
        "_launch_winograd_hw_f4x3",
    ):
        monkeypatch.setattr(real, name, lambda *a, _n = name, **k: launched.append(_n))
    monkeypatch.setattr(
        real, "prepack_ncdhw_to_cblocked", lambda t, b: (t, -(-t.shape[1] // b) * b)
    )
    xt = torch.empty(x, device = "meta", dtype = torch.bfloat16)
    wt = torch.empty(w, device = "meta", dtype = torch.bfloat16)
    if ok:
        real._route_and_run(xt, wt, None, stride, padding, (1, 1, 1), "none", 64, "ncdhw")
        assert len(launched) == 1
    else:
        with pytest.raises(U.Conv3dIndexRangeError, match = "int32"):
            real._route_and_run(xt, wt, None, stride, padding, (1, 1, 1), "none", 64, "ncdhw")
        assert not launched


def test_router_plan_and_launch_guard_agree_on_every_route(monkeypatch):
    cfg, U, real = _vendored()
    monkeypatch.setattr(cfg, "get_arch", lambda: "gfx1151")
    monkeypatch.setattr(real, "_is_amd_wave32", lambda: True)
    k = _Kernels()
    seen = set()
    for wino in (False, True):
        monkeypatch.setattr(real, "ALLOW_WINOGRAD", wino)
        for w, x in WAN_720 + [(list(_LTX_CONV_IN[0]), list(_WAN_PREPACK_LITERAL))]:
            for pad in ((0, 0, 0), (0, 1, 1)):
                if w[3] == 1 and pad != (0, 0, 0):
                    continue
                route, _extra, biggest = R.plan(k, tuple(x), tuple(w), 2, (1, 1, 1), pad, (1, 1, 1))
                OD, P, Q = real._out_dhw(*x[2:], *w[2:], (1, 1, 1), pad, (1, 1, 1))
                ext = U.launch_extents(route.name, *x, w[0], *w[2:], OD, P, Q, 64)
                assert biggest == max(ext.values()), (route.name, x, w)
                seen.add(route.name)
    assert {"ONE_X_ONE_X_ONE", "GENERAL", "CBLOCKED_NCDHW"} <= seen and any(
        s.startswith("WINOGRAD") for s in seen
    )


def _ltx_conv_in_vae():
    vae = torch.nn.Module()
    vae.decoder = torch.nn.ModuleList(
        [torch.nn.Conv3d(128, 1024, 3, padding = (0, 1, 1), device = "meta", dtype = torch.bfloat16)]
    )
    return vae


def test_prebuild_never_queues_an_input_the_router_would_refuse(cold, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    vae = _ltx_conv_in_vae()
    assert R.install(vae) == 1
    assert R.prebuild(vae) > 0
    mod = R._kernels()
    for s in cold.kicks[-1]["specs"]:
        _r, _e, biggest = R.plan(mod, s["x"], s["w"], 2, s["stride"], s["padding"], s["dilation"])
        assert biggest <= R._INT32_MAX, s["x"]
    assert list(_WAN_PREPACK_LITERAL) not in [s["x"] for s in cold.kicks[-1]["specs"]]


class _FaultingKernels(_Kernels):
    def __init__(self, bad):
        super().__init__()
        self.bad, self.poisoned, self.seen = tuple(bad), False, []

    def conv3d(self, x, w, b, stride, padding, dilation):
        self.seen.append(tuple(x.shape))
        if self.poisoned or tuple(x.shape) == self.bad:
            self.poisoned = True
            raise RuntimeError(_HIP_700)
        return super().conv3d(x, w, b, stride, padding, dilation)


_W64 = (64, 64, 3, 3, 3)
_TINY64 = [(1, 64, 1, 1, 1), (1, 64, 1, 1, 3), (1, 64, 1, 4, 4)]


def _conv64_vae():
    vae = torch.nn.Module()
    vae.decoder = torch.nn.ModuleList([torch.nn.Conv3d(64, 64, 3, padding = 1, dtype = torch.bfloat16)])
    return vae


def _job(
    cold,
    shapes,
    w = _W64,
):
    pytest.importorskip("triton")
    path = R._manifest_path()
    mod = R._kernels()
    specs = []
    for x in shapes:
        s = R._spec(x, w, _O3, _O3, _O3, torch.bfloat16, True, True, 0)
        s["key"] = R._variant_key(mod, x, w, _O3, _O3, _O3, torch.bfloat16, True, True)
        specs.append(s)
    return {
        "device": 0,
        "manifest": path,
        "oom_report": R._oom_report_path(path),
        "winograd": False,
        "selfcheck": [],
        "specs": specs,
    }


def test_child_stops_at_the_first_gpu_fault_and_refuses_that_variant(cold, monkeypatch, capsys):
    monkeypatch.setattr(R, "_child_device", lambda _t, _i: torch.device("cpu"))
    shapes = _TINY64
    job = _job(cold, shapes)
    fake = _FaultingKernels(bad = shapes[1])
    monkeypatch.setitem(R._STATE, "mod", fake)
    exits = []
    monkeypatch.setattr(R, "_child_abort", lambda rc: exits.append(rc))
    keys = [s["key"] for s in job["specs"]]
    assert len(set(keys)) == len(keys) == 3
    R._prebuild_child(job)
    assert fake.seen == shapes[:2], "the child kept launching on a poisoned context"
    data = R._read_manifest(job["manifest"])
    assert data["keys"] == [keys[0]]
    assert list(data.get("refused", {})) == [keys[1]]
    assert exits and exits[0] != 0
    err = capsys.readouterr().err
    for x in shapes[:2]:
        assert str(list(x)) in err, err
    assert "700" in err


def test_a_fault_refunds_the_variants_the_child_never_reached_and_refuses_only_the_culprit(
    cold, monkeypatch
):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setattr(R, "_child_device", lambda _t, _i: torch.device("cpu"))
    monkeypatch.setattr(R, "_child_abort", lambda rc: None)
    monkeypatch.setattr(R, "_literal_inputs", lambda *a, **k: [])
    vae = _conv64_vae()
    R._merge_manifest(R._manifest_path(), selfcheck = {R._sc_key(R._kernels(), torch.bfloat16): True})
    assert R.install(vae) == 1
    n = R.prebuild(vae)
    assert n == 3
    job = cold.kicks[-1]
    specs = job["specs"]
    bad = specs[1]
    fake = _FaultingKernels(bad = bad["x"])
    monkeypatch.setitem(R._STATE, "mod", fake)
    R._prebuild_child(job)
    R._child_exit(R.FAULT_EXIT)
    data = R._read_manifest(R._manifest_path())
    assert list(data["refused"]) == [bad["key"]] and data["keys"] == [specs[0]["key"]]
    rest = {s["key"] for s in specs[2:]}
    assert set(R._PENDING) == rest, "the unreached variants must go to the next child"
    assert all(R._ATTEMPTS.get(k, 0) == 0 for k in rest)
    assert R._ATTEMPTS.get(bad["key"]) == 1
    fake.poisoned, fake.bad = False, ()
    assert R._kick() is True
    R._prebuild_child(cold.kicks[-1])
    R._child_exit(0)
    data = R._read_manifest(R._manifest_path())
    assert set(data["keys"]) == {specs[0]["key"]} | rest and not R._PENDING
    for d in (R._READY, R._VKEYS, R._PENDING, R._ATTEMPTS):
        d.clear()
    R._REFUSED.clear()
    R._PB.clear()
    cold.kicks.clear()
    assert R.prebuild(vae) == 0 and not cold.kicks


def test_a_crashed_child_refuses_the_variant_it_was_launching(cold, monkeypatch):
    monkeypatch.setattr(R, "DEFAULT_ON_VAES", ("Module",))
    monkeypatch.setattr(R, "_literal_inputs", lambda *a, **k: [])
    vae = _conv64_vae()
    R._merge_manifest(R._manifest_path(), selfcheck = {R._sc_key(R._kernels(), torch.bfloat16): True})
    R.install(vae)
    R.prebuild(vae)
    specs = cold.kicks[-1]["specs"]
    report = cold.kicks[-1]["oom_report"]
    R._write_child_report(
        report, {"oom": [], "done": [specs[0]["key"]], "current": specs[1]["key"]}
    )
    R._child_exit(-9)
    assert not R._read_manifest(R._manifest_path()).get("refused")
    R.cancel_pending()
    R.prebuild(vae)
    R._write_child_report(
        report, {"oom": [], "done": [specs[0]["key"]], "current": specs[1]["key"]}
    )
    R._child_exit(-11)
    assert list(R._read_manifest(R._manifest_path())["refused"]) == [specs[1]["key"]]
    assert {s["key"] for s in specs[2:]} <= set(R._PENDING) and specs[1]["key"] not in R._PENDING


def test_hip_runtime_oom_requires_allocation_failure(monkeypatch):
    for text in (
        "HIP error: out of memory",
        "hipErrorOutOfMemory",
        "Triton Error [HIP]: Code: 2, Messsage: out of memory",
    ):
        assert R._hip_oom(RuntimeError(text))
    assert not R._hip_oom(ValueError("hipErrorOutOfMemory"))
    for text in (
        "out of memory",
        "Triton Error [HIP]: Code: 700, Message: illegal address",
        "hipErrorIllegalAddress after hipErrorOutOfMemory",
        "HIP error: launch failure",
        "Triton Error [HIP]: Code: 702, Message: out of memory",
    ):
        assert not R._hip_oom(RuntimeError(text))


def test_hip_runtime_oom_keeps_live_conv_retryable(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    vae = _vae()
    R.install(vae)
    x = _x()
    with torch.no_grad():
        ref = F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)
        gpu.fail = RuntimeError("Triton Error [HIP]: Code: 2, Messsage: out of memory")
        assert torch.equal(vae.conv(x), ref)
        assert not R._FAILED and R.COUNTS["fallback_memory"] == 1 and R.COUNTS["routed"] == 0
        gpu.fail = None
        assert torch.equal(vae.conv(x), ref)
        assert R.COUNTS["routed"] == 1 and R.COUNTS["fallback_error"] == 0
        gpu.fail = torch.OutOfMemoryError("HIP out of memory")
        with pytest.raises(torch.OutOfMemoryError):
            vae.conv(x)
        gpu.fail = RuntimeError("HIP error: launch failure")
        vae.conv(x)
        assert R._FAILED


@pytest.mark.parametrize("check", [True, False])
def test_hip_runtime_oom_refunds_conv_child(cold, monkeypatch, check):
    monkeypatch.setattr(R, "_child_device", lambda *_: torch.device("cpu"))
    job = _job(cold, _TINY64[:1])
    if check:
        monkeypatch.setenv(R.SELFCHECK_ENV, "1")
        job.update(selfcheck = ["bfloat16"], specs = [])
        key = "selfcheck|" + R._sc_key(cold, torch.bfloat16)
    else:
        key = job["specs"][0]["key"]
    cold.fail = RuntimeError("Triton Error [HIP]: Code: 2, Messsage: out of memory")
    R._ATTEMPTS[key] = 1
    assert R._prebuild_child_run(job) == 0
    R._child_exit(0)
    assert R._ATTEMPTS[key] == 0 and key not in R._REFUSED
    assert not R._read_manifest(job["manifest"]).get("selfcheck")
    assert not R._read_manifest(job["manifest"]).get("keys")
    cold.fail = None
    assert R._prebuild_child_run(job) == 0
    data = R._read_manifest(job["manifest"])
    if check:
        assert data["selfcheck"][R._sc_key(cold, torch.bfloat16)]
    else:
        assert key in data["keys"]


def test_hip_runtime_oom_in_live_selfcheck_caches_no_verdict(gpu, monkeypatch):
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    monkeypatch.setenv(R.SELFCHECK_ENV, "1")
    for k in [k for k in R._STATE if isinstance(k, tuple) and k[0] == "selfcheck"]:
        monkeypatch.delitem(R._STATE, k)
    vae = _vae()
    R.install(vae)
    x = _x()
    with torch.no_grad():
        ref = F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)
        gpu.fail = RuntimeError("Triton Error [HIP]: Code: 2, Messsage: out of memory")
        assert torch.equal(vae.conv(x), ref)
        assert not any(isinstance(k, tuple) and k[0] == "selfcheck" for k in R._STATE)
        assert R.COUNTS["fallback_memory"] == 1 and R.COUNTS["routed"] == 0
        gpu.fail = None
        assert torch.equal(vae.conv(x), ref)
        assert R.COUNTS["routed"] == 1
    for k in [k for k in R._STATE if isinstance(k, tuple) and k[0] == "selfcheck"]:
        R._STATE.pop(k)


def _hip_refusal_holding(store):
    def conv3d(x, w, b, stride, padding, dilation):
        import weakref

        out = torch.empty(4096)
        store.append(weakref.ref(out))
        raise RuntimeError("Triton Error [HIP]:  Code: 2, Messsage: out of memory")

    return conv3d


@pytest.mark.parametrize("check", [False, True])
def test_hip_runtime_oom_fallback_frees_the_failed_launch_and_clears_the_error(
    gpu, monkeypatch, check
):
    from core.inference import host_pinning

    monkeypatch.setenv(R.ENABLE_ENV, "1")
    if check:
        monkeypatch.setenv(R.SELFCHECK_ENV, "1")
        for k in [k for k in R._STATE if isinstance(k, tuple) and k[0] == "selfcheck"]:
            monkeypatch.delitem(R._STATE, k)
    consumed = []
    monkeypatch.setattr(host_pinning, "consume_cuda_error", lambda: consumed.append(1))
    store, alive = [], []
    monkeypatch.setattr(gpu, "conv3d", _hip_refusal_holding(store))
    stock = torch.nn.Conv3d._conv_forward

    def miopen(self, input, weight, bias):
        alive.append(store[-1]() is not None)
        return stock(self, input, weight, bias)

    monkeypatch.setattr(torch.nn.Conv3d, "_conv_forward", miopen)
    vae = _vae()
    R.install(vae)
    x = _x()
    with torch.no_grad():
        ref = F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)
        out = vae.conv(x)
    assert torch.equal(out, ref)
    assert R.COUNTS["fallback_memory"] == 1 and not R._FAILED
    assert alive == [False], "MIOpen ran while the failed Triton launch still held its tensors"
    assert consumed == [1], "the HIP refusal must not stay pending for MIOpen's launch"
    if check:
        assert not any(isinstance(k, tuple) and k[0] == "selfcheck" for k in R._STATE)
        for k in [k for k in R._STATE if isinstance(k, tuple) and k[0] == "selfcheck"]:
            R._STATE.pop(k)


@pytest.mark.parametrize("check", [True, False])
def test_hip_runtime_oom_in_conv_child_clears_the_pending_error(cold, monkeypatch, check):
    from core.inference import host_pinning

    consumed = []
    monkeypatch.setattr(host_pinning, "consume_cuda_error", lambda: consumed.append(1))
    monkeypatch.setattr(R, "_child_device", lambda *_: torch.device("cpu"))
    job = _job(cold, _TINY64[:1])
    if check:
        monkeypatch.setenv(R.SELFCHECK_ENV, "1")
        job.update(selfcheck = ["bfloat16"], specs = [])
    cold.fail = RuntimeError("Triton Error [HIP]:  Code: 2, Messsage: out of memory")
    assert R._prebuild_child_run(job) == 0
    R._child_exit(0)
    assert consumed == [1], "the next variant's launch would raise the pending HIP refusal"


def _half_loaded_kernel(monkeypatch, error):
    from unittest import mock

    tc = pytest.importorskip("triton.compiler.compiler")
    kernel = object.__new__(tc.CompiledKernel)
    kernel._run = kernel.module = kernel.function = None
    kernel.metadata = types.SimpleNamespace(shared = 0, tmem_size = None, num_warps = 1, warp_size = 32)
    kernel.metadata_group, kernel.hash = {}, "hash"
    kernel.src, kernel.name, kernel.kernel = None, "fake", b""
    loader = mock.Mock(side_effect = [error, (1, 2, 0, 0, 1024)])
    driver = types.SimpleNamespace(
        get_current_device = lambda: 0,
        launcher_cls = lambda *a: lambda function: function,
        utils = types.SimpleNamespace(load_binary = loader, unload_module = lambda m: None),
        get_current_target = lambda: types.SimpleNamespace(warp_size = 32),
    )
    monkeypatch.setattr(tc, "driver", types.SimpleNamespace(active = driver))
    monkeypatch.setattr(tc, "max_shared_mem", lambda *_: 65536)
    with pytest.raises(RuntimeError):
        kernel.run
    jit = types.SimpleNamespace(device_caches = {0: ({"key": kernel}, None, None, None, None)})
    return kernel, loader, jit


def test_hip_runtime_oom_in_module_load_reloads_the_cached_kernel(gpu, monkeypatch):
    err = RuntimeError("Triton Error [HIP]:  Code: 2, Messsage: out of memory")
    kernel, loader, jit = _half_loaded_kernel(monkeypatch, err)
    fake = types.ModuleType(R.__name__.rpartition(".")[0] + ".rocm_triton_conv3d._oom_probe")
    fake.jit = jit
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setenv(R.ENABLE_ENV, "1")
    vae = _vae()
    R.install(vae)
    x = _x()
    with torch.no_grad():
        gpu.fail = err
        vae.conv(x)
    assert R.COUNTS["fallback_memory"] == 1 and not R._FAILED
    # the retry must load the module again, not launch the cached launcher with function=None
    assert kernel.run(kernel.function) == 2 and loader.call_count == 2
    kernel.module = None


def test_a_legacy_manifest_drops_hip_refusal_verdicts_once(cold):
    import json

    path = R._manifest_path()
    os.makedirs(os.path.dirname(path), exist_ok = True)
    oom = "RuntimeError: Triton Error [HIP]:  Code: 2, Messsage: out of memory"
    fault = "RuntimeError: Triton Error [HIP]:  Code: 700, Messsage: an illegal memory access"
    with open(path, "w", encoding = "utf-8") as f:
        json.dump(
            {
                "keys": ["ok"],
                "selfcheck": {"bad|sc": False, "good|sc": True},
                "refused": {"oom": oom, "fault": fault},
            },
            f,
        )
    R._refresh(force = True)
    assert "ok" in R._READY and R._PB["selfcheck"] == {"good|sc": True}
    assert R._REFUSED == {
        "fault"
    }, "a refused HIP allocation would keep MIOpen forever after the upgrade"
    R._merge_manifest(path, selfcheck = {"bad|sc": False})
    data = R._read_manifest(path)
    assert data["v"] == R.MANIFEST_VERSION and data["selfcheck"] == {
        "bad|sc": False,
        "good|sc": True,
    }
    assert data["refused"] == {"fault": fault} and data["keys"] == ["ok"]
