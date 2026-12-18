# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MPS one-pass widen: routing, gates, latch, and the kernel formula vs torch. The real kernel runs on Apple Silicon only."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

# torch 2.16 dropped the public torch.jit.trace; the tracer itself (and torch.jit.is_tracing) remain.
_jit_trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace

import core.inference.diffusion_fp8_dequant as fd  # noqa: E402
import core.inference.diffusion_fp8_dequant_mps as mk  # noqa: E402
import core.inference.diffusion_native_quant as nq  # noqa: E402

SCALES = (
    1.0,
    2.0**-20,
    2.0**20,
    448.0,
    1 / 448,
    0.7,
    3.3e-3,
    1e-40,
    2.0**-140,
    -1.5,
    2.0**100,
    0.0,
)
FMTS = (None, "float8_e4m3fn", "float8_e5m2")
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
BITS = {2: torch.int16, 4: torch.int32}


def test_imports_own_tree():
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    for mod in (fd, mk, nq):
        assert os.path.realpath(mod.__file__).startswith(root + os.sep), mod.__file__


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.delenv(mk.MPS_DEQUANT_ENV, raising = False)
    monkeypatch.setattr(mk, "_FAILED", [False])
    monkeypatch.setattr(mk, "_LIB", [None, None, False])
    monkeypatch.setattr(mk, "_TABLES", {})
    monkeypatch.setattr(mk, "_PARAMS", {})


class _Dev:
    def __init__(self, kind):
        self.type = kind

    def __str__(self):
        return self.type


class _FakeCodes:
    """Stands in for an MPS tensor (none exists off Apple Silicon): only what the routing reads."""

    def __init__(
        self,
        shape,
        dtype,
        kind = "mps",
        contiguous = True,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = _Dev(kind)
        self.is_cuda = kind == "cuda"
        self._contiguous = contiguous

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self._contiguous

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n


def _codes(fmt):
    codes = torch.arange(256, dtype = torch.uint8).repeat(len(SCALES), 1).contiguous()
    return codes.view(torch.int8) if fmt is None else codes


def _torch_ref(codes, scale, dtype, fmt):
    wide = (
        codes.to(torch.float32)
        if fmt is None
        else codes.view(getattr(torch, fmt)).to(torch.float32)
    )
    return (wide * scale[:, None]).to(dtype)


def _rne_bf16(f, nan_bits):
    """The Metal ``unsloth_bf16_bits`` on int64 so the add cannot wrap."""
    u = f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    u = torch.where(torch.isnan(f), torch.full_like(u, nan_bits), u)
    return (u & 0xFFFF).to(torch.int32).to(torch.int16).view(torch.bfloat16)


class _EmulatedLib:
    """Each kernel computed as the Metal source does, over the uchar4 / out4 buffers it is handed."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if not name.startswith("widen_"):
            raise AttributeError(name)

        def run(codes, table, scale, out, params, threads, group_size):
            groups, cols4, nan_bits = (int(v) for v in params.tolist())
            self.calls.append((name, threads, group_size, groups, cols4))
            assert codes.dtype is torch.uint8 and codes.is_contiguous() and out.is_contiguous()
            assert threads == groups and threads * 4 == out.numel()
            flat = codes.reshape(-1).long()
            row = torch.arange(flat.numel()) // 4 // cols4
            wide = table[flat] * scale[row]
            if name == "widen_bf16":
                res = _rne_bf16(wide, nan_bits)
            elif name == "widen_f16":
                res = wide.to(torch.float16)
            else:
                res = wide
            out.view(-1).copy_(res)

        return run


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_launcher_and_kernel_formula_are_bitwise(monkeypatch, fmt, dtype):
    """Every code byte x rounding / overflow / subnormal / signed-zero scales, through the real host launcher."""
    lib = _EmulatedLib()
    monkeypatch.setattr(mk, "_LIB", [lib, None, True])
    codes = _codes(fmt)
    scale = torch.tensor(SCALES, dtype = torch.float32)
    got = mk._launch(codes, mk._table(fmt, codes.device), scale, dtype)
    ref = _torch_ref(codes, scale, dtype, fmt)
    nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(got), nan)
    assert torch.equal(
        got.view(BITS[got.element_size()])[~nan], ref.view(BITS[ref.element_size()])[~nan]
    )
    assert lib.calls == [
        ("widen_" + mk._suffix(dtype), codes.numel() // 4, mk._GROUP, codes.numel() // 4, 64)
    ]


def test_table_matches_the_mps_torch_path_table():
    for fmt in ("float8_e4m3fn", "float8_e5m2"):
        assert torch.equal(
            mk._table(fmt, "cpu").view(torch.int32),
            nq.fp8_lookup_table(fmt, "cpu").view(torch.int32),
        )
    assert torch.equal(
        mk._table(None, "cpu"), torch.arange(256, dtype = torch.uint8).view(torch.int8).float()
    )


@pytest.mark.parametrize(
    "shape, dtype, fmt, out, contiguous, want",
    [
        ((8, 16), torch.uint8, "float8_e4m3fn", torch.bfloat16, True, True),
        ((8, 16), torch.uint8, "float8_e5m2", torch.float16, True, True),
        ((8, 16), torch.int8, None, torch.float32, True, True),
        (
            (8, 16),
            torch.uint8,
            None,
            torch.bfloat16,
            True,
            False,
        ),  # unsigned integer codes: not decoded
        ((8, 16), torch.int8, "float8_e4m3fn", torch.bfloat16, True, False),
        ((8, 16), torch.uint8, "nvfp4", torch.bfloat16, True, False),
        ((8, 16), torch.uint8, "float8_e4m3fn", torch.float64, True, False),
        ((8, 18), torch.uint8, "float8_e4m3fn", torch.bfloat16, True, False),  # cols % 4
        ((8, 16), torch.uint8, "float8_e4m3fn", torch.bfloat16, False, False),
        ((8, 4, 4), torch.uint8, "float8_e4m3fn", torch.bfloat16, True, False),
        ((0, 16), torch.uint8, "float8_e4m3fn", torch.bfloat16, True, False),
    ],
)
def test_eligible(shape, dtype, fmt, out, contiguous, want):
    assert mk.eligible(_FakeCodes(shape, dtype, contiguous = contiguous), out, fmt) is want


@pytest.mark.parametrize("kind", ("cpu", "cuda", "xpu"))
def test_eligible_is_mps_only(kind):
    assert not mk.eligible(_FakeCodes((8, 16), torch.uint8, kind), torch.bfloat16, "float8_e4m3fn")


def test_kill_switch_and_latch(monkeypatch):
    codes = _FakeCodes((8, 16), torch.uint8)
    assert mk.eligible(codes, torch.bfloat16, "float8_e4m3fn")
    monkeypatch.setenv(mk.MPS_DEQUANT_ENV, "0")
    assert not mk.eligible(codes, torch.bfloat16, "float8_e4m3fn")
    monkeypatch.delenv(mk.MPS_DEQUANT_ENV)
    mk._FAILED[0] = True
    assert not mk.eligible(codes, torch.bfloat16, "float8_e4m3fn")


def test_dequant_rows_routes_mps_operands_to_the_kernel(monkeypatch):
    seen = []
    sentinel = object()
    monkeypatch.setattr(mk, "widen", lambda c, s, d, f: seen.append((c, d, f)) or sentinel)
    codes = _FakeCodes((8, 16), torch.uint8)
    scale = torch.ones(8)
    assert fd.dequant_rows(codes, scale, torch.bfloat16, None, "float8_e4m3fn") is sentinel
    assert seen == [(codes, torch.bfloat16, "float8_e4m3fn")]
    # The single-file fp8 loader's ``triton_ok=False`` call keeps its own path.
    monkeypatch.setattr(fd, "int8_one_pass_ok", lambda *a: False)
    monkeypatch.setattr(fd, "chunk_rows", lambda *a: 0)
    widen_calls = []
    out = fd.dequant_rows(
        codes,
        scale,
        torch.bfloat16,
        lambda c: widen_calls.append(1) or torch.ones(8, 16),
        triton_ok = False,
    )
    assert len(seen) == 1 and widen_calls == [1] and out.dtype == torch.bfloat16


def test_declined_kernel_keeps_the_torch_loop(monkeypatch):
    monkeypatch.setattr(mk, "widen", lambda *a: None)
    monkeypatch.setattr(fd, "int8_one_pass_ok", lambda *a: False)
    monkeypatch.setattr(fd, "chunk_rows", lambda *a: 0)
    calls = []
    out = fd.dequant_rows(
        _FakeCodes((8, 16), torch.uint8),
        torch.ones(8),
        torch.float16,
        lambda c: calls.append(1) or torch.ones(8, 16),
    )
    assert calls == [1] and out.dtype == torch.float16


@pytest.mark.parametrize("fmt", FMTS)
def test_cpu_layers_never_touch_the_kernel(monkeypatch, fmt):
    """CPU (and so CUDA, which never reaches the branch either) widen exactly as before."""
    monkeypatch.setattr(mk, "widen", lambda *a: pytest.fail("MPS kernel on a non-MPS operand"))
    monkeypatch.setattr(mk, "_library", lambda: pytest.fail("compiled on a non-MPS operand"))
    monkeypatch.setattr(fd, "CHUNK_SCRATCH_BYTES_CPU", 4)
    codes = _codes(fmt)
    scale = torch.tensor(SCALES, dtype = torch.float32)
    store = codes.view(getattr(torch, fmt)) if fmt else codes
    lin = torch.nn.Linear(codes.shape[1], codes.shape[0], bias = False, dtype = torch.bfloat16)
    layer = nq.native_linear_class()(
        lin, nq.NATIVE_FP8 if fmt else nq.NATIVE_INT8, codes = store, scale = scale
    )
    for dtype in DTYPES:
        got = layer._stored_weight(dtype)
        ref = _torch_ref(codes, scale, dtype, fmt)
        assert torch.equal(got.view(BITS[got.element_size()]), ref.view(BITS[ref.element_size()]))


def test_launch_failure_latches_and_returns_none(monkeypatch):
    class Boom:
        def __getattr__(self, name):
            def run(*a, **k):
                raise RuntimeError("pipeline state failed")

            return run

    monkeypatch.setattr(mk, "eligible", lambda *a: True)
    monkeypatch.setattr(mk, "_LIB", [Boom(), None, True])
    codes = _codes("float8_e4m3fn")
    scale = torch.ones(codes.shape[0])
    assert mk.widen(codes, scale, torch.bfloat16, "float8_e4m3fn") is None
    assert mk._FAILED[0] is True


class _Recorder:
    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        def run(*a, **k):
            self.calls += 1

        return run


@pytest.mark.parametrize("how", ["fake", "function_mode", "dispatch_mode", "jit_trace"])
def test_traced_fake_or_mode_calls_never_launch(monkeypatch, how):
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode

    lib = _Recorder()
    monkeypatch.setattr(mk, "eligible", lambda *a: True)
    monkeypatch.setattr(mk, "_LIB", [lib, None, True])
    monkeypatch.setattr(mk, "_table", lambda fmt, device: torch.zeros(256))
    codes = _codes("float8_e4m3fn")
    scale = torch.ones(codes.shape[0])
    assert mk.widen(codes, scale, torch.bfloat16, "float8_e4m3fn") is not None and lib.calls == 1

    class _F(TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    class _D(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    got = []
    if how == "fake":
        from torch._subclasses.fake_tensor import FakeTensorMode

        mode = FakeTensorMode()
        fake = mode.from_tensor(codes)
        got.append(mk.widen(fake, scale, torch.bfloat16, "float8_e4m3fn"))
        with mode:
            got.append(mk.widen(fake, mode.from_tensor(scale), torch.bfloat16, "float8_e4m3fn"))
    elif how == "function_mode":
        with _F():
            got.append(mk.widen(codes, scale, torch.bfloat16, "float8_e4m3fn"))
    elif how == "dispatch_mode":
        with _D():
            got.append(mk.widen(codes, scale, torch.bfloat16, "float8_e4m3fn"))
    else:

        def fn(c, s):
            out = mk.widen(c, s, torch.bfloat16, "float8_e4m3fn")
            got.append(out)
            return s if out is None else out

        _jit_trace(fn, (codes, scale), check_trace = False)
    assert got and all(o is None for o in got)
    assert lib.calls == 1


@pytest.mark.parametrize("stage", ["compile", "self_check"])
def test_oom_while_resolving_propagates_and_retries(monkeypatch, stage):
    oom = getattr(torch, "OutOfMemoryError", RuntimeError)
    lib = _Recorder()

    def boom(*a, **k):
        raise oom("MPS backend out of memory")

    if stage == "compile":
        monkeypatch.setattr(torch.mps, "compile_shader", boom, raising = False)
    else:
        monkeypatch.setattr(torch.mps, "compile_shader", lambda src: lib, raising = False)
        monkeypatch.setattr(mk, "_self_check", boom)
    with pytest.raises(oom):
        mk._library()
    assert mk.status()["compiled"] is None and mk.status()["reason"] is None
    monkeypatch.setattr(torch.mps, "compile_shader", lambda src: lib, raising = False)
    monkeypatch.setattr(mk, "_self_check", lambda: None)
    assert mk._library() is lib
    assert mk.status()["compiled"] is True


def test_no_compiler_declines(monkeypatch):
    monkeypatch.setattr(mk, "eligible", lambda *a: True)
    monkeypatch.delattr(torch.mps, "compile_shader", raising = False)
    codes = _codes("float8_e4m3fn")
    assert mk.widen(codes, torch.ones(codes.shape[0]), torch.bfloat16, "float8_e4m3fn") is None
    assert mk.status()["compiled"] is False and mk.status()["reason"]


_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


@pytest.mark.skipif(
    not (_MPS and hasattr(torch.mps, "compile_shader")),
    reason = "needs Apple MPS with compile_shader",
)
@pytest.mark.parametrize("fmt", FMTS)
def test_real_kernel_matches_the_mps_torch_loop(monkeypatch, fmt):
    monkeypatch.setattr(fd, "CHUNK_SCRATCH_BYTES_ACCEL", 4096)
    codes = torch.randint(0, 256, (515, 1028), dtype = torch.uint8)
    codes = codes.view(torch.int8) if fmt is None else codes
    scale = torch.rand(515, 1) + 1e-3
    store = codes.view(getattr(torch, fmt)) if fmt else codes
    lin = torch.nn.Linear(1028, 515, bias = False, dtype = torch.bfloat16)
    layer = nq.native_linear_class()(
        lin, nq.NATIVE_FP8 if fmt else nq.NATIVE_INT8, codes = store, scale = scale
    ).to("mps")
    launches = []
    real_launch = mk._launch

    def counted(c, *a, **k):
        out = real_launch(c, *a, **k)
        if tuple(c.shape) == (515, 1028):  # the production layer, not the self-check
            launches.append(out.dtype)
        return out

    monkeypatch.setattr(mk, "_launch", counted)
    for dtype in DTYPES:
        before = len(launches)
        monkeypatch.setenv(mk.MPS_DEQUANT_ENV, "0")
        ref = layer._stored_weight(dtype)
        assert len(launches) == before  # the reference never used the shader
        monkeypatch.delenv(mk.MPS_DEQUANT_ENV)
        got = layer._stored_weight(dtype)
        assert mk.status()["compiled"] is True
        # a failed launch returns the torch loop's result, which would also match ref: prove the shader ran
        assert mk.status()["failed"] is False
        assert launches[before:] == [dtype]
        nan = torch.isnan(ref)
        assert torch.equal(torch.isnan(got), nan)
        assert torch.equal(
            got.view(BITS[got.element_size()])[~nan], ref.view(BITS[ref.element_size()])[~nan]
        )
