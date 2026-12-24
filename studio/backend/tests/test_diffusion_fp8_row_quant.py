# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fused per-row fp8 quant, checked byte for byte against torchao's; ineligible or unsafe cases keep torchao's forward."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")


def _fp8_linear(
    n = 48,
    k = 64,
    bias = False,
    device = "cpu",
):
    from core.inference.diffusion_comfy_quant import _fp8_tensor

    torch.manual_seed(0)
    lin = torch.nn.Linear(k, n, bias = bias, dtype = torch.bfloat16)
    w = lin.weight.detach().float()
    scale = w.abs().amax(1, keepdim = True).clamp(min = 1e-12) / 448.0
    t = _fp8_tensor(
        "x.weight", (w / scale).to(torch.float8_e4m3fn), scale.squeeze(1), torch.bfloat16
    )
    lin.weight = torch.nn.Parameter(t, requires_grad = False)
    return lin.to(device)


def _run(code: str, **env) -> str:
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd = str(_BACKEND),
        env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", **env),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0 and "OK" in out.stdout, (out.stdout[-2000:], out.stderr[-4000:])
    return out.stdout


@pytest.fixture(autouse = True)
def _no_stored_verdicts(monkeypatch):
    # Faked checks must neither read nor store a verdict on a real GPU (test_diffusion_act_quant_persisted covers it).
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")


@pytest.fixture
def frq(monkeypatch):
    from core.inference import diffusion_fp8_row_quant as mod

    if mod.triton is None:  # routing tests stub the kernel; CPU runners may have no Triton
        monkeypatch.setattr(mod, "triton", object())
    monkeypatch.setattr(
        mod, "_STATE", {"verified": {}, "covered": {}, "calls": 0, "reason": "", "check_s": 0.0}
    )
    return mod


def test_only_hosted_per_row_fp8_linears_are_eligible(frq):
    assert frq.eligible(_fp8_linear()) == pytest.approx(1e-12)
    assert frq.eligible(torch.nn.Linear(8, 8)) is None
    lin = _fp8_linear()
    lin.weight.act_quant_kwargs.hp_value_ub = 1.0
    assert frq.eligible(lin) is None
    lin = _fp8_linear()
    lin.weight.act_quant_kwargs.hp_value_lb = None  # no floor: a zero row would divide by 0
    assert frq.eligible(lin) is None
    lin = _fp8_linear()
    lin.weight.qdata = lin.weight.qdata.t().contiguous().t()
    assert frq.eligible(lin) is None


# bf16 is checked against torchao on CPU (its divide matches CUDA's multiply by the reciprocal); fp16 against the CUDA
# formula, since CPU's exact fp16 divide differs from it on 39 magnitudes.
_ORACLE = """
import torch
from core.inference import diffusion_fp8_row_quant as frq
from torchao.quantization.quant_primitives import _quantize_affine_float8

INV = torch.tensor(1.0 / 448.0, dtype = torch.float32)

def cuda_formula(x, lb):
    amax = x.abs().amax(-1, keepdim = True)
    amax = torch.clamp(amax, min = lb)
    s = (amax.float() * INV).to(x.dtype).float()
    return _quantize_affine_float8(x.float(), s, torch.float8_e4m3fn), s

def cpu_nan_sign(got, want):
    # A NaN scale makes every code NaN (0x7f | sign). CUDA's divide returns the canonical +NaN on both sides (the GPU
    # test holds that byte for byte); x86 keeps the NaN operand's sign, which torchao takes from the input's NaN bits.
    (q, s), (rq, rs) = got, want
    rows = torch.isnan(s)[:, 0]
    rq = rq.view(torch.uint8).reshape(q.shape).clone()
    assert torch.equal(rq[rows] & 0x7F, torch.full_like(rq[rows], 0x7F))
    qb = q.view(torch.uint8)[rows]
    assert torch.equal(qb & 0x7F, torch.full_like(qb, 0x7F))
    rq[rows] = q.view(torch.uint8)[rows]
    return rq.view(torch.float8_e4m3fn), rs

def check(x, lb, tag):
    got = frq.quantize(x, lb)
    x2 = x.reshape(-1, x.shape[-1])
    want = frq.reference(x2.contiguous(), lb)
    if x.dtype == torch.bfloat16:
        assert frq.same(got, cpu_nan_sign(got, want)), tag
    else:
        assert frq.same(got, cpu_nan_sign(got, cuda_formula(x2, lb))), tag
        rows = torch.isclose(got[1], want[1].float().reshape(got[1].shape), rtol = 0, atol = 0, equal_nan = True)[:, 0]
        want = cpu_nan_sign(got, want)
        assert frq.same((got[0][rows], got[1][rows]), (want[0].reshape(got[0].shape)[rows], want[1].reshape(got[1].shape)[rows])), tag
    return got

torch.manual_seed(0)
for dtype in (torch.bfloat16, torch.float16):
    fmax = torch.finfo(dtype).max
    for m, k in ((1, 64), (19, 3000), (13, 1024), (7, 5376), (3, 8193), (5, 14336), (2, 16)):
        x = torch.randn(m, k) * torch.logspace(-8, 4, m)[:, None]
        x = x.to(dtype)
        for lb in (1e-12, 1e-4, 3.0):
            check(x, lb, (dtype, m, k, lb))
    k = 300
    rows = torch.randn(24, k)
    rows[0] = 0                                       # zero row: the floor sets the scale
    rows[1] = -0.0
    rows[2, :5] = 3e4                                 # saturating codes
    rows[3, 1::2] = 449.0                             # just above the fp8 max before scaling
    rows[4, :] = 448.0
    rows[5, :7] = fmax                                # the dtype max
    rows[6] = rows[6] * 1e-39                         # fp32 subnormals (bf16 keeps them, fp16 flushes to 0)
    rows[7, 1] = float(torch.finfo(dtype).tiny) / 8   # one input subnormal in the row
    rows[8, 2] = float("inf")
    rows[9, 3] = float("-inf")
    rows[10, 4] = float("nan")
    rows[11, :] = float("nan")
    rows[12, 0] = float("inf"); rows[12, 1] = float("nan")
    rows[13] = 1e-30
    rows[14] = torch.linspace(-449, 449, k)
    rows[15] = rows[15].sign() * 2.0 ** torch.randint(-40, 16, (k,)).float()  # exact powers of two: tie rounding
    rows[16] = (torch.arange(k) - k // 2).float() * 2.0 ** -8                  # halfway e4m3 codes
    x = rows.to(dtype)
    for lb in (1e-12, 1e-30, 0.5):
        check(x, lb, (dtype, "special", lb))
    # every bit pattern of the dtype, 256 per row, in rows with a spread of maxima
    bits = torch.arange(-(1 << 15), 1 << 15, dtype = torch.int32).to(torch.int16).view(dtype).reshape(256, 256)
    check(bits, 1e-12, (dtype, "all bit patterns"))
    # M not a multiple of anything, larger M, and 3-D activations
    check(torch.randn(2051, 40).to(dtype), 1e-12, (dtype, "M=2051"))
    x3 = torch.randn(2, 33, 96).to(dtype)
    got3 = check(x3, 1e-12, (dtype, "3-D"))
    # non-contiguous: a transposed view and a column slice quantize as their contiguous copies
    base = torch.randn(64, 200).to(dtype)
    for view in (base.t(), base[:, ::2], base[:, 7:130]):
        got = check(view, 1e-12, (dtype, "view", tuple(view.stride())))
        ref = frq.quantize(view.contiguous(), 1e-12)
        assert frq.same(got, ref)
    # rows are independent: a lockstep batch quantizes as its rows do alone
    a, b = torch.randn(5, 512).to(dtype) * 3, torch.randn(9, 512).to(dtype) * 1e-3
    qa, sa = frq.quantize(a, 1e-12)
    qb, sb = frq.quantize(b, 1e-12)
    qab, sab = frq.quantize(torch.cat([a, b]), 1e-12)
    assert torch.equal(qab.view(torch.uint8), torch.cat([qa, qb]).view(torch.uint8)) and torch.equal(sab, torch.cat([sa, sb]))
    # M = 0
    q0, s0 = frq.quantize(torch.empty(0, 64, dtype = dtype), 1e-12)
    assert q0.shape == (0, 64) and s0.shape == (0, 1)
print("OK")
"""


def test_kernel_matches_torchao_byte_for_byte_in_the_interpreter():
    pytest.importorskip("triton")
    _run(_ORACLE, TRITON_INTERPRET = "1")


def test_negative_control_fails_the_same_check(frq):
    x = torch.randn(4, 64, dtype = torch.bfloat16)
    q, s = frq.reference(x, 1e-12)
    s = s.float()
    assert frq.same((q, s), (q, s))
    assert not frq.same((q, s * (1 + 2**-7)), (q, s))
    q2 = q.view(torch.uint8).clone()
    q2[0, 0] ^= 1
    assert not frq.same((q2.view(torch.float8_e4m3fn), s), (q, s))
    nan = s.clone()
    nan[1] = float("nan")
    assert frq.same((q, nan), (q, nan)) and not frq.same((q, nan), (q, s))


def test_without_triton_the_module_imports_and_keeps_torchao():
    _run(
        """
        import importlib.util
        import sys
        # no triton and no mslk (a Windows host without triton-windows has neither); torchao imports without them
        _find = importlib.util.find_spec
        importlib.util.find_spec = lambda n, *a, **k: None if n.split(".")[0] in ("triton", "mslk") else _find(n, *a, **k)
        for name in ("triton", "triton.language", "mslk"):
            sys.modules[name] = None
        import torch
        from core.inference import diffusion_fp8_row_quant as frq
        assert frq.triton is None
        sys.path.insert(0, "tests")
        from test_diffusion_fp8_row_quant import _fp8_linear
        lin = _fp8_linear()
        assert frq.eligible(lin) is not None
        assert frq.install(lin, device = "cuda") == 0
        assert "forward" not in lin.__dict__
        assert not frq.supported(torch.device("cuda", 0)) and not frq.ready(torch.device("cuda", 0), torch.bfloat16)
        print("OK")
        """
    )


def test_install_needs_an_fp8_cuda_card(frq, monkeypatch):
    lin = _fp8_linear()
    assert frq.install(lin) == 0 and frq.install(lin, device = "cpu") == 0
    assert not frq.supported(torch.device("mps")) and not frq.supported(torch.device("cpu"))
    # A100 / T4 (no e4m3 GEMM) and ROCm: never supported, so never verified
    verified = []
    monkeypatch.setattr(frq, "_verify", lambda *a, **k: verified.append(a) or True)
    for cap, hip in (((8, 0), None), ((7, 5), None), ((9, 4), "7.1.0"), ((12, 0), "7.1.0")):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, _c = cap: _c)
        monkeypatch.setattr(torch.version, "hip", hip)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            frq, "_STATE", {"verified": {}, "covered": {}, "calls": 0, "reason": "", "check_s": 0.0}
        )
        assert not frq.supported(torch.device("cuda", 0)), cap
        assert frq.install(_fp8_linear(), device = "cuda:0") == 0, cap
    # AMD SDK / Radeon wheels: no version.hip, the ROCm tag only in __version__
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (11, 5))
    monkeypatch.setattr(torch.version, "hip", None)
    real_version = torch.__version__
    monkeypatch.setattr(torch, "__version__", "2.10.0+rocm7.1")
    assert not frq.supported(torch.device("cuda", 0))
    monkeypatch.setattr(torch, "__version__", real_version)
    assert verified == []
    # sm89+: installs after the check, which compiles the model's K and the floor
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(frq, "capturing", lambda device: False)
    for cap in ((8, 9), (9, 0), (10, 0), (12, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, _c = cap: _c)
        monkeypatch.setattr(
            frq, "_STATE", {"verified": {}, "covered": {}, "calls": 0, "reason": "", "check_s": 0.0}
        )
        verified.clear()
        root = torch.nn.Sequential(_fp8_linear(48, 64), _fp8_linear(32, 48), torch.nn.Linear(4, 4))
        assert frq.install(root, device = "cuda:0") == 2, cap
        assert frq.install(root, device = "cuda:0") == 0
        ((dev, dtype, ks, lbs),) = verified
        assert dev == torch.device("cuda", 0) and dtype is torch.bfloat16
        assert ks == (48, 64) and lbs == (pytest.approx(1e-12),)


def test_a_failed_check_or_kill_switch_keeps_torchao(frq, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(frq, "capturing", lambda device: False)

    def boom(*_a, **_k):
        raise RuntimeError("triton compile failed")

    monkeypatch.setattr(frq, "_verify", boom)
    lin = _fp8_linear()
    assert frq.install(lin, device = "cuda:0") == 0 and "forward" not in lin.__dict__
    assert "triton compile failed" in frq.describe()["reason"]
    assert frq.describe()["verified"] == {"0:bfloat16": False}
    monkeypatch.setattr(
        frq, "_STATE", {"verified": {}, "covered": {}, "calls": 0, "reason": "", "check_s": 0.0}
    )
    monkeypatch.setattr(frq, "_verify", lambda *a, **k: False)
    assert frq.install(_fp8_linear(), device = "cuda:0") == 0
    monkeypatch.setattr(frq, "_verify", lambda *a, **k: True)
    monkeypatch.setenv(frq.ROW_QUANT_ENV, "0")
    assert frq.install(_fp8_linear(), device = "cuda:0") == 0


def test_no_cold_check_inside_a_cuda_graph_capture(frq, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(frq, "_verify", lambda *a, **k: calls.append(a) or True)
    monkeypatch.setattr(frq, "supported", lambda device: True)
    monkeypatch.setattr(frq, "capturing", lambda device: True)
    assert not frq.ready(torch.device("cuda", 0), torch.bfloat16)
    assert calls == [] and frq.describe()["verified"] == {}
    monkeypatch.setattr(frq, "capturing", lambda device: False)
    assert frq.ready(torch.device("cuda", 0), torch.bfloat16) and len(calls) == 1
    monkeypatch.setattr(frq, "capturing", lambda device: True)
    assert frq.ready(torch.device("cuda", 0), torch.bfloat16) and len(calls) == 1


def test_a_new_width_or_floor_is_checked_before_it_is_served(frq, monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(frq, "_verify", lambda dev, dtype, ks, lbs: calls.append((ks, lbs)) or True)
    monkeypatch.setattr(frq, "supported", lambda device: True)
    monkeypatch.setattr(frq, "capturing", lambda device: False)
    dev = torch.device("cuda", 0)
    assert frq.ready(dev, torch.bfloat16, (64,), (1e-12,)) and calls == [((64,), (1e-12,))]
    assert frq.ready(dev, torch.bfloat16, (64,), (1e-12,)) and len(calls) == 1
    monkeypatch.setattr(frq, "capturing", lambda device: True)
    assert not frq.ready(dev, torch.bfloat16, (14336,), (1e-12,)) and len(calls) == 1
    monkeypatch.setattr(frq, "capturing", lambda device: False)
    assert frq.ready(dev, torch.bfloat16, (14336,), (1e-12,)) and calls[-1] == ((14336,), (1e-12,))
    monkeypatch.setattr(frq, "_verify", lambda *a: False)
    assert not frq.ready(dev, torch.bfloat16, (7168,), (1e-12,))
    assert not frq.ready(dev, torch.bfloat16, (64,), (1e-12,))


def test_an_oom_during_the_check_leaves_no_verdict(frq, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(frq, "supported", lambda device: True)
    monkeypatch.setattr(frq, "capturing", lambda device: False)

    def oom(*_a):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(frq, "_verify", oom)
    lin = _fp8_linear()
    assert frq.install(lin, device = "cuda:0") == 0 and frq.describe()["verified"] == {}
    monkeypatch.setattr(frq, "_verify", lambda *a: True)
    assert frq.install(lin, device = "cuda:0") == 1


def test_traced_and_function_mode_calls_keep_torchao_before_reading_the_weight(frq, monkeypatch):
    from torch.overrides import TorchFunctionMode

    lin = _installed(frq, monkeypatch)
    fake = _FakeCuda(monkeypatch, frq)
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, x: "stock")
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    floors = []
    real_floor = frq._floor
    monkeypatch.setattr(frq, "_floor", lambda m, w: floors.append(1) or real_floor(m, w))

    class Recording(TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    with Recording():
        assert lin(x) == "stock"
    monkeypatch.setattr(torch.jit, "is_tracing", lambda: True)
    assert lin(x) == "stock"
    monkeypatch.setattr(torch.jit, "is_tracing", lambda: False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert lin(x) == "stock" and floors == []
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    with torch.device("cpu"):
        assert lin(x) != "stock"
    assert len(fake.quant) == 1 and floors == [1]


def test_a_misaligned_activation_is_realigned(frq, monkeypatch):
    seen = []
    monkeypatch.setattr(
        frq, "launch", lambda x2, lb: seen.append(x2.data_ptr() % 16) or (None, None)
    )
    buf = torch.randn(4 * 64 + 1, dtype = torch.bfloat16)
    frq.quantize(buf[1:].view(4, 64), 1e-12)
    frq.quantize(buf[:-1].view(4, 64), 1e-12)
    assert seen == [0, 0]


class _FakeCuda:
    """Fakes CUDA for the routed forward on CPU (is_cuda patched); records the kernel and GEMM calls."""

    def __init__(self, monkeypatch, frq):
        self.quant, self.mm = [], []
        monkeypatch.setattr(frq, "ready", lambda device, dtype, *a: True)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))

        def quantize(x, lb):
            self.quant.append((tuple(x.shape), lb))
            x2 = x.reshape(-1, x.shape[-1])
            q, s = frq.reference(x2.contiguous(), lb)
            return q, s.float()

        def addmm(
            a,
            sa,
            b,
            sb,
            output_dtype,
            output_scale = None,
            bias = None,
            use_fast_accum = False,
        ):
            self.mm.append(dict(scale_a = sa, scale_b = sb, bias = bias, out_dtype = output_dtype))
            out = (a.float() * sa) @ (b.float() * sb)
            if bias is not None:
                out = out + bias.float()
            return out.to(output_dtype)

        from torchao.quantization.quantize_.workflows.float8 import float8_tensor as f8t

        monkeypatch.setattr(frq, "quantize", quantize)
        monkeypatch.setattr(f8t, "addmm_float8_unwrapped_inference", addmm)


def _installed(frq, monkeypatch, **kw):
    lin = _fp8_linear(**kw)
    monkeypatch.setattr(frq, "supported", lambda device: True)
    monkeypatch.setattr(frq, "ready", lambda device, dtype, *a: True)
    assert frq.install(lin, device = "cuda:0") == 1
    return lin


def test_forward_routes_only_eager_inference_bf16_fp16(frq, monkeypatch):
    lin = _installed(frq, monkeypatch, bias = True)
    fake = _FakeCuda(monkeypatch, frq)
    x = torch.randn(2, 5, 64, dtype = torch.bfloat16)
    y = lin(x)
    assert (
        y.shape == (2, 5, 48)
        and len(fake.quant) == 1
        and fake.quant[0] == ((2, 5, 64), pytest.approx(1e-12))
    )
    assert fake.mm[0]["out_dtype"] is torch.bfloat16 and fake.mm[0]["bias"] is lin.bias
    assert fake.mm[0]["scale_b"].shape == (1, 48) and frq.describe()["calls"] == 1
    lin(x.half())
    assert len(fake.quant) == 2
    stock = []
    monkeypatch.setattr(
        torch.nn.Linear, "forward", lambda self, x: stock.append(x.dtype) or "stock"
    )
    assert lin(x.float()) == "stock"  # fp32 activations keep torchao
    assert lin(x.clone().requires_grad_()) == "stock"  # grad flows only through the stock path
    with torch.no_grad():
        assert lin(x.clone().requires_grad_()) != "stock"
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert lin(x) == "stock"  # traced: Inductor sees torchao's own ops
    assert len(stock) == 3 and len(fake.quant) == 3


def test_a_compile_on_another_thread_keeps_this_threads_fast_path(frq, monkeypatch):
    # torch's compile-session flag is process-wide: a background compile on another thread must not send
    # this render thread's per-row Linears back to torchao (diffusion_compiling answers per thread).
    from core.inference import diffusion_compiling

    lin = _installed(frq, monkeypatch)
    fake = _FakeCuda(monkeypatch, frq)
    x = torch.randn(4, 64, dtype = torch.bfloat16)
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, x: "stock")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        diffusion_compiling, "_OPEN", [1]
    )  # a counted session open on another thread
    monkeypatch.setitem(diffusion_compiling._STATE, "per_thread", False)  # torch before 2.16
    assert not diffusion_compiling.thread_compiling()
    assert lin(x) != "stock" and len(fake.quant) == 1
    monkeypatch.setattr(diffusion_compiling._TLS, "depth", 1, raising = False)  # this thread compiles
    assert lin(x) == "stock" and len(fake.quant) == 1


def test_forward_keeps_torchao_under_dispatch_modes_and_subclasses(frq, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    lin = _installed(frq, monkeypatch)
    fake = _FakeCuda(monkeypatch, frq)
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, x: "stock")
    x = torch.randn(3, 64, dtype = torch.bfloat16)

    class Passthrough(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    with Passthrough():
        assert lin(x) == "stock"
    with FakeTensorMode() as mode:
        assert lin(mode.from_tensor(x)) == "stock"
    assert lin(x) != "stock" and len(fake.quant) == 1


def test_forward_follows_a_replaced_weight(frq, monkeypatch):
    """A LoRA merge or a streamer may swap the Parameter: an ineligible replacement takes the stock forward, an
    eligible one is routed with its own floor, and the old weight is not kept alive."""
    import gc
    import weakref

    lin = _installed(frq, monkeypatch)
    fake = _FakeCuda(monkeypatch, frq)
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    lin(x)
    old = weakref.ref(lin.weight)
    other = _fp8_linear()
    other.weight.act_quant_kwargs.hp_value_lb = 1e-6
    lin.weight = other.weight
    del other
    gc.collect()
    lin(x)
    assert fake.quant[-1][1] == pytest.approx(1e-6)
    assert old() is None
    stock = []
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, x: stock.append(1) or "stock")
    lin.weight = torch.nn.Parameter(torch.randn(48, 64, dtype = torch.bfloat16), requires_grad = False)
    assert lin(x) == "stock" and len(fake.quant) == 2
    # a LoRA merge requantizes into the fp8 codes and scales in place (same object): still routed, on the new values
    from core.inference import diffusion_lora_quant_merge as merge

    lin2 = _installed(frq, monkeypatch)
    before = lin2(x)
    merged = torch.randn(48, 64) * 0.05
    merge._requant_(lin2, "fp8", 0, merged, seed = 0)
    after = lin2(x)
    assert len(fake.quant) == 4 and not torch.equal(before, after)
    qx, sx = frq.reference(x, 1e-12)
    dq = lin2.weight.qdata.float() * lin2.weight.scale.float().reshape(-1, 1)
    assert torch.equal(after, ((qx.float() * sx.float()) @ dq.t()).to(after.dtype))


def test_a_failed_launch_falls_back_and_disables_the_card(frq, monkeypatch):
    lin = _installed(frq, monkeypatch)
    _FakeCuda(monkeypatch, frq)
    stock = []
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, x: stock.append(1) or "stock")

    def boom(x, lb):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(frq, "quantize", boom)
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    assert lin(x) == "stock" and frq.describe()["verified"] == {"None:bfloat16": False}

    def oom(x, lb):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(frq, "quantize", oom)
    with pytest.raises(torch.OutOfMemoryError):
        lin(x)


def _fp8_card():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        pytest.skip(reason = "GPU half: needs a CUDA (not ROCm) card")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip(reason = "e4m3 _scaled_mm needs sm89+; the install declines below it")
    pytest.importorskip("triton")
    from core.inference import diffusion_fp8_row_quant as mod

    return mod


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_gpu_kernel_matches_torchao_byte_for_byte(dtype):
    """On the card: codes byte for byte (NaN rows included: CUDA's divide gives the canonical NaN on both sides) and
    scales bit for bit against torchao's own per-row quant, over production K, edge rows, every bit pattern, M = 1,
    a large M, 3-D and non-contiguous inputs, and several floors."""
    frq = _fp8_card()
    dt = getattr(torch, dtype)
    dev = torch.device("cuda")
    gen = torch.Generator(device = dev).manual_seed(0)

    def check(x, lb, tag):
        got = frq.quantize(x, lb)
        want = frq.reference(x.reshape(-1, x.shape[-1]).contiguous(), lb)
        assert frq.same(got, want), tag
        (q, s), (rq, rs) = got, want
        assert torch.equal(
            s.view(torch.int32)[~s.isnan()],
            rs.float().reshape(s.shape).view(torch.int32)[~s.isnan()],
        )
        return got

    for k in (16, 1000, 3072, 5376, 8192, 8193, 12288, 14336, 16400):
        for lb in (1e-12, 1e-4):
            check(frq._probe_rows(13, k, dt, dev, gen), lb, (k, lb))
            check(frq._probe_rows(13, k, dt, dev, gen)[:1], lb, (k, lb, "M=1"))
    bits = torch.arange(-(1 << 15), 1 << 15, dtype = torch.int32, device = dev).to(torch.int16).view(dt)
    check(bits.reshape(256, 256), 1e-12, "bit patterns")
    check(bits.reshape(64, 1024), 1e-12, "bit patterns 1024")
    big = torch.randn(131075, 3072, device = dev, generator = gen).to(dt)
    check(big, 1e-12, "large M")
    del big
    check(torch.randn(3, 4097, 640, device = dev, generator = gen).to(dt), 1e-12, "3-D")
    base = torch.randn(512, 1536, device = dev, generator = gen).to(dt)
    for view in (base.t(), base[:, ::2], base[:, 7:1030]):
        check(view, 1e-12, ("view", tuple(view.stride())))
    q0, s0 = frq.quantize(torch.empty(0, 64, dtype = dt, device = dev), 1e-12)
    assert q0.shape == (0, 64) and s0.shape == (0, 1)
    # rows are independent of their neighbours (lockstep batches)
    a = torch.randn(7, 3072, device = dev, generator = gen).to(dt) * 50
    b = torch.randn(11, 3072, device = dev, generator = gen).to(dt) * 1e-3
    qa, sa = frq.quantize(a, 1e-12)
    qb, sb = frq.quantize(b, 1e-12)
    qab, sab = frq.quantize(torch.cat([a, b]), 1e-12)
    assert torch.equal(
        qab.view(torch.uint8), torch.cat([qa, qb]).view(torch.uint8)
    ) and torch.equal(sab, torch.cat([sa, sb]))


@pytest.mark.gpu
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("fast_accum", [False, True])
def test_gpu_linear_equals_torchao_linear_bitwise(bias, fast_accum):
    frq = _fp8_card()
    frq._STATE["verified"].clear()
    lin = _fp8_linear(n = 3072, k = 5376, bias = bias, device = "cuda")
    lin.weight.mm_config = type(lin.weight.mm_config)(use_fast_accum = fast_accum)
    shapes = [(1, 5376), (257, 5376), (2, 4096, 5376), (4, 1, 5376)]
    xs = [torch.randn(*s, device = "cuda").to(torch.bfloat16) for s in shapes]
    stock = [torch.nn.Linear.forward(lin, x) for x in xs]
    calls = frq.describe()["calls"]
    assert frq.install(lin, device = "cuda") == 1
    for x, ref in zip(xs, stock):
        y = lin(x)
        assert y.shape == ref.shape and y.dtype == ref.dtype and torch.equal(y, ref), tuple(x.shape)
    assert frq.describe()["calls"] == calls + len(xs)
    with torch.no_grad():  # inference-mode style call, the product's denoise
        assert torch.equal(lin(xs[1]), stock[1])
    # kill switch at call time is not consulted per call; a fresh install honours it
    os.environ[frq.ROW_QUANT_ENV] = "0"
    try:
        assert frq.install(_fp8_linear(device = "cuda"), device = "cuda") == 0
    finally:
        del os.environ[frq.ROW_QUANT_ENV]


@pytest.mark.gpu
def test_gpu_capture_safe_and_no_persistent_memory():
    """After install the routed Linear captures into a CUDA graph (no host sync, no cold check) and replays the eager
    stock output bit for bit; repeated calls keep no buffer alive and peak below torchao's fp32 chain."""
    frq = _fp8_card()
    frq._STATE["verified"].clear()
    lin = _fp8_linear(n = 3072, k = 3072, device = "cuda")
    from core.inference.diffusion_cuda_graph import fp8_rowwise_capture_refusal

    refusal = fp8_rowwise_capture_refusal([lin], torch.device("cuda", 0))
    if refusal:
        pytest.skip(reason = f"Studio never captures row-wise fp8 here: {refusal}")
    x = torch.randn(1024, 3072, device = "cuda").to(torch.bfloat16)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ref = torch.nn.Linear.forward(lin, x)
    stock_peak = torch.cuda.max_memory_allocated() - base
    del ref
    assert frq.install(lin, device = "cuda") == 1
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        y = lin(x)
        del y
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == base
    assert torch.cuda.max_memory_allocated() - base < stock_peak
    ref = torch.nn.Linear.forward(lin, x)
    static_x = x.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        lin(static_x)
    torch.cuda.current_stream().wait_stream(s)
    calls = frq.describe()["calls"]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = lin(static_x)
    assert frq.describe()["calls"] == calls + 1  # the fused path was captured, not the stock one
    x2 = torch.randn_like(x)
    static_x.copy_(x2)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, torch.nn.Linear.forward(lin, x2))
    static_x.copy_(x)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
    # a card or dtype not checked yet is never checked inside a capture: that call keeps the stock path
    frq._STATE["verified"].clear()
    xh = static_x.half()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        assert not frq.ready(xh.device, torch.float16)
    assert frq.describe()["verified"] == {}


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["force", "fallback"])
def test_gpu_routed_linear_keeps_the_unit_scale_dispatcher(monkeypatch, mode):
    """sm89 precise accumulate (and cards without the row-wise kernel) run torchao's GEMM through Studio's unit-scale
    dispatcher; the routed Linear calls the same patched entry, so it stays bitwise the stock Linear there too."""
    frq = _fp8_card()
    from core.inference import diffusion_fp8_unit_scale as us

    monkeypatch.setenv(us.UNIT_SCALE_ENV, mode)
    us.uninstall()
    if not us.install(fast_accum = False):
        pytest.skip(
            reason = f"unit-scale dispatcher does not install in mode {mode} on this card or torch"
        )
    try:
        frq._STATE["verified"].clear()
        lin = _fp8_linear(n = 3072, k = 5376, bias = True, device = "cuda")
        xs = [torch.randn(m, 5376, device = "cuda").to(torch.bfloat16) for m in (1, 300, 1024)]
        stock = [torch.nn.Linear.forward(lin, x) for x in xs]
        before = dict(us.stats())
        assert frq.install(lin, device = "cuda") == 1
        for x, ref in zip(xs, stock):
            assert torch.equal(lin(x), ref), tuple(x.shape)
        after = us.stats()
        assert sum(after[k] for k in ("unit_scale", "triton_gemm")) > sum(
            before[k] for k in ("unit_scale", "triton_gemm")
        )
    finally:
        us.uninstall()


def test_a_streamer_can_swap_a_routed_weight(frq, monkeypatch):
    """The DiT streamer swaps parameters with ``torch.utils.swap_tensors``, which refuses a tensor that has a weakref:
    the routed Linear must hold none, and must follow the swapped-in weight's own floor."""
    lin = _installed(frq, monkeypatch)
    fake = _FakeCuda(monkeypatch, frq)
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    lin(x)
    other = _fp8_linear()
    other.weight.act_quant_kwargs.hp_value_lb = 1e-6
    torch.utils.swap_tensors(lin.weight, other.weight)
    lin(x)
    assert fake.quant[-1][1] == pytest.approx(1e-6)
    torch.utils.swap_tensors(lin.weight, other.weight)
    lin(x)
    assert fake.quant[-1][1] == pytest.approx(1e-12) and len(fake.quant) == 3


def test_h3_video_uncompiled_load_wires_fp8_row_quant(frq, monkeypatch):
    """Uncompiled MiniMax-H3 video loads wire diffusion_fp8_row_quant.install on the render denoiser (transformer or
    transformer_ref), while compiled loads and speed=off skip it."""
    import textwrap
    import types
    from core.inference.diffusion_speed import SPEED_OFF

    video_path = Path(frq.__file__).with_name("video.py")
    src = video_path.read_text(encoding = "utf-8")
    marker = "# Uncompiled FP8 Linears:"
    end_marker = 'speed_optims += ("fp8_row_quant",)'
    assert marker in src and end_marker in src
    i = src.index(marker)
    j = src.index(end_marker, i) + len(end_marker)
    snippet = textwrap.dedent(src[src.rindex("\n", 0, i) + 1 : j]).replace(
        "from . import diffusion_fp8_row_quant",
        "from core.inference import diffusion_fp8_row_quant",
    )

    seen = []

    def fake_install(
        root,
        device = None,
        logger = None,
    ):
        seen.append((root, device))
        return 6

    monkeypatch.setattr(frq, "install", fake_install)
    denoiser = object()

    for speed in ("eager", "default", "max"):
        seen.clear()
        ns = {
            "effective_speed": speed,
            "SPEED_OFF": SPEED_OFF,
            "speed_optims": ("h3_strided_attn", "h3_row_mod"),
            "pipe": types.SimpleNamespace(transformer_ref = denoiser),
            "denoiser_component": "transformer_ref",
            "device": "cuda:0",
            "logger": None,
        }
        exec(compile(snippet, str(video_path), "exec"), ns)  # noqa: S102
        assert seen == [(denoiser, "cuda:0")]
        assert ns["speed_optims"][-1] == "fp8_row_quant"

    for speed, optims in (("default", ("compiled",)), ("off", ())):
        seen.clear()
        ns = {
            "effective_speed": speed,
            "SPEED_OFF": SPEED_OFF,
            "speed_optims": optims,
            "pipe": types.SimpleNamespace(transformer = denoiser),
            "denoiser_component": "transformer",
            "device": "cuda:0",
            "logger": None,
        }
        exec(compile(snippet, str(video_path), "exec"), ns)  # noqa: S102
        assert seen == []
        assert "fp8_row_quant" not in ns["speed_optims"]
