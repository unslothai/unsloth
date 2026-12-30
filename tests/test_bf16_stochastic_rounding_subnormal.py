# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Subnormal exp_avg_sq made gfx1151's sqrt return NaN; one-pass kernels must stay finite."""

import importlib.util
import os
import subprocess
import sys
import types

import pytest
from real_accelerator import has_real_cuda

torch = pytest.importorskip("torch")


def _default_device_to_restore():
    """set_default_device(<cpu>) keeps a DeviceContext pushed: restore None if none was set."""
    holder = getattr(torch, "_GLOBAL_DEVICE_CONTEXT", None)
    return None if getattr(holder, "device_context", None) is None else torch.get_default_device()


pytest.importorskip("triton")

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "optimizers",
    "bf16_stochastic_rounding.py",
)
_GRADS = [0.0, 1e-45, 1e-40, 1e-30, 1e-22, 1e-20, 1e-19, 1e-18, 1e-15, 1e-5, 1.0]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.triton is None:
        pytest.skip("triton.language did not import, so the module has no one-pass kernels")
    return module


_INTERPRETED = r"""
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("_sr_interp", sys.argv[1])
sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
tl = sr.tl

@sr.triton.jit
def k(X, Y, Z, N, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    ok = i < N
    x = tl.load(X + i, ok, 1.0)
    tl.store(Y + i, sr._sqrt_rn(x), ok)
    tl.store(Z + i, sr._sqrt(x), ok)

g = torch.Generator().manual_seed(0)
bits = torch.cat([torch.randint(1, 1 << 23, (2000,), generator = g), torch.randint(1 << 23, 0x7F800000, (2000,), generator = g)])
x = bits.to(torch.int32).view(torch.float32)
x = torch.cat([x, torch.tensor([0.0, 1.1754943508222875e-38, 1.1754942e-38, 1.401298464324817e-45])])
y, z = torch.empty_like(x), torch.empty_like(x)
k[(1,)](x, y, z, x.numel(), BLOCK = 8192)
ref = torch.sqrt(x.double()).float()
assert torch.equal(y.view(torch.int32), ref.view(torch.int32)), "sqrt_rn"
assert torch.equal(z.view(torch.int32), ref.view(torch.int32)), "sqrt"
print("OK")
"""


def test_subnormal_sqrt_is_exact_interpreted():
    env = dict(os.environ, TRITON_INTERPRET = "1")
    out = subprocess.run(
        [sys.executable, "-c", _INTERPRETED, _PATH],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stdout + out.stderr


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU to run the one-pass kernels")
@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_tiny_gradients_keep_weights_finite(grad_dtype):
    sr = _load("_bf16_sr_subnormal")
    assert sr._triton_ok(torch.device("cuda"))
    grads = torch.tensor(_GRADS + [-x for x in _GRADS])
    n = grads.numel()
    p = torch.full((n,), 0.0123, dtype = torch.bfloat16, device = "cuda")
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    g = grads.to(grad_dtype).cuda()
    sr._adamw_kernel[sr._grid(n)](
        p, g, m, v, n, 1 << 40, 0, 1.0, 0.1, 0.999, 0.001, -0.0, 0.001**0.5, 1e-8,
        BLOCK = sr._BLOCK, enable_fp_fusion = False,
    )  # fmt: skip
    torch.cuda.synchronize()
    assert torch.isfinite(m.float()).all() and torch.isfinite(v.float()).all()
    assert torch.equal(p, torch.full_like(p, 0.0123)), p.float().tolist()


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU to run the one-pass kernels")
def test_tiny_gradient_full_step_matches_float32_route(monkeypatch):
    sr = _load("_bf16_sr_subnormal_step")
    torch.manual_seed(0)
    ws = [
        (torch.randn(4096) * 0.02).to(torch.bfloat16),
        (torch.randn(64, 64) * 0.02).to(torch.bfloat16),
    ]
    grads = [torch.randn(4096) * 1e-19, torch.randn(64, 64) * 1e-19]
    weights = {}
    for fused in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_BF16_SR_FUSED", fused)
        ps = [torch.nn.Parameter(w.clone().cuda()) for w in ws]
        opt = torch.optim.AdamW(ps, lr = 1e-5, weight_decay = 0.0)
        sr.enable_bf16_stochastic_rounding(opt, verbose = False)
        for _ in range(2):
            for p, g in zip(ps, grads):
                p.grad = g.to(torch.bfloat16).cuda()
            opt.step()
        counts = {
            k: v
            for k, v in vars(opt).items()
            if k.startswith("_unsloth_sr_") and isinstance(v, int)
        }
        if fused == "1":
            # The one-pass kernels must run, or the float32 route is compared with itself.
            assert counts.get("_unsloth_sr_fused_steps", 0) > 0, counts
            assert counts.get("_unsloth_sr_multi_tensor_launches", 0) > 0, counts
        else:
            assert not counts.get("_unsloth_sr_fused_steps"), counts
        weights[fused] = [p.detach().float().cpu() for p in ps]
    for w, fused_w, copy_w in zip(ws, weights["1"], weights["0"]):
        assert torch.isfinite(fused_w).all() and torch.isfinite(copy_w).all()
        # The routes draw different noise.
        assert (fused_w - copy_w).abs().max() <= w.float().abs().max() * 2**-7


def _constexpr_params(fn):
    import ast
    args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    return {
        a.arg
        for a in args
        if isinstance(a.annotation, ast.Attribute) and a.annotation.attr == "constexpr"
    }


def _sqrt_calls_on_one_path(nodes, constexprs):
    """A tl.constexpr `if` compiles one branch; tl.where or a runtime if evaluates every sqrt."""
    import ast

    calls = []
    for node in nodes:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id in constexprs
        ):
            arms = [
                _sqrt_calls_on_one_path(node.body, constexprs),
                _sqrt_calls_on_one_path(node.orelse, constexprs),
            ]
            calls.extend(max(arms, key = len))
            continue
        calls.extend(
            c.func.attr
            for c in ast.walk(node)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and c.func.attr in ("sqrt", "sqrt_rn")
        )
    return calls


def _jit_sqrt_calls_in_source(source, name):
    import ast

    fns = [
        n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    assert fns, name
    return _sqrt_calls_on_one_path(fns[0].body, _constexpr_params(fns[0]))


def _jit_sqrt_calls(path, name):
    with open(path, encoding = "utf-8") as fh:
        return _jit_sqrt_calls_in_source(fh.read(), name)


_ADAMW_4BIT = os.path.join(os.path.dirname(os.path.dirname(_PATH)), "kernels", "adamw_4bit.py")


@pytest.mark.parametrize(
    "path, name",
    [(_PATH, "_sqrt_rn"), (_PATH, "_sqrt"), (_ADAMW_4BIT, "_sqrt_rn")],
    ids = ["sr-sqrt_rn", "sr-sqrt", "adamw_4bit-sqrt_rn"],
)
def test_subnormal_sqrt_takes_one_sqrt(path, name):
    # Two sqrts per element (one per tl.where branch) slowed the AdamW kernels on NVIDIA.
    assert len(_jit_sqrt_calls(path, name)) == 1


_ONE_SQRT_PER_PATH = """
def f(x, FIX: tl.constexpr = True):
    if FIX:
        return tl.sqrt_rn(tl.where(x < 1, x * 4.0, x))
    else:
        return tl.sqrt_rn(x)
"""
_TWO_SQRTS_IN_A_WHERE = """
def f(x):
    return tl.where(x < 1, tl.sqrt_rn(x * 4.0) * 0.5, tl.sqrt_rn(x))
"""
_TWO_SQRTS_BEHIND_A_RUNTIME_IF = """
def f(x, fix):
    if fix:
        y = tl.sqrt_rn(x)
    else:
        y = x
    return y + tl.sqrt_rn(x)
"""
_TWO_SQRTS_IN_ONE_CONSTEXPR_ARM = """
def f(x, FIX: tl.constexpr = True):
    if FIX:
        return tl.where(x < 1, tl.sqrt_rn(x * 4.0) * 0.5, tl.sqrt_rn(x))
    else:
        return tl.sqrt_rn(x)
"""


@pytest.mark.parametrize(
    "source, expected",
    [
        (_ONE_SQRT_PER_PATH, 1),
        (_TWO_SQRTS_IN_A_WHERE, 2),
        (_TWO_SQRTS_BEHIND_A_RUNTIME_IF, 2),
        (_TWO_SQRTS_IN_ONE_CONSTEXPR_ARM, 2),
    ],
    ids = ["constexpr-branches", "where", "runtime-if", "constexpr-arm-with-where"],
)
def test_sqrt_count_follows_the_compiled_path(source, expected):
    # A tl.constexpr branch compiles away, so it must not count twice; a tl.where or a runtime branch must.
    assert len(_jit_sqrt_calls_in_source(source, "f")) == expected


_EMULATED = r"""
import importlib.util, sys, contextlib
import numpy as np, torch
import triton.runtime.interpreter as interp

# Triton 3.6 on gfx1151, as measured there: sqrt_rn of a float32 subnormal is NaN, sqrt flushes it to 0.
ib = interp.interpreter_builder
def broken(orig, value):
    def fn(x):
        out = orig(x)
        if x.data.dtype == np.float32:
            sub = (x.data > 0) & (x.data < np.float32(1.1754943508222875e-38))
            return interp.TensorHandle(np.where(sub, np.float32(value), out.data), out.dtype.scalar)
        return out
    return fn
ib.create_precise_sqrt = broken(ib.create_precise_sqrt, np.nan)
ib.create_sqrt = broken(ib.create_sqrt, 0.0)
torch.cuda.device = lambda d: contextlib.nullcontext()

import os, types
# Only the kernel module: the unsloth package itself needs a GPU to import.
for name, sub in (("unsloth", ""), ("unsloth.kernels", "kernels")):
    pkg = types.ModuleType(name)
    pkg.__path__ = [os.path.join(sys.argv[1], "unsloth", sub)]
    sys.modules[name] = pkg
import importlib
adamw_4bit = importlib.import_module("unsloth.kernels.adamw_4bit")

grads = torch.tensor([0.0, 1e-20, 1e-19, 1e-18, 3e-18, 1e-15, 1e-3])
p = torch.full((grads.numel(),), 0.0123, dtype = torch.bfloat16)
m, v = torch.zeros(grads.numel()), torch.zeros(grads.numel())
# lr = 0 (a warmup step): the weight must come back unchanged.
n = grads.numel()
adamw_4bit._adamw32_sr_kernel[(1,)](
    p, grads, m, v, n, 0.9, 0.999, 0.1, 0.001, 1e-8, 1.0, 0.0, 1.0 / 0.001**0.5, 1 << 40, 0,
    IS_BF16 = True, E = adamw_4bit._E32,
)
assert torch.isfinite(p.float()).all(), p.float().tolist()
assert torch.equal(p, torch.full_like(p, 0.0123)), p.float().tolist()
print("OK")
"""


def test_adamw_4bit_tiny_gradients_with_gfx1151_sqrt():
    root = os.path.dirname(os.path.dirname(os.path.dirname(_PATH)))
    out = subprocess.run(
        [sys.executable, "-c", _EMULATED, root],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stdout[-2000:] + out.stderr[-4000:]


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a GPU to run the 4-bit AdamW kernels")
def test_adamw_4bit_tiny_gradients_keep_weights_gpu():
    from unsloth.optimizers.adamw_4bit import AdamW4bit

    torch.manual_seed(0)
    # 8192 elements take the 4-bit state kernel, 64 the 32-bit one.
    ws = [(torch.randn(n, device = "cuda") * 0.02).to(torch.bfloat16) for n in (8192, 64)]
    ps = [torch.nn.Parameter(w.clone()) for w in ws]
    opt = AdamW4bit(ps, lr = 0.0, weight_decay = 0.0)
    for _ in range(2):
        for p in ps:
            p.grad = (torch.randn_like(p, dtype = torch.float32) * 1e-19).to(torch.bfloat16)
        opt.step()
    torch.cuda.synchronize()
    assert opt.kernel_calls > 0
    for w, p in zip(ws, ps):
        assert torch.equal(p.detach(), w), p.detach().float().isfinite().all().item()


def test_bnb_multi_tensor_seeds_follow_the_kernel_probe(monkeypatch):
    sr = _load("_bf16_sr_subnormal_seed_for")

    class Opt:
        def __init__(self, params):
            self.param_groups = [{"params": params}]

        def update_step(self, group, p, gindex, pindex):
            return None

    # active() reads only dtype and device, so a stand-in works on hosts without CUDA.
    p = types.SimpleNamespace(dtype = torch.bfloat16, device = torch.device("cuda", 0))
    opt = Opt([p])
    sr._wrap_bitsandbytes(opt, {id(p)}, 1234)
    seed_for = vars(opt)["_unsloth_sr_seed_for"]
    monkeypatch.setattr(sr, "_bnb_fused_enabled", lambda: True)
    monkeypatch.setattr(sr, "_triton_ok", lambda device: True)
    assert seed_for.active()
    monkeypatch.setattr(sr, "_triton_ok", lambda device: False)
    assert not seed_for.active()


@pytest.mark.parametrize("case", ["meta", "compiling", "tracing", "fake_tensors"])
def test_bnb_seed_probe_skips_non_cuda_and_tracing(monkeypatch, case):
    sr = _load("_bf16_sr_subnormal_seed_probe")

    class Opt:
        def __init__(self, params):
            self.param_groups = [{"params": params}]

        def update_step(self, group, p, gindex, pindex):
            return None

    device = torch.device("meta") if case == "meta" else torch.device("cuda", 0)
    p = types.SimpleNamespace(dtype = torch.bfloat16, device = device)
    opt = Opt([p])
    sr._wrap_bitsandbytes(opt, {id(p)}, 1234)
    probed = []
    monkeypatch.setattr(sr, "_bnb_fused_enabled", lambda: True)
    monkeypatch.setattr(sr, "_triton_ok", lambda device: probed.append(device) or True)
    if case == "compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    if case == "tracing":
        monkeypatch.setattr(sr, "_tracing", lambda: True)
    if case == "fake_tensors":
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            assert not vars(opt)["_unsloth_sr_seed_for"].active()
    else:
        assert not vars(opt)["_unsloth_sr_seed_for"].active()
    assert probed == []


@pytest.mark.parametrize("context", ["device", "default_device"])
def test_bnb_seed_probe_ignores_default_device_context(monkeypatch, context):
    # A default-device DeviceContext mode traces nothing: seeded rounding stays active.
    sr = _load("_bf16_sr_subnormal_seed_device_ctx")

    class Opt:
        def __init__(self, params):
            self.param_groups = [{"params": params}]

        def update_step(self, group, p, gindex, pindex):
            return None

    p = types.SimpleNamespace(dtype = torch.bfloat16, device = torch.device("cuda", 0))
    opt = Opt([p])
    sr._wrap_bitsandbytes(opt, {id(p)}, 1234)
    monkeypatch.setattr(sr, "_bnb_fused_enabled", lambda: True)
    monkeypatch.setattr(sr, "_triton_ok", lambda device: True)
    if context == "device":
        with torch.device("meta"):
            assert not sr._tracing()
            assert vars(opt)["_unsloth_sr_seed_for"].active()
    else:
        previous = _default_device_to_restore()
        torch.set_default_device("meta")
        try:
            assert not sr._tracing()
            assert vars(opt)["_unsloth_sr_seed_for"].active()
        finally:
            torch.set_default_device(previous)


def test_bnb_fused_step_returns_before_any_work_under_dispatch_mode(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    sr = _load("_bf16_sr_subnormal_fused_step_mode")

    class Mode(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    read = []

    class Opt:
        state = {}

        @property
        def optimizer_name(self):
            read.append(True)
            return "adam"

    p = types.SimpleNamespace(device = torch.device("cuda", 0), is_contiguous = lambda: True, grad = None)
    monkeypatch.setattr(sr, "_bnb_fused_enabled", lambda: True)
    with Mode():
        assert sr._bnb_fused_step(Opt(), {}, p, 0, 0, 1234) is False
    assert read == []


@pytest.mark.parametrize("context", ["device", "default_device"])
def test_multi_tensor_chunk_table_stays_on_host_under_default_device(context):
    sr = _load("_bf16_sr_subnormal_chunk_table_device_ctx")
    sizes = [3, 1025, 16384 * 2 + 5]
    expected = sr._chunk_table(types.SimpleNamespace(), torch.device("cpu"), sizes)
    holder = types.SimpleNamespace()
    if context == "device":
        with torch.device("meta"):
            table = sr._chunk_table(holder, torch.device("cpu"), sizes)
    else:
        previous = _default_device_to_restore()
        torch.set_default_device("meta")
        try:
            table = sr._chunk_table(holder, torch.device("cpu"), sizes)
        finally:
            torch.set_default_device(previous)
    assert table.device.type == "cpu"
    assert torch.equal(table, expected)
