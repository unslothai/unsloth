# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bf16 stochastic rounding under tracing and under a default-device context.

A dispatch mode (fake tensors, make_fx, op counters) must never reach a raw-pointer Triton probe or launch, and
must not leave a cached kernel verdict behind. A default-device context (with torch.device(...) /
set_default_device) is not tracing, so the rounding paths run there: their host-side scalars and tables must
stay on the host instead of following the context."""

import os
import subprocess
import sys
import textwrap
import types
import importlib.util

import pytest

torch = pytest.importorskip("torch")


def _default_device_to_restore():
    """set_default_device(<cpu>) keeps a DeviceContext pushed: restore None when no default device was set."""
    holder = getattr(torch, "_GLOBAL_DEVICE_CONTEXT", None)
    return None if getattr(holder, "device_context", None) is None else torch.get_default_device()


pytest.importorskip("triton")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPT = os.path.join(REPO, "unsloth", "optimizers")


def _load(name, filename = "bf16_stochastic_rounding.py"):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sr(monkeypatch):
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    module = _load("_sr_trace_device_ctx")
    if module.triton is None:
        pytest.skip("triton.language did not import, so the module has no one-pass kernels")
    return module


class _Mode(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("warm", [False, True])
def test_float32_step_never_probes_or_launches_under_dispatch_mode(sr, monkeypatch, warm):
    # bitsandbytes' per-weight fallback steps a float32 copy and rounds it back: under a dispatch mode the
    # rounding must go through torch ops (make_fx records the write), not a raw Triton launch
    probed, launched = [], []
    real_probe = sr._triton_ok
    monkeypatch.setattr(
        sr, "_triton_ok", lambda device: probed.append(device) or real_probe(device)
    )
    monkeypatch.setattr(sr, "_round_cuda_", lambda dst, src, seed: launched.append(seed))
    if warm:
        sr._TRITON_OK["cuda:0"] = True
    p = types.SimpleNamespace(device = torch.device("cuda", 0))
    with _Mode():
        step = sr._Float32Step(types.SimpleNamespace(state = {}), p, 1234, triton_round = True)
    assert step.triton_round is False
    assert probed == [] and launched == []
    assert sr._TRITON_OK == ({"cuda:0": True} if warm else {})


def test_cold_probes_do_not_cache_a_verdict_under_tracing(sr, monkeypatch):
    # a traced call has no real launch to judge: it declines, and the first eager step still probes
    def boom(*args, **kwargs):
        raise AssertionError("a probe kernel ran under a dispatch mode")

    monkeypatch.setattr(sr.torch.cuda, "device", boom)
    with _Mode():
        assert sr._triton_ok(torch.device("cuda", 0)) is False
        assert sr._bnb_triton_ok(torch.device("cuda", 0)) is False
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert sr._triton_ok(torch.device("cuda", 1)) is False
    assert sr._bnb_triton_ok(torch.device("cuda", 1)) is False
    assert sr._TRITON_OK == {} and sr._BNB_OK == {}


def test_fused_adamw_group_declines_under_dispatch_mode(sr):
    group = dict(lr = 1e-3, eps = 1e-8, weight_decay = 0.0, betas = (0.9, 0.999))
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))])
    assert sr._fused_group(opt, group)
    with _Mode():
        assert not sr._fused_group(opt, group)


_BNB_FAKE_STEP = r"""
import contextlib, importlib.util, sys, torch
repo = sys.argv[1]
spec = importlib.util.spec_from_file_location("_shim", f"{repo}/unsloth/bnb_shim/__init__.py")
shim = importlib.util.module_from_spec(spec); spec.loader.exec_module(shim); assert shim.install()
spec = importlib.util.spec_from_file_location("_sr", f"{repo}/unsloth/optimizers/bf16_stochastic_rounding.py")
sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
from bitsandbytes.optim import AdamW8bit
from torch._subclasses.fake_tensor import FakeTensorMode
torch.cuda.device = lambda device: contextlib.nullcontext()  # CPU host: fake CUDA weights only
launched = []
sr._round_cuda_ = lambda dst, src, seed: launched.append(seed)
sr._reseed = lambda *args, **kwargs: None
sr.stochastic_round_to_bf16_ = lambda dst, src, generator: dst.copy_(src)
for warm in (False, True):
    sr._TRITON_OK.clear()
    if warm:
        sr._TRITON_OK["cuda:0"] = True
    mode = FakeTensorMode()
    with mode:
        p = torch.nn.Parameter(torch.ones(16, dtype = torch.bfloat16, device = "cuda:0"))
        p.grad = torch.ones_like(p)
    opt = AdamW8bit([p], lr = 1e-3)
    assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == 1
    with mode:
        opt.step()
    assert launched == [], ("raw rounding launch under FakeTensorMode", warm)
    assert sr._TRITON_OK == ({"cuda:0": True} if warm else {}), (sr._TRITON_OK, warm)
print("OK")
"""


def _fake_cuda_copies_work():
    """A CPU-only torch wheel builds fake CUDA tensors but refuses an in-place copy_ into one (no CUDA device
    guard): "PyTorch is not linked with support for cuda devices". bitsandbytes' step writes its weight that way."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    try:
        with FakeTensorMode():
            t = torch.ones(2, device = "cuda:0")
            t.copy_(t * 2)
    except RuntimeError:
        return False
    return True


def test_bnb_step_under_fake_tensors_leaves_kernel_cache_alone():
    if not _fake_cuda_copies_work():
        pytest.skip("this torch cannot copy_ into a fake CUDA tensor (CPU-only build)")
    env = dict(
        os.environ, UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1", CUDA_VISIBLE_DEVICES = ""
    )
    env.pop("PYTHONPATH", None)
    env.pop("UNSLOTH_BF16_STOCHASTIC_ROUNDING", None)
    proc = subprocess.run(
        [sys.executable, "-c", _BNB_FAKE_STEP, REPO],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr


@pytest.mark.parametrize("pre_dispatch", ["functional", "proxy"])
def test_tracing_sees_pre_dispatch_modes(sr, pre_dispatch):
    if not hasattr(torch._ops, "_len_torch_dispatch_stack_pre_dispatch"):
        pytest.skip("this torch has no pre-dispatch mode stack")
    if pre_dispatch == "functional":
        from torch._subclasses.functional_tensor import FunctionalTensorMode
        mode = FunctionalTensorMode(pre_dispatch = True)
    else:
        from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode, PythonKeyTracer
        mode = ProxyTorchDispatchMode(PythonKeyTracer(), "real", pre_dispatch = True)
    assert not sr._tracing()
    with mode:
        assert sr._tracing()


def test_tracing_sees_functorch_transforms(sr):
    seen = []

    def f(x):
        seen.append(sr._tracing())
        return x * 2

    torch.func.vmap(f)(torch.ones(2, 3))
    assert seen == [True]


def _device_context(kind, device):
    if kind == "device":
        return torch.device(device)
    previous = _default_device_to_restore()

    class _Default:
        def __enter__(self):
            torch.set_default_device(device)

        def __exit__(self, *exc):
            torch.set_default_device(previous)

    return _Default()


@pytest.mark.parametrize("kind", ["device", "default_device"])
def test_host_scalars_stay_on_host_under_default_device(sr, kind):
    with _device_context(kind, "meta"):
        assert sr._f32(0.9).device.type == "cpu"


@pytest.mark.parametrize("kind", ["device", "default_device"])
def test_muon_rounding_under_default_device_context(sr, kind):
    muon = _load("_sr_trace_device_ctx_muon", "muon.py")
    w = torch.nn.Parameter(torch.ones(16, 16, dtype = torch.bfloat16))
    opt = muon.UnslothMuon([w], lr = 0.02)
    assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == 1
    for step in range(2):
        w.grad = torch.full((16, 16), 0.1, dtype = torch.bfloat16)
        with _device_context(kind, "meta"):
            opt.step()
        assert opt.state[w]["step"].device.type == "cpu"
    w.grad = torch.full((16, 16), 0.1, dtype = torch.bfloat16)
    opt.step()  # and after the context: the state was not left on meta
    assert int(opt.state[w]["step"].item()) == 3
    assert torch.isfinite(w.float()).all() and not torch.equal(w, torch.ones_like(w))


@pytest.mark.parametrize("kind", ["device", "default_device"])
def test_cpu_adamw_rounding_under_default_device_context(sr, kind):
    w = torch.nn.Parameter(torch.ones(32, dtype = torch.bfloat16))
    opt = torch.optim.AdamW([w], lr = 1e-3)
    assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == 1
    w.grad = torch.ones_like(w)
    with _device_context(kind, "meta"):
        opt.step()
    assert opt.state[w]["step"].device.type == "cpu"
    w.grad = torch.ones_like(w)
    opt.step()
    assert float(opt.state[w]["step"]) == 2.0 and torch.isfinite(w.float()).all()


_PLAN = r"""
import contextlib, os, sys, types, torch
repo = sys.argv[1]
for name, path in (("unsloth", "unsloth"), ("unsloth.kernels", "unsloth/kernels")):
    module = types.ModuleType(name); module.__path__ = [os.path.join(repo, path)]; sys.modules[name] = module
import importlib
blockwise = importlib.import_module("unsloth.kernels.adam8bit_blockwise")
torch.cuda.device = lambda device: contextlib.nullcontext()  # CPU host: the plan's tables only
qmap = torch.linspace(-1, 1, 256)
params = [torch.nn.Parameter(torch.ones(256, dtype = torch.bfloat16)) for _ in range(2)]
states = [
    dict(step = 3, state1 = torch.zeros(256, dtype = torch.uint8), state2 = torch.zeros(256, dtype = torch.uint8),
         absmax1 = torch.zeros(1), absmax2 = torch.zeros(1), qmap1 = qmap, qmap2 = qmap.abs())
    for _ in range(2)
]
for kind in ("device", "default_device"):
    previous = torch.get_default_device()
    context = torch.device("meta") if kind == "device" else contextlib.nullcontext()
    if kind == "default_device":
        torch.set_default_device("meta")
    try:
        with context:
            plan = blockwise.MultiTensorPlan(params, states, [0, 0], eight = True)
            plan.set_grads([torch.ones(256, dtype = torch.bfloat16, device = "cpu") for _ in range(2)])
            plan.set_seeds([111, 222])
    finally:
        torch.set_default_device(previous)
    for name in ("ptrs", "numels", "groups", "steps", "seeds", "block_t", "block_j"):
        assert getattr(plan, name).device.type == "cpu", (kind, name, getattr(plan, name).device)
    assert plan.seeds.tolist() == [111, 222] and plan.steps.tolist() == [3, 3]
print("OK")
"""


def test_multi_tensor_plan_tables_stay_on_host_under_default_device():
    # the bitsandbytes multi-tensor step now runs (and seeds) under a default-device context
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", _PLAN, REPO],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr
