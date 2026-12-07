# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bf16 stochastic rounding steps traced with fake tensors, make_fx or functorch transforms.

The CPU AdamW step reads its counter on the host, so it must leave a traced step to torch's route. A make_fx
replay of the float32-copy route must step the live weight, not values frozen at trace time. The bitsandbytes
stand-in's Triton kernels must stay off under vmap / functionalize, whose wrapped tensors have no real
data pointer."""

import importlib.util
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SR = os.path.join(REPO, "unsloth", "optimizers", "bf16_stochastic_rounding.py")


@pytest.fixture
def sr(monkeypatch):
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    spec = importlib.util.spec_from_file_location("_sr_trace_replay", _SR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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


def test_cpu_group_declines_under_tracing(sr, monkeypatch):
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2, dtype = torch.bfloat16))], lr = 1e-3)
    (group,) = opt.param_groups
    if not sr._cpu_group(opt, group):
        pytest.skip(reason = "the CPU stochastic rounding step is off in this torch build")
    with _Mode():
        assert not sr._cpu_group(opt, group)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not sr._cpu_group(opt, group)


_CPU_FAKE = r"""
import importlib, importlib.machinery, os, sys, types, torch
repo = sys.argv[1]
for name, path in (("unsloth", "unsloth"), ("unsloth.optimizers", "unsloth/optimizers")):
    module = types.ModuleType(name); module.__path__ = [os.path.join(repo, path)]
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True); sys.modules[name] = module
sr = importlib.import_module("unsloth.optimizers.bf16_stochastic_rounding")
if sr._zoo_cpu_sr() is None:
    print("SKIP"); sys.exit(0)
from torch._subclasses.fake_tensor import FakeTensorMode
mode = FakeTensorMode()
with mode:
    w = torch.nn.Parameter(torch.ones(64, dtype = torch.bfloat16))
    w.grad = torch.ones_like(w)
opt = torch.optim.AdamW([w], lr = 1e-2)
assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == 1
assert sr._cpu_group(opt, opt.param_groups[0])  # the CPU step would take this weight eagerly
with mode:
    opt.step()  # the CPU step read its counter with .item(): a data-dependent error under fake tensors
assert opt.state[w]["exp_avg"].shape == w.shape
print("OK")
"""


def test_cpu_adamw_step_under_fake_tensors():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    env.pop("UNSLOTH_BF16_STOCHASTIC_ROUNDING", None)
    env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)  # a CPU-only process: unsloth_zoo must accept it
    zoo = importlib.util.find_spec("unsloth_zoo")
    if zoo is not None and zoo.origin:
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(zoo.origin))
    proc = subprocess.run(
        [sys.executable, "-c", _CPU_FAKE, REPO],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    if proc.returncode == 0 and "SKIP" in proc.stdout:
        pytest.skip(reason = "unsloth_zoo's CPU stochastic rounding step is not importable here")
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr


_SHIM = r"""
import importlib.util, sys, torch
repo = sys.argv[1]
spec = importlib.util.spec_from_file_location("_shim", f"{repo}/unsloth/bnb_shim/__init__.py")
shim = importlib.util.module_from_spec(spec); spec.loader.exec_module(shim); assert shim.install()
spec = importlib.util.spec_from_file_location("_sr", f"{repo}/unsloth/optimizers/bf16_stochastic_rounding.py")
sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
from bitsandbytes.optim import AdamW8bit
from bitsandbytes.optim import optimizer as O
from torch.fx.experimental.proxy_tensor import make_fx

# functorch transforms wrap tensors: no raw-pointer Triton launch under them
seen = []
torch.func.functionalize(lambda x: seen.append(O._modes_active()) or x + 1)(torch.ones(2))
torch.func.vmap(lambda x: seen.append(O._modes_active()) or x + 1)(torch.ones(2, 2))
assert seen == [True, True], seen
assert not O._modes_active()

def make():
    p = torch.nn.Parameter(torch.ones(4096, dtype = torch.bfloat16))
    opt = AdamW8bit([p], lr = 0.1)
    assert sr.enable_bf16_stochastic_rounding(opt, seed = 1, verbose = False) == 1
    p.grad = torch.full_like(p, 0.5)
    opt.step()  # warm state
    return p, opt

p, opt = make()
g = torch.full((4096,), 0.25, dtype = torch.bfloat16)

def traced(grad):
    p.grad = grad
    opt.step()
    return p.clone()

gm = make_fx(traced)(g)
eager_p, eager_opt = make()
for key, value in eager_opt.state[eager_p].items():
    if torch.is_tensor(value) and torch.is_tensor(opt.state[p].get(key)):
        opt.state[p][key].copy_(value)
p.data.fill_(3.0)
eager_p.data.fill_(3.0)
with torch.no_grad():
    gm(g)
eager_p.grad = g.clone()
eager_opt.step()
# the replay must start from the live weight (3.0), not the trace-time copy
live, want = p.float().mean().item(), eager_p.float().mean().item()
assert abs(live - want) < 0.05, (live, want)
print("OK")
"""


def test_bnb_stand_in_traced_step_uses_the_live_weight_and_no_kernel_under_functorch():
    env = dict(
        os.environ, UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1", CUDA_VISIBLE_DEVICES = ""
    )
    env.pop("PYTHONPATH", None)
    env.pop("UNSLOTH_BF16_STOCHASTIC_ROUNDING", None)
    proc = subprocess.run(
        [sys.executable, "-c", _SHIM, REPO],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr


def test_rounding_with_a_generator_traces_on_any_torch():
    from torch.fx.experimental.proxy_tensor import make_fx

    spec = importlib.util.spec_from_file_location(
        "_sr_traced_generator",
        os.path.join(REPO, "unsloth", "optimizers", "bf16_stochastic_rounding.py"),
    )
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    generator = torch.Generator().manual_seed(3)

    def step(src):
        dst = torch.empty(src.shape, dtype = torch.bfloat16)
        return sr.stochastic_round_to_bf16_(dst, src, generator)

    src = torch.linspace(-2, 2, 64)
    graph = make_fx(step)(src)
    out = graph(src)
    assert out.dtype == torch.bfloat16 and torch.allclose(out.float(), src, atol = 2e-2)
    a = sr.stochastic_round_to_bf16_(
        torch.empty(64, dtype = torch.bfloat16), src, torch.Generator().manual_seed(3)
    )
    b = sr.stochastic_round_to_bf16_(
        torch.empty(64, dtype = torch.bfloat16), src, torch.Generator().manual_seed(3)
    )
    assert torch.equal(a, b)


def test_make_fx_replay_of_torch_adamw_steps_the_live_moments(monkeypatch):
    """The float32 route rounds the moments back into the state's own bfloat16 tensors: a make_fx graph holds
    those, so each replay steps them as torch's capturable AdamW does (a fresh tensor left replays on the
    trace-time ones)."""
    from torch.fx.experimental.proxy_tensor import make_fx

    # capturable keeps `step` a tensor the graph steps; torch allows it on accelerators only, CPU stands in here
    modules = [
        importlib.import_module(f"torch.optim.{name}") for name in ("optimizer", "adam", "adamw")
    ]
    supported = modules[0]._get_capturable_supported_devices
    for module in modules:
        if hasattr(module, "_get_capturable_supported_devices"):
            monkeypatch.setattr(
                module,
                "_get_capturable_supported_devices",
                lambda *args, **kwargs: supported(*args, **kwargs) + ["cpu"],
            )

    spec = importlib.util.spec_from_file_location(
        "_sr_traced_moments",
        os.path.join(REPO, "unsloth", "optimizers", "bf16_stochastic_rounding.py"),
    )
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)

    def make():
        p = torch.nn.Parameter(torch.ones(4096, dtype = torch.bfloat16))
        opt = torch.optim.AdamW([p], lr = 0.1, capturable = True)
        assert sr.enable_bf16_stochastic_rounding(opt, seed = 1, verbose = False) == 1
        p.grad = torch.full_like(p, 0.5)
        opt.step()  # warm state: exp_avg > 0
        return p, opt

    p, opt = make()
    moment = opt.state[p]["exp_avg"]

    def traced(grad):
        p.grad = grad
        opt.step()
        return p.clone()

    gm = make_fx(traced)(torch.full((4096,), 0.25, dtype = torch.bfloat16))
    assert opt.state[p]["exp_avg"] is moment
    eager_p, eager_opt = make()
    for key, value in eager_opt.state[eager_p].items():
        if torch.is_tensor(value) and torch.is_tensor(opt.state[p].get(key)):
            opt.state[p][key].copy_(value)
    g = torch.full((4096,), -0.5, dtype = torch.bfloat16)
    with torch.no_grad():
        gm(g)
        gm(g)
    for _ in range(2):
        eager_p.grad = g.clone()
        eager_opt.step()
    live = opt.state[p]["exp_avg"].float().mean().item()
    want = eager_opt.state[eager_p]["exp_avg"].float().mean().item()
    assert want < 0 and abs(live - want) < 1e-3, (live, want)
