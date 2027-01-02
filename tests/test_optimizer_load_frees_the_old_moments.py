# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Cached launch plans and CUDA graphs must not keep the moments that a loaded state replaced."""

import copy
import gc
import importlib.util
import os
import subprocess
import sys
import weakref

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_ADAMW = """
import copy, gc, importlib.util, os, sys, types, weakref

repo, how, bits = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [repo, os.path.join(repo, "tests", "_shared")]


def module(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(repo, *path))
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


assert module("_unsloth_bnb_shim", "unsloth", "bnb_shim", "__init__.py").install()
import torch
import bitsandbytes as bnb
from bitsandbytes.optim import optimizer as O

if "radeon" not in sys.argv:  # there bitsandbytes loads after the patch ran and found nothing
    module("_unsloth_import_fixes", "unsloth", "import_fixes.py").patch_bitsandbytes_paged_optimizer_resume()
weight = torch.nn.Parameter(torch.randn(128, 64))
opt = (bnb.optim.AdamW8bit if bits == "8" else bnb.optim.AdamW)([weight], lr = 1e-3)
weight.grad = torch.randn_like(weight)
opt.step()
state = opt.state[weight]
# What _multi_tensor_launch keeps after a step on a GPU.
plan = types.SimpleNamespace(members = [[weight, state, 0, O._state_ids(state), 1, weight.data_ptr()]])
vars(opt)[O._PLANS] = {(weight.dtype, bits == "8", False): plan}
del plan
old = [weakref.ref(state[key]) for key in ("state1", "state2")]
saved = copy.deepcopy(opt.state_dict())
del state
if how == "same":
    opt.load_state_dict(saved)
else:
    from unsloth_models_loader import load_models_module

    reference = torch.optim.AdamW([weight], lr = 1e-3)
    reference.step()
    load_models_module("portable_resume")._bnb_import(opt, copy.deepcopy(reference.state_dict()))
gc.collect()
assert [ref() is None for ref in old] == [True, True], "the old moments are still alive"
assert "state1" in opt.state[weight]
opt.step()
print("OK")
"""


def _run(script, *args):
    env = dict(
        os.environ, UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1", CUDA_VISIBLE_DEVICES = ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, REPO, *args],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr


@pytest.mark.parametrize("bits", ["8", "32"])
@pytest.mark.parametrize("how", ["same", "another_optimizer"])
@pytest.mark.parametrize("card", ["nvidia", "radeon"])
def test_loading_adamw_state_frees_the_moments_of_the_launch_plans(how, bits, card):
    _run(_ADAMW, how, bits, card)


_LAUNCH = (
    _ADAMW.split("weight = ")[0]
    + """
native, on_gpu, built, launched = torch.Tensor.device, [False], [], []
torch.Tensor.device = property(
    lambda t: torch.device("cuda", 0) if on_gpu[0] else native.__get__(t)
)


class Plan:
    def __init__(self, params, states, groups, eight):
        self.params, self.dtype = params, params[0].dtype
        built.append(len(params))

    def set_grads(self, grads):
        pass

    def set_seeds(self, seeds):
        pass

    def launch(self, *args, **kwargs):
        on_gpu[0] = False
        for i, p in enumerate(self.params):
            owner[0].update_step(owner[0].param_groups[0], p, 0, i)
            owner[0].state[p]["step"] -= 1  # _multi_tensor_launch counts it
        on_gpu[0] = True
        launched.append(len(self.params))


fake = types.SimpleNamespace(MultiTensorPlan = Plan, bump_versions = lambda params: None)
O._bf16_triton_ok = lambda device: True


def run(fast, dtype):
    O._triton_kernels = lambda device: fake if device.type == "cuda" else None
    torch.manual_seed(0)
    weights = [torch.nn.Parameter(torch.randn(64, 32, dtype = dtype)) for _ in range(8)]
    opt = (bnb.optim.AdamW8bit if bits == "8" else bnb.optim.AdamW)(weights, lr = 1e-2)
    owner[:] = [opt]

    def step():
        for p in weights:
            p.grad = torch.randn(p.shape, dtype = dtype)
        on_gpu[0] = fast and bool(opt.state)
        opt.step()
        on_gpu[0] = False

    for _ in range(3):
        step()
    saved = copy.deepcopy(opt.state_dict())
    opt.load_state_dict(saved)
    for _ in range(3):
        step()
    try:
        opt.load_state_dict({**saved, "param_groups": saved["param_groups"] * 2})
    except ValueError:
        step()
    return [p.detach() for p in weights]


owner = []
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    built.clear(), launched.clear()
    fast = run(True, dtype)
    assert (built, launched) == ([8, 8], [8] * 6), (dtype, built, launched)
    assert all(torch.equal(a, b) for a, b in zip(fast, run(False, dtype)))
    assert launched == [8] * 6
print("OK")
"""
)


@pytest.mark.parametrize("bits", ["8", "32"])
def test_one_launch_steps_all_weights_again_after_a_load(bits):
    _run(_LAUNCH, "", bits)


def _muon():
    spec = importlib.util.spec_from_file_location(
        "unsloth.optimizers.muon_load_under_test",
        os.path.join(REPO, "unsloth", "optimizers", "muon.py"),
    )
    muon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(muon)
    return muon


def test_loading_muon_state_frees_the_momentum_of_the_graphs(monkeypatch):
    muon = _muon()
    weight = torch.nn.Parameter(torch.randn(32, 16))
    opt = muon.UnslothMuon([{"params": [weight], "use_muon": True}], lr = 0.02)
    weight.grad = torch.randn_like(weight)
    opt.step()
    momentum = opt.state[weight]["momentum_buffer"]
    plan = muon._GraphPlan(key = None)
    plan.segments = [{"bufs": [momentum]}]  # as _GraphPlan.build keeps them
    plan.graph, plan.buffer = True, torch.zeros(1)
    opt.__dict__["_muon_graphs"] = {(id(weight),): plan}
    old = weakref.ref(momentum)
    saved = copy.deepcopy(opt.state_dict())
    del momentum, plan
    # A replay may still be running: wait for it while its buffers are alive.
    waits = []
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda device: waits.append(opt.state[weight]["momentum_buffer"] is old()),
    )
    opt.load_state_dict(saved)
    gc.collect()
    assert old() is None and waits == [True]
    assert torch.equal(opt.state[weight]["momentum_buffer"], saved["state"][0]["momentum_buffer"])
    opt.step()
