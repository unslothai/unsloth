# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""max_unorm / percentile_clipping follow-ups, CPU, fresh interpreter loading the stand-in by path:
percentile_clipping=0 (clip at the history's minimum) counts as clipping in the optimizer-state offload and fused
bf16 eligibility checks; turning clipping on when resuming a checkpoint saved without it seeds the history from the
first gradient instead of clipping against 99 zeros; with percentile_clipping the weight decays after the step, as
in bitsandbytes < 0.50 (the releases with the option); the clipping scales stay on the device; an invalid per-weight
percentile override is refused before any weight moves; Unsloth's 32-bit route never compares a tensor scale on the
host."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "unsloth")

BODY = f"""
import importlib.machinery as M, importlib.util, json, sys, types
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {os.path.join(ROOT, "bnb_shim", "__init__.py")!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
for name, path in (("unsloth", {ROOT!r}), ("unsloth.optimizers", {os.path.join(ROOT, "optimizers")!r})):
    pkg = types.ModuleType(name); pkg.__path__ = [path]
    pkg.__spec__ = M.ModuleSpec(name, None, is_package = True); pkg.__spec__.submodule_search_locations = [path]
    sys.modules[name] = pkg
import torch
import bitsandbytes as bnb
import bitsandbytes.optim.optimizer as O
out = {{}}

# 1. percentile_clipping=0 is clipping: offload tiling and the fused bf16 launch must not take it
import unsloth.optimizers.state_offload as so
import unsloth.optimizers.bf16_stochastic_rounding as sr
w = torch.nn.Parameter(torch.zeros(8))
o0 = bnb.optim.AdamW([w], percentile_clipping = 0)
cfg = o0.get_config(0, 0, o0.param_groups[0])
out["zero"] = dict(
    tileable = so._bnb_tileable(o0),
    keys32 = so._bnb_32bit_keys(o0, w, cfg),
    sr_clipping = sr._clipping_on(cfg["percentile_clipping"]) if hasattr(sr, "_clipping_on") else None,
    off_tileable = so._bnb_tileable(bnb.optim.AdamW([torch.nn.Parameter(torch.zeros(8))])),
)
w.grad = torch.ones(8); o0.step()
out["zero"]["steps"] = bool(torch.isfinite(w).all()) and not torch.equal(w, torch.zeros(8))

# 2. resume a clipping-off checkpoint with clipping on: the first resumed step moves the weight
w = torch.nn.Parameter(torch.ones(16))
a = bnb.optim.AdamW([w], lr = 0.1, betas = (0.0, 0.999), weight_decay = 0.0)
w.grad = torch.zeros(16); a.step()
sd = a.state_dict()
w2 = torch.nn.Parameter(w.detach().clone())
b = bnb.optim.AdamW([w2], lr = 0.1, betas = (0.0, 0.999), weight_decay = 0.0, percentile_clipping = 5)
b.load_state_dict(sd)
moved = []
for _ in range(3):
    before = w2.detach().clone()
    w2.grad = torch.ones(16); b.step()
    moved.append(not torch.equal(before, w2))
out["resume"] = dict(moved = moved, hist_min = b.state[w2]["gnorm_vec"].min().item())

# 3. decay order with percentile_clipping: bitsandbytes 0.49.2's CUDA update, then decay
def ref(grads, lr, wd, b1, b2, eps):
    p, m, v = 1.0, 0.0, 0.0
    hist = torch.zeros(100, dtype = torch.float64)
    for t, g in enumerate(grads, 1):
        n2 = g * g * 1.0
        if t == 1:
            hist += n2
        else:
            hist[t % 100] = n2
        cur, clip = hist[t % 100].sqrt().item(), hist.sort().values[5].sqrt().item()
        g = g * (clip / cur if cur > clip else 1.0)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        c2 = (1 - b2**t) ** 0.5
        p = p + (-lr * c2 / (1 - b1**t)) * (m / (v**0.5 + eps * c2))
        p = p * (1 - lr * wd)
    return p
w = torch.nn.Parameter(torch.ones(1))
d = bnb.optim.AdamW([w], lr = 0.1, weight_decay = 0.1, percentile_clipping = 5)
for g in (0.1, 1.0):
    w.grad = torch.full((1,), g); d.step()
out["decay"] = dict(got = w.item(), want = ref((0.1, 1.0), 0.1, 0.1, 0.9, 0.999, 1e-8))

# 4. scales stay on the device: no host read under make_fx
from torch.fx.experimental.proxy_tensor import make_fx
st = dict(state1 = torch.zeros(64), state2 = torch.zeros(64), gnorm_vec = torch.rand(100))
cfg = dict(percentile_clipping = 5, max_unorm = 0.1)
def scales(p, g, s1, s2, h):
    gs, us = O._clipping_scales(p, g, dict(state1 = s1, state2 = s2, gnorm_vec = h), cfg, 7, 0.9, 0.999, 1e-8)
    return gs, us
try:
    make_fx(scales, tracing_mode = "fake")(torch.randn(64), torch.randn(64), st["state1"], st["state2"], st["gnorm_vec"])
    out["traced"] = "ok"
except Exception as error:
    out["traced"] = type(error).__name__ + ": " + str(error)[:120]

# 5. an invalid per-weight percentile override is refused before any weight steps
x, y = torch.nn.Parameter(torch.ones(8)), torch.nn.Parameter(torch.ones(8))
mng = bnb.optim.GlobalOptimManager.get_instance()
mng.initialize(); mng.register_parameters([x, y])
bad = {{}}
for value in (-1, 101, 5.5):
    mng.override_config(y, "percentile_clipping", value)
    opt = bnb.optim.AdamW([x, y], lr = 0.1)
    x.grad, y.grad = torch.ones(8), torch.ones(8)
    try:
        opt.step(); refused = False
    except ValueError:
        refused = True
    bad[str(value)] = dict(refused = refused, x_unchanged = torch.equal(x, torch.ones(8)))
mng.initialize()
out["override"] = bad

# 6. Unsloth's 32-bit route: a tensor gnorm_scale on a half-precision gradient is not compared on the host
import unsloth.optimizers.own_8bit as own
calls = []
def native(optimizer_name, g, p, state1, beta1, eps, step, lr, state2 = None, beta2 = 0.0, beta3 = 0.0, alpha = 0.0,
           weight_decay = 0.0, gnorm_scale = 1.0, unorm_vec = None, max_unorm = 0.0, skip_zeros = False):
    calls.append(1)
    return None
route = own._route_32bit(native)
def call(g, scale):
    route("adam", g, g.clone(), g.clone(), 0.9, 1e-8, 1, 1e-3, g.clone(), 0.999, gnorm_scale = scale)
    return g
try:
    make_fx(call, tracing_mode = "fake")(torch.ones(8, dtype = torch.float16), torch.tensor(0.5))
    out["route"] = "ok"
except Exception as error:
    out["route"] = type(error).__name__ + ": " + str(error)[:120]
print("OUT " + json.dumps(out))
"""


def _run():
    env = dict(
        os.environ, UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1", CUDA_VISIBLE_DEVICES = ""
    )
    env.pop("PYTHONPATH", None)
    env.pop("UNSLOTH_BNB_DECAY_AFTER_STEP", None)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


@pytest.fixture(scope = "module")
def out():
    return _run()


def test_percentile_zero_is_clipping(out):
    row = out["zero"]
    assert row["tileable"] is False and row["keys32"] is None, row
    assert row["sr_clipping"] is True and row["off_tileable"] is True and row["steps"], row


def test_resume_without_history_does_not_suppress_updates(out):
    assert out["resume"]["moved"] == [True, True, True], out["resume"]
    assert out["resume"]["hist_min"] > 0.0, out["resume"]


def test_clipping_decays_after_the_step_as_bitsandbytes_049(out):
    got, want = out["decay"]["got"], out["decay"]["want"]
    assert abs(got - want) < 1e-6, (got, want)


def test_clipping_scales_stay_on_device(out):
    assert out["traced"] == "ok", out["traced"]


def test_invalid_percentile_override_refused_before_any_step(out):
    for value, row in out["override"].items():
        assert row == {"refused": True, "x_unchanged": True}, (value, row)


def test_route_never_branches_on_a_tensor_scale(out):
    assert out["route"] == "ok", out["route"]


TAIL_BODY = f"""
import importlib.machinery as M, json, sys, types
for name, path in (("unsloth", {ROOT!r}), ("unsloth.kernels", {os.path.join(ROOT, "kernels")!r})):
    pkg = types.ModuleType(name); pkg.__path__ = [path]
    pkg.__spec__ = M.ModuleSpec(name, None, is_package = True); pkg.__spec__.submodule_search_locations = [path]
    sys.modules[name] = pkg
import torch
import unsloth.kernels.adam8bit_blockwise as K
missing = []
def run_on(device, kernel, grid, args, **constexprs):
    missing.append([n for n in kernel.arg_names[len(args):] if n not in constexprs])
K._run_on, K._fused_decay, K._check = run_on, lambda *a: False, lambda *a, **k: None
g, code = torch.ones(512), torch.linspace(-1, 1, 256)
K.adam_32bit_step(torch.zeros(512), g, torch.zeros(512), torch.zeros(512), 1, 1e-3, 0.9, 0.999, 1e-8, 0.0)
K.adam_8bit_blockwise_step(torch.zeros(512), g, torch.zeros(512, dtype = torch.uint8),
                           torch.zeros(512, dtype = torch.uint8), code, code.abs(), torch.zeros(2),
                           torch.zeros(2), 1, 1e-3, 0.9, 0.999, 1e-8, 0.0)
print("OUT " + json.dumps(missing))
"""


def test_unclipped_launches_pass_every_constexpr():
    # the cached launcher's constexpr tail is built only when every trailing constexpr is passed
    pytest.importorskip("triton")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(TAIL_BODY)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    missing = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    assert missing == [[], []], missing
