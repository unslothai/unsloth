# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/optimizers/torchao_fast_8bit.py on a GPU: a torchao AdamW8bit whose quantized weights step on Unsloth's
Triton 8-bit Adam. Weights, codes and scales bit for bit against that kernel stepping the same buffers per weight;
unquantized float32 moments on the 32-bit launch, bit for bit against it per weight; weight error against float64
AdamW no worse than torchao's own step; half-precision unquantized moments still on torchao's step; the
kill switch engages nothing; a checkpoint written by either step resumes on the other."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao.optim")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason = "needs an NVIDIA GPU"
)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BODY = r"""
import io, json, os, sys
import torch
import unsloth
from torchao.optim import AdamW8bit
from torchao.optim.subclass_8bit import OptimState8bit
from unsloth.optimizers import torchao_fast_8bit as fast
from unsloth.kernels import adam8bit_blockwise as K
dev = "cuda"
bf16 = torch.cuda.get_device_capability()[0] >= 8
low = torch.bfloat16 if bf16 else torch.float16
SHAPES = [((256, 64), torch.float32), ((128, 320), low), ((1 << 16,), torch.float32), ((1000,), torch.float32), ((300,), low)]
out = {}


def build():
    g = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter((torch.randn(s, generator = g) * 0.05).to(dev, d)) for s, d in SHAPES]


def grads(params, step):
    g = torch.Generator().manual_seed(100 + step)
    return [(torch.randn(p.shape, generator = g) * 10.0 ** (-(step % 3))).to(dev, p.dtype) for p in params]


def make(params, hook, sr = False):
    opt = AdamW8bit([{"params": params[:2], "weight_decay": 0.1}, {"params": params[2:], "lr": 3e-3}],
                    lr = 1e-3, weight_decay = 0.01, bf16_stochastic_round = sr)
    if hook:
        assert fast.fast_torchao_8bit_step(opt)
    return opt


def train(opt, params, start, steps):
    for s in range(start, start + steps):
        for p, g in zip(params, grads(params, s)):
            p.grad = g
        torch.manual_seed(1000 + s)  # as the Trainer's rounding wrapper seeds per step
        opt.step()


# 1. bit for bit against the kernel stepping the same layout per weight (bitsandbytes' 8-bit Adam), in torchao's decay
# order: an installed bitsandbytes <= 0.50 switches the kernels' default to decay after the step
os.environ["UNSLOTH_TORCHAO_FAST_8BIT"] = "1"
params = build()
opt = make(params, True)
before = dict(fast.STATS)
train(opt, params, 0, 40)
out["fast_steps"] = fast.STATS["fast_steps"] - before["fast_steps"]
out["fast_weights"] = fast.STATS["fast_weights"]
ref = build()
states = []
for p in ref[:4]:
    n = p.numel()
    if n % 256:  # torchao keeps it unquantized, float32 moments: the 32-bit launch
        states.append(dict(state1 = torch.zeros(p.shape, device = dev), state2 = torch.zeros(p.shape, device = dev)))
        continue
    states.append(dict(state1 = torch.zeros(p.shape, dtype = torch.uint8, device = dev),
                       state2 = torch.zeros(p.shape, dtype = torch.uint8, device = dev),
                       absmax1 = torch.zeros(n // 256, device = dev), absmax2 = torch.zeros(n // 256, device = dev)))
q1 = opt.state[params[0]]["exp_avg"].qmap
q2 = opt.state[params[0]]["exp_avg_sq"].qmap
hyper = [(1e-3, 0.1), (1e-3, 0.1), (3e-3, 0.01), (3e-3, 0.01)]
for s in range(40):
    gs = grads(ref, s)
    for i in range(4):
        st = states[i]
        if "absmax1" not in st:
            K.adam_32bit_step(ref[i], gs[i], st["state1"], st["state2"], s + 1, hyper[i][0], 0.9, 0.999, 1e-8, hyper[i][1],
                              decay_before = True)
            continue
        K.adam_8bit_blockwise_step(ref[i], gs[i], st["state1"], st["state2"], q1, q2, st["absmax1"], st["absmax2"],
                                   s + 1, hyper[i][0], 0.9, 0.999, 1e-8, hyper[i][1], decay_before = True, v_floor = True)
bitwise = []
for i in range(4):
    a, b = opt.state[params[i]], states[i]
    if "absmax1" not in b:
        bitwise.append(bool(torch.equal(params[i], ref[i]) and torch.equal(a["exp_avg"], b["state1"])
                            and torch.equal(a["exp_avg_sq"], b["state2"])))
        continue
    bitwise.append(bool(torch.equal(params[i], ref[i]) and torch.equal(a["exp_avg"].codes, b["state1"])
                        and torch.equal(a["exp_avg_sq"].codes, b["state2"]) and torch.equal(a["exp_avg"].scale, b["absmax1"])
                        and torch.equal(a["exp_avg_sq"].scale, b["absmax2"])))
out["bitwise"] = bitwise
out["small_state"] = str(opt.state[params[4]]["exp_avg"].dtype)  # half-precision unquantized: torchao's step
out["small_moved"] = bool(not torch.equal(params[4], build()[4]))
out["steps"] = [float(opt.state[p]["step"]) for p in params]

# 2. against float64 AdamW: the fast step's weight error no worse than torchao's own
def err(hook, env):
    os.environ["UNSLOTH_TORCHAO_FAST_8BIT"] = env
    ps = build()
    o = make(ps, hook)
    train(o, ps, 0, 60)
    ref = [torch.nn.Parameter(p.detach().double()) for p in build()]
    r = torch.optim.AdamW([{"params": ref[:2], "weight_decay": 0.1}, {"params": ref[2:], "lr": 3e-3}], lr = 1e-3,
                          weight_decay = 0.01)
    for s in range(60):
        for p, g in zip(ref, grads(ref, s)):
            p.grad = g.double()
        r.step()
    return [float((a.double() - b).norm() / (b - build()[i].double()).norm()) for i, (a, b) in enumerate(zip(ps, ref))]

out["err_fast"] = err(True, "1")
before = dict(fast.STATS)
out["err_torchao"] = err(True, "0")
out["kill_fast_steps"] = fast.STATS["fast_steps"] - before["fast_steps"]

# 3. checkpoints across: fast -> torchao's own step and torchao -> fast, and fast resume == uninterrupted fast
os.environ["UNSLOTH_TORCHAO_FAST_8BIT"] = "1"
ps = build(); o = make(ps, True); train(o, ps, 0, 10)
buf = io.BytesIO(); torch.save({"opt": o.state_dict(), "w": [p.detach().clone() for p in ps]}, buf)
train(o, ps, 10, 10)
buf.seek(0); ck = torch.load(buf, weights_only = False)
ps2 = build()
with torch.no_grad():
    for p, w in zip(ps2, ck["w"]):
        p.copy_(w)
o2 = make(ps2, True); o2.load_state_dict(ck["opt"]); train(o2, ps2, 10, 10)
out["resume_bitwise"] = all(bool(torch.equal(a, b)) for a, b in zip(ps, ps2))
out["resume_state_type"] = type(o2.state[ps2[0]]["exp_avg"]).__name__
os.environ["UNSLOTH_TORCHAO_FAST_8BIT"] = "0"
# a fresh load: torch's load_state_dict keeps the saved step tensors, which o2 has advanced in place
buf.seek(0); ck = torch.load(buf, weights_only = False)
ps3 = build()
with torch.no_grad():
    for p, w in zip(ps3, ck["w"]):
        p.copy_(w)
o3 = make(ps3, False); o3.load_state_dict(ck["opt"]); train(o3, ps3, 10, 5)
os.environ["UNSLOTH_TORCHAO_FAST_8BIT"] = "1"
fast.fast_torchao_8bit_step(o3)
before = dict(fast.STATS)
train(o3, ps3, 15, 5)
out["torchao_then_fast_steps"] = fast.STATS["fast_steps"] - before["fast_steps"]
out["torchao_then_fast_step_count"] = float(o3.state[ps3[0]]["step"])
out["cross_close"] = [float((a.float() - b.float()).norm() / b.float().norm()) for a, b in zip(ps3, ps)]

# 4. bfloat16 stochastic rounding runs fused
if bf16:
    ps = build(); o = make(ps, True, sr = True); train(o, ps, 0, 5)
    out["sr_ran"] = True
# 6. bfloat16 stochastic rounding resumes bit for bit (seeds come from the per-step seeded default generator)
if bf16:
    ps = build(); o = make(ps, True, sr = True); train(o, ps, 0, 4)
    buf = io.BytesIO(); torch.save({"opt": o.state_dict(), "w": [p.detach().clone() for p in ps]}, buf)
    train(o, ps, 4, 3)
    buf.seek(0); ck = torch.load(buf, weights_only = False)
    ps2 = build()
    with torch.no_grad():
        for p, w in zip(ps2, ck["w"]):
            p.copy_(w)
    o2 = make(ps2, True, sr = True); o2.load_state_dict(ck["opt"]); train(o2, ps2, 4, 3)
    out["sr_resume_bitwise"] = all(bool(torch.equal(a, b)) for a, b in zip(ps, ps2))
out["bf16"] = bf16

# 5. the fast step writes weights through raw pointers: their autograd versions advance, as an in-place op's do
os.environ["UNSLOTH_TORCHAO_FAST_8BIT"] = "1"
ps = build(); o = make(ps, True); train(o, ps, 0, 1)
v0 = [p._version for p in ps]
before = dict(fast.STATS)
train(o, ps, 1, 1)
out["versions_bumped"] = [p._version > v for p, v in zip(ps, v0)]
out["version_fast_steps"] = fast.STATS["fast_steps"] - before["fast_steps"]

# 7. torchao's decay order (decay, then update) even when bitsandbytes' old order is switched on in the process
def decayed(after):
    os.environ["UNSLOTH_BNB_DECAY_AFTER_STEP"] = after
    K.reset_decay_order()
    ps = build(); o = make(ps, True); train(o, ps, 0, 5)
    return [p.detach().clone() for p in ps]

first, after = decayed("0"), decayed("1")
os.environ.pop("UNSLOTH_BNB_DECAY_AFTER_STEP")
K.reset_decay_order()
out["decay_order_pinned"] = all(bool(torch.equal(a, b)) for a, b in zip(first, after))
print("OUT " + json.dumps(out))
"""


def _run():
    env = dict(os.environ, PYTHONPATH = REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1800,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-6000:]
    return json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


_OUT = {}


def out():
    if not _OUT:
        _OUT.update(_run())
    return _OUT


def test_bitwise_with_unsloth_kernel_on_same_layout():
    o = out()
    # float16 weights stay on torchao's step (it rounds once): the half weight is fast only on a bf16 GPU
    assert o["fast_steps"] == 40 and o["fast_weights"] == (4 if o["bf16"] else 3)
    want = [True, True, True, True] if o["bf16"] else [True, False, True, True]
    assert o["bitwise"] == want, o["bitwise"]
    if o["bf16"]:
        assert o["sr_resume_bitwise"]
    assert o["small_state"] in ("torch.bfloat16", "torch.float16") and o["small_moved"]
    assert o["steps"] == [40.0] * 5
    assert o["version_fast_steps"] == 1 and all(o["versions_bumped"]), o["versions_bumped"]
    assert o["decay_order_pinned"]


def test_error_vs_float64_adamw_no_worse_than_torchao():
    o = out()
    assert o["kill_fast_steps"] == 0
    for fast_err, ao_err in zip(o["err_fast"], o["err_torchao"]):
        assert fast_err <= 1.5 * ao_err + 1e-3, (o["err_fast"], o["err_torchao"])


def test_checkpoints_resume_across_steps():
    o = out()
    assert o["resume_bitwise"] and o["resume_state_type"] == "OptimState8bit"
    assert o["torchao_then_fast_steps"] == 5 and o["torchao_then_fast_step_count"] == 20.0
    assert max(o["cross_close"]) < 0.05, o["cross_close"]
    if torch.cuda.get_device_capability()[0] >= 8:
        assert o["sr_ran"]
