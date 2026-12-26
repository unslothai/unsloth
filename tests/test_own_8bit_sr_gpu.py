# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bfloat16 stochastic rounding fused into the multi-tensor 8-bit / 32-bit Adam launch (unsloth/kernels/
adam8bit_blockwise.py): unbiased against a float64 oracle of the update, the same draws as the per-weight kernel in
unsloth/optimizers/bf16_stochastic_rounding.py, reproducible across runs and a checkpoint handover, engaged in place
of the per-weight kernel (UNSLOTH_BF16_SR_FUSED_BNB=0 turns both off), and bit-identical to bitsandbytes without SR."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 8,
    reason = "needs an NVIDIA GPU with bfloat16 (sm80+)",
)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope = "module", autouse = True)
def _bitsandbytes_encoding():
    # Bit for bit against bitsandbytes, which lets a second moment encode to zero (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


BODY = r"""
import json, os
import torch
import unsloth  # noqa: F401
import bitsandbytes as bnb
from unsloth.optimizers.bf16_stochastic_rounding import enable_bf16_stochastic_rounding
dev = "cuda"
SHAPES = [(4097,), (300, 1031), (1 << 17,), (2000,)]  # the last one keeps 32-bit state (< min_8bit_size)


def build():
    g = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter((1.0 + torch.randn(s, generator = g) * 0.02).to(dev, torch.bfloat16)) for s in SHAPES]


def grads(params, step):
    g = torch.Generator().manual_seed(100 + step)
    return [(torch.randn(p.shape, generator = g) * 1e-3).to(dev, p.dtype) for p in params]


def run(steps = 20, sr = True, multi = True, own = True, handover = False, lr = 1e-4):
    os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = "1" if multi else "0"
    os.environ["UNSLOTH_OWN_8BIT_OPTIM"] = "1" if own else "0"
    params = build()
    opt = bnb.optim.AdamW8bit(params, lr = lr, weight_decay = 0.01)
    if sr:
        enable_bf16_stochastic_rounding(opt, seed = 3407)
    for step in range(steps):
        if handover and step == steps // 2:
            sd = opt.state_dict()
            opt = bnb.optim.AdamW8bit(params, lr = lr, weight_decay = 0.01)
            if sr:
                enable_bf16_stochastic_rounding(opt, seed = 3407)
            opt.load_state_dict(sd)
        for p, g in zip(params, grads(params, step)):
            p.grad = g
        opt.step()
    torch.cuda.synchronize()
    counts = {k: opt.__dict__.get(k, 0) for k in
              ("_unsloth_sr_multi_tensor_steps", "_unsloth_sr_bnb_fused_steps", "_unsloth_multi_tensor_steps")}
    return [p.detach().clone() for p in params], counts


def equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


out = {}
fused, c_fused = run()
fused2, _ = run()
per_weight, c_per = run(multi = False)
handed, _ = run(handover = True)
out["counts_fused"], out["counts_per_weight"] = c_fused, c_per
out["reproducible"] = equal(fused, fused2)
out["handover_equal"] = equal(fused, handed)
# same Philox draws as the per-weight kernel: the float32 value before rounding differs only by fast math
same = sum(int((x == y).sum()) for x, y in zip(fused, per_weight))
total = sum(x.numel() for x in fused)
ulps = max(int((x.view(torch.int16).int() - y.view(torch.int16).int()).abs().max()) for x, y in zip(fused, per_weight))
out["same_as_per_weight_share"], out["max_ulp_vs_per_weight"] = same / total, ulps
os.environ["UNSLOTH_BF16_SR_FUSED_BNB"] = "0"
_, c_off = run(steps = 3)
out["counts_fused_bnb_off"] = c_off
os.environ.pop("UNSLOTH_BF16_SR_FUSED_BNB")
# without SR: bit-identical to bitsandbytes' own kernels
a, _ = run(sr = False, own = False)
b, c_nosr = run(sr = False, own = True)
out["no_sr_equal_bnb"], out["counts_no_sr"] = equal(a, b), c_nosr

# Unbiased: one step from identical state with 512 seeds vs the float64 oracle of the pre-rounding value.
from unsloth.kernels import adam8bit_blockwise as K
from unsloth.bnb_shim.bitsandbytes.optim._adam_torch import adam_8bit_blockwise_torch, adam_32bit_torch
from unsloth.bnb_shim.bitsandbytes import functional as SF
n = 1 << 14
g0 = torch.Generator().manual_seed(7)
w = (1.0 + torch.randn(n, generator = g0) * 0.02).to(torch.bfloat16)
grad = (torch.randn(n, generator = g0) * 1e-3).to(torch.bfloat16)
q1, q2 = SF.create_dynamic_map(signed = True).to(dev), SF.create_dynamic_map(signed = False).to(dev)
reps, lr = 512, 3e-3
P = w.to(dev).repeat(reps, 1).contiguous()
results = {}
for eight in (True, False):
    params = [torch.nn.Parameter(P[i].clone()) for i in range(reps)]
    states = []
    for p in params:
        p.grad = grad.to(dev)
        st = {"step": 0}
        if eight:
            st.update(state1 = torch.full((n,), 128, dtype = torch.uint8, device = dev), state2 = torch.zeros(n, dtype = torch.uint8, device = dev),
                      qmap1 = q1, qmap2 = q2, absmax1 = torch.zeros(n // 256, device = dev), absmax2 = torch.zeros(n // 256, device = dev))
        else:
            st.update(state1 = torch.zeros(n, device = dev), state2 = torch.zeros(n, device = dev))
        states.append(st)
    plan = K.MultiTensorPlan(params, states, [0] * reps, eight)
    plan.set_grads([p.grad for p in params])
    plan.set_seeds(list(range(1, reps + 1)))
    plan.launch([(lr, 0.9, 0.999, 1e-8, 0.01)])
    got = torch.stack([p.detach().double() for p in params])
    # float64 oracle of the value before rounding
    ref = w.double().clone()
    if eight:
        s1, s2 = torch.full((n,), 128, dtype = torch.uint8), torch.zeros(n, dtype = torch.uint8)
        a1, a2 = torch.zeros(n // 256), torch.zeros(n // 256)
        adam_8bit_blockwise_torch(ref, grad.double(), s1, s2, q1.cpu(), q2.cpu(), a1, a2, 1, lr, 0.9, 0.999, 1e-8, 0.01, compute_dtype = torch.float64)
    else:
        adam_32bit_torch(ref, grad.double(), torch.zeros(n, dtype = torch.float64), torch.zeros(n, dtype = torch.float64), 1, lr, 0.9, 0.999, 1e-8, 0.01, compute_dtype = torch.float64)
    ref = ref.to(dev)
    ulp = 2.0 ** (torch.floor(torch.log2(ref.abs())) - 7)  # bfloat16 spacing at the value
    mean = got.mean(0)
    z = ((mean - ref).abs() / (ulp * 0.5 / reps ** 0.5)).max()
    neighbours = bool((((got - ref).abs() <= ulp * 1.0001)).all())
    results["8bit" if eight else "32bit"] = {"max_z": float(z), "neighbours": neighbours,
                                              "mean_abs_err_ulps": float(((mean - ref).abs() / ulp).mean())}
out["unbiased"] = results
print("OUT " + json.dumps(out))
"""


def test_fused_stochastic_rounding():
    pytest.importorskip("bitsandbytes")
    env = dict(os.environ, UNSLOTH_BNB_SHIM = "0")
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    print(json.dumps(out, indent = 1))
    assert out["counts_fused"]["_unsloth_sr_multi_tensor_steps"] == 20
    assert out["counts_fused"]["_unsloth_sr_bnb_fused_steps"] == 0
    assert out["counts_per_weight"]["_unsloth_sr_multi_tensor_steps"] == 0
    assert out["counts_per_weight"]["_unsloth_sr_bnb_fused_steps"] > 0
    assert out["counts_fused_bnb_off"]["_unsloth_sr_multi_tensor_steps"] == 0
    assert out["counts_no_sr"]["_unsloth_sr_multi_tensor_steps"] == 0
    assert out["counts_no_sr"]["_unsloth_multi_tensor_steps"] == 20
    assert out["reproducible"] and out["handover_equal"]
    assert out["no_sr_equal_bnb"]
    assert out["same_as_per_weight_share"] > 0.99 and out["max_ulp_vs_per_weight"] <= 1
    for kind, row in out["unbiased"].items():
        assert row["neighbours"], (kind, row)
        assert row["max_z"] < 6.0, (kind, row)


PAGED_ORDER = r"""
import json, os
import torch
import unsloth  # noqa: F401
import bitsandbytes as bnb
import bitsandbytes.functional as F
from unsloth.optimizers.bf16_stochastic_rounding import enable_bf16_stochastic_rounding
dev = "cuda"
# the installed bitsandbytes' own order: one float32 step with lr = wd = 0.5 from p = g = 1 (0.375 after, 0.25 first)
p, g = torch.ones(1, device = dev), torch.ones(1, device = dev)
s1, s2 = torch.zeros(1, device = dev), torch.zeros(1, device = dev)
F.optimizer_update_32bit.__wrapped__("adam", g, p, s1, 0.9, 1e-8, 1, 0.5, state2 = s2, beta2 = 0.999, weight_decay = 0.5) \
    if hasattr(F.optimizer_update_32bit, "__wrapped__") else \
    F.optimizer_update_32bit("adam", g, p, s1, 0.9, 1e-8, 1, 0.5, state2 = s2, beta2 = 0.999, weight_decay = 0.5)
out = {"native": p.item()}
for n in (1024, 4096):  # 32-bit state, 8-bit state
    w = torch.nn.Parameter(torch.ones(n, device = dev, dtype = torch.bfloat16))
    w.grad = torch.ones_like(w)
    opt = bnb.optim.PagedAdamW8bit([w], lr = 0.5, weight_decay = 0.5)
    enable_bf16_stochastic_rounding(opt, seed = 3407)
    opt.step()
    out[str(n)] = sorted(set(w.float().tolist()))
    out[f"fused_{n}"] = opt.__dict__.get("_unsloth_sr_bnb_fused_steps", 0)
    out[f"multi_{n}"] = opt.__dict__.get("_unsloth_sr_multi_tensor_steps", 0)
print("OUT " + json.dumps(out))
"""


def test_paged_fused_sr_follows_the_installed_decay_order():
    # paged optimizers take the multi-tensor launch where concurrent managed access allows it, else bitsandbytes'
    # step with the one-pass SR kernel: either must use the installed order
    pytest.importorskip("bitsandbytes")
    env = dict(os.environ, UNSLOTH_BNB_SHIM = "0")
    env.pop("UNSLOTH_BNB_DECAY_AFTER_STEP", None)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(PAGED_ORDER)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    native = round(out["native"], 3)
    assert native in (0.375, 0.25), out
    for n in ("1024", "4096"):
        # bfloat16 stochastic rounding of bitsandbytes' exact result lands on its two bfloat16 neighbours (0.375 and
        # 0.3770 for 0.37501); the other decay order would give 0.25
        assert out[n] and all(abs(v - out["native"]) < 2.0**-8 for v in out[n]), out
        assert out[f"fused_{n}"] + out[f"multi_{n}"] > 0, out
