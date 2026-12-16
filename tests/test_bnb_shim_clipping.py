# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The bitsandbytes stand-in's Adam / AdamW max_unorm and percentile_clipping follow bitsandbytes' CUDA
semantics: percentile_clipping keeps the last 100 squared gradient norms of each weight (all slots on step 1)
and scales the gradient by clip / norm above the given percentile; max_unorm caps the bias-corrected update
norm at max_unorm times the weight norm on 32-bit state and leaves 8-bit blockwise state alone. Checked
against a float64 re-implementation, on CPU (torch path), in a fresh interpreter that loads the stand-in."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

BODY = f"""
import importlib.util, json, math
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
import torch
import bitsandbytes as bnb
from bitsandbytes.optim.optimizer import Optimizer2State

def grads(params, step, gen):
    spike = 25.0 if step % 7 == 3 else 1.0
    for p in params:
        p.grad = torch.randn(p.shape, generator = gen) * 1e-2 * spike

def oracle(p0, grads_seq, lr, b1, b2, eps, wd, percentile, max_unorm):
    # bitsandbytes' CUDA Adam, float64: decay before the step (the stand-in's default) for max_unorm,
    # after it with percentile_clipping (bitsandbytes < 0.50)
    p = p0.double().clone()
    m = torch.zeros_like(p); v = torch.zeros_like(p); hist = torch.zeros(100, dtype = torch.float64)
    for step, g in enumerate(grads_seq, 1):
        g = g.double()
        scale = 1.0
        if percentile < 100:
            n2 = (g * g).sum()
            if step == 1:
                hist += n2
            else:
                hist[step % 100] = n2
            cur, clip = hist[step % 100].sqrt(), hist.sort().values[percentile].sqrt()
            scale = float(clip / cur) if cur > clip else 1.0
        g = g * scale
        m1 = m * b1 + (1 - b1) * g
        v1 = v * b2 + (1 - b2) * g * g
        us = 1.0
        if max_unorm > 0:
            u = (m1 / (1 - b1**step)) / ((v1 / (1 - b2**step)).sqrt() + eps)
            un, lim = (u * u).sum().sqrt(), max_unorm * p.norm()
            us = float(lim / un) if un > lim else 1.0
        c2 = math.sqrt(1 - b2**step)
        step_size = -lr * c2 / (1 - b1**step)
        if percentile < 100:  # bitsandbytes < 0.50 (the releases with percentile_clipping): decay after
            p = p + us * step_size * (m1 / (v1.sqrt() + eps * c2))
            p = p * (1 - lr * wd)
        else:
            p = p * (1 - lr * wd)
            p = p + us * step_size * (m1 / (v1.sqrt() + eps * c2))
        m, v = m1, v1
    return p

out = {{}}
lr, b1, b2, eps, wd = 1e-2, 0.9, 0.999, 1e-8, 0.01
for name, bits, percentile, max_unorm in (
    ("pclip32", 32, 5, 0.0),
    ("pclip50_32", 32, 50, 0.0),
    ("unorm32", 32, 100, 0.02),
    ("both32", 32, 5, 0.02),
):
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(s) * 0.1) for s in ((40, 50), (300,))]
    p0 = [p.detach().clone() for p in params]
    opt = Optimizer2State("adam", params, lr = lr, betas = (b1, b2), eps = eps, weight_decay = wd,
                          optim_bits = bits, max_unorm = max_unorm, percentile_clipping = percentile)
    gen = torch.Generator().manual_seed(1)
    seq = [[], []]
    for step in range(1, 41):
        grads(params, step, gen)
        for i, p in enumerate(params):
            seq[i].append(p.grad.clone())
        opt.step()
    errs = []
    for i, p in enumerate(params):
        ref = oracle(p0[i], seq[i], lr, b1, b2, eps, wd, percentile, max_unorm)
        errs.append(((p.double() - ref).abs().max() / ref.abs().max()).item())
        # the clipped run differs from the unclipped one (the option engaged)
    plain = [torch.nn.Parameter(x.clone()) for x in p0]
    opt2 = Optimizer2State("adam", plain, lr = lr, betas = (b1, b2), eps = eps, weight_decay = wd, optim_bits = bits)
    for step in range(40):
        for i, p in enumerate(plain):
            p.grad = seq[i][step]
        opt2.step()
    st = opt.state[params[0]]
    out[name] = dict(
        err = max(errs),
        engaged = any(not torch.equal(a, b) for a, b in zip(params, plain)),
        keys = sorted(k for k, v in st.items() if torch.is_tensor(v)),
    )

# step 1 fills every history slot; later steps write slot step % 100
p = torch.nn.Parameter(torch.zeros(10))
opt = bnb.optim.AdamW8bit([p], percentile_clipping = 5)
p.grad = torch.full((10,), 2.0); opt.step()
h1 = opt.state[p]["gnorm_vec"].clone()
p.grad = torch.full((10,), 1.0); opt.step()
h2 = opt.state[p]["gnorm_vec"].clone()
out["history"] = dict(all40 = bool((h1 == 40).all()), slot2 = h2[2].item(), rest40 = bool((h2[torch.arange(100) != 2] == 40).all()))

# 8-bit blockwise state: max_unorm leaves the step bit-identical (as bitsandbytes); percentile_clipping engages
res = {{}}
for key, kw in (("plain", {{}}), ("unorm", dict(max_unorm = 0.01)), ("pclip", dict(percentile_clipping = 5))):
    torch.manual_seed(0)
    q = torch.nn.Parameter(torch.randn(64, 128) * 0.1)
    o = bnb.optim.AdamW8bit([q], **kw) if "percentile_clipping" in kw else Optimizer2State("adam", [q], optim_bits = 8, **kw)
    gen = torch.Generator().manual_seed(1)
    for step in range(1, 21):
        grads([q], step, gen)
        o.step()
    res[key] = q.detach().clone()
    if key == "pclip":
        sd = o.state_dict()
        o3 = bnb.optim.AdamW8bit([torch.nn.Parameter(q.detach().clone())], percentile_clipping = 5)
        o3.load_state_dict(sd)
        res_hist = torch.equal(next(iter(o3.state.values()))["gnorm_vec"], o.state[q]["gnorm_vec"])
out["eight"] = dict(unorm_same = torch.equal(res["plain"], res["unorm"]), pclip_differs = not torch.equal(res["plain"], res["pclip"]), resume_hist = res_hist)

# refused: capturable, other optimizers, bad percentile
errs = {{}}
for label, make in (
    ("capturable", lambda: bnb.optim.AdamW([torch.nn.Parameter(torch.zeros(4))], capturable = True, percentile_clipping = 5)),
    ("ademamix", lambda: Optimizer2State("ademamix", [torch.nn.Parameter(torch.zeros(4))], max_unorm = 1.0)),
    ("range", lambda: bnb.optim.AdamW([torch.nn.Parameter(torch.zeros(4))], percentile_clipping = 101)),
):
    try:
        make(); errs[label] = "built"
    except ValueError as e:
        errs[label] = str(e)
out["errors"] = errs
print("OUT " + json.dumps(out))
"""


def test_clipping_matches_float64_bitsandbytes_semantics():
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
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    for name in ("pclip32", "pclip50_32", "unorm32", "both32"):
        row = out[name]
        assert row["err"] < 1e-5 and row["engaged"], (name, row)
    assert "gnorm_vec" in out["pclip32"]["keys"] and "unorm_vec" in out["unorm32"]["keys"]
    assert "gnorm_vec" not in out["unorm32"]["keys"] and "unorm_vec" not in out["pclip32"]["keys"]
    assert out["history"] == {"all40": True, "slot2": 10.0, "rest40": True}
    assert out["eight"] == {"unorm_same": True, "pclip_differs": True, "resume_hist": True}
    assert "capturable" in out["errors"]["capturable"]
    assert "Adam / AdamW" in out["errors"]["ademamix"]
    assert "[0, 100]" in out["errors"]["range"]
