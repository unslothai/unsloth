# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The bitsandbytes stand-in's matmul_4bit under non-reentrant checkpoint takes dX from the recomputed weight,
not the forward-time view that block swap / FSDP later refills with another layer. CPU only; each case runs
in a fresh interpreter that loads the stand-in by path (no `import unsloth`), like tests/test_bnb_shim.py."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

PRELUDE = f"""
import importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install() is True
import torch
import bitsandbytes as bnb
assert bnb.__unsloth_shim__ is True
from bitsandbytes import functional as F
from torch.utils.checkpoint import checkpoint
torch.manual_seed(0)
w = torch.randn(48, 64) / 8
packed, st = F.quantize_4bit(w, blocksize = 64, quant_type = "nf4")


def dx_of(x0, fn):
    x = x0.clone().requires_grad_(True)
    y = fn(x)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    return dx
"""


def run(body):
    env = dict(os.environ)
    env["UNSLOTH_BNB_SHIM"] = "1"
    env["UNSLOTH_BNB_SHIM_QUIET"] = "1"
    env["UNSLOTH_BNB_SHIM_CACHE"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("PYTHONPATH", None)
    code = PRELUDE + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 300
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    return json.loads(lines[-1][4:])


MOVED_VIEW = """
holder = {"w": packed.clone()}
x0 = torch.randn(3, 5, 64, dtype = DTYPE)

def layer(x):
    return bnb.matmul_4bit(x, holder["w"].t(), quant_state = st)

ref = dx_of(x0, layer)
x = x0.clone().requires_grad_(True)
y = checkpoint(layer, x, use_reentrant = False)
# Block swap between forward and backward: the layer comes back in a new slot, the old one holds another layer.
old = holder["w"]
holder["w"] = old.clone()
old.fill_(0x77)
(dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
print("OUT " + json.dumps({"finite": bool(torch.isfinite(dx).all()), "equal": bool(torch.equal(dx, ref))}))
"""


@pytest.mark.parametrize("dtype", ["torch.float32", "torch.float16"])
def test_moved_view_after_checkpointed_forward(dtype):
    out = run("DTYPE = " + dtype + "\n" + MOVED_VIEW)
    assert out[
        "equal"
    ], f"dX used the weight's forward-time storage instead of the recomputed weight: {out}"


NO_GETTER = (
    "from bitsandbytes.autograd import _functions as _fn\n"
    "_fn._TOP_HOOKS = None\n"
    "getattr(_fn, '_install_checkpoint_depth_counter', lambda: None)()\n"
)


def test_moved_view_without_the_saved_hooks_getter():
    # torch 2.6 has no torch._C._autograd._top_saved_tensors_default_hooks: the fallback must still see it.
    out = run(NO_GETTER + "DTYPE = torch.float32\n" + MOVED_VIEW)
    assert out["equal"], out


def test_fallback_never_walks_the_stack():
    # R: no code-path choice by walking the stack. The torch 2.6 fallback decides from hook contexts entered,
    # so every MatMul4Bit forward (inside and outside a checkpoint) runs with the module's sys._getframe raising.
    out = run(
        NO_GETTER
        + """
def _no_stack_walk(*a, **k):
    raise AssertionError("sys._getframe called")

x0 = torch.randn(2, 8, 64)
seen = []

def layer(x):
    y = bnb.matmul_4bit(x, packed.t(), quant_state = st)
    seen.append(int(y.grad_fn.B is None))
    return y

import types
_fn.sys = types.SimpleNamespace(_getframe = _no_stack_walk)
plain = layer(x0.clone().requires_grad_(True))
x = x0.clone().requires_grad_(True)
with torch.utils.checkpoint.set_checkpoint_early_stop(False):
    y = checkpoint(layer, x, use_reentrant = False)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
print("OUT " + json.dumps({"saved": seen, "depth": getattr(_fn._CHECKPOINT_DEPTH, "n", 0)}))
"""
    )
    # Plain forward keeps the attribute; checkpoint forward and its recompute save the weight.
    assert out == {"saved": [0, 1, 1], "depth": 0}, out


def test_rebound_parameter_data_like_block_swap():
    # Block swap rebinds param.data to a slot; Unsloth Zoo's Linear4bit forward passes weight.data.t().
    out = run(
        """
        p = torch.nn.Parameter(packed.clone(), requires_grad = False)
        x0 = torch.randn(2, 7, 64)

        def layer(x):
            return bnb.matmul_4bit(x, p.data.t(), quant_state = st)

        ref = dx_of(x0, layer)
        x = x0.clone().requires_grad_(True)
        y = checkpoint(layer, x, use_reentrant = False)
        old = p.data
        p.data = old.clone()
        old.fill_(0x77)
        (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        print("OUT " + json.dumps({"equal": bool(torch.equal(dx, ref))}))
        """
    )
    assert out["equal"], out


def test_no_checkpoint_keeps_the_attribute_path():
    out = run(
        """
        x = torch.randn(2, 8, 64, requires_grad = True)
        y = bnb.matmul_4bit(x, packed.t(), quant_state = st)
        node = y.grad_fn
        attr, saved = isinstance(node.B, torch.Tensor), len(node.saved_tensors)
        (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        W = F.dequantize_4bit(packed, st)
        print("OUT " + json.dumps({
            "attr": attr,
            "saved": saved,
            "close": bool(torch.allclose(dx, torch.ones_like(y) @ W, rtol = 1e-5, atol = 1e-5)),
        }))
        """
    )
    assert out == {"attr": True, "saved": 0, "close": True}, out


def test_checkpoint_saves_the_weight_and_matches_plain():
    out = run(
        """
        seen = []

        def layer(x):
            y = bnb.matmul_4bit(x, packed.t(), quant_state = st, bias = None)
            seen.append(y.grad_fn)
            return y

        x0 = torch.randn(2, 8, 64)
        x = x0.clone().requires_grad_(True)
        y = checkpoint(layer, x, use_reentrant = False)
        node = seen[0]
        (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        ref = dx_of(x0, lambda t: bnb.matmul_4bit(t, packed.t(), quant_state = st))
        print("OUT " + json.dumps({"attr_none": node.B is None, "equal": bool(torch.equal(dx, ref))}))
        """
    )
    assert out == {"attr_none": True, "equal": True}, out
