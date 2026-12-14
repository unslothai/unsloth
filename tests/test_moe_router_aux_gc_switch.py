# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A MoE whose config has a router aux coefficient but output_router_logits = False computes no aux loss, so it
keeps Unsloth's reentrant offloaded checkpointing. The first forward that asks for the router logits (or a trainer
with the aux loss on) switches it to non-reentrant, so the aux loss keeps its gradient."""

import json
import os
import subprocess
import sys

import pytest

from real_accelerator import (
    has_real_accelerator,
)  # tests/_shared, on sys.path via tests/conftest.py

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not has_real_accelerator(), reason = "loads a model with offloaded gradient checkpointing"
    ),
]

REPO = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"

_CHILD = r"""
import json, sys
import unsloth  # noqa: F401
from unsloth import FastModel
import torch
import unsloth_zoo.gradient_checkpointing as zoo_gc

repo, mode = sys.argv[1], sys.argv[2]
calls = [0]
_forward = zoo_gc.UnslothCheckpointFunction.forward

def _counted(ctx, *args):
    calls[0] += 1
    return _forward(ctx, *args)

zoo_gc.UnslothCheckpointFunction.forward = staticmethod(_counted)
model, tok = FastModel.from_pretrained(repo, max_seq_length = 512, dtype = torch.bfloat16, load_in_4bit = False)
text = model.config.get_text_config()
text.router_aux_loss_coef = 0.9
text.output_router_logits = mode == "config_on"
model = FastModel.get_peft_model(
    model, r = 8, lora_alpha = 16, random_state = 0,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing = "unsloth" if mode not in ("plain", "late_enable") else False,
)
if mode == "late_enable":
    # Checkpointing off at load, turned on later by a custom loop.
    model.gradient_checkpointing_enable()
for module in model.modules():
    if hasattr(module, "router_aux_loss_coef"):
        module.router_aux_loss_coef = 0.9
generator = torch.Generator().manual_seed(1)
with torch.no_grad():
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.copy_((torch.randn(p.shape, generator = generator) * 0.02).to(p.dtype))
model.train()
ids = torch.randint(10, 1000, (2, 48), generator = torch.Generator().manual_seed(2)).cuda()
kwargs = {} if mode == "off" else {"output_router_logits": True}
if mode == "compiled":
    # A custom loop compiling the whole model before the first forward that asks for router logits.
    model = torch.compile(model)
if mode == "off_then_wrapped":
    # A step without router logits first, then wrappers like routing replay's and block swap's around each
    # layer's (still reentrant) checkpoint, then the forward that asks for router logits.
    model(input_ids = ids, labels = ids).loss.backward()
    model.zero_grad(set_to_none = True)
    assert calls[0] > 0, calls
    calls[0] = 0

    class Replay:
        def __init__(self, checkpoint):
            self._unsloth_replay_checkpoint = checkpoint

        def __call__(self, function, *args, **kw):
            return self._unsloth_replay_checkpoint(function, *args, **kw)

    def swap(inner):
        def run_in_checkpoint(function, *args, **kw):
            return inner(function, *args, **kw)
        run_in_checkpoint._unsloth_block_swap = object()
        run_in_checkpoint._unsloth_block_swap_wrapper = run_in_checkpoint
        run_in_checkpoint.__wrapped__ = inner
        return run_in_checkpoint

    for module in model.modules():
        func = module.__dict__.get("_gradient_checkpointing_func")
        if func is not None and getattr(module, "gradient_checkpointing", False):
            module._gradient_checkpointing_func = swap(Replay(func))
out = model(input_ids = ids, labels = ids, **kwargs)
out.loss.backward()
grads = {n: p.grad.float() for n, p in model.named_parameters() if "lora_" in n and p.grad is not None}
norm = float(torch.sqrt(sum(g.pow(2).sum() for g in grads.values())))
funcs = [
    m.__dict__["_gradient_checkpointing_func"] for m in model.modules()
    if m.__dict__.get("_gradient_checkpointing_func") is not None and getattr(m, "gradient_checkpointing", False)
]
def _innermost(f):
    for _ in range(8):
        f = getattr(f, "__wrapped__", None) or getattr(f, "_unsloth_replay_checkpoint", None) or f
        if isinstance(f, __import__("functools").partial) or hasattr(f, "_unsloth_original"):
            break
    return getattr(f, "func", f)
non_reentrant = [hasattr(_innermost(f), "_unsloth_original") for f in funcs]
aux = getattr(out, "aux_loss", None)
print("@@@" + json.dumps({
    "calls": calls[0], "loss": float(out.loss), "aux": None if aux is None else float(aux), "norm": norm,
    "n_funcs": len(funcs), "non_reentrant": sum(non_reentrant),
}))
"""


def _run(mode):
    env = dict(os.environ, UNSLOTH_COMPILE_DISABLE = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0"))
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, REPO, mode],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("@@@")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][3:])


def test_coef_alone_keeps_unsloth_reentrant_checkpointing():
    off = _run("off")
    assert off["aux"] is None, off
    assert off["calls"] > 0, off
    assert off["n_funcs"] > 0 and off["non_reentrant"] == 0, off


def test_router_logits_kwarg_switches_and_keeps_the_aux_gradient():
    plain = _run("plain")
    kwarg = _run("kwarg")
    config_on = _run("config_on")
    wrapped = _run("off_then_wrapped")
    late = _run("late_enable")
    compiled = _run("compiled")
    assert plain["calls"] == 0 and plain["aux"] is not None, plain
    for got in (kwarg, config_on, wrapped, late, compiled):
        assert got["calls"] == 0, got
        assert got["n_funcs"] > 0 and got["non_reentrant"] == got["n_funcs"], got
        if got is compiled:  # compiled kernels round differently from eager
            assert abs(got["aux"] - plain["aux"]) / plain["aux"] < 1e-4, (got, plain)
        else:
            assert got["aux"] == plain["aux"], (got, plain)
        assert abs(got["norm"] - plain["norm"]) / plain["norm"] < 2e-2, (got, plain)
