# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""UNSLOTH_ASYNC_CHECKPOINT host snapshot of torchao low-bit optimizer state.

The snapshot must keep OptimState4bit / OptimState8bit as quantized subclasses: a dense copy
writes a 3-7x larger optimizer.pt, overspends the RAM budget by the same factor and resumes
the optimizer with plain fp32 moments.
"""

import importlib.util
import io
import sys
from pathlib import Path

import pytest
import torch

torchao_optim = pytest.importorskip("torchao.optim")


def _module():
    name = "_test_async_checkpoint_subclass"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "unsloth/models/_async_checkpoint.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _trained(optim_cls, steps = 2):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(256, 256))
    opt = optim_cls([p], lr = 1e-2)
    for _ in range(steps):
        p.grad = torch.randn_like(p)
        opt.step()
    return p, opt


def _saved(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


@pytest.mark.parametrize("name", ["AdamW4bit", "AdamW8bit"])
def test_snapshot_keeps_low_bit_optimizer_state(name):
    A = _module()
    optim_cls = getattr(torchao_optim, name)
    p, opt = _trained(optim_cls)
    sd = opt.state_dict()
    live = sd["state"][0]["exp_avg"]
    snap, nbytes = A._snapshot(sd)
    copied = snap["state"][0]["exp_avg"]
    assert type(copied) is type(live)
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(snap["state"][0][key].dequantize(), sd["state"][0][key].dequantize())
    # Same bytes on disk as the synchronous save, and the budget counts the packed size.
    sync_bytes = _saved(sd)
    assert len(_saved(snap)) == len(sync_bytes)
    assert nbytes == A._nbytes(sd)
    assert nbytes < p.numel() * 4  # two fp32 moments would be 8 B/param

    # The snapshot owns its storage: further training must not change it.
    before = copied.dequantize().clone()
    p.grad = torch.randn_like(p)
    opt.step()
    assert torch.equal(copied.dequantize(), before)


@pytest.mark.parametrize("name", ["AdamW4bit", "AdamW8bit"])
def test_resume_from_snapshot_matches_sync_save(name):
    A = _module()
    optim_cls = getattr(torchao_optim, name)
    _, opt = _trained(optim_cls)
    sd = opt.state_dict()
    sync = torch.load(io.BytesIO(_saved(sd)), weights_only = False)
    snap = torch.load(io.BytesIO(_saved(A._snapshot(sd)[0])), weights_only = False)

    results = []
    for state in (sync, snap):
        torch.manual_seed(1)
        q = torch.nn.Parameter(torch.randn(256, 256))
        resumed = optim_cls([q], lr = 1e-2)
        resumed.load_state_dict(state)
        assert type(resumed.state[q]["exp_avg"]) is type(sd["state"][0]["exp_avg"])
        q.grad = torch.ones_like(q)
        resumed.step()
        results.append(q.detach().clone())
    assert torch.equal(results[0], results[1])


def test_plain_tensors_unchanged():
    A = _module()
    t = torch.randn(4, 5)
    snap, nbytes = A._snapshot({"a": t, "b": [t]})
    assert type(snap["a"]) is torch.Tensor and torch.equal(snap["a"], t)
    assert snap["a"] is snap["b"][0]  # shared tensors stay shared
    assert snap["a"].data_ptr() != t.data_ptr()
    assert nbytes == t.numel() * 4
