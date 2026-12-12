# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AdamW4bit restored from a packed (4-bit / 8-bit) state dict owns its step counters: stepping it leaves the
source state dict alone, so two optimizers loaded from one dict apply the same updates (the float32 state path
already copied its step)."""

import importlib.util
import os

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _module():
    spec = importlib.util.spec_from_file_location(
        "_test_adamw_4bit_step_owned", os.path.join(_ROOT, "unsloth", "optimizers", "adamw_4bit.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("bits", [4, 8, 32])
def test_resumed_optimizers_own_step(bits):
    AdamW4bit = _module().AdamW4bit
    groups = lambda ps: ps if bits == 4 else [{"params": ps, "optim_bits": bits}]
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(32, 128))
    opt = AdamW4bit(groups([p]), lr = 1e-2)
    p.grad = torch.randn_like(p)
    opt.step()
    sd = opt.state_dict()
    branches = []
    for _ in range(2):
        q = torch.nn.Parameter(p.detach().clone())
        o = AdamW4bit(groups([q]), lr = 1e-2)
        o.load_state_dict(sd)
        branches.append((o, q))
    for _ in range(2):
        g = torch.randn_like(p)
        for o, q in branches:
            q.grad = g.clone()
            o.step()
    assert float(sd["state"][0]["step"]) == 1.0
    assert [float(o.state[q]["step"]) for o, q in branches] == [3.0, 3.0]
    torch.testing.assert_close(branches[0][1], branches[1][1], rtol = 0, atol = 0)
