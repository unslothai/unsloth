# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/optimizers/torchao_fast_8bit.py without a GPU: torchao's 8-bit state uses bitsandbytes' dynamic maps (the
maps Unsloth's Triton 8-bit Adam is verified against, when bitsandbytes is installed), the hook installs once, and CPU weights (and the kill switch)
keep torchao's own step bit for bit."""

import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao.optim")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fast = _load("_unsloth_torchao_fast_8bit", "unsloth/optimizers/torchao_fast_8bit.py")


def test_torchao_maps_are_bitsandbytes_dynamic_maps():
    from torchao.optim.subclass_8bit import get_qmap_signed, get_qmap_unsigned
    functional = pytest.importorskip("bitsandbytes.functional")
    for signed, ours in ((True, get_qmap_signed()), (False, get_qmap_unsigned())):
        ours = torch.tensor(ours, dtype = torch.float32)
        theirs = functional.create_dynamic_map(signed = signed).float().cpu()
        assert torch.equal(ours, theirs), signed
        assert bool((ours[1:] >= ours[:-1]).all())  # the kernel's binary search needs sorted codes


def _run(
    steps,
    hook,
    env = "1",
):
    from torchao.optim import AdamW8bit

    os.environ["UNSLOTH_TORCHAO_FAST_8BIT"] = env
    torch.manual_seed(0)
    big = torch.nn.Parameter(torch.randn(64, 256) * 0.02)
    small = torch.nn.Parameter(torch.ones(1024))
    opt = AdamW8bit([big, small], lr = 1e-3, weight_decay = 0.01)
    if hook:
        assert fast.fast_torchao_8bit_step(opt) is True
        assert fast.fast_torchao_8bit_step(opt) is False  # once
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        big.grad = torch.randn(big.shape, generator = g)
        small.grad = torch.randn(small.shape, generator = g)
        opt.step()
    return big.detach().clone(), small.detach().clone(), opt


@pytest.mark.parametrize("env", ["1", "0"])
def test_cpu_weights_and_kill_switch_keep_torchao_step(monkeypatch, env):
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    before = dict(fast.STATS)
    ref_big, ref_small, _ = _run(3, hook = False)
    big, small, opt = _run(3, hook = True, env = env)
    assert torch.equal(big, ref_big) and torch.equal(small, ref_small)
    assert fast.STATS["fast_steps"] == before["fast_steps"]
    assert fast.STATS["torchao_steps"] == before["torchao_steps"] + 3
    assert type(opt.state[opt.param_groups[0]["params"][0]]["exp_avg"]).__name__ == "OptimState8bit"


def test_only_torchao_8bit_adam_is_hooked():
    from torchao.optim import AdamW4bit

    p = torch.nn.Parameter(torch.zeros(4096))
    assert fast.fast_torchao_8bit_step(AdamW4bit([p])) is False
    assert fast.fast_torchao_8bit_step(torch.optim.AdamW([p])) is False
    assert fast.fast_torchao_8bit_step(None) is False
