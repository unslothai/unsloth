# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Schedule-free optimizers step in chunks: group bookkeeping (k, weight_sum, lr_max) advances once per step."""

import importlib.util
import os

import pytest
import torch

try:
    import schedulefree
except ImportError:
    schedulefree = None

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_schedulefree", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ScheduleFreeLike(torch.optim.Optimizer):
    """Stand-in for when schedulefree is not installed: per-call group bookkeeping drives the update."""

    def __init__(self, params, lr):
        super().__init__(params, dict(lr = lr, k = 0, weight_sum = 0.0, train_mode = True))

    def train(self):
        pass

    def eval(self):
        pass

    @torch.no_grad()
    def step(self, closure = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            k = group["k"]
            weight_sum = group["weight_sum"] = group["weight_sum"] + (k + 1)
            ckp1 = (k + 1) / weight_sum
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "z" not in state:
                    state["z"] = p.clone()
                p.lerp_(state["z"], ckp1)
                p.add_(p.grad, alpha = -group["lr"])
                state["z"].sub_(p.grad, alpha = group["lr"])
            group["k"] = k + 1
        return loss


_ScheduleFreeLike.__module__ = "schedulefree.sgd_schedulefree"

_FACTORIES = {"stand_in": lambda p: _ScheduleFreeLike(p, lr = 1e-2)}
if schedulefree is not None:
    _FACTORIES.update(
        adamw = lambda p: schedulefree.AdamWScheduleFree(
            p, lr = 1e-2, warmup_steps = 2, weight_decay = 0.01
        ),
        adamw_loop = lambda p: schedulefree.AdamWScheduleFree(
            p, lr = 1e-2, warmup_steps = 2, foreach = False
        ),
        radam = lambda p: schedulefree.RAdamScheduleFree(p, lr = 1e-2),
        sgd = lambda p: schedulefree.SGDScheduleFree(p, lr = 1e-2, warmup_steps = 2),
    )


def _params():
    g = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter(torch.randn(32, 16, generator = g)) for _ in range(4)]


def _grads(step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(32, 16, generator = g) for _ in range(4)]


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_chunked_schedule_free_matches_the_unchunked_step(name):
    module = _module()
    base_params, head_params = _params(), _params()
    base, head = _FACTORIES[name](base_params), _FACTORIES[name](head_params)
    assert module._chunk_safe(head)
    offloader = module._StateOffloader(head, chunk_bytes = 1)
    head.register_step_pre_hook(offloader._pre_step)
    head.register_step_post_hook(offloader._post_step)
    calls = []
    unhooked = module._unhooked_step

    def counting(optimizer):
        step = unhooked(optimizer)

        def run(self, *args, **kwargs):
            calls.append(sum(p.grad is not None for g in self.param_groups for p in g["params"]))
            return step(self, *args, **kwargs)

        return run

    module._unhooked_step = counting
    for optimizer in (base, head):
        optimizer.train()
    for i in range(4):
        for params in (base_params, head_params):
            for p, g in zip(params, _grads(i)):
                p.grad = g.clone()
        base.step()
        head.step()
    # One parameter per call: chunked, never the whole state at once.
    assert calls == [1] * 16
    for a, b in zip(base_params, head_params):
        assert torch.equal(a, b)
    for ga, gb in zip(base.param_groups, head.param_groups):
        assert {k: v for k, v in ga.items() if k != "params"} == {
            k: v for k, v in gb.items() if k != "params"
        }
    assert head.param_groups[0]["k"] == 4
    for p, q in zip(base_params, head_params):
        for key, value in base.state[p].items():
            assert torch.equal(value, head.state[q][key]), key
    # eval() / train() read z from wherever it is.
    base.eval()
    head.eval()
    for a, b in zip(base_params, head_params):
        assert torch.equal(a, b)


@pytest.mark.skipif(schedulefree is None, reason = "schedulefree not installed")
def test_closure_variant_is_not_replayed():
    module = _module()
    optimizer = schedulefree.AdamWScheduleFreeClosure(_params(), lr = 1e-2)
    assert not module._group_replay_step(optimizer)
