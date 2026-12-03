# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torch.optim.Muon / Adafactor report __module__ == "torch.optim": they must step in chunks too."""

import importlib.util
import os

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_torch_optim", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _factories():
    out = []
    if hasattr(torch.optim, "Muon"):
        out.append(("muon", lambda p: torch.optim.Muon(p, lr = 1e-2, weight_decay = 0.01)))
    if hasattr(torch.optim, "Adafactor"):
        out.append(("adafactor", lambda p: torch.optim.Adafactor(p, lr = 1e-2)))
        out.append(("adafactor_foreach", lambda p: torch.optim.Adafactor(p, lr = 1e-2, foreach = True)))
    return out


def _params():
    g = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter(torch.randn(32, 16, generator = g)) for _ in range(4)]


def _grads(step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(32, 16, generator = g) for _ in range(4)]


@pytest.mark.parametrize(
    "name, factory",
    _factories() or [pytest.param("none", None, marks = pytest.mark.skip(reason = "torch too old"))],
)
def test_torch_optim_module_classes_step_in_chunks(name, factory):
    module = _module()
    base_params, head_params = _params(), _params()
    base = factory(base_params)
    head = factory(head_params)
    assert module._chunk_safe(head)
    # One parameter's state per chunk: four chunks per step.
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
    for i in range(3):
        for params in (base_params, head_params):
            for p, g in zip(params, _grads(i)):
                p.grad = g.clone()
        base.step()
        head.step()
    # Chunked: one call per parameter per step, never the whole state at once.
    assert calls == [1] * 12
    for a, b in zip(base_params, head_params):
        assert torch.equal(a, b)
    for p, q in zip(base_params, head_params):
        for key, value in base.state[p].items():
            other = head.state[q][key]
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, other.to(value.device)), key
