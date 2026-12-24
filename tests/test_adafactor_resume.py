# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A run with optim = "adafactor" resumes: its eps is a pair, which the reader of packed Adam moments took as a number.
The resumed run equals the unbroken one, also with bf16 weights, whose Adafactor state is float32."""

import types

import pytest
import torch
from transformers.optimization import Adafactor

from unsloth.models import portable_resume
from unsloth.optimizers import cpu_offload_step


def _model(dtype):
    torch.manual_seed(3)
    return torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Linear(5, 3)).to(dtype)


def _adafactor(model):
    return Adafactor(model.parameters(), lr = 1e-2, relative_step = False, scale_parameter = False)


def _steps(model, optimizer, seeds):
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        for p in model.parameters():
            p.grad = torch.randn(p.shape, generator = generator).to(p.dtype)
        optimizer.step()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adafactor_resumes_as_if_never_stopped(dtype, tmp_path):
    whole, first = _model(dtype), _model(dtype)
    whole_optimizer, first_optimizer = _adafactor(whole), _adafactor(first)
    _steps(whole, whole_optimizer, range(6))
    _steps(first, first_optimizer, range(3))
    torch.save(first_optimizer.state_dict(), tmp_path / "optimizer.pt")

    second = _model(dtype)
    second.load_state_dict(first.state_dict())
    optimizer = _adafactor(second)
    saved = torch.load(tmp_path / "optimizer.pt", weights_only = False)
    saved = dict(saved, state = cpu_offload_step.float_moments_of(optimizer, saved))
    optimizer.load_state_dict(saved)
    portable_resume._keep_adafactor_precision(optimizer, saved)
    assert optimizer.state[second[0].weight]["exp_avg_sq_row"].dtype == torch.float32
    _steps(second, optimizer, range(3, 6))
    for a, b in zip(whole.parameters(), second.parameters()):
        assert torch.equal(a, b)


def test_other_optimizers_are_left_alone():
    model = _model(torch.bfloat16)
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1, momentum = 0.9)
    _steps(model, optimizer, range(1))
    before = {p: dict(s) for p, s in optimizer.state.items()}
    portable_resume._keep_adafactor_precision(optimizer, optimizer.state_dict())
    assert all(optimizer.state[p][k] is v for p, s in before.items() for k, v in s.items())


@pytest.mark.parametrize(
    "group, eps",
    [
        ({"eps": 1e-6}, 1e-6),
        ({"eps": (1e-30, 1e-3)}, 1e-8),
        ({"eps": [None, 1e-3]}, 1e-8),
        ({"eps": None}, 1e-8),
        ({}, 1e-8),
    ],
)
def test_the_eps_of_packed_adam_moments(group, eps):
    assert cpu_offload_step._adam_eps(group) == eps
    p = torch.nn.Parameter(torch.zeros(1))
    optimizer = types.SimpleNamespace(param_groups = [{"params": [p], **group}])
    assert cpu_offload_step._optimizer_eps(optimizer, p) == eps
