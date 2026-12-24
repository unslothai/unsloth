# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A tensor parallel checkpoint written with Unsloth's AdamW4bit resumes into torch AdamW on the same layout.
AdamW4bit exports DTensor params as dense moments but keeps a plain param's packed 4-bit codes (a trainable
embedding next to LoRA): those must be decoded with the saved eps, or torch AdamW fails on the first step."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402


def _stepped_adamw4bit(eps):
    from unsloth.optimizers.adamw_4bit import AdamW4bit

    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(64, 128))  # 8192 elements: packed 4-bit state
    opt = AdamW4bit([p], lr = 1e-2, weight_decay = 0.01, eps = eps)
    for _ in range(3):
        p.grad = torch.randn_like(p)
        opt.step()
    assert "m_codes" in opt.state[p]
    return p, opt


@pytest.mark.parametrize("eps", [1e-8, 1e-5])
def test_adamw4bit_packed_state_resumes_into_torch_adamw(eps):
    from unsloth.optimizers.adamw_4bit import _dequantize_4bit, _table

    saved_param, saved_opt = _stepped_adamw4bit(eps)
    raw = {
        k: v.clone() if torch.is_tensor(v) else v for k, v in saved_opt.state[saved_param].items()
    }
    want_m, want_v = _dequantize_4bit(raw, saved_param.numel(), _table(), eps)
    saved = tpn._optimizer_local_state(saved_opt)
    assert "m_codes" in saved["state"][0]

    param = torch.nn.Parameter(saved_param.detach().clone())
    opt = torch.optim.AdamW([param], lr = 1e-2, weight_decay = 0.01, eps = eps)
    tpn._load_optimizer_local_state(opt, saved)
    state = opt.state[param]
    assert "m_codes" not in state
    assert torch.equal(state["exp_avg"], want_m.view_as(param))
    assert torch.equal(state["exp_avg_sq"], want_v.view_as(param))
    assert float(state["step"]) == 3.0
    assert "foreach" in opt.param_groups[0]

    # The first resumed update is torch AdamW's on the decoded moments.
    grad = torch.randn_like(param)
    ref = torch.nn.Parameter(param.detach().clone())
    ref_opt = torch.optim.AdamW([ref], lr = 1e-2, weight_decay = 0.01, eps = eps)
    ref_opt.state[ref] = {
        "step": torch.tensor(3.0),
        "exp_avg": want_m.view_as(ref).clone(),
        "exp_avg_sq": want_v.view_as(ref).clone(),
    }
    param.grad, ref.grad = grad.clone(), grad.clone()
    opt.step()
    ref_opt.step()
    assert torch.equal(param.detach(), ref.detach())
    assert torch.equal(opt.state[param]["exp_avg"], ref_opt.state[ref]["exp_avg"])


def test_adamw4bit_state_still_resumes_into_adamw4bit():
    from unsloth.optimizers.adamw_4bit import AdamW4bit

    saved_param, saved_opt = _stepped_adamw4bit(1e-8)
    saved = tpn._optimizer_local_state(saved_opt)
    param = torch.nn.Parameter(saved_param.detach().clone())
    opt = AdamW4bit([param], lr = 1e-2, weight_decay = 0.01)
    tpn._load_optimizer_local_state(opt, saved)
    for key, value in saved_opt.state[saved_param].items():
        if torch.is_tensor(value):
            assert torch.equal(opt.state[param][key], value), key


@pytest.mark.parametrize("cls", [torch.optim.Adam, torch.optim.AdamW])
def test_adamw4bit_packed_state_resumes_into_amsgrad(cls):
    from unsloth.optimizers.adamw_4bit import _dequantize_4bit, _table

    saved_param, saved_opt = _stepped_adamw4bit(1e-8)
    raw = {k: v.clone() for k, v in saved_opt.state[saved_param].items() if torch.is_tensor(v)}
    want_m, want_v = _dequantize_4bit(raw, saved_param.numel(), _table(), 1e-8)
    saved = tpn._optimizer_local_state(saved_opt)

    param = torch.nn.Parameter(saved_param.detach().clone())
    opt = cls([param], lr = 1e-2, amsgrad = True)
    tpn._load_optimizer_local_state(opt, saved)
    group = opt.param_groups[0]
    assert group["amsgrad"] is True
    assert torch.equal(opt.state[param]["max_exp_avg_sq"], want_v.view_as(param))

    # The restored group keeps the saved weight_decay (0.01, also for Adam).
    ref = torch.nn.Parameter(param.detach().clone())
    ref_opt = cls([ref], lr = 1e-2, amsgrad = True, weight_decay = group["weight_decay"])
    ref_opt.state[ref] = {
        "step": torch.tensor(3.0),
        "exp_avg": want_m.view_as(ref).clone(),
        "exp_avg_sq": want_v.view_as(ref).clone(),
        "max_exp_avg_sq": want_v.view_as(ref).clone(),
    }
    grad = torch.randn_like(param)
    param.grad, ref.grad = grad.clone(), grad.clone()
    opt.step()
    ref_opt.step()
    assert torch.equal(param.detach(), ref.detach())
