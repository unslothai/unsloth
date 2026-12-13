# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An expert parallel rank checkpoint written with Unsloth's AdamW4bit (packed 4-bit local expert moments,
8-bit embedding state) resumes into torch AdamW: the moments are decoded with the saved eps, the live group
options are kept, and the first resumed step is torch AdamW's on the decoded moments."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402,F401  (the unsloth package stub: no GPU / triton import)
from unsloth_models_loader import load_models_module  # noqa: E402

epn = load_models_module("ep_native")


def _stepped(eps, embedding_bits):
    from unsloth.optimizers.adamw_4bit import AdamW4bit

    torch.manual_seed(0)
    experts = torch.nn.Parameter(torch.randn(2, 64, 128))  # packed 4-bit
    embed = torch.nn.Parameter(torch.randn(96, 128))
    small = torch.nn.Parameter(torch.randn(16))  # float32 state
    params = [experts, embed, small]
    opt = AdamW4bit(params, lr = 1e-2, weight_decay = 0.01, eps = eps)
    if embedding_bits == 8:
        opt._numels_8bit = (embed.numel(),)
    for _ in range(3):
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
    return params, opt


def _dense(opt, p, eps):
    from unsloth.models.fsdp2_bnb_optim import _dequantize
    from unsloth.optimizers.adamw_4bit import _dequantize_4bit, _table

    st = {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state[p].items()}
    if "m_codes" in st:
        m, v = _dequantize_4bit(st, p.numel(), _table(), eps)
    elif "state1" in st:
        m, v = (_dequantize(st, k, torch.device("cpu")) for k in ("state1", "state2"))
    else:
        m, v = st["exp_avg"], st["exp_avg_sq"]
    return m.reshape(p.shape), v.reshape(p.shape)


@pytest.mark.parametrize("eps,embedding_bits", [(1e-8, 4), (1e-5, 4), (1e-8, 8)])
def test_ep_adamw4bit_rank_state_resumes_into_torch_adamw(eps, embedding_bits):
    saved_params, saved_opt = _stepped(eps, embedding_bits)
    assert "m_codes" in saved_opt.state[saved_params[0]]
    if embedding_bits == 8:
        assert "state1" in saved_opt.state[saved_params[1]]
    want = [_dense(saved_opt, p, eps) for p in saved_params]
    payload = {"optimizer": saved_opt.state_dict()}

    params = [torch.nn.Parameter(p.detach().clone()) for p in saved_params]
    opt = torch.optim.AdamW(params, lr = 1e-2, weight_decay = 0.01, eps = eps)
    epn._load_rank_optimizer(None, opt, None, payload = payload)
    assert "foreach" in opt.param_groups[0] and "min_4bit_numel" not in opt.param_groups[0]

    refs = [torch.nn.Parameter(p.detach().clone()) for p in params]
    ref_opt = torch.optim.AdamW(refs, lr = 1e-2, weight_decay = 0.01, eps = eps)
    for p, r, (m, v) in zip(params, refs, want):
        st = opt.state[p]
        assert torch.equal(st["exp_avg"], m) and torch.equal(st["exp_avg_sq"], v)
        assert float(st["step"]) == 3.0
        ref_opt.state[r] = {
            "step": torch.tensor(3.0),
            "exp_avg": m.clone(),
            "exp_avg_sq": v.clone(),
        }
        p.grad = torch.randn_like(p)
        r.grad = p.grad.clone()
    opt.step()
    ref_opt.step()
    for p, r in zip(params, refs):
        assert torch.equal(p.detach(), r.detach())
        assert torch.equal(opt.state[p]["exp_avg_sq"], ref_opt.state[r]["exp_avg_sq"])


def test_ep_adamw4bit_rank_state_still_resumes_into_adamw4bit():
    from unsloth.optimizers.adamw_4bit import AdamW4bit

    saved_params, saved_opt = _stepped(1e-8, 4)
    payload = {"optimizer": saved_opt.state_dict()}
    params = [torch.nn.Parameter(p.detach().clone()) for p in saved_params]
    opt = AdamW4bit(params, lr = 1e-2, weight_decay = 0.01)
    epn._load_rank_optimizer(None, opt, None, payload = payload)
    for p, q in zip(saved_params, params):
        for key, value in saved_opt.state[p].items():
            if torch.is_tensor(value):
                assert torch.equal(opt.state[q][key], value), key


def test_ep_adamw4bit_rank_state_left_to_the_cpu_optimizer_step_loader():
    saved_params, saved_opt = _stepped(1e-8, 4)
    payload = {"optimizer": saved_opt.state_dict()}
    params = [torch.nn.Parameter(p.detach().clone()) for p in saved_params]
    opt = torch.optim.AdamW(params, lr = 1e-2, weight_decay = 0.01)
    seen = []
    opt._unsloth_cpu_optimizer_step = type("Step", (), {"engine": object()})()
    opt.load_state_dict = seen.append
    epn._load_rank_optimizer(None, opt, None, payload = payload)
    assert seen == [payload["optimizer"]]
