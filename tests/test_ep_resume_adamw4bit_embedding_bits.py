# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel rank state of a Trainer AdamW4bit resumes across embedding_bits 32 <-> 4 / 8: 32-bit moves the
embedding-sized weights into their own groups, so the positional rank state is re-grouped by parameter first (the
1-GPU loader's _remap_embedding_bits), instead of torch refusing the changed group sizes."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402,F401  (the unsloth package stub: no GPU / triton import)
from unsloth_models_loader import load_models_module  # noqa: E402

epn = load_models_module("ep_native")
EMB = 96 * 32


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(96, 32)
        self.experts = torch.nn.Parameter(torch.randn(2, 32, 64) * 0.02)
        self.proj = torch.nn.Linear(32, 32)
        self.norm = torch.nn.LayerNorm(32)
        self.lm_head = torch.nn.Linear(32, 96, bias = False)


class _Trainer:
    def __init__(self, model):
        self.model = model

    def get_decay_parameter_names(self, model):
        return [n for n, _ in model.named_parameters() if "bias" not in n and "norm" not in n]


def _build(bits):
    from unsloth.optimizers.adamw_4bit import AdamW4bitFromTrainer

    model = _Model()
    trainer = _Trainer(model)
    decay = set(trainer.get_decay_parameter_names(model))
    groups = [
        {"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n not in decay], "weight_decay": 0.0},
    ]
    opt = AdamW4bitFromTrainer(groups, lr = 1e-3, embedding_bits = bits, embedding_numels = (EMB,))
    return model, trainer, opt


def _moments(opt, p):
    from unsloth.optimizers.adamw_4bit import _dequantize_4bit, _dequantize_8bit, _table

    st = opt.state[p]
    if "m_codes" in st:
        return _dequantize_4bit(dict(st), p.numel(), _table(), 1e-8)
    if "state1" in st:
        return (
            _dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float()),
            _dequantize_8bit(st["state2"], st["absmax2"], st["qmap2"].float()),
        )
    return st["exp_avg"].reshape(-1).float(), st["exp_avg_sq"].reshape(-1).float()


@pytest.mark.parametrize("saved_bits,bits", [(4, 32), (32, 4), (8, 32), (32, 8)])
def test_ep_rank_state_resumes_across_embedding_bits(saved_bits, bits):
    model, _, opt = _build(saved_bits)
    for seed in (1, 2):
        g = torch.Generator().manual_seed(seed)
        for p in model.parameters():
            p.grad = torch.randn(p.shape, generator = g)
        opt.step()
    saved = opt.state_dict()
    names = {id(p): n for n, p in model.named_parameters()}
    written = {names[id(p)]: _moments(opt, p) for g in opt.param_groups for p in g["params"]}

    model2, trainer2, opt2 = _build(bits)
    assert [len(g["params"]) for g in opt2.param_groups] != [
        len(g["params"]) for g in saved["param_groups"]
    ]
    # the expert parallel Trainer hook passes its Trainer (an older loader without it refused the groups)
    import inspect

    extra = (
        {"trainer": trainer2}
        if "trainer" in inspect.signature(epn._load_rank_optimizer).parameters
        else {}
    )
    epn._load_rank_optimizer(model2, opt2, "unused", {"optimizer": saved}, **extra)
    for n, p in model2.named_parameters():
        m, v = _moments(opt2, p)
        sm, sv = written[n]
        if p.numel() != EMB or 32 in (saved_bits, bits):
            # float32 <-> 4 / 8-bit embedding: decoded exactly when going to float32, requantized otherwise
            tol = 0 if (p.numel() != EMB or bits == 32) else 0.2
            assert (m - sm).norm() <= tol * sm.norm(), n
            assert (v - sv).norm() <= tol * sv.norm() + 1e-30, n
        assert int(opt2.state[p]["step"]) == 2
    # hyperparameters follow each weight's own saved group (decay vs no decay)
    name_of = {id(p): n for n, p in model2.named_parameters()}
    for g in opt2.param_groups:
        no_decay = {("bias" in name_of[id(p)] or "norm" in name_of[id(p)]) for p in g["params"]}
        assert no_decay == {g["weight_decay"] == 0.0}
    # and the next update runs
    for p in model2.parameters():
        p.grad = torch.ones_like(p)
    opt2.step()
    assert all(torch.isfinite(p).all() for p in model2.parameters())
