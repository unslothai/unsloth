# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402,F401  (side effect: unsloth stub)
from unsloth_models_loader import load_models_module  # noqa: E402

bnb = pytest.importorskip("bitsandbytes")
epn = load_models_module("ep_native")
EMB = 160 * 32
EPS = 1e-6  # not the default: the 4-bit first moment decodes with the saved eps


def _bnb_cpu_optim():
    try:
        w = torch.nn.Parameter(torch.zeros(8))
        w.grad = torch.ones(8)
        bnb.optim.AdamW([w], lr = 1e-3, optim_bits = 8).step()
        return True
    except Exception:
        return False


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(160, 32)
        self.experts = torch.nn.Parameter(torch.randn(2, 32, 64) * 0.02)
        self.proj = torch.nn.Linear(32, 32)
        self.norm = torch.nn.LayerNorm(32)
        self.lm_head = torch.nn.Linear(32, 160, bias = False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


class _Trainer:
    def __init__(self, model):
        self.model = model

    def get_decay_parameter_names(self, model):
        return [n for n, _ in model.named_parameters() if "bias" not in n and "norm" not in n]


def _groups(model):
    decay = set(_Trainer(model).get_decay_parameter_names(model))
    return [
        {"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n not in decay], "weight_decay": 0.0},
    ]


def _source(bits):
    from unsloth.optimizers.adamw_4bit import AdamW4bitFromTrainer, embedding_numels

    model = _Model()
    opt = AdamW4bitFromTrainer(
        _groups(model),
        lr = 1e-3,
        eps = EPS,
        embedding_bits = bits,
        embedding_numels = embedding_numels(model),
    )
    for seed in (1, 2):
        g = torch.Generator().manual_seed(seed)
        for p in model.parameters():
            p.grad = torch.randn(p.shape, generator = g)
        opt.step()
    return model, opt


def _decoded(opt, p):
    from unsloth.optimizers.adamw_4bit import _dequantize_4bit, _dequantize_8bit, _table

    st = opt.state[p]
    if "m_codes" in st:
        m, v = _dequantize_4bit(dict(st), p.numel(), _table(), EPS)
    elif "state1" in st:
        m = _dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float())
        v = _dequantize_8bit(st["state2"], st["absmax2"], st["qmap2"].float())
    else:
        m, v = st["exp_avg"], st["exp_avg_sq"]
    return m.reshape(p.shape).float(), v.reshape(p.shape).float()


def _receiver(kind):
    model = _Model()
    if kind == "bnb":
        bnb.optim.GlobalOptimManager.get_instance().initialize()
        opt = bnb.optim.AdamW(_groups(model), lr = 1e-3, eps = EPS, optim_bits = 8)
    else:
        opt = torch.optim.AdamW(_groups(model), lr = 1e-3, eps = EPS)
    return model, opt


def _check_groups(model, opt):
    name_of = {id(p): n for n, p in model.named_parameters()}
    assert len(opt.param_groups) == 2
    for g in opt.param_groups:
        no_decay = {"bias" in name_of[id(p)] or "norm" in name_of[id(p)] for p in g["params"]}
        assert no_decay == {g["weight_decay"] == 0.0}
        assert g["lr"] == 1e-3 and g["eps"] == EPS


@pytest.mark.skipif(not _bnb_cpu_optim(), reason = "bitsandbytes without CPU optimizers")
@pytest.mark.parametrize("bits", [4, 8, 32])
def test_ep_adamw4bit_rank_state_resumes_into_bnb_adamw_8bit(bits):
    from unsloth.models.fsdp2_bnb_optim import _dequantize

    src_model, src_opt = _source(bits)
    saved = src_opt.state_dict()
    assert any("m_codes" in s for s in saved["state"].values())
    written = {n: _decoded(src_opt, p) for n, p in src_model.named_parameters()}

    model, opt = _receiver("bnb")
    epn._load_rank_optimizer(model, opt, ".", {"optimizer": saved}, trainer = _Trainer(model))
    _check_groups(model, opt)
    quantized = 0
    for n, p in model.named_parameters():
        st = opt.state[p]
        assert int(st["step"]) == 2, n
        m, v = written[n]
        if st["state1"].dtype == torch.uint8:
            quantized += 1
            got = [
                _dequantize(st, k, torch.device("cpu")).reshape(p.shape)
                for k in ("state1", "state2")
            ]
            for want, have in zip((m, v), got):
                assert (have - want).norm() <= 0.025 * want.norm(), n
        else:
            assert torch.equal(st["state1"].reshape(p.shape), m), n
            assert torch.equal(st["state2"].reshape(p.shape), v), n
    assert quantized >= 3
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(int(opt.state[p]["step"]) == 3 for p in model.parameters())


@pytest.mark.parametrize("bits", [4, 8, 32])
def test_ep_adamw4bit_rank_state_resumes_into_torch_adamw_across_groups(bits):
    src_model, src_opt = _source(bits)
    saved = src_opt.state_dict()
    if bits == 32:
        assert len(saved["param_groups"]) != 2
    written = {n: _decoded(src_opt, p) for n, p in src_model.named_parameters()}

    model, opt = _receiver("torch")
    epn._load_rank_optimizer(model, opt, ".", {"optimizer": saved}, trainer = _Trainer(model))
    _check_groups(model, opt)
    ref_model, ref_opt = _receiver("torch")
    refs = dict(ref_model.named_parameters())
    for n, p in model.named_parameters():
        st = opt.state[p]
        m, v = written[n]
        assert float(st["step"]) == 2.0, n
        assert torch.equal(st["exp_avg"], m) and torch.equal(st["exp_avg_sq"], v), n
        ref_opt.state[refs[n]] = {
            "step": torch.tensor(2.0),
            "exp_avg": m.clone(),
            "exp_avg_sq": v.clone(),
        }
        p.grad = torch.randn_like(p)
        refs[n].grad = p.grad.clone()
    opt.step()
    ref_opt.step()
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), refs[n].detach()), n


def _source_unpacked(bits):
    # min_4bit_numel above every weight: AdamW4bit's layout without one packed slot
    from unsloth.optimizers.adamw_4bit import AdamW4bitFromTrainer, embedding_numels

    model = _Model()
    opt = AdamW4bitFromTrainer(
        _groups(model),
        lr = 1e-3,
        eps = EPS,
        embedding_bits = bits,
        embedding_numels = embedding_numels(model),
        min_4bit_numel = 1 << 20,
    )
    g = torch.Generator().manual_seed(1)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator = g)
    opt.step()
    return model, opt


@pytest.mark.parametrize("kind", ["bnb", "torch"])
@pytest.mark.parametrize("bits", [8, 32])
def test_ep_adamw4bit_without_packed_slots_resumes(kind, bits):
    if kind == "bnb" and not _bnb_cpu_optim():
        pytest.skip(reason = "bitsandbytes without CPU optimizers")
    src_model, src_opt = _source_unpacked(bits)
    saved = src_opt.state_dict()
    assert not any("m_codes" in s for s in saved["state"].values())
    written = {n: _decoded(src_opt, p) for n, p in src_model.named_parameters()}

    model, opt = _receiver(kind)
    epn._load_rank_optimizer(model, opt, ".", {"optimizer": saved}, trainer = _Trainer(model))
    _check_groups(model, opt)
    for n, p in model.named_parameters():
        st = opt.state[p]
        if kind == "torch":
            m, v = written[n]
            assert torch.equal(st["exp_avg"], m) and torch.equal(st["exp_avg_sq"], v), n
        else:
            assert "state1" in st and "state2" in st, n
        p.grad = torch.randn_like(p)
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("bits", [8, 32])
def test_ep_adamw4bit_resume_keeps_torch_amsgrad(bits):
    src_model, src_opt = _source(bits)
    saved = src_opt.state_dict()
    written = {n: _decoded(src_opt, p) for n, p in src_model.named_parameters()}

    model = _Model()
    opt = torch.optim.AdamW(_groups(model), lr = 1e-3, eps = EPS, amsgrad = True, foreach = False)
    epn._load_rank_optimizer(model, opt, ".", {"optimizer": saved}, trainer = _Trainer(model))
    _check_groups(model, opt)
    assert all(g["amsgrad"] is True and g["foreach"] is False for g in opt.param_groups)
    for n, p in model.named_parameters():
        assert torch.equal(opt.state[p]["max_exp_avg_sq"], written[n][1]), n
        p.grad = torch.randn_like(p)
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.skipif(not _bnb_cpu_optim(), reason = "bitsandbytes without CPU optimizers")
def test_bnb_mixed_precision_checkpoint_is_not_taken_for_adamw4bit():
    from unsloth.models.portable_resume import _prepare_packed_adam, _written_by_adamw_4bit

    model = _Model()
    groups = _groups(model)
    groups[1]["optim_bits"] = 32  # a group key bitsandbytes keeps in its state dict
    bnb.optim.GlobalOptimManager.get_instance().initialize()
    opt = bnb.optim.AdamW(groups, lr = 1e-3, eps = EPS, optim_bits = 8)
    bnb.optim.GlobalOptimManager.get_instance().override_config(model.norm.weight, "optim_bits", 32)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    saved = opt.state_dict()
    assert saved["state"]
    assert not _written_by_adamw_4bit(saved)
    assert _prepare_packed_adam(_Trainer(model), opt, saved) is saved
