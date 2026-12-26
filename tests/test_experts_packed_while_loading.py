# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _onthefly_fp4_case as case
from unsloth.models import onthefly_quant as oq
from unsloth.models import packed_expert_loader as pel

pe = pytest.importorskip("unsloth_zoo.packed_experts")
FP8 = {"quant_method": "torchao", "quant_type": {"default": {"_type": "Float8WeightOnlyConfig"}}}


@pytest.fixture(scope = "module")
def tiny_moe(tmp_path_factory):
    return case.build(str(tmp_path_factory.mktemp("moe")), moe = True)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(oq, "_QUANT_DEVICES", ("cuda", "xpu", "cpu"))
    monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", "fp8_block")
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)


def _load(path):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16)
    experts = [m for m in model.modules() if m._parameters.get("gate_up_proj") is not None]
    if not experts:
        pytest.skip("this Transformers keeps one Linear per expert")
    return model, experts


def test_the_loaded_model_is_the_one_packed_afterwards(env, tiny_moe, monkeypatch, capsys):
    after, want = _load(tiny_moe)
    assert pel.quantize_moe_experts_if_requested(after) == 4
    capsys.readouterr()
    seen, pack, models = [], pe.quantize_moe_expert_stacks, []
    prepare = oq._mark_experts
    monkeypatch.setattr(oq, "_mark_experts", lambda m, *a: models.append(m) or prepare(m, *a))

    def packing(experts, *args, **kwargs):
        dense = [
            p for p in models[0].parameters() if type(p) is torch.nn.Parameter and p.dim() == 3
        ]
        seen.append(sum(p.device.type != "meta" for p in dense))
        return pack(experts, *args, **kwargs)

    monkeypatch.setattr(pe, "quantize_moe_expert_stacks", packing)
    with oq.experts_packed_while_loading():
        model, got = _load(tiny_moe)
        assert seen == [2, 2]
        assert pel.quantize_moe_experts_if_requested(model) == 4
        assert pel.quantize_moe_experts_if_requested(model) == 0
    assert (
        capsys.readouterr().out.count("quantized 4 16-bit routed-expert stacks to FP8_BLOCK") == 1
    )
    for a, b in zip(got, want):
        assert type(a) is type(b) and set(a.__dict__) == set(b.__dict__)
        for name in ("gate_up_proj", "down_proj"):
            x, y = a._parameters[name], b._parameters[name]
            assert type(x) is type(y) is pe.Fp8BlockExpertParam
            assert torch.equal(x.data, y.data) and torch.equal(x.packed_scales, y.packed_scales)
    ids = torch.arange(3, 20)[None]
    assert torch.equal(model(ids).logits, after(ids).logits)


def test_outside_and_where_it_is_switched_off_the_experts_stay_16bit(env, tiny_moe, monkeypatch):
    def dense():
        return all(type(m.gate_up_proj) is torch.nn.Parameter for m in _load(tiny_moe)[1])

    assert dense()
    with oq.experts_packed_while_loading():
        with oq.no_expert_packing():
            assert dense()
        monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", "0")
        assert dense()
    with oq.experts_packed_while_loading(full_finetuning = True):
        monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", "fp8_block")
        assert dense()


@pytest.mark.parametrize(
    "setting, fp8, quant, reason, want",
    [
        ("", True, FP8, None, "fp8_block"),
        ("", "block", FP8, None, "fp8_block"),
        ("", True, FP8, "not measured here", None),
        ("", True, None, None, None),
        ("", False, FP8, None, None),
        ("0", True, FP8, None, None),
        ("nvfp4", True, FP8, None, "nvfp4"),
        ("nf4", False, None, None, None),
    ],
)
def test_the_format(monkeypatch, setting, fp8, quant, reason, want):
    model = torch.nn.Module()
    model.gate_up_proj = torch.nn.Parameter(torch.empty(2, 4, 4, device = "meta"))
    model.down_proj = torch.nn.Parameter(torch.empty(2, 4, 4, device = "meta"))
    model.config = types.SimpleNamespace(quantization_config = quant)
    monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", setting)
    monkeypatch.delenv("UNSLOTH_ENABLE_FULL_FINETUNING", raising = False)
    monkeypatch.setattr(pel, "_fp8_experts_keep_16bit_reason", lambda *args: reason)
    assert pel.experts_format_while_loading(model, fp8) == want
    assert pel.experts_format_while_loading(model, fp8, True) is None


def test_the_planner_counts_the_packed_size(env, tiny_moe):
    from transformers import AutoConfig, AutoModelForCausalLM

    with torch.device("meta"):
        empty = AutoModelForCausalLM.from_config(
            AutoConfig.from_pretrained(tiny_moe), dtype = torch.bfloat16
        )
    planned = copy.deepcopy(empty)
    with oq.experts_packed_while_loading():
        loaded, experts = _load(tiny_moe)
        peak = oq._apply_planned_sizes(planned, None, stacks_in_place = True, experts_fmt = "fp8_block")
    sizes = {name: p.nbytes for name, p in planned.named_parameters()}
    for name, p in loaded.named_parameters():
        packed = isinstance(p, pe.Fp8BlockExpertParam)
        assert sizes[name] == (p.nbytes + p.packed_scales.nbytes if packed else p.nbytes), name
    assert peak >= sum(p.nbytes for p in empty.parameters() if p.dim() == 3) // 2
