# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import copy
import pickle

import torch
import torch.nn as nn
import torch.nn.utils.parametrize

from unsloth.models import remote_moe_shims as rms


class _TinyExpert(nn.Module):
    def __init__(
        self,
        d: int = 16,
        h: int = 16,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias = False, dtype = torch.bfloat16)
        self.up_proj = nn.Linear(d, h, bias = False, dtype = torch.bfloat16)
        self.down_proj = nn.Linear(h, d, bias = False, dtype = torch.bfloat16)
        self.act_fn = nn.SiLU()


class _TinyMoE(nn.Module):
    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.experts = nn.ModuleList([_TinyExpert() for _ in range(num_experts)])


def test_grouped_experts_invalidates_when_non_first_expert_rebound(monkeypatch):
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    first_stacked = rms._grouped_experts(block)
    assert first_stacked is not None

    new_weight = nn.Parameter(block.experts[1].down_proj.weight.detach() * 5.0)
    block.experts[1].down_proj.weight = new_weight

    rebound_stacked = rms._grouped_experts(block)
    assert rebound_stacked is not None
    assert rebound_stacked is not first_stacked
    assert block.experts[1].down_proj.weight.data_ptr() == rebound_stacked[2][1].data_ptr()
    assert torch.equal(rebound_stacked[2][1], new_weight.detach())


def test_grouped_experts_invalidates_when_non_first_expert_wrapped(monkeypatch):
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    first_stacked = rms._grouped_experts(block)
    assert first_stacked is not None

    block.experts[2].gate_proj = nn.Sequential(block.experts[2].gate_proj)

    assert rms._grouped_experts(block) is None


def test_grouped_experts_invalidates_when_non_first_expert_data_rebound(monkeypatch):
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    first_stacked = rms._grouped_experts(block)
    assert rms._grouped_experts(block) is first_stacked

    weight = block.experts[1].up_proj.weight
    new_data = weight.detach() * 5.0
    weight.data = new_data
    assert block.experts[1].up_proj.weight is weight

    rebound_stacked = rms._grouped_experts(block)
    assert rebound_stacked is not first_stacked
    assert torch.equal(rebound_stacked[1][1], new_data)
    assert rms._grouped_experts(block) is rebound_stacked


def test_grouped_experts_invalidates_when_an_expert_or_the_list_is_replaced(monkeypatch):
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    stacked = rms._grouped_experts(block)
    block.experts[3] = _TinyExpert()
    replaced = rms._grouped_experts(block)
    assert replaced is not stacked
    assert torch.equal(replaced[0][3], block.experts[3].gate_proj.weight)

    block.experts.append(_TinyExpert())
    assert rms._grouped_experts(block)[0].shape[0] == 5

    block.experts = nn.ModuleList([_TinyExpert() for _ in range(5)])
    assert torch.equal(rms._grouped_experts(block)[2][4], block.experts[4].down_proj.weight)


def test_grouped_experts_of_a_copied_block_are_its_own(monkeypatch):
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    stacked = rms._grouped_experts(block)
    copied = copy.deepcopy(block)
    copied_stacked = rms._grouped_experts(copied)
    assert copied_stacked[0][2].data_ptr() == copied.experts[2].gate_proj.weight.data_ptr()
    assert copied_stacked[0].data_ptr() != stacked[0].data_ptr()
    assert rms._grouped_experts(block) is stacked


def test_grouped_experts_invalidates_when_a_linear_changes_class_in_place(monkeypatch):
    # float8_training converts an nn.Linear by assigning __class__: same module, same weight, other forward.
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    class _OtherLinear(nn.Linear):
        pass

    block = _TinyMoE(num_experts = 4)
    assert rms._grouped_experts(block) is not None
    block.experts[2].up_proj.__class__ = _OtherLinear
    assert rms._grouped_experts(block) is None


def test_grouped_experts_invalidates_when_a_weight_is_parametrized(monkeypatch):
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    assert rms._grouped_experts(block) is not None
    nn.utils.parametrize.register_parametrization(
        block.experts[1].gate_proj, "weight", nn.Identity()
    )
    assert rms._grouped_experts(block) is None


def test_experts_sharing_a_weight_keep_the_loop(monkeypatch):
    # One Parameter cannot alias two slices of the stack, so an in-place update would miss one.
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    block.experts[1].gate_proj.weight = block.experts[0].gate_proj.weight
    assert rms._grouped_experts(block) is None


def test_data_parallel_replicas_keep_the_loop(monkeypatch):
    # nn.DataParallel replicas hold `weight` as a plain attribute, not in _parameters.
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    stacked = rms._grouped_experts(block)
    replica = block._replicate_for_data_parallel()
    replica.experts = block.experts._replicate_for_data_parallel()
    for index, expert in enumerate(block.experts):
        copied = expert._replicate_for_data_parallel()
        for name, linear in expert.named_children():
            child = linear._replicate_for_data_parallel()
            if isinstance(linear, nn.Linear):
                child._parameters["bias"] = None
                child.weight = linear.weight.detach().clone()
            copied._modules[name] = child
        replica.experts._modules[str(index)] = copied
    assert rms._grouped_experts(replica) is None
    assert rms._grouped_experts(block) is stacked


def test_a_plain_tuple_stack_from_an_older_pickle_is_rebuilt(monkeypatch):
    # Builds before the snapshot cached a plain tuple, which torch.save(model) keeps.
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    block.__dict__["_unsloth_grouped_experts"] = tuple(rms._grouped_experts(block))
    rms.prepare_remote_moe_for_inference(block)
    assert "_unsloth_grouped_experts" not in block.__dict__

    block.__dict__["_unsloth_grouped_experts"] = tuple(rms._grouped_experts(block))
    assert rms._grouped_experts(block).snapshot is not None


def test_a_pickled_stack_does_not_name_a_class_older_builds_lack(monkeypatch):
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    stacked = rms._grouped_experts(_TinyMoE(num_experts = 4))
    assert b"_ExpertStack" not in pickle.dumps(stacked)
    assert type(pickle.loads(pickle.dumps(stacked))) is tuple


def test_a_wrapped_or_scripted_expert_keeps_the_loop(monkeypatch):
    # torch.compile(expert) and PEFT's modules_to_save forward `gate_proj` without owning it.
    monkeypatch.setattr(rms, "_grouped_mm_for", lambda weights: "grouped_mm")

    block = _TinyMoE(num_experts = 4)
    block.experts[1] = torch.compile(block.experts[1])
    assert type(block.experts[1].gate_proj) is nn.Linear
    assert rms._grouped_experts(block) is None

    # A ScriptModule's _modules is not a dict. torch 2.16 has none (Unsloth restores only the decorator).
    if hasattr(torch.jit, "trace"):
        block = _TinyMoE(num_experts = 4)
        block.experts[1] = torch.jit.script(nn.Sequential(block.experts[1].gate_proj))
        assert rms._grouped_experts(block) is None
