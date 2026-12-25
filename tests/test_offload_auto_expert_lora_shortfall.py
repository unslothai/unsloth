# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers = 'auto' on an MoE model whose expert-stack LoRA fits no layer count plans for adapters on the
attention / dense linears only. The load says so, and get_peft_model turns the out-of-memory error an expert-stack
adapter then hits into that reason plus the way out."""

import ast
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from unsloth.models import _utils as utils_mod
from unsloth.models import loader_utils as lu

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NOTE = (
    "LoRA on every expert stack would need 8.31 GiB more, which no layer count frees on this card: planned for "
    "adapters on the attention / dense linears only. Adapters on the expert stacks as well will not fit at this "
    "sequence length."
)


def _plan(dense_only, layers = 0):
    basis = "LoRA rank 16 with adamw_8bit" + (" on the dense linears" if dense_only else "")
    notes = [
        "the reserve assumes LoRA rank 16 on the attention / dense linears, trained with adamw_8bit"
    ]
    if dense_only:
        notes.append(_NOTE)
    return SimpleNamespace(
        layers = layers,
        reserve_basis = basis,
        notes = notes,
        offload_embedding = True,
        device_plan = None,
        describe = lambda: f"block swap: the input embedding (0.95 GiB) stay in host RAM ({basis})",
    )


def test_the_note_is_read_only_from_a_dense_only_plan():
    assert lu.expert_lora_shortfall_note(_plan(True)) == _NOTE
    assert lu.expert_lora_shortfall_note(_plan(False)) is None
    assert lu.expert_lora_shortfall_note(SimpleNamespace()) is None


@pytest.fixture
def one_card(monkeypatch):
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(lu, "is_distributed", lambda: False)
    monkeypatch.setattr(utils_mod, "usable_cuda_bytes", lambda device: 10 * 2**30)


def _resolve(monkeypatch, plan):
    import unsloth_zoo.device_map_planner as planner
    monkeypatch.setattr(planner, "plan_block_swap", lambda *a, **k: plan)
    return lu.resolve_auto_block_swap(
        "sequential", "some/moe", max_seq_length = 512, offload_embedding = True
    )


def test_auto_reports_and_remembers_a_dense_only_plan(one_card, monkeypatch, capsys):
    _resolve(monkeypatch, _plan(True))
    assert lu.auto_plan_expert_lora_note() == _NOTE
    out = capsys.readouterr().out
    assert _NOTE.split(" Adapters on")[0] in out
    assert "get_peft_model plans again for your rank" in out and "will not fit" not in out


@pytest.mark.parametrize("why", ["no bf16", "switched off"])
def test_the_note_promises_no_second_plan_where_there_is_none(one_card, monkeypatch, capsys, why):
    if why == "no bf16":
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    else:
        monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_ROOM", "0")
    _resolve(monkeypatch, _plan(True))
    assert _NOTE in capsys.readouterr().out


def test_a_plan_that_covers_expert_lora_is_unchanged(one_card, monkeypatch, capsys):
    _resolve(monkeypatch, _plan(True))
    capsys.readouterr()
    # Dense models and MoE plans with room for expert-stack adapters: same result, no note, the old one cleared.
    out = _resolve(monkeypatch, _plan(False, layers = 3))
    assert out == (3, {"": 0}, True)
    assert lu.auto_plan_expert_lora_note() is None
    assert "expert stack" not in capsys.readouterr().out


class _Wrapped(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.base_model = inner


def test_get_peft_model_oom_names_the_plan_and_the_way_out():
    hf = nn.Linear(2, 2)
    setattr(hf, utils_mod.EXPERT_LORA_NOTE_ATTR, _NOTE)
    error = torch.OutOfMemoryError("CUDA out of memory")
    for model in (hf, _Wrapped(hf)):
        with pytest.raises(torch.OutOfMemoryError, match = "attention / dense linears only") as info:
            utils_mod.raise_if_expert_lora_shortfall(model, error)
        assert "target_modules" in str(info.value) and _NOTE in str(info.value)
        assert info.value.__cause__ is error


def test_an_oom_without_the_note_is_left_alone():
    assert (
        utils_mod.raise_if_expert_lora_shortfall(nn.Linear(2, 2), torch.OutOfMemoryError("x"))
        is None
    )


def _functions(path, name):
    mod = ast.parse(open(os.path.join(HERE, "unsloth", "models", path), encoding = "utf-8").read())
    return [n for n in ast.walk(mod) if isinstance(n, ast.FunctionDef) and n.name == name]


@pytest.mark.parametrize("path", ["vision.py", "llama.py"])
def test_get_peft_model_guards_the_adapter_creation(path):
    guarded = 0
    for fn in _functions(path, "get_peft_model"):
        for node in ast.walk(fn):
            if not isinstance(node, ast.Try):
                continue
            body = ast.unparse(node.body)
            handlers = " ".join(ast.unparse(h) for h in node.handlers)
            if (
                "_get_peft_model(" in body
                and "OutOfMemoryError" in handlers
                and "raise_if_expert_lora_shortfall" in handlers
            ):
                guarded += 1
    assert guarded == 1


@pytest.mark.parametrize("path", ["vision.py", "llama.py"])
def test_from_pretrained_carries_the_note_to_the_model(path):
    src = "\n".join(ast.unparse(fn) for fn in _functions(path, "from_pretrained"))
    assert "auto_plan_expert_lora_note()" in src
    assert "setattr(model, EXPERT_LORA_NOTE_ATTR, _expert_lora_note)" in src
