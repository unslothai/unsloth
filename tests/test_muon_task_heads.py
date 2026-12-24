# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Task readouts (sequence / token classification score, QA qa_outputs) train with AdamW under Muon, like lm_head."""

import importlib.util
import os
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)


def _load():
    name = "_muon_task_heads_pkg"
    pkg = types.ModuleType(name)
    pkg.__path__ = [_OPT]
    import sys

    sys.modules[name] = pkg
    for mod in ("muon_8bit", "muon"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{mod}", os.path.join(_OPT, f"{mod}.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


M = _load()


def _config(family, **kw):
    cfg = getattr(transformers, f"{family}Config")(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64,
        pad_token_id = 0, tie_word_embeddings = False, **kw,
    )  # fmt: skip
    return cfg


CASES = [
    ("Llama", "ForSequenceClassification", "score", dict(num_labels = 4)),
    ("Qwen2", "ForSequenceClassification", "score", dict(num_labels = 1)),
    ("Llama", "ForTokenClassification", "score", dict(num_labels = 5)),
    ("Llama", "ForQuestionAnswering", "qa_outputs", {}),
]


def _model(family, task, kw):
    torch.manual_seed(0)
    return getattr(transformers, family + task)(_config(family, **kw)).float()


@pytest.mark.parametrize("family, task, head, kw", CASES, ids = [c[0] + c[1] for c in CASES])
def test_task_head_trains_with_adamw_and_hidden_weights_with_muon(family, task, head, kw):
    model = _model(family, task, kw)
    weight = getattr(model, head).weight
    hidden = next(p for n, p in model.named_parameters() if n.endswith("q_proj.weight"))
    opt = M.UnslothMuon(
        list(model.parameters()), lr = 1e-3, weight_decay = 0.02,
        adamw_param_ids = M.adamw_param_ids_for(model), adamw_betas = (0.9, 0.99), adamw_eps = 1e-8,
    )  # fmt: skip
    route = {id(p): g["use_muon"] for g in opt.param_groups for p in g["params"]}
    assert route[id(weight)] is False
    assert route[id(hidden)] is True
    shadow = torch.nn.Parameter(weight.detach().clone())
    ref = torch.optim.AdamW([shadow], lr = 1e-3, betas = (0.9, 0.99), eps = 1e-8, weight_decay = 0.02)
    ids = torch.randint(1, 64, (2, 7), generator = torch.Generator().manual_seed(1))
    for _ in range(2):
        out = model(input_ids = ids)
        loss = sum(v.float().pow(2).mean() for k, v in out.items() if k.endswith("logits"))
        loss.backward()
        shadow.grad = weight.grad.detach().clone()
        opt.step()
        ref.step()
        opt.zero_grad()
        assert torch.equal(weight.detach(), shadow.detach())
    assert set(opt.state[weight]) == {"step", "exp_avg", "exp_avg_sq"}
    assert "momentum_buffer" in opt.state[hidden]
    # The public group helper routes the same way.
    groups = M.muon_param_groups(model)
    assert not next(g["use_muon"] for g in groups if any(p is weight for p in g["params"]))


def test_inner_router_named_score_stays_on_muon():
    # Only a task model's own direct readout moves; a "score" Linear deeper inside keeps Muon.
    class Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.score = torch.nn.Linear(16, 4, bias = False)
            self.proj = torch.nn.Linear(16, 16, bias = False)

    class TinyForCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Router()
            self.score = torch.nn.Linear(16, 2, bias = False)

    model = TinyForCausalLM()
    ids = M.adamw_param_ids_for(model)
    assert id(model.block.score.weight) not in ids
    assert id(model.score.weight) not in ids  # not a task model class


def test_checkpoint_with_head_on_muon_still_loads():
    # A checkpoint saved when the score head trained with Muon resumes: the head restarts its AdamW moments.
    old, new = _model("Llama", "ForSequenceClassification", dict(num_labels = 4)), None
    new = _model("Llama", "ForSequenceClassification", dict(num_labels = 4))
    legacy_ids = M._adamw_only_ids(old, legacy = True)
    assert id(old.score.weight) not in legacy_ids
    saved = M.UnslothMuon(list(old.parameters()), lr = 0.02, adamw_param_ids = legacy_ids)
    for p in old.parameters():
        p.grad = torch.randn_like(p)
    saved.step()
    assert "momentum_buffer" in saved.state[old.score.weight]
    opt = M.UnslothMuon(list(new.parameters()), lr = 0.02, adamw_param_ids = M.adamw_param_ids_for(new))
    opt.load_state_dict(saved.state_dict())
    route = {id(p): g["use_muon"] for g in opt.param_groups for p in g["params"]}
    assert route[id(new.score.weight)] is False
    assert not opt.state.get(new.score.weight)
    q = new.model.layers[0].self_attn.q_proj.weight
    q_old = old.model.layers[0].self_attn.q_proj.weight
    assert torch.equal(opt.state[q]["momentum_buffer"], saved.state[q_old]["momentum_buffer"])
    for p in new.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    assert set(opt.state[new.score.weight]) == {"step", "exp_avg", "exp_avg_sq"}


def test_checkpoint_from_before_task_heads_with_2d_norm_still_loads():
    # Saved with norms already on AdamW but the head on Muon: a 2-D norm weight tells this layout from the oldest.
    class TinyForSequenceClassification(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(16, 16, bias = False)
            self.norm = torch.nn.LayerNorm((8, 16), bias = False)
            self.score = torch.nn.Linear(16, 2, bias = False)

    torch.manual_seed(0)
    old, new = TinyForSequenceClassification(), TinyForSequenceClassification()
    saved = M.UnslothMuon(
        list(old.parameters()), lr = 0.02, adamw_param_ids = M._adamw_only_ids(old, heads = False)
    )
    for p in old.parameters():
        p.grad = torch.randn_like(p)
    saved.step()
    assert "momentum_buffer" in saved.state[old.score.weight]
    assert "exp_avg" in saved.state[old.norm.weight]
    opt = M.UnslothMuon(list(new.parameters()), lr = 0.02, adamw_param_ids = M.adamw_param_ids_for(new))
    opt.load_state_dict(saved.state_dict())
    route = {id(p): g["use_muon"] for g in opt.param_groups for p in g["params"]}
    assert route == {
        id(new.proj.weight): True,
        id(new.norm.weight): False,
        id(new.score.weight): False,
    }
    assert not opt.state.get(new.score.weight)
    assert torch.equal(
        opt.state[new.proj.weight]["momentum_buffer"],
        saved.state[old.proj.weight]["momentum_buffer"],
    )
    assert torch.equal(
        opt.state[new.norm.weight]["exp_avg"], saved.state[old.norm.weight]["exp_avg"]
    )
    for p in new.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    assert set(opt.state[new.score.weight]) == {"step", "exp_avg", "exp_avg_sq"}
