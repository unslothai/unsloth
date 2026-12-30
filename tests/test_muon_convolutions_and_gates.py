# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""optim = "muon" trains convolutions and one-row gates with AdamW; every other weight keeps its optimizer."""

import copy

import pytest
import torch
import torch.distributed as dist
import transformers

from unsloth.models import fsdp2_native, portable_resume, tp_native
from unsloth.optimizers import muon as M

LR, DECAY = 1e-3, 0.02


class _Hybrid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 16, bias = False)
        self.conv1d = torch.nn.Conv1d(16, 16, 4, groups = 16)
        self.gate = torch.nn.Linear(16, 1, bias = False)
        self.qkv_conv = torch.nn.Parameter(torch.randn(48, 4))
        self.static_weight = torch.nn.Parameter(torch.randn(4, 16))
        self.experts = torch.nn.Parameter(torch.randn(3, 16, 8))
        self.norm = torch.nn.LayerNorm(16)


ON_ADAMW = ("conv1d.weight", "gate.weight", "qkv_conv", "static_weight")


def _muon(model, ids = None):
    ids = M.adamw_param_ids_for(model) if ids is None else ids
    return M.UnslothMuon(
        [p for p in model.parameters() if p.requires_grad], lr = LR, weight_decay = DECAY,
        adamw_param_ids = ids, adamw_betas = (0.9, 0.99), adamw_eps = 1e-8,
    )  # fmt: skip


def _routes(model, opt):
    route = {id(p): g["use_muon"] for g in opt.param_groups for p in g["params"]}
    return {n: route[id(p)] for n, p in model.named_parameters() if p.requires_grad}


def _step(
    model,
    opt,
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        # Filters and gates with gradients of very different sizes.
        p.grad = torch.randn(p.shape, generator = g) * torch.logspace(-6, 0, len(p)).view(
            -1, *[1] * (p.ndim - 1)
        )
    opt.step()


def test_filters_and_gates_step_like_torch_adamw():
    torch.manual_seed(0)
    model = _Hybrid()
    opt = _muon(model)
    routes = _routes(model, opt)
    assert [n for n in ON_ADAMW if routes[n]] == []
    assert routes["proj.weight"] and routes["experts"]
    params = dict(model.named_parameters())
    shadow = {n: torch.nn.Parameter(params[n].detach().clone()) for n in ON_ADAMW}
    ref = torch.optim.AdamW(
        list(shadow.values()), lr = LR, betas = (0.9, 0.99), eps = 1e-8, weight_decay = DECAY
    )
    for seed in range(3):
        _step(model, opt, seed)
        for n, p in shadow.items():
            p.grad = params[n].grad.clone()
        ref.step()
    for n, p in shadow.items():
        assert torch.equal(params[n], p), n


FAMILIES = [
    ("FalconH1", "mamba.conv1d.weight", dict(mamba_d_ssm = 32, mamba_n_heads = 4, mamba_d_head = 8)),
    ("Qwen3Next", "shared_expert_gate.weight", dict(
        moe_intermediate_size = 16, shared_expert_intermediate_size = 16, num_experts = 4,
        num_experts_per_tok = 2, linear_num_key_value_heads = 2, linear_num_attention_heads = 2,
        linear_key_head_dim = 8, linear_value_head_dim = 8, head_dim = 8,
        layer_types = ["linear_attention"])),
]  # fmt: skip


@pytest.mark.parametrize("family, name, kw", FAMILIES, ids = [f[0] for f in FAMILIES])
def test_hybrid_models_route_their_filters_and_gates(family, name, kw):
    if not hasattr(transformers, f"{family}Config"):
        pytest.skip(f"no {family} in this transformers")
    config = getattr(transformers, f"{family}Config")(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = False, **kw,
    )  # fmt: skip
    model = getattr(transformers, f"{family}ForCausalLM")(config)
    routes = _routes(model, _muon(model))
    found = [n for n in routes if n.endswith((name, "conv1d.weight"))]
    assert found and not any(routes[n] for n in found)
    assert all(m for n, m in routes.items() if n.endswith("_proj.weight"))


def test_lora_stays_on_muon():
    model = torch.nn.Module()
    model.lora_A = torch.nn.Parameter(torch.randn(1, 16))
    model.lora_B = torch.nn.Parameter(torch.randn(16, 1))
    model.lora_A_experts = torch.nn.Parameter(torch.randn(4, 1, 16))
    model.lora_B_experts = torch.nn.Parameter(torch.randn(4, 16, 1))
    # PEFT builds the LoRA of a convolution from convolutions.
    model.conv1d = torch.nn.Module()
    model.conv1d.lora_A = torch.nn.ModuleDict({"default": torch.nn.Conv1d(16, 4, 4, bias = False)})
    model.conv1d.lora_B = torch.nn.ModuleDict({"default": torch.nn.Conv1d(4, 16, 1, bias = False)})
    assert all(_routes(model, _muon(model)).values())


def test_models_without_such_layers_keep_their_groups():
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2,
    )  # fmt: skip
    model = transformers.LlamaForCausalLM(config)
    ids = M.adamw_param_ids_for(model)
    assert set(ids) == set(ids.legacy[0])
    opt = _muon(model)
    groups = opt.param_groups
    with opt.routed_as_saved(opt.state_dict()["param_groups"]):
        assert opt.param_groups is groups


def _older(model):
    """The optimizer of a run from before filters and gates moved to AdamW."""
    names = {id(p): n for n, p in model.named_parameters()}
    ids = {i for i in M._adamw_only_ids(model) if names[i] not in ON_ADAMW}
    return _muon(model, ids)


def _by_position(model, opt, saved, _older_model):
    opt.load_state_dict(saved)


def _by_name(model, opt, saved, older_model):
    names = [n for g in _older(older_model).param_groups for n in _names(older_model, g["params"])]
    named = {
        "state": {names[i]: s for i, s in saved["state"].items()},
        "param_groups": [
            {**g, "params": [names[i] for i in g["params"]]} for g in saved["param_groups"]
        ],
    }
    portable_resume._load_named(model, opt, named)


def _names(model, params):
    names = {id(p): n for n, p in model.named_parameters()}
    return [names[id(p)] for p in params]


def _by_rank(model, opt, saved, _older_model):
    tp_native._load_optimizer_local_state(opt, dict(saved, dtensor = []))


@pytest.mark.parametrize("load", [_by_position, _by_name, _by_rank])
def test_an_older_checkpoint_resumes(load):
    torch.manual_seed(0)
    old, new = _Hybrid(), _Hybrid()
    new.load_state_dict(old.state_dict())
    before = _older(old)
    assert all(_routes(old, before)[n] for n in ON_ADAMW)
    _step(old, before)
    opt = _muon(new)
    load(new, opt, copy.deepcopy(before.state_dict()), old)
    _assert_resumed(old, before, new, opt)


def _assert_resumed(old, before, new, opt):
    was = dict(old.named_parameters())
    assert not any(_routes(new, opt)[n] for n in ON_ADAMW)
    for n, p in new.named_parameters():
        if n in ON_ADAMW:
            assert not opt.state.get(p), n
            continue
        for key, value in before.state[was[n]].items():
            assert torch.equal(torch.as_tensor(opt.state[p][key]), torch.as_tensor(value)), (n, key)
    _step(new, opt, 2)
    params = dict(new.named_parameters())
    assert all("exp_avg" in opt.state[params[n]] for n in ON_ADAMW)


@pytest.fixture
def one_rank(tmp_path):
    if dist.is_initialized():
        pytest.skip("a process group is already up")
    dist.init_process_group("gloo", init_method = f"file://{tmp_path}/rdzv", rank = 0, world_size = 1)
    yield
    dist.destroy_process_group()


def test_an_older_checkpoint_resumes_when_shards_split_the_groups(one_rank):
    # Tensor parallel puts sharded and whole weights into groups of their own once the optimizer is built.
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, distribute_tensor

    mesh = init_device_mesh("cpu", (1,))
    torch.manual_seed(0)
    old, new = _Hybrid(), _Hybrid()
    new.load_state_dict(old.state_dict())
    for model in (old, new):
        model.proj.weight = torch.nn.Parameter(
            distribute_tensor(model.proj.weight.detach(), mesh, [Replicate()])
        )
    before, opt = _older(old), _muon(new)
    for optimizer in (before, opt):
        assert fsdp2_native._split_mixed_param_groups(optimizer)
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    before.step()
    opt.load_state_dict(before.state_dict())
    was = dict(old.named_parameters())
    for n, p in new.named_parameters():
        if n in ON_ADAMW:
            assert not opt.state.get(p), n
            continue
        for key, value in before.state[was[n]].items():
            assert opt.state[p][key].shape == value.shape, (n, key)
    for p in new.parameters():
        p.grad = torch.ones_like(p)
    opt.step()


def test_an_older_one_device_checkpoint_names_its_weights_on_pipeline_stages(monkeypatch):
    # A stage holds a part of the weights, and here only the first one holds filters and gates.
    def build(*stages):
        torch.manual_seed(0)
        model = torch.nn.ModuleDict(
            {
                "embed": torch.nn.Embedding(8, 16),
                "hybrid": _Hybrid(),
                "dense": torch.nn.Linear(16, 16),
                "lm_head": torch.nn.Linear(16, 8),
            }
        )
        for i, name in enumerate(model):
            if i // 2 not in stages:
                model[name] = torch.nn.Identity()
        decay = [p for p in model.parameters() if p.ndim > 1]
        rest = [p for p in model.parameters() if p.ndim == 1]
        return model, [{"params": decay, "weight_decay": DECAY}, {"params": rest}]

    whole, groups = build(0, 1)
    names = {id(p): n for n, p in whole.named_parameters()}
    ids = {i for i in M._adamw_only_ids(whole) if names[i].removeprefix("hybrid.") not in ON_ADAMW}
    older = M.UnslothMuon(groups, lr = LR, adamw_param_ids = ids)
    _step(whole, older)
    saved = older.state_dict()
    want = {names[id(p)]: older.state[p] for g in older.param_groups for p in g["params"]}

    stages = []
    for rank in (0, 1):
        model, groups = build(rank)
        ids = M.adamw_param_ids_for(model)
        stages.append((model, M.UnslothMuon(groups, lr = LR, adamw_param_ids = ids)))
    seen = [[], []]
    for (model, opt), sent in zip(stages, seen):
        monkeypatch.setattr(portable_resume, "_all_gather_object", lambda x: sent.append(x) or [x])
        with pytest.raises(RuntimeError, match = "parameter groups of sizes"):
            portable_resume._named_from_positional(model, opt, saved)
    for model, opt in stages:
        gathered = map(list, zip(*seen))
        monkeypatch.setattr(portable_resume, "_all_gather_object", lambda _: next(gathered))
        portable_resume.portable_load_optimizer(model, opt, copy.deepcopy(saved))
        for n, p in model.named_parameters():
            if n.removeprefix("hybrid.") in ON_ADAMW:
                assert not opt.state.get(p), n
                continue
            for key, value in want[n].items():
                assert torch.equal(torch.as_tensor(opt.state[p][key]), torch.as_tensor(value)), n


def test_the_schedule_resumes_when_the_filters_open_a_new_group():
    # Without trained embeddings the older run had no AdamW group with weight decay.
    def build(older):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Conv1d(16, 16, 4))
        ids = [id(p) for p in model.parameters() if p.ndim < 2]
        groups = [
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": DECAY},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ]
        opt = M.UnslothMuon(
            groups, lr = LR, adamw_param_ids = ids if older else M.adamw_param_ids_for(model)
        )
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 - step / 10)
        return model, opt, schedule

    def step(model, opt, schedule):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        schedule.step()

    old, new = build(True), build(False)
    step(*old)
    assert [len(run[1].param_groups) for run in (old, new)] == [2, 3]
    model, opt, schedule = new
    opt.load_state_dict(old[1].state_dict())
    schedule.load_state_dict(portable_resume.remap_scheduler_state(opt, old[2].state_dict()))
    step(*new)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([LR * 0.8] * 3)
