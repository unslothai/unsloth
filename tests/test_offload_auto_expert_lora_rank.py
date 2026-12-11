# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers = 'auto' on an MoE model where LoRA rank 16 on the expert stacks fits no layer count but a lower
rank does: the load plans for that rank, carries it to the model, and get_peft_model trains the expert stacks at it
(alpha scaled to the same update scale) instead of running out of memory creating rank-16 expert adapters."""

import ast
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from unsloth.models import _utils as utils_mod
from unsloth.models import loader_utils as lu

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RANK_NOTE = (
    "LoRA rank 16 on every expert stack would need 4.31 GiB more, which no layer count frees on this card: planned "
    "for rank 8 on the expert stacks instead."
)


def _plan(rank = None, layers = 38):
    basis = "LoRA rank 16 with adamw_8bit" + (f", rank {rank} on the expert stacks" if rank else "")
    notes = ["the reserve assumes LoRA rank 16 on the attention / dense linears"]
    if rank:
        notes.append(_RANK_NOTE)
    plan = SimpleNamespace(
        layers = layers,
        reserve_basis = basis,
        notes = notes,
        offload_embedding = True,
        device_plan = None,
        describe = lambda: f"block swap: {layers} of 40 decoder layers stay in host RAM ({basis})",
    )
    if rank is not None:
        plan.expert_lora_rank = rank
    return plan


@pytest.fixture
def one_card(monkeypatch):
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(lu, "is_distributed", lambda: False)
    monkeypatch.setattr(utils_mod, "usable_cuda_bytes", lambda device: 14 * 2**30)


def _resolve(monkeypatch, plan):
    import unsloth_zoo.device_map_planner as planner
    monkeypatch.setattr(planner, "plan_block_swap", lambda *a, **k: plan)
    return lu.resolve_auto_block_swap(
        "sequential", "some/moe", max_seq_length = 1024, offload_embedding = True
    )


def test_a_rank_capped_plan_is_reported_and_remembered(one_card, monkeypatch, capsys):
    assert _resolve(monkeypatch, _plan(8)) == (38, {"": 0}, True)
    assert lu.auto_plan_expert_lora_rank() == 8
    # Not the dense-only fallback: get_peft_model still adds the expert adapters.
    assert lu.auto_plan_expert_lora_note() is None
    out = capsys.readouterr().out
    assert _RANK_NOTE in out and "at rank 8 at most" in out


def test_a_full_rank_plan_and_an_older_zoo_carry_no_cap(one_card, monkeypatch, capsys):
    _resolve(monkeypatch, _plan(8))
    capsys.readouterr()
    _resolve(monkeypatch, _plan(None, layers = 12))
    assert lu.auto_plan_expert_lora_rank() is None
    assert "expert stack" not in capsys.readouterr().out
    assert lu.expert_lora_rank_cap(SimpleNamespace(expert_lora_rank = True)) is None
    assert lu.expert_lora_rank_cap(SimpleNamespace(expert_lora_rank = 0)) is None


def _capped(rank):
    m = nn.Linear(2, 2)
    if rank is not None:
        setattr(m, utils_mod.EXPERT_LORA_RANK_ATTR, rank)
    return m


_TARGETS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


def test_get_peft_model_caps_only_the_expert_stacks(capsys):
    rank, alpha = utils_mod.cap_expert_lora_rank(_capped(8), 16, 32, _TARGETS)
    assert set(rank.values()) == {8} and len(rank) == 2
    # alpha / r stays 2, so the expert updates keep their scale.
    assert set(alpha.values()) == {16}
    out = capsys.readouterr().out
    # One line: the requested rank, the rank used, and how to keep the requested one.
    line = [l for l in out.splitlines() if "requested" in l]
    assert len(line) == 1
    assert "LoRA rank 16 requested" in line[0] and "train at rank 8" in line[0]
    assert "fixed offload_layers count" in line[0]
    # rsLoRA scales by alpha / sqrt(r).
    _, alpha = utils_mod.cap_expert_lora_rank(_capped(4), 16, 16, _TARGETS, use_rslora = True)
    assert set(alpha.values()) == {8}


@pytest.mark.parametrize(
    "model, r, targets",
    [
        (
            _capped(None),
            16,
            _TARGETS,
        ),  # no cap: dense models, plans with room for rank 16 on the experts
        (_capped(8), 8, _TARGETS),  # already at or below the cap
        (_capped(8), 4, _TARGETS),
        (_capped(8), 16, None),  # no expert adapters
        (_capped(8), 16, []),
    ],
)
def test_nothing_changes_without_a_cap_to_apply(model, r, targets, capsys):
    assert utils_mod.cap_expert_lora_rank(model, r, 16, targets, None, None) == (None, None)
    assert capsys.readouterr().out == ""


def test_callers_expert_patterns_are_kept():
    mine = {"experts": 2}
    rank, alpha = utils_mod.cap_expert_lora_rank(_capped(8), 16, 16, _TARGETS, mine, {"experts": 7})
    assert (rank, alpha) == (mine, {"experts": 7})
    # A pattern for other modules stays, the expert stacks are added beside it.
    rank, _ = utils_mod.cap_expert_lora_rank(_capped(8), 16, 16, _TARGETS, {"q_proj": 4})
    assert rank["q_proj"] == 4 and sorted(rank.values()) == [4, 8, 8]


def test_the_cap_is_read_through_the_peft_wrappers():
    class _Wrapped(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.base_model = inner

    rank, _ = utils_mod.cap_expert_lora_rank(_Wrapped(_capped(4)), 16, 16, _TARGETS)
    assert set(rank.values()) == {4}


class _Experts(nn.Module):
    def __init__(
        self,
        n = 4,
        hidden = 16,
        width = 8,
    ):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(n, 2 * width, hidden))
        self.down_proj = nn.Parameter(torch.randn(n, hidden, width))

    def forward(self, x):
        return x


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias = False)
        self.mlp = nn.Module()
        self.mlp.experts = _Experts()

    def forward(self, x):
        return self.q_proj(x)


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def test_peft_builds_the_capped_rank_on_the_expert_parameters():
    peft = pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    import inspect

    if "target_parameters" not in inspect.signature(LoraConfig).parameters:
        pytest.skip(
            reason = "PEFT < 0.17 has no LoraConfig.target_parameters to build expert adapters on"
        )
    model = _Tiny()
    setattr(model, utils_mod.EXPERT_LORA_RANK_ATTR, 4)
    targets = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    rank, alpha = utils_mod.cap_expert_lora_rank(model, 16, 16, targets)
    config = LoraConfig(
        r = 16,
        lora_alpha = 16,
        target_modules = ["q_proj"],
        target_parameters = targets,
        rank_pattern = rank,
        alpha_pattern = alpha,
    )
    peft_model = get_peft_model(model, config)
    ranks = {}
    for name, module in peft_model.named_modules():
        r = getattr(module, "r", None)
        if isinstance(r, dict) and "default" in r and "lora_A" in dict(module.named_children()):
            ranks[name] = (r["default"], module.scaling["default"])
    q = {k: v for k, v in ranks.items() if k.endswith("q_proj")}
    experts = {k: v for k, v in ranks.items() if "experts" in k}
    assert q and all(v == (16, 1.0) for v in q.values())
    # Both stacks of both layers at rank 4, same scale as the rank-16 adapters.
    assert len(experts) == 4 and all(v == (4, 1.0) for v in experts.values()), experts


def _functions(path, name):
    mod = ast.parse(open(os.path.join(HERE, "unsloth", "models", path), encoding = "utf-8").read())
    return [n for n in ast.walk(mod) if isinstance(n, ast.FunctionDef) and n.name == name]


@pytest.mark.parametrize("path", ["vision.py", "llama.py"])
def test_from_pretrained_carries_the_cap_and_get_peft_model_applies_it(path):
    load = "\n".join(ast.unparse(fn) for fn in _functions(path, "from_pretrained"))
    assert "auto_plan_expert_lora_rank()" in load
    assert "setattr(model, EXPERT_LORA_RANK_ATTR, _expert_lora_rank)" in load
    peft_src = "\n".join(ast.unparse(fn) for fn in _functions(path, "get_peft_model"))
    assert "cap_expert_lora_rank(" in peft_src
    # Applied before PEFT builds the adapters.
    assert peft_src.index("cap_expert_lora_rank(") < peft_src.index("_get_peft_model(")


def test_only_expert_stacks_are_capped(capsys):
    # A caller's non-expert parameter target keeps the requested rank.
    rank, alpha = utils_mod.cap_expert_lora_rank(
        _capped(8), 16, 16, _TARGETS + ["self_attn.q_proj.weight"]
    )
    assert len(rank) == 2 and all("experts" in k for k in rank) and set(rank.values()) == {8}
    assert len(alpha) == 2 and all("experts" in k for k in alpha)
    assert utils_mod.cap_expert_lora_rank(_capped(8), 16, 16, ["self_attn.q_proj.weight"]) == (
        None,
        None,
    )


def test_an_uncapped_auto_plan_marker_changes_nothing(capsys):
    assert utils_mod.cap_expert_lora_rank(_capped(0), 16, 16, _TARGETS) == (None, None)
    assert capsys.readouterr().out == ""


def test_no_collective_without_the_opt_in(monkeypatch):
    import torch.distributed as dist

    monkeypatch.delenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", raising = False)
    monkeypatch.setattr(lu, "is_distributed", lambda: True)

    def _boom(*a, **k):
        raise AssertionError("no collective expected")

    monkeypatch.setattr(dist, "all_reduce", _boom)
    monkeypatch.setattr(dist, "init_process_group", _boom)
    rank, _ = utils_mod.cap_expert_lora_rank(_capped(8), 16, 16, _TARGETS)
    assert set(rank.values()) == {8}


# The child runs only the agreement function (from source: a fresh `import unsloth` needs a usable GPU) over a
# real two-process gloo group.
_DDP_RANK = """
import ast, sys
import torch
import torch.distributed as dist
from torch import nn

src = open(sys.argv[2], encoding = "utf-8").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_agree_on_expert_lora_rank")
ns = {"torch": torch}
exec(compile(ast.Module(body = [fn], type_ignores = []), "agree", "exec"), ns)
dist.init_process_group("gloo")
cap = int(sys.argv[1]) or None
print("AGREED", ns["_agree_on_expert_lora_rank"](nn.Linear(2, 2), cap, 16))
dist.destroy_process_group()
"""


@pytest.mark.parametrize("caps, expect", [((8, 4), "4"), ((0, 8), "8"), ((0, 0), "None")])
def test_ddp_ranks_agree_on_the_lowest_expert_rank(caps, expect):
    # Each rank plans its own card; adapter shapes must still match across ranks or DDP refuses the model.
    import socket
    import subprocess
    import sys

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    source = os.path.join(HERE, "unsloth", "models", "_utils.py")
    procs = []
    for rank, cap in enumerate(caps):
        env = dict(
            os.environ,
            RANK = str(rank),
            WORLD_SIZE = "2",
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
        )
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", _DDP_RANK, str(cap), source],
                env = env,
                stdout = subprocess.PIPE,
                stderr = subprocess.STDOUT,
                text = True,
            )
        )
    outs = [p.communicate(timeout = 300)[0] for p in procs]
    for p, out in zip(procs, outs):
        assert p.returncode == 0, out[-3000:]
        assert f"AGREED {expect}" in out, out[-3000:]


def test_get_peft_model_applies_the_agreed_rank_under_ddp(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", "1")
    monkeypatch.setattr(lu, "is_distributed", lambda: True)
    seen = []

    def _agree(model, cap, r):
        seen.append(cap)
        return 4

    monkeypatch.setattr(utils_mod, "_agree_on_expert_lora_rank", _agree)
    # A rank with room for rank 16 still joins the agreement and builds the peers' rank.
    rank, _ = utils_mod.cap_expert_lora_rank(_capped(0), 16, 16, _TARGETS)
    assert seen == [None] and set(rank.values()) == {4}


def test_a_layer_specific_caller_rank_keeps_its_scale():
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    model = _Tiny()
    setattr(model, utils_mod.EXPERT_LORA_RANK_ATTR, 8)
    targets = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    mine = {"layers.0.mlp.experts.gate_up_proj": 2}
    rank, alpha = utils_mod.cap_expert_lora_rank(model, 16, 16, targets, mine)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r = 16,
            lora_alpha = 16,
            target_modules = ["q_proj"],
            target_parameters = targets,
            rank_pattern = rank,
            alpha_pattern = alpha,
        ),
    )
    found = {}
    for name, module in peft_model.named_modules():
        r = getattr(module, "r", None)
        if isinstance(r, dict) and "default" in r and "lora_A" in dict(module.named_children()):
            if "experts" in name:
                found[(name, getattr(module, "parameter_name", None))] = (
                    r["default"],
                    module.scaling["default"],
                )
    layer0_gate_up = [v for (n, p), v in found.items() if "layers.0." in n and p == "gate_up_proj"]
    others = [v for (n, p), v in found.items() if not ("layers.0." in n and p == "gate_up_proj")]
    assert layer0_gate_up == [(2, 8.0)], found
    assert others and all(v == (8, 1.0) for v in others), found


def test_bare_suffix_targets_resolve_to_the_expert_stacks():
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    model = _Tiny()
    setattr(model, utils_mod.EXPERT_LORA_RANK_ATTR, 8)
    targets = ["gate_up_proj", "down_proj"]
    rank, alpha = utils_mod.cap_expert_lora_rank(model, 16, 16, targets)
    assert rank and set(rank.values()) == {8}
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r = 16,
            lora_alpha = 16,
            target_modules = ["q_proj"],
            target_parameters = targets,
            rank_pattern = rank,
            alpha_pattern = alpha,
        ),
    )
    experts = [
        (m.r["default"], m.scaling["default"])
        for n, m in peft_model.named_modules()
        if "experts" in n
        and isinstance(getattr(m, "r", None), dict)
        and "default" in m.r
        and "lora_A" in dict(m.named_children())
    ]
    assert len(experts) == 4 and all(v == (8, 1.0) for v in experts), experts
