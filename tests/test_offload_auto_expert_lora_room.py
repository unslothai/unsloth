# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import os
from types import SimpleNamespace

import peft
import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from unsloth.models import _utils as U
from unsloth.models import loader

GIB = 2**30
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E, IN, OUT = 8, 32, 16


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.zeros(E, OUT, IN, dtype = torch.bfloat16), requires_grad = False
        )
        self.down_proj = nn.Parameter(
            torch.zeros(E, IN, OUT, dtype = torch.bfloat16), requires_grad = False
        )


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(IN, IN, bias = False)
        self.experts = _Experts()

    def forward(self, x):
        return self.q_proj(x)


class _Swap:
    def __init__(self, n, layer_bytes):
        self.indices, self.layer_bytes, self.extended = list(range(n)), layer_bytes, []

    def can_extend(self):
        return True

    def more_layers(self, layers, reserve, free):
        room, picks = min(free.values()), []
        rest = [i for i in range(len(layers)) if i not in self.indices]
        while room < reserve and len(rest) > 1:
            picks.append(rest.pop(0))
            room += self.layer_bytes
        return picks, {d: room for d in free}

    def extend(self, layers, picks):
        self.extended = list(picks)
        self.indices += picks
        return picks


NEED = 2 * E * (IN + OUT)


def _model(
    monkeypatch,
    free_gib,
    layers = 10,
    swapped = 5,
    note = True,
    bf16 = True,
):
    m = nn.Module()
    m.layers = nn.ModuleList(_Layer() for _ in range(layers))
    m.config, m.max_seq_length = PretrainedConfig(), 1024
    if note:
        setattr(m, U.EXPERT_LORA_NOTE_ATTR, "left out")
    m._unsloth_block_swap = _Swap(swapped, GIB)
    unit = GIB / (16 * NEED * layers)
    monkeypatch.setattr(U, "find_decoder_layers", lambda model: list(m.layers))
    monkeypatch.setattr(U, "lora_param_count", lambda *a, **k: 0)
    monkeypatch.setattr(U, "block_swap_shaped", lambda model: U.contextlib.nullcontext())
    monkeypatch.setattr(
        U, "training_step_bytes", lambda c, s, extra_bytes = 0: int(2 * GIB + extra_bytes * unit)
    )
    monkeypatch.setattr(
        U,
        "estimate_training_reserve_bytes",
        lambda c, s, extra_bytes = 0: int(2.25 * GIB + extra_bytes * unit),
    )
    monkeypatch.setattr(U, "_layer_devices", lambda layers: ["cuda:0"])
    monkeypatch.setattr(
        U, "_offload_free_bytes", lambda model, devices: {"cuda:0": int(free_gib * GIB)}
    )
    monkeypatch.setattr(U, "_offload_embedding_for_room", lambda model: False)
    monkeypatch.setattr(U, "_drop_layer_int8", lambda *a: None)
    monkeypatch.setattr(U, "host_offload_budget_bytes", lambda: 1 << 50)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16)
    return m


def _room(
    model,
    config,
    dtype = None,
):
    call = {"dtype": dtype}
    token = U.LORA_CALL.set(call)
    try:
        U.make_room_for_expert_lora(model, config)
    finally:
        U.LORA_CALL.reset(token)
    return bool(call.get("planned_bf16"))


def _config(**kw):
    kw.setdefault("target_parameters", ["experts.gate_up_proj", "experts.down_proj"])
    return peft.LoraConfig(target_modules = ["q_proj"], **{"r": 16, **kw})


def test_layers_leave_the_gpu_before_the_adapters_exist(monkeypatch, capsys):
    m = _model(monkeypatch, free_gib = 3)
    assert _room(m, _config())
    assert len(m._unsloth_block_swap.indices) == 9
    assert "9 of 10" in capsys.readouterr().out


def test_the_room_holds_the_decoded_layer_and_the_windows_margin(monkeypatch):
    got = {}
    m = _model(monkeypatch, free_gib = 3)
    step, reserve = U.training_step_bytes, U.estimate_training_reserve_bytes
    for name, f in (("training_step_bytes", step), ("estimate_training_reserve_bytes", reserve)):
        monkeypatch.setattr(
            U,
            name,
            lambda c, s, extra_bytes = 0, decoded_bytes = 0, f = f: (
                f(c, s, extra_bytes = extra_bytes) + decoded_bytes
            ),
        )
    more = m._unsloth_block_swap.more_layers
    m._unsloth_block_swap.more_layers = lambda layers, wanted, free: (
        got.setdefault("reserve", wanted),
        more(layers, wanted, free),
    )[1]
    monkeypatch.setattr(U, "_kept_decoded_bytes", lambda model: GIB // 2)
    monkeypatch.setattr(U, "plan_margin", lambda device = None: GIB)
    assert _room(m, _config())
    needs = 16 * NEED * 10 * 6 * GIB / (16 * NEED * 10)
    assert got["reserve"] == int(2 * GIB + needs) + GIB // 2 + GIB


def test_host_ram_that_holds_a_part_of_the_layers_takes_them(monkeypatch):
    m = _model(monkeypatch, free_gib = 6)
    monkeypatch.setattr(U, "_auto_offload_host_bytes", lambda layers, picks: len(picks) * GIB)
    monkeypatch.setattr(U, "host_offload_budget_bytes", lambda: int(1.5 * GIB))
    assert _room(m, _config())
    assert len(m._unsloth_block_swap.extended) == 1


@pytest.mark.parametrize("ram_gib, moved", [(0.5, 0), (2.5, 2), (9, 3)])
def test_a_larger_batch_moves_the_layers_that_host_ram_holds(monkeypatch, capsys, ram_gib, moved):
    m = _model(monkeypatch, free_gib = 3)
    monkeypatch.setattr(U, "_auto_offload_host_bytes", lambda layers, picks: len(picks) * GIB)
    monkeypatch.setattr(U, "host_offload_budget_bytes", lambda: int(ram_gib * GIB))
    monkeypatch.setattr(U, "_note_auto_replan", lambda *a: None)
    swap = m._unsloth_block_swap
    U._grow_auto_swap(m, swap, list(m.layers), 6 * GIB, 2, 1024)
    assert len(swap.extended) == moved
    assert ("the plan stays as it is" in capsys.readouterr().out) is (moved == 0)


@pytest.mark.parametrize("wanted_gib", [8, 200])
@pytest.mark.parametrize("ram_gib, moved", [(0.5, 0), (2.1, 2), (6.9, 6)])
def test_the_plan_for_host_ram_tells_the_room_it_leaves(monkeypatch, wanted_gib, ram_gib, moved):
    calls = []

    def plan(wanted):
        calls.append(wanted)
        n = min(7, max(0, -(-(wanted - GIB) // GIB)))
        return list(range(n)), min(wanted, (1 + n) * GIB)

    monkeypatch.setattr(U, "_auto_offload_host_bytes", lambda layers, picks: len(picks) * GIB)
    picks, room = U._within_host_ram(plan, None, wanted_gib * GIB, int(ram_gib * GIB))
    assert len(picks) == moved and len(calls) <= 20
    if moved:
        # A lower number would refuse a step that fits.
        assert 0 <= (1 + moved) * GIB - room <= 4 * 1024**2


def test_the_trainer_steps_the_planned_adapters_in_bfloat16(monkeypatch):
    from unsloth_zoo.training_utils import prepare_model_for_training

    from unsloth.optimizers.bf16_stochastic_rounding import cast_auto_bf16_adapters_

    m = _model(monkeypatch, free_gib = 20)
    m.config.torch_dtype = torch.bfloat16
    m.get_input_embeddings = m.get_output_embeddings = lambda: nn.Embedding(2, IN)
    monkeypatch.setattr(loader, "_auto_lora_dtype", lambda model: None)

    def get_peft_model(model, config):
        U.make_room_for_expert_lora(model, config)
        out = peft.get_peft_model(model, config)
        return prepare_model_for_training(out, use_gradient_checkpointing = False)

    count = U._expert_lora_params(m, _config())
    out = loader._lora_dtype_peft(get_peft_model)(m, _config())
    lora = [p for p in out.parameters() if p.requires_grad]
    assert lora and all(p.dtype == torch.float32 and p._unsloth_auto_bf16_lora for p in lora)
    experts = [p for n, p in out.named_parameters() if ".experts." in n and p.requires_grad]
    assert sum(p.numel() for p in experts) == count == 16 * NEED * 10
    cast_auto_bf16_adapters_(torch.optim.AdamW(lora))
    assert all(p.dtype == torch.bfloat16 for p in lora)


def test_rank_patterns_are_counted(monkeypatch):
    m = _model(monkeypatch, free_gib = 20)
    config = _config(rank_pattern = {"experts.down_proj": 4})
    assert U._expert_lora_params(m, config) == 10 * E * (IN + OUT) * (16 + 4)


def test_flat_bitsandbytes_stacks_count_like_dense_ones(monkeypatch):
    m = _model(monkeypatch, free_gib = 20)
    want = U._expert_lora_params(m, _config())
    for layer in m.layers:
        for name, p in list(layer.experts.named_parameters()):
            flat = nn.Parameter(
                torch.zeros(p.numel() // 2, 1, dtype = torch.uint8), requires_grad = False
            )
            flat.quant_state = SimpleNamespace(shape = p.shape)
            setattr(layer.experts, name, flat)
    assert U._expert_lora_params(m, _config()) == want == 16 * NEED * 10
    assert _room(m, _config())


@pytest.mark.parametrize(
    "change",
    ["attention only", "plan covered them", "switched off", "float32 asked", "no bf16", "two GPUs"],
)
def test_who_keeps_todays_path(monkeypatch, change):
    m = _model(
        monkeypatch, free_gib = 1, note = change != "plan covered them", bf16 = change != "no bf16"
    )
    if change == "two GPUs":
        monkeypatch.setattr(U, "_layer_devices", lambda layers: ["cuda:0", "cuda:1"])
    config = _config(target_parameters = None) if change == "attention only" else _config()
    if change == "switched off":
        monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_ROOM", "0")
    assert not _room(m, config, torch.float32 if change == "float32 asked" else None)
    assert not m._unsloth_block_swap.extended and not hasattr(m, "_unsloth_expert_lora_room")


def test_a_rank_that_cannot_fit_is_refused_with_the_one_that_does(monkeypatch):
    m = _model(monkeypatch, free_gib = 1)
    with pytest.raises(torch.OutOfMemoryError, match = r"r = (\d+) should fit") as info:
        U.make_room_for_expert_lora(m, _config())
    assert not m._unsloth_block_swap.extended and not any(
        "lora_" in n for n, _ in m.named_parameters()
    )
    assert not hasattr(m, "_unsloth_expert_lora_room")
    rank = int(str(info.value).split("r = ")[1].split(" ")[0])
    assert 0 < rank < 16
    U.make_room_for_expert_lora(m, _config(r = rank))


@pytest.mark.parametrize("free_gib, hint", [(2.25, True), (20, False)])
def test_a_tight_fit_names_the_4bit_optimizer(monkeypatch, capsys, free_gib, hint):
    m = _model(monkeypatch, free_gib = free_gib, swapped = 5 if hint else 0)
    if not hint:
        monkeypatch.setattr(
            U, "estimate_training_reserve_bytes", lambda c, s, extra_bytes = 0: 21 * GIB
        )
    assert _room(m, _config())
    out = capsys.readouterr().out
    assert "decoder layers in host RAM" in out and ("adamw_4bit_unsloth" in out) == hint


def test_the_trainers_own_check_charges_the_adapters_once(monkeypatch):
    m = _model(monkeypatch, free_gib = 20)
    monkeypatch.setattr(
        U, "estimate_training_reserve_bytes", lambda c, s, batch_size = 1, extra_bytes = 0: extra_bytes
    )
    out = loader._lora_dtype_peft(
        lambda model, config: [
            U.make_room_for_expert_lora(model, config),
            peft.get_peft_model(model, config),
        ][1]
    )(m, _config())
    for p in out.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in out.parameters() if p.requires_grad)
    assert U._training_reserve_bytes(out, 1024, optim = "adamw_8bit")[0] == 2 * n
    assert U._training_reserve_bytes(out, 1024, optim = "sgd")[0] == (4 + 8) * n
    assert U._training_reserve_bytes(out, 1024, optim = "stable_adamw")[0] == (4 + 12) * n
    off = SimpleNamespace(optim = "adamw_torch_8bit", optim_args = "bf16_stochastic_round=False")
    assert U._training_reserve_bytes(out, 1024, optim = off.optim, args = off)[0] == (4 + 2) * n
    assert out._unsloth_expert_lora_room == 1024


@pytest.mark.parametrize(
    "tokens, optim, refused",
    [(1024, "adamw_8bit", False), (2048, "adamw_8bit", True), (1024, "adamw_torch", True)],
)
def test_the_trainer_does_not_refuse_what_get_peft_model_made_room_for(
    monkeypatch, tokens, optim, refused
):
    m = _model(monkeypatch, free_gib = 3)
    m.lora = nn.Parameter(torch.zeros(4))
    m._unsloth_expert_lora_room, m._unsloth_offload_layers_auto = 1024, 1
    monkeypatch.setattr(U, "_trainer_offload_replan_skip", lambda *a: None)
    monkeypatch.setattr(U, "_trainer_batch", lambda t: (1, 1, tokens, optim))
    monkeypatch.setattr(U, "_known_row_tokens", lambda *a: (tokens, tokens))
    monkeypatch.setattr(U, "training_step_bytes", lambda *a, **k: 100 * GIB)
    monkeypatch.setattr(U, "estimate_training_reserve_bytes", lambda *a, **k: 100 * GIB)
    monkeypatch.setattr(U, "_note_auto_replan", lambda *a, **k: None)
    trainer = SimpleNamespace(model = m, args = SimpleNamespace(), train_dataset = None)
    if refused:
        with pytest.raises(U.AutoOffloadDoesNotFit):
            U.replan_auto_offload_for_trainer(trainer)
    else:
        assert U.replan_auto_offload_for_trainer(trainer) is m._unsloth_block_swap


def test_the_callers_lora_dtype_reaches_the_plan():
    seen = []
    fn = loader._lora_dtype_peft(lambda model: seen.append(U.LORA_CALL.get()["dtype"]))
    fn(None, lora_dtype = torch.float32)
    fn(None)
    assert seen == [torch.float32, None] and U.LORA_CALL.get() is None


@pytest.mark.parametrize("path", ["vision.py", "llama.py"])
def test_get_peft_model_makes_room_first(path):
    source = open(os.path.join(HERE, "unsloth", "models", path), encoding = "utf-8").read()
    fn = next(
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef)
        and n.name == "get_peft_model"
        and "_get_peft_model(" in ast.unparse(n)
    )
    text = ast.unparse(fn)
    order = [
        text.index(s)
        for s in (
            "cap_expert_lora_rank(",
            "make_room_for_expert_lora(",
            "_get_peft_model(model, lora_config)",
        )
    ]
    assert order == sorted(order)
