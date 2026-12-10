# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""from_pretrained(offload_layers = "auto") sizes the training reserve for adamw_8bit. When the trainer builds an
optimizer with more state per parameter (torch AdamW's two fp32 moments, Muon, SGD, ...), the trainer re-plans the
load-time plan before step 0 and moves more layers to host RAM; adamw_8bit, a 4-bit AdamW, a prebuilt optimizer or
no trainer at all keep the plan exactly. A tiny Qwen3-MoE with real PEFT adapters on every expert stack; the GPU
side (free memory, BlockSwap) is faked, helpers extracted from _utils.py."""

import importlib.util, os, sys, types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_offload_auto_adapter_replan as base  # noqa: E402

LOAD_SWAPPED = 2


def _setup(
    layer_n = 4,
    free_n = 9,
    expert_note = None,
):
    model = base._tiny_moe(targets_experts = True)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert all(p.element_size() == 4 for p in model.parameters() if p.requires_grad)
    # Reserve = trainable * (4-byte grad + state): adamw_8bit 6n, torch AdamW 16n. By default each layer frees 4n;
    # after the load-time plan (2 layers out) 9n is free, so adamw_8bit fits and torch AdamW is 7n short.
    layer_bytes = layer_n * n
    ns, state = base._harness(layer_bytes, free_n * n - LOAD_SWAPPED * layer_bytes)
    swapper = ns["_new_block_swap"](base._layers(model), LOAD_SWAPPED, 2)
    base._layers(model)._unsloth_block_swap = swapper
    hf_model = model.base_model.model
    hf_model._unsloth_block_swap = swapper
    hf_model._unsloth_offload_layers_load_auto = 2
    if expert_note is not None:
        # The load found no count for adapters on every expert stack and priced dense-linear adapters only.
        hf_model._unsloth_auto_offload_expert_lora_note = expert_note
    assert state.free == free_n * n
    # get_peft_model (no count named): expert adapters keep the load-time plan.
    assert ns["install_block_swap"](model, 0) is swapper and not state.removed
    return ns, state, model, swapper, n


def _trainer(
    model,
    optim = None,
    **kw,
):
    t = base._trainer(model, batch_size = 2, **kw)
    if optim is not None:
        t.args.optim = optim
    return t


@pytest.mark.parametrize(
    "optim", ["adamw_torch", "adamw_torch_fused", "sgd", "muon_via_optim_args"]
)
def test_heavier_optimizer_moves_more_layers_out_before_step_0(optim, capsys):
    ns, state, model, loaded, n = _setup()
    trainer = _trainer(model, optim)
    if optim == "muon_via_optim_args":
        trainer.args.optim, trainer.args.optim_args = "adamw_torch", "unsloth_muon=True"
    swapper = ns["_replan_auto_offload_safely"](trainer)
    assert state.removed == [loaded]
    kept = swapper.indices
    # The union keeps the load-time layers out and adds what the real optimizer state needs.
    assert set(range(LOAD_SWAPPED)) <= set(kept) and len(kept) > LOAD_SWAPPED
    assert model._unsloth_block_swap is swapper
    per_param = 4 + ns["_optimizer_state_bytes_per_param"](ns["_trainer_optim_name"](trainer))
    assert state.free >= n * per_param
    assert "re-planned" in capsys.readouterr().out


def test_torch_adamw_count():
    ns, state, model, loaded, n = _setup()
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, "adamw_torch"))
    # After the restore 1n is free, 16n is needed: ceil(15n / 4n) = 4 more layers, 6 in all.
    assert sorted(swapper.indices) == [0, 1, 4, 5, 6, 7]
    assert state.free == 25 * n


@pytest.mark.parametrize(
    "optim",
    [None, "adamw_8bit", "paged_adamw_8bit", "adamw_torch_4bit", "adamw_torch_fp8"],
)
def test_light_or_unknown_optimizer_keeps_the_plan_identical(optim, capsys):
    ns, state, model, loaded, n = _setup()
    before = (list(loaded.indices), state.free)
    ns["_replan_auto_offload_safely"](_trainer(model, optim))
    assert model._unsloth_block_swap is loaded and not state.removed and len(state.swaps) == 1
    assert (list(loaded.indices), state.free) == before
    assert "re-planned" not in capsys.readouterr().out


def test_prebuilt_optimizer_keeps_the_plan():
    ns, state, model, loaded, n = _setup()
    trainer = _trainer(model, "adamw_torch", optimizer = object())
    ns["_replan_auto_offload_safely"](trainer)
    assert not state.removed and loaded.indices == [0, 1]


def test_no_trainer_keeps_the_plan():
    # A hand-written loop never reaches the trainer hook: the get_peft_model plan stays.
    ns, state, model, loaded, n = _setup()
    assert model._unsloth_block_swap is loaded and loaded.indices == [0, 1] and not state.removed


def test_optimizer_cls_and_kwargs_names_the_optimizer():
    ns, state, model, loaded, n = _setup()
    bnb = type("AdamW8bit", (), {"__module__": "bitsandbytes.optim.adamw"})
    ns["_replan_auto_offload_safely"](
        _trainer(model, "adamw_torch", optimizer_cls_and_kwargs = (bnb, {}))
    )
    assert not state.removed
    ns["_replan_auto_offload_safely"](
        _trainer(model, "adamw_8bit", optimizer_cls_and_kwargs = (torch.optim.AdamW, {}))
    )
    assert state.removed == [loaded]


def test_restore_that_does_not_fit_keeps_the_plan_and_names_a_count(capsys):
    ns, state, model, loaded, n = _setup()
    state.free = 7 * n  # the 8n restore does not fit
    assert ns["_replan_auto_offload_safely"](_trainer(model, "adamw_torch")) is loaded
    assert not state.removed
    assert "get_peft_model(offload_layers =" in capsys.readouterr().out


def test_state_bytes_table():
    ns, _ = base._harness(1, 0)
    per = ns["_optimizer_state_bytes_per_param"]
    table = {
        None: 12,
        "adamw_torch": 12,
        "adamw_torch_fused": 12,
        "adamw_8bit": 2,
        "paged_adamw_8bit": 2,
        "ademamix_8bit": 3,
        "adamw_torch_4bit": 1,
        "adamw_4bit_unsloth": 1,
        "adamw_torch_fp8": 2,
        "paged_adamw_32bit": 8,
        "paged_lion_32bit": 4,
        "muon": 8,
        "muon_8bit": 2,
        "sgd": 8,
        "adafactor": 4,
        "ademamix": 16,
        "galore_adamw": 12,
    }
    assert {k: per(k) for k in table} == table
    outgrows = ns["_optimizer_outgrows_load_plan"]
    model = base._tiny_moe(targets_experts = True)
    assert all(outgrows(model, o) for o in ("adamw_torch", "sgd", "paged_adamw_32bit"))
    assert not any(
        outgrows(model, o) for o in (None, "", "adamw_8bit", "adamw_torch_4bit", "adamw_torch_fp8")
    )


def _state_size():
    path = os.path.join(base.HERE, "unsloth", "optimizers", "state_size.py")
    spec = importlib.util.spec_from_file_location("_unsloth_state_size_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_4bit_adamw_prices_its_fp32_fallback_tensors():
    # LoRA tensors under the 4096-element floor (or off the 128 block) keep two fp32 moments: 8 bytes, not 1.
    ns, _ = base._harness(1, 0)
    ns["_state_size_module"] = _state_size
    price = ns["_optimizer_state_bytes"]
    small = [torch.zeros(16, 64, requires_grad = True)]
    big = [torch.zeros(16, 4096, requires_grad = True)]
    assert price(small, "adamw_4bit_unsloth") == price(small, "adamw_torch_4bit") == 8 * 16 * 64
    assert price(big, "adamw_4bit_unsloth") < 2 * 16 * 4096 <= price(big, "adamw_8bit")
    assert price(small, "adamw_8bit") == 2 * 16 * 64  # the 8-bit pricing is unchanged


def test_4bit_adamw_on_small_adapters_re_plans():
    ns, state, model, loaded, n = _setup()
    ns["_state_size_module"] = _state_size
    trainer = _trainer(model, "adamw_torch")
    trainer.args.optim_args = "unsloth_adamw_4bit=True"
    swapper = ns["_replan_auto_offload_safely"](trainer)
    # The tiny model's adapters are all under the 4-bit floor: fp32 moments, so the plan grows.
    assert state.removed == [loaded] and len(swapper.indices) > LOAD_SWAPPED


def test_trainer_optim_name():
    ns, _ = base._harness(1, 0)
    name = ns["_trainer_optim_name"]
    args = lambda **kw: types.SimpleNamespace(args = types.SimpleNamespace(**kw))  # noqa: E731
    assert name(args(optim = "adamw_torch")) == "adamw_torch"
    assert name(args(optim = "adamw_torch", optim_args = "unsloth_muon=True")) == "muon"
    assert (
        name(args(optim = "adamw_torch", optim_args = "unsloth_muon=True, momentum_8bit=True"))
        == "muon"
    )
    assert (
        name(args(optim = "adamw_torch", optim_args = "unsloth_adamw_4bit=True"))
        == "adamw_4bit_unsloth"
    )
    assert name(args()) == ""


def test_expert_adapters_the_load_left_out_re_plan_even_with_adamw_8bit(capsys):
    # Each layer frees 2n, 5n is free: adamw_8bit's 6n reserve is n short once the expert adapters exist.
    note = "LoRA on every expert stack would need 9.36 GiB more"
    ns, state, model, loaded, n = _setup(layer_n = 2, free_n = 5, expert_note = note)
    swapper = ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert state.removed == [loaded]
    # After the 4n restore 1n is free, 6n is needed: ceil(5n / 2n) = 3 more layers.
    assert sorted(swapper.indices) == [0, 1, 5, 6, 7] and state.free >= 6 * n
    assert "re-planned" in capsys.readouterr().out


def test_same_shortfall_without_the_note_keeps_the_plan():
    # The load priced these adapters: an adamw_8bit trainer keeps its plan exactly.
    ns, state, model, loaded, n = _setup(layer_n = 2, free_n = 5)
    ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert model._unsloth_block_swap is loaded and loaded.indices == [0, 1] and not state.removed


def test_expert_note_with_room_to_spare_keeps_the_plan():
    ns, state, model, loaded, n = _setup(
        expert_note = "LoRA on every expert stack would need 1 GiB more"
    )
    ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert model._unsloth_block_swap is loaded and loaded.indices == [0, 1] and not state.removed


def test_muon_8bit_prices_small_tensors_at_full_precision():
    # 8-bit momentum needs 1M+ elements: LoRA-sized matrices keep fp32 momentum, so this is no adamw_8bit plan.
    ns, _ = base._harness(1, 0)
    ns["_state_size_module"] = _state_size
    price = ns["_optimizer_state_bytes"]
    args = types.SimpleNamespace(
        optim = "adamw_torch", optim_args = "unsloth_muon=True,momentum_8bit=True"
    )
    lora = [torch.zeros(16, 4096, requires_grad = True)]
    optim = ns["_trainer_optim_name"](types.SimpleNamespace(args = args))
    assert price(lora, optim, args = args) >= 4 * 16 * 4096 > price(lora, "adamw_8bit")


def test_optimizer_cls_and_kwargs_low_bit_classes_are_priced_per_tensor():
    ns, _ = base._harness(1, 0)
    ns["_state_size_module"] = _state_size
    name, options = ns["_trainer_optim_name"], ns["_trainer_optim_options"]
    unsloth_4bit = type("AdamW4bit", (), {"__module__": "unsloth.optimizers.adamw_4bit"})
    torchao_fp8 = type("AdamWFp8", (), {"__module__": "torchao.optim.adam"})
    muon = type(
        "UnslothMuon", (), {"__module__": "unsloth.optimizers.muon", "_unsloth_muon_sr": True}
    )
    trainer = lambda cls, kw = None: types.SimpleNamespace(  # noqa: E731
        args = types.SimpleNamespace(optim = "adamw_torch"), optimizer_cls_and_kwargs = (cls, kw or {})
    )
    assert name(trainer(unsloth_4bit)) == "adamw_4bit_unsloth"
    assert name(trainer(torchao_fp8)) == "adamw_torch_fp8"
    assert name(trainer(muon)) == "muon"
    big = [torch.zeros(16, 4096, requires_grad = True)]
    price = ns["_optimizer_state_bytes"]
    # A min_4bit_numel above the tensor keeps fp32 moments: the kwargs reach the pricing.
    kw = options(trainer(unsloth_4bit, {"min_4bit_numel": 10**6}))
    assert price(big, "adamw_4bit_unsloth", options = kw) == 8 * 16 * 4096
    assert price(big, "adamw_4bit_unsloth") < 2 * 16 * 4096


def test_4bit_marker_on_fused_adamw_follows_the_optimizer_hook():
    # On CUDA the hook strips the marker under adamw_torch_fused and builds fused AdamW (fp32 moments).
    ns, _ = base._harness(1, 0)
    name = ns["_trainer_optim_name"]
    args = lambda **kw: types.SimpleNamespace(args = types.SimpleNamespace(**kw))  # noqa: E731
    marked = "unsloth_adamw_4bit=1"
    assert name(args(optim = "adamw_torch_fused", optim_args = marked)) == "adamw_torch_fused"
    assert name(args(optim = "adamw_torch_fused", optim_args = marked, use_cpu = True)) == (
        "adamw_4bit_unsloth"
    )
    assert name(args(optim = "adamw_torch", optim_args = marked)) == "adamw_4bit_unsloth"
