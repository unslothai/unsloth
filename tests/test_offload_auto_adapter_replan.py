# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""from_pretrained(offload_layers = "auto") plans before the adapters exist, pricing LoRA on every linear and
expert stack. get_peft_model re-plans once the real targets are known: attention-only adapters on a MoE bring
layers back to the GPU, adapters on the experts keep the load-time plan. A tiny Qwen3-MoE with real PEFT
adapters on CPU; the planner's GPU side (free memory, BlockSwap) is faked, helpers extracted from _utils.py."""

import ast, collections, contextlib, os, re, types

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(HERE, "unsloth", "models", "_utils.py")
SRC = open(UTILS, encoding = "utf-8").read()
NAMES = (
    "_training_reserve_bytes",
    "_outgrows_load_plan",
    "_drop_layer_int8",
    "_trainer_evaluates",
    "_rows_with_eval",
    "_tokenized_row_lengths",
    "_known_row_tokens",
    "_grow_auto_swap",
    "_note_auto_replan",
    "_optimizer_state_bytes_per_param",
    "_auto_block_swap_indices",
    "_auto_offload_host_bytes",
    "_auto_offload_too_big_message",
    "_step_cannot_fit",
    "AutoOffloadDoesNotFit",
    "auto_plan_depth",
    "_offload_restore_bytes",
    "install_block_swap",
    "finish_block_swap_load",
    "_wrapper_chain",
    "_offload_device_caps",
    "_capped_usable_bytes",
    "_offload_free_bytes",
    "_replan_load_auto_offload_for_adapters",
    "_promote_disk_layers_to_spare_vram",
    "_promote_disk_layers_for_trainer",
    "_trainer_batch",
    "_trainer_offload_replan_skip",
    "replan_auto_offload_for_trainer",
    "_replan_auto_offload_safely",
    "_trainer_optim_name",
    "_trainer_optim_options",
    "_optimizer_outgrows_load_plan",
    "_optimizer_state_bytes",
    "_load_plan_left_out_expert_lora",
    "_host_first_picks",
    "_layer_offload_home_bytes",
    "_shared_layer_param_ids",
    "_host_first_params",
    "_move_layers_to_host",
    "_move_layers_back",
    "_trainer_generates_or_teaches",
    "_host_promotion_swapper",
    "_promote_host_layers_at_step",
    "_host_promotion_run",
    "_promote_host_layers_by_estimate",
    "_arm_measured_host_promotion",
    "_input_tokens",
    "_activation_growth_bytes",
    "_promote_host_layers_measured",
    "_MEASURED_PROMOTION_FLOOR",
    "_MEASURED_PROMOTION_MARGIN",
    "_MEASURED_PROMOTION_MARGIN_SHARE",
    "_demote_host_layers_for_eval",
    "_demote_host_layers_before_eval",
)
N_LAYERS = 8
LOAD_SWAPPED = 6


def _tiny_moe(targets_experts):
    torch.manual_seed(0)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        moe_intermediate_size = 32,
        num_hidden_layers = N_LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        num_experts = 32,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        max_position_embeddings = 128,
    )
    model = transformers.Qwen3MoeForCausalLM(config)
    kwargs = dict(r = 8, lora_alpha = 8, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
    if targets_experts:
        fused = [n for n, p in model.named_parameters() if p.dim() == 3 and ".experts." in n]
        if fused:
            # transformers 5 fuses each layer's experts into 3D parameters.
            kwargs["target_parameters"] = sorted(
                {n.split("layers.")[1].split(".", 1)[1] for n in fused}
            )
        else:
            kwargs["target_modules"] = kwargs["target_modules"] + [
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
    model = peft.get_peft_model(model, peft.LoraConfig(**kwargs))
    model.max_seq_length = 64
    return model


def _layers(model):
    return model.base_model.model.model.layers


def _trainable_bytes(model, state_bytes):
    # The weight plus the optimizer state per trainable parameter.
    return sum(
        p.numel() * (p.element_size() + state_bytes) for p in model.parameters() if p.requires_grad
    )


def _harness(layer_bytes, free_after_load):
    """A card with `free_after_load` bytes free once the load-time swap moved its layers out; every swapped layer
    frees `layer_bytes`. The reserve is the trainable bytes: what the LoRA targets change."""
    mod = ast.parse(SRC)
    nodes = {
        n.name: n
        for n in mod.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES
    }
    nodes.update(
        {
            n.targets[0].id: n
            for n in mod.body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in NAMES
        }
    )
    # Helpers this checkout lacks stay out, so a checkout without the re-plan fails on behaviour, not on a name.
    ns_names = [name for name in NAMES if name in nodes]
    state = types.SimpleNamespace(
        free = free_after_load,
        swaps = [],
        removed = [],
        promoted = [],
        host_promoted = [],
        host_demoted = 0,
        demote_failures = 0,
    )

    def estimate(
        config,
        seq_len,
        batch_size = 1,
        extra_bytes = 0,
        flash_attention = None,
    ):
        return int(extra_bytes)

    def auto(layers, reserve, depth):
        need = reserve - state.free
        n = 0 if need <= 0 else min(len(layers) - 1, -(-need // layer_bytes))
        return list(range(len(layers) - n, len(layers))), 0

    class FakeSwap:
        device = "cuda:0"

        def __init__(
            self,
            layers,
            n,
            depth,
            placement = "spread",
            device = None,
        ):
            self.indices = list(range(n)) if isinstance(n, int) else list(n)
            self.depth = depth
            self.free = {}
            state.swaps.append(self)
            state.free += len(self.indices) * layer_bytes

        @property
        def blocks(self):
            return [
                types.SimpleNamespace(home = "cuda:0", nbytes = lambda: layer_bytes, resident = False)
                for _ in self.indices
            ]

        def host_bytes(self):
            return len(self.indices) * layer_bytes

        def promote_disk_to_vram(self, budgets):
            state.promoted.append(dict(budgets))
            return 0, 0

        def demote_host_promotions(self):
            if state.demote_failures:
                # A failed stream drain: Zoo raises and keeps every card copy.
                state.demote_failures -= 1
                raise RuntimeError("drain failed")
            state.host_demoted += 1
            return 1, 1

        def promote_host_to_vram(self, budgets):
            state.host_promoted.append(dict(budgets))
            return 1, 1

        def remove(self):
            state.removed.append(self)
            state.free -= self.host_bytes()
            self.indices = []

    def attach(
        model,
        indices,
        depth,
        device = None,
    ):
        swapper = FakeSwap(None, indices, depth, device = device)
        swapper.attach_device = device
        _layers(model)._unsloth_block_swap = swapper
        model._unsloth_block_swap = swapper
        return swapper

    ns = {
        "__name__": "unsloth.models._utils",
        "__package__": "unsloth.models",
        "BlockSwap": FakeSwap,
        "is_integrated_unified_memory_gpu": lambda: False,
        "find_decoder_layers": _layers,
        "auto_swap_indices": auto,
        "training_step_bytes": None,
        "_STEP_SURELY_TAKES": 0.85,
        "_MEDIA_COLUMN": re.compile("image|pixel|video|audio|input_features"),
        "np": np,
        "estimate_training_reserve_bytes": estimate,
        "_gguf_planner_view": lambda model: contextlib.nullcontext(),
        "_offload_embedding_for_room": lambda model: False,
        "_check_block_swap": lambda model: None,
        "_new_block_swap": lambda layers, n, depth, placement = "spread", device = None: FakeSwap(
            layers, n, depth, placement, device
        ),
        "_attach_block_swap": attach,
        "_layer_devices": lambda layers: {"cuda:0"},
        "usable_cuda_bytes": lambda device: state.free,
        "host_offload_budget_bytes": None,
        "_block_swap_swappable": None,
        "disk_tier_reason": None,
        "inspect": __import__("inspect"),
        "functools": __import__("functools"),
        "weakref": __import__("weakref"),
        "collections": collections,
        "os": os,
        "_AUTO_OFFLOAD_BATCH_SIZE": 2,
        "EXPERT_LORA_NOTE_ATTR": "_unsloth_auto_offload_expert_lora_note",
        "_PAIRED_FORWARD_TRAINERS": ("DPOTrainer", "ORPOTrainer", "CPOTrainer"),
        "_MULTI_FORWARD_TRAINERS": ("GRPOTrainer", "RLOOTrainer", "PPOTrainer", "OnlineDPOTrainer"),
        "torch": types.SimpleNamespace(
            cuda = types.SimpleNamespace(
                is_available = lambda: True, current_device = lambda: 0, empty_cache = lambda: None
            ),
            device = torch.device,
        ),
    }
    for name in ns_names:
        exec(ast.get_source_segment(SRC, nodes[name]), ns)
    ns["_REPLAN_FAILED_PRINTED"] = False
    return ns, state


def _load_time_plan(ns, model):
    """What from_pretrained(offload_layers = "auto") leaves: LOAD_SWAPPED layers in host RAM, marked as an auto plan."""
    swapper = ns["_new_block_swap"](_layers(model), LOAD_SWAPPED, 2)
    _layers(model)._unsloth_block_swap = swapper
    # The load marks the HF model; get_peft_model sees it through the PEFT wrapper.
    hf_model = model.base_model.model
    hf_model._unsloth_block_swap = swapper
    hf_model._unsloth_offload_layers_load_auto = 2
    return swapper


def _sizes():
    # The load-time plan priced adapters on every expert: with that reserve LOAD_SWAPPED layers had to move out.
    # The load-time planner assumes adamw_8bit (2 bytes of state); get_peft_model, not knowing the optimizer, 12.
    expert_reserve = _trainable_bytes(_tiny_moe(True), 2)
    dense_reserve = _trainable_bytes(_tiny_moe(False), 12)
    assert dense_reserve * 3 < expert_reserve
    layer_bytes = expert_reserve // (LOAD_SWAPPED + 1)
    free_before_swap = expert_reserve - LOAD_SWAPPED * layer_bytes
    return layer_bytes, free_before_swap, dense_reserve


def test_attention_only_adapters_bring_layers_back():
    layer_bytes, free_before_swap, dense_reserve = _sizes()
    ns, state = _harness(layer_bytes, free_before_swap)
    model = _tiny_moe(targets_experts = False)
    _load_time_plan(ns, model)
    # get_peft_model passes 0 when the caller named no count.
    swapper = ns["install_block_swap"](model, 0)
    kept = len(getattr(swapper, "indices", None) or ())
    expected = max(0, -(-(dense_reserve - free_before_swap) // layer_bytes))
    assert kept == expected < LOAD_SWAPPED
    # The card still keeps the attention-only reserve free.
    assert state.free >= dense_reserve
    # The re-planned count is an auto plan the trainer may grow for its real batch.
    assert model._unsloth_offload_layers_auto == 2
    hf_model = model.base_model.model
    assert "_unsloth_offload_layers_load_auto" not in hf_model.__dict__
    # No wrapper level still names the removed load-time swap.
    assert hf_model._unsloth_block_swap is swapper and _layers(model)._unsloth_block_swap is swapper


def test_expert_adapters_keep_the_load_time_plan():
    layer_bytes, free_before_swap, _ = _sizes()
    ns, state = _harness(layer_bytes, free_before_swap)
    model = _tiny_moe(targets_experts = True)
    loaded = _load_time_plan(ns, model)
    assert ns["install_block_swap"](model, 0) is loaded
    assert loaded.indices == list(range(LOAD_SWAPPED)) and not state.removed
    assert getattr(model, "_unsloth_offload_layers_auto", None) is None


def test_explicit_count_or_unmarked_load_is_untouched():
    layer_bytes, free_before_swap, _ = _sizes()
    ns, state = _harness(layer_bytes, free_before_swap)
    model = _tiny_moe(targets_experts = False)
    loaded = _load_time_plan(ns, model)
    assert ns["install_block_swap"](model, 3) is loaded and not state.removed
    # A load with an explicit offload_layers = N carries no auto mark.
    model.base_model.model.__dict__.pop("_unsloth_offload_layers_load_auto", None)
    assert ns["install_block_swap"](model, None) is loaded and not state.removed


def test_restore_that_does_not_fit_keeps_the_plan():
    layer_bytes, free_before_swap, _ = _sizes()
    # Less free than the swapped layers need to come back first.
    ns, state = _harness(layer_bytes, free_before_swap)
    model = _tiny_moe(targets_experts = False)
    loaded = _load_time_plan(ns, model)
    state.free = LOAD_SWAPPED * layer_bytes - 1
    assert ns["install_block_swap"](model, None) is loaded and not state.removed


def test_only_auto_loads_are_marked():
    ns, _ = _harness(1, 0)
    for auto in (True, False):
        model = _tiny_moe(targets_experts = False)
        state = types.SimpleNamespace(layers = _layers(model), indices = [0, 1])
        ns["finish_block_swap_load"](model, state, 2, auto = auto)
        assert (model.__dict__.get("_unsloth_offload_layers_load_auto") == 2) is auto


GiB = 1024**3


class SFTTrainer(types.SimpleNamespace):
    pass


class GRPOTrainer(types.SimpleNamespace):
    pass


def _trainer(
    model,
    batch_size = 2,
    cls = SFTTrainer,
    **kw,
):
    args = types.SimpleNamespace(
        per_device_train_batch_size = batch_size,
        per_device_eval_batch_size = kw.pop("eval_batch_size", 8),
        eval_strategy = kw.pop("eval_strategy", "no"),
        max_length = None,
        world_size = 1,
    )
    return cls(model = model, args = args, optimizer = kw.pop("optimizer", None), **kw)


def _too_big_for_the_card(monkeypatch, free):
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK_TO_VRAM", raising = False)
    ns, state = _harness(4 * GiB, 0)
    model = _tiny_moe(targets_experts = False)
    loaded = _load_time_plan(ns, model)
    state.free = free
    assert ns["install_block_swap"](model, None) is loaded and not state.removed
    return ns, state, model


def _reserve(ns, model, rows):
    return ns["_training_reserve_bytes"](model, batch_size = rows)[0]


def test_too_big_to_replan_gives_spare_vram_to_disk_layers(monkeypatch):
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    assert state.promoted == [] and model._unsloth_offload_disk_to_vram
    ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 2))
    assert state.promoted == [{"cuda:0": 10 * GiB - _reserve(ns, model, 2) - 2 * GiB}]
    ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 2))
    assert len(state.promoted) == 1


def test_spare_vram_follows_the_trainer_batch(monkeypatch):
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    ns["estimate_training_reserve_bytes"] = lambda config, seq_len, batch_size = 1, extra_bytes = 0: (
        int(extra_bytes) + batch_size * GiB
    )
    ns["_promote_disk_layers_for_trainer"](_trainer(model, batch_size = 3))
    assert _reserve(ns, model, 3) == _reserve(ns, model, 2) + GiB
    assert state.promoted == [{"cuda:0": 10 * GiB - _reserve(ns, model, 3) - 2 * GiB}]
    ns2, state2, model2 = _too_big_for_the_card(monkeypatch, 10 * GiB)
    ns2["estimate_training_reserve_bytes"] = ns["estimate_training_reserve_bytes"]
    ns2["_promote_disk_layers_for_trainer"](_trainer(model2, batch_size = 1))
    assert state2.promoted == [{"cuda:0": 10 * GiB - _reserve(ns2, model2, 2) - 2 * GiB}]
    for eval_dataset, rows in ((None, 2), ([0], 4)):
        ns3, state3, model3 = _too_big_for_the_card(monkeypatch, 10 * GiB)
        ns3["estimate_training_reserve_bytes"] = ns["estimate_training_reserve_bytes"]
        trainer = _trainer(
            model3, eval_batch_size = 4, eval_strategy = "steps", eval_dataset = eval_dataset
        )
        ns3["_promote_disk_layers_for_trainer"](trainer)
        assert state3.promoted == [{"cuda:0": 10 * GiB - _reserve(ns3, model3, rows) - 2 * GiB}]


def test_spare_vram_kill_switch_no_room_and_generating_trainers(monkeypatch):
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_TO_VRAM", "0")
    ns["_promote_disk_layers_for_trainer"](_trainer(model))
    assert state.promoted == [] and state.host_promoted == []
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK_TO_VRAM")
    ns, state, model = _too_big_for_the_card(monkeypatch, 2 * GiB)
    ns["_promote_disk_layers_for_trainer"](_trainer(model))
    assert state.promoted == []
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    ns["_promote_disk_layers_for_trainer"](_trainer(model, cls = GRPOTrainer))
    assert state.promoted == []
    # Distributed keeps every rank's plan; a pre-built optimizer is fine (frozen weights only move).
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = _trainer(model)
    trainer.args.world_size = 2
    ns["_promote_disk_layers_for_trainer"](trainer)
    assert state.promoted == []
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    ns["_promote_disk_layers_for_trainer"](_trainer(model, optimizer = object()))
    assert len(state.promoted) == 1


def test_replanned_load_does_not_promote():
    layer_bytes, free_before_swap, _ = _sizes()
    ns, state = _harness(layer_bytes, free_before_swap)
    model = _tiny_moe(targets_experts = False)
    _load_time_plan(ns, model)
    ns["install_block_swap"](model, 0)
    assert not getattr(model, "_unsloth_offload_disk_to_vram", False)
    ns["_promote_disk_layers_for_trainer"](_trainer(model))
    assert state.promoted == []


def test_spare_vram_also_serves_host_ram_layers(monkeypatch):
    """The load priced LoRA on every expert stack; with attention adapters the room left after the real batch's
    reserve also takes host RAM layers. They are copied at the first training step, not in the trainer constructor
    (GKD / GOLD place their teacher after it), and given back before evaluate / predict."""
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = _trainer(model, batch_size = 2)
    ns["_replan_auto_offload_safely"](trainer)
    keep = _reserve(ns, model, 2) + 2 * GiB
    assert state.promoted == [{"cuda:0": 10 * GiB - keep}] and state.host_promoted == []
    # The first step measures free memory then: a teacher placed after the constructor is already counted.
    state.free = 9 * GiB
    ns["_promote_host_layers_at_step"](trainer)
    assert state.host_promoted == [{"cuda:0": 9 * GiB - keep}]
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 1
    # evaluate / predict give the card copies back; the next training step copies them again.
    assert ns["_demote_host_layers_for_eval"](trainer) == 1 and state.host_demoted == 1
    assert ns["_demote_host_layers_for_eval"](trainer) == 0
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 2


def test_host_promotion_at_step_stays_under_the_load_max_memory(monkeypatch):
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    keep = _reserve(ns, model, 2) + 2 * GiB
    allocated = GiB
    cap = keep + allocated + GiB
    ns["torch"].cuda.memory_allocated = lambda device = None: allocated
    model.base_model.model.__dict__["_unsloth_offload_max_memory"] = {0: cap}
    trainer = _trainer(model, batch_size = 2)
    ns["_replan_auto_offload_safely"](trainer)
    assert state.promoted == [{"cuda:0": GiB}]
    ns["_promote_host_layers_at_step"](trainer)
    assert state.host_promoted == [{"cuda:0": GiB}]
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    ns["torch"].cuda.memory_allocated = lambda device = None: allocated
    model.base_model.model.__dict__["_unsloth_offload_max_memory"] = {0: allocated}
    trainer = _trainer(model, batch_size = 2)
    ns["_replan_auto_offload_safely"](trainer)
    ns["_promote_host_layers_at_step"](trainer)
    assert state.promoted == [] and state.host_promoted == []


class GKDTrainer(SFTTrainer):
    pass


@pytest.mark.parametrize(
    "make",
    [
        lambda m: _trainer(m, cls = GRPOTrainer),
        # A distillation trainer is an SFTTrainer: its teacher, not its class name, rules it out.
        lambda m: _trainer(m, cls = GKDTrainer, teacher_model = object()),
        lambda m: _trainer(m, generation_config = object()),
        lambda m: _trainer(m, use_vllm = True),
    ],
)
def test_host_promotion_skips_teachers_and_generation(monkeypatch, make):
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = make(model)
    ns["_replan_auto_offload_safely"](trainer)
    ns["_promote_host_layers_at_step"](trainer)
    assert state.host_promoted == []


def test_host_promotion_needs_room_and_the_zoo_method(monkeypatch):
    ns, state, model = _too_big_for_the_card(monkeypatch, 2 * GiB)
    trainer = _trainer(model)
    ns["_replan_auto_offload_safely"](trainer)
    ns["_promote_host_layers_at_step"](trainer)
    assert state.host_promoted == []
    # Room that only appears after the constructor (memory freed before train()) is used at the first step.
    ns, state, model = _too_big_for_the_card(monkeypatch, 2 * GiB)
    trainer = _trainer(model)
    ns["_replan_auto_offload_safely"](trainer)
    assert state.promoted == []
    state.free = 10 * GiB
    ns["_promote_host_layers_at_step"](trainer)
    assert state.host_promoted == [{"cuda:0": 10 * GiB - _reserve(ns, model, 2) - 2 * GiB}]
    # Without a trainer step nothing moves: a standalone predict() runs with every host layer still in host RAM.
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    ns["_replan_auto_offload_safely"](_trainer(model))
    assert state.host_promoted == []
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    model._unsloth_block_swap.__class__.promote_host_to_vram = None
    try:
        trainer = _trainer(model)
        ns["_replan_auto_offload_safely"](trainer)
        ns["_promote_host_layers_at_step"](trainer)
    finally:
        del model._unsloth_block_swap.__class__.promote_host_to_vram
    assert len(state.promoted) == 1 and state.host_promoted == []


class EvalTrainer(SFTTrainer):
    # Stands in for UnslothSFTTrainer, whose evaluate / predict were bound before any class-level patch.
    def evaluate(self, *args, **kwargs):
        self.calls.append(("evaluate", self.state.host_demoted))
        return "metrics"

    def predict(self, test_dataset, **kwargs):
        self.calls.append(("predict", self.state.host_demoted))
        return test_dataset


def test_evaluate_and_predict_give_promoted_layers_back_first(monkeypatch):
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = _trainer(model, cls = EvalTrainer, calls = [], state = state)
    ns["_replan_auto_offload_safely"](trainer)
    # Nothing promoted yet: the class methods stay as they are.
    assert "predict" not in trainer.__dict__
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 1
    # Marked so layer-major gradient accumulation still accepts the trainer.
    assert (
        trainer.__dict__["predict"]._unsloth_layer_major_safe
        and trainer.__dict__["evaluate"]._unsloth_layer_major_safe
    )
    assert trainer.predict("ds") == "ds" and trainer.calls[-1] == ("predict", 1)
    # Already given back: a second call demotes nothing more.
    assert trainer.evaluate() == "metrics" and trainer.calls[-1] == ("evaluate", 1)
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 2
    assert trainer.evaluate() == "metrics" and trainer.calls[-1] == ("evaluate", 2)
    assert EvalTrainer.__dict__["predict"].__name__ == "predict"


def test_failed_demotion_stays_pending_and_retries(monkeypatch, capsys):
    """A failed drain keeps the card copies: the promotion stays pending, evaluate still runs (with a warning), and
    the next evaluate gives the copies back; the step after that promotes again."""
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = _trainer(model, cls = EvalTrainer, calls = [], state = state)
    ns["_replan_auto_offload_safely"](trainer)
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 1
    state.demote_failures = 1
    assert trainer.evaluate() == "metrics" and trainer.calls[-1] == ("evaluate", 0)
    assert model._unsloth_block_swap.__dict__["_unsloth_host_promoted_now"]
    assert "could not give its promoted layers back before evaluate" in capsys.readouterr().out
    # Still promoted: a training step in between copies nothing more.
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 1
    assert trainer.evaluate() == "metrics" and trainer.calls[-1] == ("evaluate", 1)
    assert not model._unsloth_block_swap.__dict__["_unsloth_host_promoted_now"]
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 2


def test_instance_evaluate_override_is_wrapped_once(monkeypatch):
    """An evaluate / predict set on the trainer instance still gives the promoted layers back first, keeps its own
    behaviour and layer-major mark, and repeated promotions do not stack wrappers."""
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = _trainer(model, cls = EvalTrainer, calls = [], state = state)

    def evaluate(*args, **kwargs):
        trainer.calls.append(("override", state.host_demoted))
        return "own metrics"

    trainer.evaluate = evaluate
    ns["_replan_auto_offload_safely"](trainer)
    ns["_promote_host_layers_at_step"](trainer)
    wrapped = trainer.__dict__["evaluate"]
    assert wrapped is not evaluate and wrapped._unsloth_host_demote_wrapper
    # Unmarked override: layer-major gradient accumulation still sees an unknown instance method.
    assert not wrapped._unsloth_layer_major_safe
    assert trainer.__dict__["predict"]._unsloth_layer_major_safe
    assert trainer.evaluate() == "own metrics" and trainer.calls[-1] == ("override", 1)
    ns["_promote_host_layers_at_step"](trainer)
    assert len(state.host_promoted) == 2
    # Re-installed on the second promotion: the same wrappers, each demoting once per call.
    assert trainer.__dict__["evaluate"] is wrapped
    assert trainer.evaluate() == "own metrics" and trainer.calls[-1] == ("override", 2)
    predict = trainer.__dict__["predict"]
    ns["_demote_host_layers_before_eval"](trainer)
    assert trainer.__dict__["predict"] is predict and trainer.__dict__["evaluate"] is wrapped
    # A marked override keeps its mark.
    marked = lambda *a, **k: "marked"
    marked._unsloth_layer_major_safe = True
    trainer2 = _trainer(model, cls = EvalTrainer, calls = [], state = state)
    trainer2.evaluate = marked
    ns["_demote_host_layers_before_eval"](trainer2)
    assert (
        trainer2.__dict__["evaluate"]._unsloth_layer_major_safe and trainer2.evaluate() == "marked"
    )


def test_no_room_at_first_step_retries_in_a_later_train_run(monkeypatch):
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = _trainer(model)
    trainer.state = types.SimpleNamespace()
    ns["_replan_auto_offload_safely"](trainer)
    state.free = 1 * GiB
    assert ns["_promote_host_layers_at_step"](trainer) == 0
    state.free = 10 * GiB
    assert ns["_promote_host_layers_at_step"](trainer) == 0 and state.host_promoted == []
    trainer.state = types.SimpleNamespace()
    assert ns["_promote_host_layers_at_step"](trainer) == 1
    assert len(state.host_promoted) == 1


def test_host_promotion_wraps_outside_layer_major():
    tree = ast.parse(SRC)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "patch_gradient_accumulation_fix"
    )
    lines = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name == "patch_layer_major_gradient_accumulation":
                lines.setdefault("layer_major", node.lineno)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Attribute) and t.attr == "_unsloth_host_promotion_wrapped":
                    lines.setdefault("promotion", node.lineno)
    assert set(lines) == {"layer_major", "promotion"}
    assert lines["promotion"] > lines["layer_major"]


def _measured_card(
    ns,
    state,
    allocated,
    peak,
    reserved,
    total = 16 * GiB,
):
    cuda = ns["torch"].cuda
    cuda.memory_allocated = lambda device = None: allocated
    cuda.max_memory_allocated = lambda device = None: peak
    cuda.memory_reserved = lambda device = None: reserved
    cuda.get_device_properties = lambda device = None: types.SimpleNamespace(total_memory = total)


def _armed(
    monkeypatch,
    free_at_init = 10 * GiB,
    **kw,
):
    monkeypatch.delenv("UNSLOTH_OFFLOAD_MEASURED_PROMOTION", raising = False)
    ns, state, model = _too_big_for_the_card(monkeypatch, free_at_init)
    trainer = _trainer(model, **kw)
    trainer.state = types.SimpleNamespace(global_step = 0)
    ns["_replan_auto_offload_safely"](trainer)
    return ns, state, model, trainer


def _step_inputs(tokens):
    return {"input_ids": torch.zeros(1, tokens, dtype = torch.long)}


def test_measured_promotion_uses_the_room_the_first_step_left(monkeypatch):
    """The estimate prices the step high: after two optimizer steps, the room the second left unused takes more host RAM
    layers, less the step's measured need and a margin; nothing moves before that step has run."""
    ns, state, model, trainer = _armed(monkeypatch)
    plan = model._unsloth_block_swap.__dict__["_unsloth_measured_promotion"]
    estimate = plan["reserve"]
    seq = plan["tokens"]
    state.free = 1 * GiB  # no room for the estimate-priced copy at the first step
    assert ns["_promote_host_layers_at_step"](trainer, _step_inputs(seq)) == 0
    assert state.host_promoted == []
    # Step 1 done: its peak came before the optimizer state existed, so it is not measured yet.
    trainer.state.global_step = 1
    state.free = 8 * GiB
    _measured_card(ns, state, 5 * GiB, 6 * GiB, 5 * GiB)
    ns["_promote_host_layers_at_step"](trainer, _step_inputs(seq))
    assert plan.get("done") is not True
    state.host_promoted.clear()
    # Step 2 done: 8 GiB usable, the step peaked 1 GiB above what it holds (more than a third of the estimate).
    trainer.state.global_step = 2
    state.free = 8 * GiB
    held = 5 * GiB
    _measured_card(ns, state, held, held + 1 * GiB, held + 256 * 1024**2)
    assert ns["_promote_host_layers_at_step"](trainer, _step_inputs(seq)) == 1
    need = max(1 * GiB, estimate // 3)
    assert state.host_promoted == [{"cuda:0": 8 * GiB - need - 1536 * 1024**2}]
    # Once per run.
    assert ns["_promote_host_layers_at_step"](trainer, _step_inputs(seq)) == 0
    assert len(state.host_promoted) == 1


def test_measured_promotion_counts_cached_blocks_and_longer_batches(monkeypatch):
    """A reset peak counter still leaves the allocator's cached blocks; a measured step shorter than the trainer's
    longest batch keeps the estimate's growth to it, even after a longer first step (that one peaked before the
    optimizer state existed, so the measured peak does not cover its length)."""
    ns, state, model, trainer = _armed(monkeypatch)
    plan = model._unsloth_block_swap.__dict__["_unsloth_measured_promotion"]
    plan["reserve"] = 0
    grown = {"n": 0}

    def estimate(
        config,
        seq_len,
        batch_size = 1,
        extra_bytes = 0,
        flash_attention = None,
    ):
        grown["n"] += 1
        return int(seq_len) * 1024

    ns["estimate_training_reserve_bytes"] = estimate
    state.free = 1 * GiB
    ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"]))
    trainer.state.global_step = 1
    ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"] // 4))
    assert plan["seen"] == plan["tokens"] // 4
    trainer.state.global_step = 2
    state.free = 8 * GiB
    held = 5 * GiB
    _measured_card(ns, state, held, held, held + 2 * GiB)
    assert ns["_promote_host_layers_at_step"](trainer, None) == 1
    growth = (plan["tokens"] - plan["tokens"] // 4) * 1024
    assert state.host_promoted == [{"cuda:0": 8 * GiB - 2 * GiB - growth - 1536 * 1024**2}]


def test_measured_promotion_leaves_a_tight_card_and_its_switches_alone(monkeypatch):
    ns, state, model, trainer = _armed(monkeypatch)
    state.free = 3 * GiB // 4
    assert ns["_promote_host_layers_at_step"](trainer, None) == 0
    trainer.state.global_step = 2
    # 0.75 GiB usable: the 0.5 GiB step peak and the 1.5 GiB margin leave nothing.
    state.free = 3 * GiB // 4
    _measured_card(ns, state, 5 * GiB, 5 * GiB + GiB // 2, 5 * GiB)
    assert ns["_promote_host_layers_at_step"](trainer, None) == 0 and state.host_promoted == []
    # Kill switch, at arm time.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_MEASURED_PROMOTION", "0")
    ns, state, model = _too_big_for_the_card(monkeypatch, 10 * GiB)
    trainer = _trainer(model)
    ns["_replan_auto_offload_safely"](trainer)
    assert "_unsloth_measured_promotion" not in model._unsloth_block_swap.__dict__
    monkeypatch.delenv("UNSLOTH_OFFLOAD_MEASURED_PROMOTION")
    # Generating / teaching trainers keep every host RAM layer where it is.
    ns, state, model, trainer = _armed(monkeypatch, cls = GRPOTrainer)
    assert "_unsloth_measured_promotion" not in model._unsloth_block_swap.__dict__
    ns, state, model, trainer = _armed(monkeypatch, teacher_model = object())
    ns["_promote_host_layers_at_step"](trainer, None)
    trainer.state.global_step = 2
    state.free = 8 * GiB
    _measured_card(ns, state, 5 * GiB, 5 * GiB, 5 * GiB)
    assert ns["_promote_host_layers_at_step"](trainer, None) == 0 and state.host_promoted == []


def test_measured_promotion_measures_again_after_an_evaluate(monkeypatch):
    ns, state, model, trainer = _armed(monkeypatch, cls = EvalTrainer, calls = [], state = None)
    trainer.state = types.SimpleNamespace(global_step = 0, host_demoted = 0)
    plan = model._unsloth_block_swap.__dict__["_unsloth_measured_promotion"]
    state.free = 1 * GiB
    ns["_promote_host_layers_at_step"](trainer, None)
    trainer.state.global_step = 1
    ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"]))
    assert plan["seen"] == plan["tokens"]
    trainer.state.global_step = 2
    state.free = 8 * GiB
    _measured_card(ns, state, 5 * GiB, 5 * GiB, 5 * GiB)
    ns["_promote_host_layers_at_step"](trainer, None)
    first = len(state.host_promoted)
    assert first >= 1
    trainer.state.global_step = 3
    trainer.evaluate()
    assert state.host_demoted == 1
    # The lengths seen before the evaluate do not describe the step measured after it.
    assert plan["seen"] == 0 and not plan["done"]
    # The first step after the evaluate copies by the estimate; the one after it measures again.
    ns["_promote_host_layers_at_step"](trainer, None)
    n = len(state.host_promoted)
    trainer.state.global_step = 4
    ns["_promote_host_layers_at_step"](trainer, None)
    assert len(state.host_promoted) == n + 1


def test_replanned_auto_plan_still_gets_the_first_step_copy(monkeypatch):
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK_TO_VRAM", raising = False)
    dense_reserve = _sizes()[2]
    layer_bytes = dense_reserve // 3
    ns, state = _harness(layer_bytes, dense_reserve - (3 * layer_bytes) // 2)
    model = _tiny_moe(targets_experts = False)
    _load_time_plan(ns, model)
    swapper = ns["install_block_swap"](model, 0)
    assert swapper is not None and 0 < len(swapper.indices) < LOAD_SWAPPED
    assert not getattr(model, "_unsloth_offload_disk_to_vram", False)
    trainer = _trainer(model)
    ns["_replan_auto_offload_safely"](trainer)
    swapper = model._unsloth_block_swap
    keep = swapper.__dict__.get("_unsloth_host_promotion_keep")
    assert keep is not None and keep >= 2 * GiB
    state.free = keep + 3 * GiB
    assert ns["_promote_host_layers_at_step"](trainer) == 1
    assert state.host_promoted == [{"cuda:0": 3 * GiB}]


def test_measured_promotion_waits_for_a_step_of_this_run_and_reads_batch_encodings(monkeypatch):
    """A run resumed from a checkpoint starts past step 1: its first step is not measured yet. A BatchEncoding
    (a UserDict, not a dict) still gives the measured step's token count."""
    ns, state, model, trainer = _armed(monkeypatch)
    plan = model._unsloth_block_swap.__dict__["_unsloth_measured_promotion"]
    trainer.state.global_step = 50
    state.free = 1 * GiB
    held = 5 * GiB
    _measured_card(ns, state, held, held + 1 * GiB, held)
    inputs = collections.UserDict(_step_inputs(plan["tokens"] // 2))
    assert ns["_promote_host_layers_at_step"](trainer, inputs) == 0
    assert plan["seen"] == 0 and not plan.get("done")
    trainer.state.global_step = 51
    assert ns["_promote_host_layers_at_step"](trainer, inputs) == 0 and not plan.get("done")
    assert plan["seen"] == plan["tokens"] // 2
    trainer.state.global_step = 52
    state.free = 8 * GiB
    assert ns["_promote_host_layers_at_step"](trainer, inputs) == 1 and plan["done"]


def test_measured_promotion_charges_full_growth_for_an_unknown_batch(monkeypatch):
    """A measured step whose batch length is unknown keeps the estimate's growth from one token to the longest batch."""
    ns, state, model, trainer = _armed(monkeypatch)
    plan = model._unsloth_block_swap.__dict__["_unsloth_measured_promotion"]
    plan["reserve"] = 0
    ns["estimate_training_reserve_bytes"] = (
        lambda config, seq_len, batch_size = 1, **kw: int(seq_len) * 1024
    )
    state.free = 1 * GiB
    ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"]))
    trainer.state.global_step = 1
    ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"]))
    ns["_promote_host_layers_at_step"](trainer, [[1, 2, 3]])
    assert plan["seen"] == -1
    trainer.state.global_step = 2
    state.free = 8 * GiB
    held = 5 * GiB
    _measured_card(ns, state, held, held + 1 * GiB, held)
    assert ns["_promote_host_layers_at_step"](trainer, None) == 1
    growth = (plan["tokens"] - 1) * 1024
    assert state.host_promoted == [{"cuda:0": 8 * GiB - 1 * GiB - growth - 1536 * 1024**2}]


def test_measured_promotion_prices_growth_per_card(monkeypatch):
    """The growth to the longest batch is estimated for the card holding the layers (its flash attention workspace),
    not the current one."""
    ns, state, model, trainer = _armed(monkeypatch)
    plan = model._unsloth_block_swap.__dict__["_unsloth_measured_promotion"]
    plan["reserve"] = 0
    devices = []

    def estimate(
        config,
        seq_len,
        batch_size = 1,
        device = None,
        **kw,
    ):
        devices.append(device)
        return int(seq_len) * (2048 if device == "cuda:0" else 1024)

    ns["estimate_training_reserve_bytes"] = estimate
    state.free = 1 * GiB
    ns["_promote_host_layers_at_step"](trainer, None)
    trainer.state.global_step = 1
    ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"] // 4))
    trainer.state.global_step = 2
    state.free = 8 * GiB
    held = 5 * GiB
    _measured_card(ns, state, held, held + 1 * GiB, held)
    assert ns["_promote_host_layers_at_step"](trainer, None) == 1
    assert set(devices) == {"cuda:0"}
    growth = (plan["tokens"] - plan["tokens"] // 4) * 2048
    assert state.host_promoted == [{"cuda:0": 8 * GiB - 1 * GiB - growth - 1536 * 1024**2}]


def test_measured_promotion_retries_in_a_later_train_run(monkeypatch):
    """A run whose card had no room measures again in the next train() (each builds a new TrainerState)."""
    ns, state, model, trainer = _armed(monkeypatch)
    plan = model._unsloth_block_swap.__dict__["_unsloth_measured_promotion"]
    state.free = 1 * GiB
    held = 5 * GiB
    _measured_card(ns, state, held, held + 1 * GiB, held)
    for step in (0, 1, 2):
        trainer.state.global_step = step
        assert ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"])) == 0
    assert plan["done"] and state.host_promoted == []
    trainer.state = types.SimpleNamespace(global_step = 0)
    for step in (0, 1):
        trainer.state.global_step = step
        assert ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"])) == 0
    state.free = 8 * GiB
    trainer.state.global_step = 2
    assert ns["_promote_host_layers_at_step"](trainer, _step_inputs(plan["tokens"])) == 1


def test_measured_promotion_switch_off_drops_a_pending_plan(monkeypatch):
    """Arming again with UNSLOTH_OFFLOAD_MEASURED_PROMOTION=0 leaves no earlier plan behind to copy."""
    ns, state, model, trainer = _armed(monkeypatch)
    swapper = model._unsloth_block_swap
    assert "_unsloth_measured_promotion" in swapper.__dict__
    monkeypatch.setenv("UNSLOTH_OFFLOAD_MEASURED_PROMOTION", "0")
    assert ns["_arm_measured_host_promotion"](trainer) is None
    assert "_unsloth_measured_promotion" not in swapper.__dict__
    state.free = 1 * GiB
    held = 5 * GiB
    _measured_card(ns, state, held, held, held)
    for step in (0, 1, 2):
        trainer.state.global_step = step
        state.free = 8 * GiB if step == 2 else 1 * GiB
        assert ns["_promote_host_layers_at_step"](trainer, None) == 0
    assert state.host_promoted == []
