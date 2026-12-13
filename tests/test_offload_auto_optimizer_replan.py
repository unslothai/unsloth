# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Auto offload re-plans for optimizers heavier than adamw_8bit, with the GPU side (free memory, BlockSwap) faked."""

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
    # Reserve = trainable * (4-byte grad + state): adamw_8bit 6n, torch AdamW 16n.
    layer_bytes = layer_n * n
    ns, state = base._harness(layer_bytes, free_n * n - LOAD_SWAPPED * layer_bytes)
    swapper = ns["_new_block_swap"](base._layers(model), LOAD_SWAPPED, 2)
    base._layers(model)._unsloth_block_swap = swapper
    hf_model = model.base_model.model
    hf_model._unsloth_block_swap = swapper
    hf_model._unsloth_offload_layers_load_auto = 2
    if expert_note is not None:
        hf_model._unsloth_auto_offload_expert_lora_note = expert_note
    assert state.free == free_n * n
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
    state.free = 7 * n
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
        "paged_ademamix_32bit": 12,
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
    ns, _ = base._harness(1, 0)
    ns["_state_size_module"] = _state_size
    price = ns["_optimizer_state_bytes"]
    small = [torch.zeros(16, 64, requires_grad = True)]
    big = [torch.zeros(16, 4096, requires_grad = True)]
    assert price(small, "adamw_4bit_unsloth") == price(small, "adamw_torch_4bit") == 8 * 16 * 64
    assert price(big, "adamw_4bit_unsloth") < 2 * 16 * 4096 <= price(big, "adamw_8bit")
    assert price(small, "adamw_8bit") == 2 * 16 * 64  # the 8-bit pricing is unchanged


def test_4bit_adamw_fp32_fallback_re_plans():
    # Raise the floor past every adapter: adapter shapes differ across transformers / PEFT versions.
    ns, state, model, loaded, n = _setup()
    ns["_state_size_module"] = _state_size
    trainer = _trainer(model, "adamw_torch")
    trainer.args.optim_args = "unsloth_adamw_4bit=True,min_4bit_numel=1000000000"
    swapper = ns["_replan_auto_offload_safely"](trainer)
    assert state.removed == [loaded] and len(swapper.indices) > LOAD_SWAPPED


def test_4bit_adamw_that_quantizes_prices_below_8bit():
    ns, _ = base._harness(1, 0)
    ns["_state_size_module"] = _state_size
    price = ns["_optimizer_state_bytes"]
    big = [torch.zeros(64, 4096, requires_grad = True)]
    args = types.SimpleNamespace(
        optim = "adamw_torch", optim_args = "unsloth_adamw_4bit=True,min_4bit_numel=0"
    )
    assert price(big, "adamw_4bit_unsloth", args = args) < price(big, "adamw_8bit")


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


def test_muon_8bit_prices_small_tensors_at_full_precision():
    # 8-bit momentum needs 1M+ elements: LoRA-sized matrices keep fp32 momentum.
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


def test_rmsprop_options_add_their_buffers():
    ns, _ = base._harness(1, 0)
    price = ns["_optimizer_state_bytes"]
    p = [torch.zeros(16, 64, requires_grad = True)]
    n = 16 * 64
    assert price(p, "torch.optim.rmsprop.rmsprop") == 8 * n
    assert price(p, "torch.optim.rmsprop.rmsprop", options = {"momentum": 0.9}) == 12 * n
    assert (
        price(p, "torch.optim.rmsprop.rmsprop", options = {"momentum": 0.9, "centered": True})
        == 16 * n
    )


def test_torchao_adam_low_bit_classes_use_their_layouts():
    ns, _ = base._harness(1, 0)
    ns["_state_size_module"] = _state_size
    name, price = ns["_trainer_optim_name"], ns["_optimizer_state_bytes"]
    trainer = lambda cls: types.SimpleNamespace(  # noqa: E731
        args = types.SimpleNamespace(optim = "adamw_torch"), optimizer_cls_and_kwargs = (cls, {})
    )
    small = [torch.zeros(16, 64, requires_grad = True)]
    for cls_name in ("Adam4bit", "AdamFp8", "AdamW4bit", "AdamWFp8"):
        optim = name(trainer(type(cls_name, (), {"__module__": "torchao.optim.adam"})))
        assert optim.startswith("adamw_torch_"), (cls_name, optim)
        assert price(small, optim) == 8 * 16 * 64


def test_expert_adapters_the_load_left_out_re_plan_even_with_adamw_8bit(capsys):
    note = "LoRA on every expert stack would need 9.36 GiB more"
    ns, state, model, loaded, n = _setup(layer_n = 2, free_n = 5, expert_note = note)
    swapper = ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert state.removed == [loaded]
    # After the 4n restore 1n is free, 6n is needed: ceil(5n / 2n) = 3 more layers.
    assert sorted(swapper.indices) == [0, 1, 5, 6, 7] and state.free >= 6 * n
    assert "re-planned" in capsys.readouterr().out


def test_same_shortfall_without_the_note_keeps_the_plan():
    ns, state, model, loaded, n = _setup(layer_n = 2, free_n = 5)
    ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert model._unsloth_block_swap is loaded and loaded.indices == [0, 1] and not state.removed


def test_expert_note_with_room_to_spare_keeps_the_plan():
    ns, state, model, loaded, n = _setup(
        expert_note = "LoRA on every expert stack would need 1 GiB more"
    )
    ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert model._unsloth_block_swap is loaded and loaded.indices == [0, 1] and not state.removed


def _host_first(ns, state, n, layer_n):
    moved = []

    def move(layers, picks):
        moved.extend(picks)
        state.free += len(picks) * layer_n * n
        return {i: "cuda:0" for i in picks}

    ns["_shared_layer_param_ids"] = lambda layers: set()
    ns["_layer_offload_home_bytes"] = lambda layer, **kw: ("cuda:0", layer_n * n)
    ns["_move_layers_to_host"] = move
    ns["_move_layers_back"] = lambda layers, homes: None
    ns["_HOST_FIRST_MARGIN"] = 0
    return moved


def test_expert_adapters_re_plan_without_room_to_restore_moves_layers_out_first(capsys):
    note = "LoRA on every expert stack would need 9.36 GiB more"
    ns, state, model, loaded, n = _setup(layer_n = 4, free_n = 5, expert_note = note)
    moved = _host_first(ns, state, n, 4)
    swapper = ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    # One more layer (the one farthest from the swapped ones) leaves before the restore: 5n + 4n covers 8n.
    assert moved == [7] and state.removed == [loaded]
    assert sorted(swapper.indices) == [0, 1, 7]
    assert swapper.attach_device == "cuda:0"
    assert "1 -> " not in capsys.readouterr().out


def test_host_first_without_host_ram_for_the_picks_keeps_the_plan(capsys):
    note = "LoRA on every expert stack would need 9.36 GiB more"
    ns, state, model, loaded, n = _setup(layer_n = 4, free_n = 5, expert_note = note)
    moved = _host_first(ns, state, n, 4)
    ns["_auto_offload_host_bytes"] = lambda layers, picks: len(picks) * 4 * n
    ns["host_offload_budget_bytes"] = lambda: 4 * n - 1
    assert ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit")) is loaded
    assert not moved and not state.removed
    assert "get_peft_model(offload_layers =" in capsys.readouterr().out
    ns["host_offload_budget_bytes"] = lambda: 4 * n
    ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert moved == [7] and state.removed == [loaded]


def test_host_first_attach_failure_restores_the_old_plan_before_the_picks(capsys):
    note = "LoRA on every expert stack would need 9.36 GiB more"
    ns, state, model, loaded, n = _setup(layer_n = 4, free_n = 5, expert_note = note)
    _host_first(ns, state, n, 4)
    events, attach = [], ns["_attach_block_swap"]

    def failing_attach(model, indices, depth, **kw):
        events.append(("attach", sorted(indices)))
        if kw.get("device") is not None:
            raise RuntimeError("host RAM")
        return attach(model, indices, depth)

    ns["_attach_block_swap"] = failing_attach
    ns["_move_layers_back"] = lambda layers, homes: events.append(("back", sorted(homes)))
    ns["_replan_auto_offload_safely"](_trainer(model, "adamw_8bit"))
    assert events == [("attach", [0, 1, 7]), ("attach", [0, 1]), ("back", [7])]
    assert sorted(model._unsloth_block_swap.indices) == [0, 1]


def test_host_first_picks_spread_and_keep_a_layer_per_card():
    ns, state, model, loaded, n = _setup()
    _host_first(ns, state, n, 1)
    picks = ns["_host_first_picks"]
    layers = list(range(8))
    home = "cuda:0"
    assert picks(layers, [0, 1], {"cuda:0": 4}, {"cuda:0": 2}, 0, margin = 0, home = home)
    got = picks(layers, [0, 1], {"cuda:0": 3 * n + 1}, {"cuda:0": 0}, 0, margin = 0, home = home)
    assert len(got) == 4 and 7 in got and not set(got) & {0, 1}
    assert picks(layers, [0, 1], {"cuda:0": 100 * n}, {"cuda:0": 0}, 0, margin = 0, home = home) is None
    assert picks(layers, [0, 1], {"cuda:0": 4}, {"cuda:0": 2}, 0, margin = 0) is None


def test_host_first_picks_never_grow_the_slot_pool():
    # A layer bigger than every swapped block would need a bigger slot than the pool priced.
    ns, state, model, loaded, n = _setup()
    sizes = {i: ("cuda:0", 2 * n if i in (6, 7) else n) for i in range(8)}
    ns["_shared_layer_param_ids"] = lambda layers: set()
    ns["_layer_offload_home_bytes"] = lambda layer, **kw: sizes[layer]
    picks = ns["_host_first_picks"]
    got = picks(
        list(range(8)),
        [0, 1],
        {"cuda:0": 2 * n},
        {"cuda:0": n},
        0,
        margin = 0,
        home = "cuda:0",
        max_bytes = n,
    )
    assert got and not set(got) & {6, 7}
    sizes.update({i: ("cuda:0", 2 * n) for i in range(2, 8)})
    assert (
        picks(
            list(range(8)),
            [0, 1],
            {"cuda:0": 2 * n},
            {"cuda:0": n},
            0,
            margin = 0,
            home = "cuda:0",
            max_bytes = n,
        )
        is None
    )


def test_failed_host_copy_puts_the_moved_weights_back():
    ns, _ = base._harness(1, 0)
    ns["torch"] = torch
    calls = []

    class P:
        def __init__(self, fail):
            self.fail, self.where = fail, "cuda"

        @property
        def device(self):
            return types.SimpleNamespace(type = self.where)

        @property
        def data(self):
            return self

        @data.setter
        def data(self, value):
            pass

        def to(self, target):
            if target == "cpu" and self.fail:
                raise RuntimeError("host OOM")
            calls.append(target)
            self.where = "cpu" if target == "cpu" else "cuda"
            return self

    # The third weight was in host RAM before staging (a prepared GGUF block): the undo leaves it there.
    layers = {3: [P(False), P(True)]}
    host = P(False)
    host.where = "cpu"
    layers[3].insert(0, host)
    ns["_block_swap_swappable"] = lambda layer: [(str(k), p) for k, p in enumerate(layer)]
    ns["_shared_layer_param_ids"] = lambda layers: set()
    with pytest.raises(RuntimeError):
        ns["_move_layers_to_host"](layers, [3])
    assert layers[3][1].where == "cuda" and calls[0] == "cpu" and len(calls) == 2
    assert host.where == "cpu"


def test_host_first_leaves_weights_other_layers_share_on_the_card():
    # BlockSwap keeps a weight two decoder layers hold on the card: staging must not move it either.
    ns, _ = base._harness(1, 0)
    ns["torch"] = torch
    tied = torch.nn.Parameter(torch.ones(4), requires_grad = False)
    layers = []
    for _ in range(3):
        layer = torch.nn.Module()
        layer.own = torch.nn.Parameter(torch.ones(8), requires_grad = False)
        layers.append(layer)
    layers[0].tied, layers[2].tied = tied, tied
    shared = ns["_shared_layer_param_ids"](layers)
    assert shared == {id(tied)}
    assert [id(p) for p in ns["_host_first_params"](layers[2], shared)] == [id(layers[2].own)]


def test_host_first_picks_only_help_the_swappers_card():
    ns, state, model, loaded, n = _setup()
    sizes = {i: ("cuda:0" if i < 4 else "cuda:1", n) for i in range(8)}
    layers = list(range(8))
    ns["_shared_layer_param_ids"] = lambda layers: set()
    ns["_layer_offload_home_bytes"] = lambda layer, **kw: sizes[layer]
    picks = ns["_host_first_picks"]
    free = {"cuda:0": 4 * n, "cuda:1": n}
    one = picks(layers, [3, 7], {"cuda:1": 2 * n}, free, 0, margin = 0, home = "cuda:1")
    assert one and all(i >= 4 for i in one)
    both = {"cuda:0": 2 * n, "cuda:1": 2 * n}
    free = {"cuda:0": n, "cuda:1": n}
    assert picks(layers, [3, 7], both, free, 0, margin = 0, home = "cuda:1") is None
    free = {"cuda:0": n, "cuda:1": 4 * n}
    assert picks(layers, [3, 7], {"cuda:0": 2 * n}, free, 0, margin = 0, home = "cuda:1") is None
