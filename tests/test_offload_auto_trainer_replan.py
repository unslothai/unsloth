# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast, inspect, os, re, types, weakref

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(HERE, "unsloth", "models", "_utils.py")
NAMES = (
    "_kept_decoded_bytes",
    "_within_host_ram",
    "_training_reserve_bytes",
    "_outgrows_load_plan",
    "_drop_layer_int8",
    "_trainer_evaluates",
    "_rows_with_eval",
    "_tokenized_row_lengths",
    "_known_row_tokens",
    "_grow_auto_swap",
    "_note_auto_replan",
    "_gguf_planner_view",
    "_auto_block_swap_indices",
    "install_block_swap",
    "auto_plan_depth",
    "_attach_block_swap",
    "_layer_devices",
    "_replan_auto_offload_safely",
    "_trainer_offload_replan_skip",
    "replan_auto_offload_for_trainer",
    "_replan_load_auto_offload_for_adapters",
    "_wrapper_chain",
    "_offload_device_caps",
    "_capped_usable_bytes",
    "_offload_free_bytes",
    "_optimizer_state_bytes_per_param",
    "_auto_offload_host_bytes",
    "_auto_offload_too_big_message",
    "AutoOffloadDoesNotFit",
    "_step_cannot_fit",
    "_trainer_batch",
    "_promote_disk_layers_for_trainer",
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
)
GIB = 2**30
SRC = open(UTILS, encoding = "utf-8").read()


def _load(
    *,
    free = 100 * GIB,
    per_row = GIB,
    cuda = True,
    pick = None,
    left = 0,
    host_budget = None,
    disk_tier = False,
):
    """The planner swaps ceil((reserve - free) / 1 GiB) layers; each frees 1 GiB."""
    mod = ast.parse(SRC)
    nodes = {
        n.name: n
        for n in mod.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES
    }
    assert set(nodes) == set(NAMES), f"missing from _utils.py: {set(NAMES) - set(nodes)}"
    nodes.update(
        (n.name, n)
        for n in mod.body
        if isinstance(n, ast.FunctionDef) and n.name == "_offload_restore_bytes"
    )
    state = types.SimpleNamespace(
        free = free,
        free_by = {},
        homes = {},
        estimates = [],
        extras = [],
        swaps = [],
        removed = [],
        fail = 0,
        layer_devices = {"cuda:0"},
        resident = False,
        idle_slot_bytes = 0,
        slabs = [],
    )

    def estimate(
        config,
        seq_len,
        batch_size = 1,
        extra_bytes = 0,
        flash_attention = None,
    ):
        state.estimates.append((seq_len, batch_size))
        state.extras.append(extra_bytes)
        return batch_size * per_row

    def auto(layers, reserve, depth):
        if pick is not None:
            return pick, left
        need = reserve - state.free
        n = 0 if need <= 0 else min(len(layers) - 1, -(-need // GIB))
        return list(range(len(layers) - n, len(layers))), 0

    class FakeSwap:
        device = "cuda:0"

        def __init__(
            self,
            layers,
            n,
            depth,
            placement = "tail",
        ):
            if state.fail:
                state.fail -= 1
                raise RuntimeError("pinned allocation failed")
            self.indices = list(range(n)) if isinstance(n, int) else list(n)
            self.depth = depth
            state.swaps.append(self)
            state.free += len(self.indices) * GIB

        @property
        def blocks(self):
            return [
                types.SimpleNamespace(
                    home = state.homes.get(i, "cuda:0"), nbytes = lambda: GIB, resident = state.resident
                )
                for i in self.indices
            ]

        @property
        def free(self):
            buf = types.SimpleNamespace(numel = lambda: state.idle_slot_bytes, element_size = lambda: 1)
            out = {"sig": [({"cuda:0": buf}, None)]} if state.idle_slot_bytes else {}
            if state.slabs:
                out[("shared", "key")] = list(state.slabs)
            return out

        def host_bytes(self):
            return len(self.indices) * GIB

        def remove(self):
            state.removed.append(self)
            state.free -= self.host_bytes()
            self.indices = []

    ns = {
        # _utils.py's identity, so the exec'd functions' relative imports resolve.
        "__name__": "unsloth.models._utils",
        "__package__": "unsloth.models",
        "is_moe_model": lambda m: False,
        "is_integrated_unified_memory_gpu": lambda: False,
        "BlockSwap": FakeSwap,
        "build_host_layers": object(),
        "find_decoder_layers": lambda m: m.layers,
        "auto_swap_indices": auto,
        "_offload_embedding_for_room": lambda model: False,
        "_check_block_swap": lambda model: None,
        "_new_block_swap": lambda layers, n, depth, placement: FakeSwap(
            layers, n, depth, placement
        ),
        "training_step_bytes": None,
        "decoded_layer_bytes": None,
        "plan_margin": lambda device = None: 0,
        "_STEP_SURELY_TAKES": 0.85,
        "_MEDIA_COLUMN": re.compile("image|pixel|video|audio|input_features"),
        "np": np,
        "estimate_training_reserve_bytes": estimate,
        "host_offload_budget_bytes": None if host_budget is None else (lambda: host_budget),
        "_block_swap_swappable": None,
        "disk_tier_reason": lambda: None if disk_tier else "UNSLOTH_OFFLOAD_DISK=0",
        "inspect": inspect,
        "re": re,
        "usable_cuda_bytes": lambda device: state.free_by.get(device, state.free),
        "_AUTO_OFFLOAD_BATCH_SIZE": 2,
        "EXPERT_LORA_NOTE_ATTR": "_unsloth_auto_offload_expert_lora_note",
        "torch": types.SimpleNamespace(cuda = types.SimpleNamespace(is_available = lambda: cuda)),
    }
    for node in nodes.values():
        exec(ast.get_source_segment(SRC, node), ns)
    ns["_layer_devices"] = lambda layers: set(state.layer_devices)
    exec("_REPLAN_FAILED_PRINTED = False", ns)
    exec(
        '_PAIRED_FORWARD_TRAINERS = ("DPOTrainer", "ORPOTrainer", "CPOTrainer", "RewardTrainer")',
        ns,
    )
    exec('_MULTI_FORWARD_TRAINERS = ("GRPOTrainer", "RLOOTrainer", "OnlineDPOTrainer")', ns)
    return ns, state


class _Layers(list):
    pass


class _Layer:
    """A decoder layer: like nn.Module, `modules()` yields itself and its submodules (one GGUF base here)."""

    def __init__(self, name):
        self.name = name
        self.base = types.SimpleNamespace()

    def modules(self):
        return [self, self.base]


class _Model:
    config = None
    max_seq_length = 2048

    def __init__(self, n = 8):
        self.layers = _Layers(_Layer(f"L{i}") for i in range(n))

    def parameters(self):
        return []

    def modules(self):
        return [self]


def _trainer(
    model,
    batch_size = 8,
    **kw,
):
    args = types.SimpleNamespace(
        per_device_train_batch_size = batch_size,
        max_length = kw.pop("max_length", None),
        world_size = kw.pop("world_size", 1),
    )
    return types.SimpleNamespace(model = model, args = args, optimizer = kw.pop("optimizer", None), **kw)


def test_batch_size_reaches_the_estimate():
    ns, state = _load()
    reserve, seq_len = ns["_training_reserve_bytes"](_Model(), 512, batch_size = 4)
    assert (reserve, seq_len) == (4 * GIB, 512)
    assert state.estimates[-1] == (512, 4)
    ns["_training_reserve_bytes"](_Model())
    assert state.estimates[-1] == (2048, 1)


def test_attach_time_auto_plans_for_batch_two():
    ns, state = _load(free = 10 * GIB)
    ns["install_block_swap"](_Model(), "auto")
    assert state.estimates[-1] == (2048, 2)


def test_only_attach_time_auto_is_marked():
    ns, state = _load(free = 10 * GIB)
    fits = _Model()
    ns["install_block_swap"](fits, "auto", prefetch_depth = 3)
    assert fits._unsloth_offload_layers_auto == 3 and not state.swaps
    counted = _Model()
    ns["install_block_swap"](counted, 2)
    assert not hasattr(counted, "_unsloth_offload_layers_auto")
    loaded = _Model()
    loaded._unsloth_block_swap = object()
    ns["install_block_swap"](loaded, "auto")
    assert not hasattr(loaded, "_unsloth_offload_layers_auto")


def test_unmarked_model_is_untouched():
    ns, state = _load(free = GIB)
    assert ns["replan_auto_offload_for_trainer"](_trainer(_Model())) is None
    assert not state.estimates and not state.swaps


def test_no_op_when_the_real_batch_fits(capsys):
    ns, state = _load(free = 10 * GIB)
    model = _Model()
    ns["install_block_swap"](model, "auto")
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 8))
    assert not state.swaps and "re-planned" not in capsys.readouterr().out
    assert state.estimates[-1] == (2048, 8)


def test_installs_when_short_and_nothing_was_swapped(capsys):
    ns, state = _load(free = 5 * GIB)
    model = _Model()
    ns["install_block_swap"](model, "auto")
    assert not state.swaps
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 8, max_length = 1024))
    assert swapper is model._unsloth_block_swap is model.layers._unsloth_block_swap
    assert len(swapper.indices) == 3
    assert state.estimates[-1] == (1024, 8)
    assert "0 -> 3 decoder layers" in capsys.readouterr().out


def test_rebuilds_a_smaller_plan_when_the_restore_fits(capsys):
    ns, state = _load(free = 1 * GIB)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    assert len(first.indices) == 1
    state.free = 3 * GIB
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 6))
    assert state.removed == [first] and swapper is not first
    # 3 GiB free with layer 1 out -> 2 GiB after restore, so 4 layers cover a 6 GiB reserve.
    assert len(swapper.indices) == 4
    assert "1 -> 4 decoder layers" in capsys.readouterr().out


def test_rebuild_is_refused_when_the_restore_does_not_fit(capsys):
    ns, state = _load(free = 0)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    assert len(first.indices) == 2
    state.free = GIB // 2  # less than the 2 GiB the old layers would bring back
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 4))
    assert swapper is first and not state.removed and len(state.swaps) == 1
    out = capsys.readouterr().out
    assert "offload_layers = 6" in out and "lower per_device_train_batch_size" in out


def test_never_shrinks_an_existing_plan():
    ns, state = _load(free = 0, pick = [7])
    model = _Model()
    ns["install_block_swap"](model, "auto")
    model._unsloth_block_swap.indices = [5, 6, 7]
    state.free = 3 * GIB
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 5))
    assert swapper.indices == [5, 6, 7]


def test_skips_with_an_optimizer_distributed_or_no_cuda():
    for kw, load in (
        ({"optimizer": object()}, {}),
        ({"world_size": 2}, {}),
        ({"is_fsdp_enabled": True}, {}),
        ({"is_deepspeed_enabled": True}, {}),
        ({}, {"cuda": False}),
    ):
        ns, state = _load(free = 5 * GIB, **load)
        model = _Model()
        model._unsloth_offload_layers_auto = 2
        assert ns["replan_auto_offload_for_trainer"](_trainer(model, **kw)) is None, kw
        assert not state.swaps and not state.estimates


def test_errors_never_break_trainer_init(capsys):
    ns, state = _load(free = GIB)
    model = _Model()
    model._unsloth_offload_layers_auto = 2

    def boom(*a, **k):
        raise RuntimeError("probe failed")

    ns["estimate_training_reserve_bytes"] = boom
    assert ns["_replan_auto_offload_safely"](_trainer(model)) is None
    assert ns["_replan_auto_offload_safely"](_trainer(model)) is None
    assert capsys.readouterr().out.count("could not re-plan") == 1


def test_trainer_init_wrapper_calls_the_safe_replan():
    mod = ast.parse(SRC)
    wrapper = next(
        n
        for n in ast.walk(mod)
        if isinstance(n, ast.FunctionDef) and n.name == "_unsloth_trainer_init"
    )
    calls = [
        c.func.id
        for c in ast.walk(wrapper)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
    ]
    assert "_replan_auto_offload_safely" in calls
    assert calls.index("_replan_auto_offload_safely") > calls.index("_original_trainer_init")


def test_a_short_second_card_still_rebuilds():
    ns, state = _load(free = 1 * GIB)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    state.homes = {i: "cuda:1" for i in range(8)}
    state.layer_devices = {"cuda:0", "cuda:1"}
    state.free = 3 * GIB
    state.free_by = {"cuda:0": 100 * GIB}
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 6))
    assert state.removed == [first] and swapper is not first


def test_a_failed_rebuild_puts_the_old_plan_back(capsys):
    ns, state = _load(free = 1 * GIB)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    old = list(first.indices)
    state.free = 3 * GIB
    state.fail = 1  # the replacement plan's allocation fails, the old plan's re-attach does not
    assert ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 6)) is None
    assert model._unsloth_block_swap is not first and model._unsloth_block_swap.indices == old
    assert "could not re-plan" in capsys.readouterr().out


def test_newly_swapped_layers_recompute_in_backward():
    ns, state = _load(free = 1 * GIB)
    model = _Model()
    ns["install_block_swap"](model, "auto")
    for layer in model.layers:
        layer.__dict__["_unsloth_skip_checkpoint"] = True
    state.free = 3 * GIB
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 6))
    for i, layer in enumerate(model.layers):
        assert layer.__dict__.get("_unsloth_skip_checkpoint", False) == (i not in swapper.indices)


def test_a_card_without_swapped_layers_is_checked():
    ns, state = _load(free = 1 * GIB)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    state.layer_devices = {"cuda:0", "cuda:1"}
    state.free = 3 * GIB
    state.free_by = {"cuda:0": 100 * GIB}
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 6))
    assert state.removed == [first] and swapper is not first


def test_resident_blocks_and_idle_slots_need_no_restore():
    ns, state = _load(free = 0)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    assert len(first.indices) == 2
    state.resident = True
    state.idle_slot_bytes = GIB
    state.free = GIB // 2
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 4))
    assert state.removed == [first] and swapper is not first


class _Buffer:
    def __init__(
        self,
        nbytes,
        element_size = 1,
    ):
        self.numel = lambda: nbytes // element_size
        self.element_size = lambda: element_size


def test_shared_slabs_in_the_idle_pool_count_toward_the_restore(capsys, monkeypatch):
    ns, state = _load(free = 0)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    assert len(first.indices) == 2
    state.idle_slot_bytes = GIB
    state.slabs = [
        {"cuda:0": _Buffer(GIB // 2, 2)},
        {"cuda:0": _Buffer(GIB // 2), "cuda:1": _Buffer(GIB)},
    ]
    refs = [weakref.ref(buf) for slab in state.slabs for buf in slab.values()]
    remove = type(first).remove

    def remove_and_check_buffers(self):
        state.slabs.clear()
        assert all(ref() is None for ref in refs)
        remove(self)

    monkeypatch.setattr(type(first), "remove", remove_and_check_buffers)
    state.free = GIB // 2
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 4))
    assert state.removed == [first] and swapper is not first
    assert "could not re-plan" not in capsys.readouterr().out


def test_shared_slabs_alone_are_not_enough_to_restore(capsys):
    ns, state = _load(free = 0)
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    state.slabs = [{"cuda:0": _Buffer(GIB // 2)}]
    state.free = GIB // 2
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 4))
    assert swapper is first and not state.removed
    assert "lower per_device_train_batch_size" in capsys.readouterr().out


def test_a_rebuild_keeps_the_old_plans_layers_swapped():
    ns, state = _load(free = 0, pick = [3, 7])
    model = _Model()
    first = ns["install_block_swap"](model, "auto")
    assert first.indices == [3, 7]
    state.free = 3 * GIB
    ns["auto_swap_indices"] = lambda layers, reserve, depth: ([1, 4, 7], 0)
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 6))
    assert swapper.indices == [1, 3, 4, 7]


def test_preference_trainers_plan_for_both_rows_of_a_pair():
    ns, state = _load(free = 100 * GIB)
    model = _Model()
    model._unsloth_offload_layers_auto = 2

    # Unsloth's generated trainer copies TRL's source, so TRL's DPOTrainer is not in the MRO.
    class _UnslothDPOTrainer:
        pass

    class UnslothDPOTrainer(_UnslothDPOTrainer):
        pass

    trainer = UnslothDPOTrainer()
    trainer.__dict__.update(vars(_trainer(model, batch_size = 3)))
    ns["replan_auto_offload_for_trainer"](trainer)
    assert state.estimates[-1][1] == 6
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 3))
    assert state.estimates[-1][1] == 3


def test_an_installed_swap_moves_merged_qat_masters_to_follow_it(monkeypatch):
    import unsloth.models._qat_lora_merged_experts as merged

    seen = []
    monkeypatch.setattr(merged, "place_masters_for_offload", lambda model: seen.append(model) or 0)
    ns, state = _load(free = 1)
    model = _Model()
    ns["install_block_swap"](model, 2)
    assert state.swaps and seen == [model]
    seen.clear()
    ns["install_block_swap"](_Model(), 0)
    assert seen == []


def test_swapped_layers_drop_their_gguf_int8_codes():
    # Swapped weights leave the GPU between uses, so their int8 codes must go; layers that stay keep theirs.
    ns, state = _load(free = 10 * GIB)
    model = _Model()
    for layer in model.layers:
        layer.base.__dict__.update(_unsloth_gguf_int8_ok = True, _unsloth_gguf_int8_codes = object())
    ns["install_block_swap"](model, 2)
    swapped = set(model._unsloth_block_swap.indices)
    assert swapped and len(swapped) < len(model.layers)
    for i, layer in enumerate(model.layers):
        base = layer.base.__dict__
        if i in swapped:
            assert (
                base["_unsloth_gguf_int8_ok"] is False and "_unsloth_gguf_int8_codes" not in base
            ), i
        else:
            assert base["_unsloth_gguf_int8_ok"] is True and "_unsloth_gguf_int8_codes" in base, i


def test_layer_devices_counts_layers_whose_gguf_blocks_are_in_host_ram():
    import torch
    from torch import nn

    ns = {}
    node = next(
        n
        for n in ast.parse(SRC).body
        if isinstance(n, ast.FunctionDef) and n.name == "_layer_devices"
    )
    exec(ast.get_source_segment(SRC, node), ns)
    layer = nn.Module()
    layer.q_proj = nn.Module()
    layer.q_proj.weight_packed = nn.Parameter(
        torch.zeros(2, 2, dtype = torch.uint8), requires_grad = False
    )
    # Blocks in host RAM next to their int8 codes: the layer belongs on cuda:1.
    layer.q_proj.__dict__["_unsloth_gguf_packed_home"] = torch.device("cuda", 1)
    assert ns["_layer_devices"]([layer]) == {torch.device("cuda", 1)}
    plain = nn.Linear(2, 2)
    assert ns["_layer_devices"]([plain]) == set()


def test_failed_swap_sends_restored_gguf_blocks_back_to_host_ram(monkeypatch):
    import pytest
    from unsloth.models import gguf_packed as gp

    ns, state = _load()
    model = _Model(4)
    restored = [object()]
    offloaded = []
    monkeypatch.setattr(gp, "_GGUF_OFFLOADED_LAYERS", [object()])
    monkeypatch.setattr(
        gp, "restore_offloaded_gguf_packed", lambda model, keep_host = False: restored
    )
    monkeypatch.setattr(gp, "offload_prepared_gguf_packed", lambda layers: offloaded.append(layers))
    state.fail = 1
    with pytest.raises(RuntimeError, match = "pinned allocation failed"):
        ns["_attach_block_swap"](model, 2, 1)
    assert offloaded == [restored]


class _Param:
    def __init__(
        self,
        nbytes,
        device = "cuda",
        numel = 0,
        element_size = 4,
        requires_grad = False,
    ):
        self.nbytes = nbytes
        self.device = types.SimpleNamespace(type = device)
        self.requires_grad = requires_grad
        self._numel, self._element_size = numel, element_size

    def numel(self):
        return self._numel

    def element_size(self):
        return self._element_size


class _WeightedLayer(_Layer):
    def parameters(self):
        return [_Param(GIB)]

    def named_parameters(self):
        return [
            ("mlp.base_layer.weight", _Param(GIB)),
            ("mlp.lora_A.weight", _Param(GIB, requires_grad = True)),
        ]


def _weighted_model(n = 8):
    model = _Model(n)
    model.layers = _Layers(_WeightedLayer(f"L{i}") for i in range(n))
    return model


def test_optimizer_state_bytes_follow_the_trainer_optimizer():
    per = _load()[0]["_optimizer_state_bytes_per_param"]
    assert per("adamw_8bit") == per("paged_adamw_8bit") == 2
    assert per(types.SimpleNamespace(value = "adamw_8bit")) == 2
    assert per("adamw_torch") == per(None) == 12


def test_trainable_state_uses_the_optimizer():
    ns, state = _load()
    model = _Model()
    model.parameters = lambda: [_Param(0, numel = 1000, element_size = 4, requires_grad = True)]
    ns["_training_reserve_bytes"](model, 512, batch_size = 1, optim = "adamw_8bit")
    ns["_training_reserve_bytes"](model, 512, batch_size = 1)
    assert state.extras[-2:] == [1000 * (4 + 2), 1000 * (4 + 12)]


def _full_rows(ns):
    """Every row is known to be max_seq_length long, and a step takes 1 GiB per row."""
    ns["_known_row_tokens"] = lambda trainer, rows, seq_len: (seq_len, seq_len)
    ns["training_step_bytes"] = lambda config, seq_len, batch_size, extra_bytes: batch_size * GIB
    estimate = ns["estimate_training_reserve_bytes"]
    ns["estimate_training_reserve_bytes"] = lambda *a, known_batch = False, **kw: estimate(*a, **kw)


def test_trainer_batch_that_no_plan_fits_fails_fast():
    ns, state = _load(free = 2 * GIB, pick = [5, 6, 7], left = 6 * GIB)
    _full_rows(ns)
    with pytest.raises(ns["AutoOffloadDoesNotFit"]) as err:
        model = _Model()
        model._unsloth_offload_layers_auto = 2
        ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 32))
    msg = str(err.value)
    assert "per_device_train_batch_size = 32" in msg and "Lower per_device_train_batch_size" in msg
    assert "32.00 GiB" in msg and "26.00 GiB is free" in msg


def test_load_time_shortfall_only_warns(capsys):
    ns, state = _load(free = 1 * GIB, pick = [6, 7], left = GIB)
    model = _Model()
    ns["install_block_swap"](model, "auto")
    assert "still 1.00 GiB short" in capsys.readouterr().out


def test_host_ram_too_small_keeps_every_layer_at_load(capsys):
    ns, state = _load(free = 1 * GIB, pick = [5, 6, 7], host_budget = 2 * GIB)
    assert ns["install_block_swap"](_weighted_model(), "auto") is None
    assert not state.swaps
    assert "3.00 GiB to host RAM, but only 2.00 GiB" in capsys.readouterr().out


@pytest.mark.parametrize("budget, moved", [(0.5, 0), (2, 2), (2.5, 2), (64, 7)])
def test_host_ram_takes_as_many_layers_as_it_holds(budget, moved, capsys):
    ns, state = _load(free = 1 * GIB, per_row = 4 * GIB, host_budget = int(budget * GIB))
    ns["install_block_swap"](_weighted_model(), "auto")
    assert (len(state.swaps[-1].indices) if state.swaps else 0) == moved
    said = capsys.readouterr().out
    assert ("nothing is swapped" in said) is (moved == 0)
    assert ("2 of 8 decoder layers move there" in said) is (moved == 2)
    # What the moved layers leave is still short of the step.
    assert (f"still {7 - moved:.2f} GiB short" in said) is (moved == 2)


def test_layers_already_in_host_ram_count_toward_what_it_holds():
    ns, state = _load(free = 2 * GIB, host_budget = 3 * GIB)
    model = _weighted_model()
    ns["install_block_swap"](model, 1)
    model._unsloth_offload_layers_auto = 2
    swapper = ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 8))
    assert swapper.indices == [0, 6, 7]


def test_host_ram_too_small_fails_fast_for_the_trainer():
    ns, state = _load(free = 1 * GIB, pick = [5, 6, 7], host_budget = 2 * GIB)
    model = _weighted_model()
    model._unsloth_offload_layers_auto = 2
    # Row lengths not known: nothing is swapped and training starts.
    ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 16))
    assert not state.swaps
    _full_rows(ns)
    with pytest.raises(ns["AutoOffloadDoesNotFit"], match = "host RAM"):
        ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 16))


def test_host_ram_that_holds_the_plan_changes_nothing():
    ns, state = _load(free = 1 * GIB, pick = [5, 6, 7], host_budget = 64 * GIB)
    ns["install_block_swap"](_weighted_model(), "auto")
    assert state.swaps[-1].indices == [5, 6, 7]


def test_host_ram_too_small_is_left_to_the_disk_tier():
    ns, state = _load(free = 1 * GIB, pick = [5, 6, 7], host_budget = 2 * GIB, disk_tier = True)
    model = _weighted_model()
    ns["install_block_swap"](model, "auto")
    assert state.swaps[-1].indices == [5, 6, 7]
    model._unsloth_offload_layers_auto = 2
    ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 16))


def test_older_zoo_only_warns_for_the_trainer(capsys):
    ns, state = _load(free = 2 * GIB, pick = [5, 6, 7], left = 6 * GIB)
    model = _Model()
    model._unsloth_offload_layers_auto = 2
    ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 32))
    assert "still 6.00 GiB short" in capsys.readouterr().out


def test_host_ram_is_checked_against_the_plan_after_the_embedding_moves():
    ns, state = _load(free = 1 * GIB, host_budget = 2 * GIB)
    plans = iter([([5, 6, 7], 0), ([7], 0)])
    ns["auto_swap_indices"] = lambda layers, reserve, depth: next(plans)
    ns["_offload_embedding_for_room"] = lambda model: True
    ns["install_block_swap"](_weighted_model(), "auto")
    assert state.swaps[-1].indices == [7]


def test_host_ram_counts_only_the_weights_block_swap_moves():
    ns, state = _load(free = 1 * GIB, pick = [5, 6, 7], host_budget = 3 * GIB)
    ns["install_block_swap"](_weighted_model(), "auto")
    assert state.swaps[-1].indices == [5, 6, 7]
