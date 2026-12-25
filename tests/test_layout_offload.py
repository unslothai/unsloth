# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers under a layout that cuts the model: the request waits for the cut. CPU; the runs against one card
are in test_layout_offload_nccl.py."""

import types

import pytest
import torch

from unsloth import parallel_capabilities as caps
from unsloth.models import layout_offload


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(4, 4, bias = False)


class Model(torch.nn.Module):
    def __init__(self, layers = 8):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(Layer() for _ in range(layers))
        self.gradient_checkpointing = True


@pytest.fixture
def launch(monkeypatch):
    """launch(name): the environment looks like that layout's; a card is present."""
    for key in (
        "UNSLOTH_FSDP2",
        "UNSLOTH_TP_SIZE",
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(layout_offload, "layout_cuts", lambda: None)
    return lambda name: monkeypatch.setattr(layout_offload, "layout_cuts", lambda: name)


def test_take_only_where_the_layout_cuts(launch):
    kwargs = {"offload_layers": 3}
    assert layout_offload.take(kwargs) is None and kwargs == {
        "offload_layers": 3
    }  # data parallel: swaps at load
    launch("tp")
    assert layout_offload.take(kwargs) == (3, 2) and kwargs == {}
    assert layout_offload.take({"block_swap_layers": 2, "prefetch_depth": "auto"}) == (2, "auto")
    assert layout_offload.take({"offload_layers": "auto"}) == ("auto", 2)
    for off in (0, None, False):
        assert layout_offload.take({"offload_layers": off}) is None
    with pytest.raises(ValueError, match = "layer count"):
        layout_offload.take({"offload_layers": -1})


def test_tensor_parallel_asks_for_a_zoo_that_keeps_its_shards(launch, monkeypatch):
    from unsloth.models import tp_env
    from unsloth_zoo import block_swap

    launch("tp")
    monkeypatch.setattr(tp_env, "env_layout", lambda: types.SimpleNamespace(tp = 2, pp = 1))
    monkeypatch.setattr(block_swap, "_KeepShards", object, raising = False)
    assert layout_offload.take({"offload_layers": 3}) == (3, 2)
    monkeypatch.delattr(block_swap, "_KeepShards")
    with pytest.raises(ImportError, match = "pip install --upgrade unsloth_zoo"):
        layout_offload.take({"offload_layers": 3})
    monkeypatch.setattr(tp_env, "env_layout", lambda: types.SimpleNamespace(tp = 1, pp = 2))
    assert layout_offload.take({"offload_layers": 3}) == (3, 2)  # the other layouts never needed it


def test_cpu_keeps_the_loaders_own_message(launch, monkeypatch):
    launch("tp")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kwargs = {"offload_layers": 3}
    assert layout_offload.take(kwargs) is None and kwargs == {"offload_layers": 3}


def _installs(monkeypatch):
    from unsloth.models import _utils

    calls = []

    def attach(model, indices, depth):
        calls.append((indices, depth))
        return types.SimpleNamespace(indices = indices, host_bytes = lambda: 0)

    monkeypatch.setattr(_utils, "_check_block_swap", lambda model: None)
    monkeypatch.setattr(_utils, "_attach_block_swap", attach)
    return calls


def test_a_pipeline_stage_swaps_the_layers_it_owns(launch, monkeypatch):
    from unsloth_zoo.block_swap import swap_indices

    calls = _installs(monkeypatch)
    every = swap_indices(8, 4, "spread")
    seen = []
    for owned in (range(0, 4), range(4, 8)):
        model = Model()
        for i, layer in enumerate(model.model.layers):
            layer._unsloth_pipeline_stand_in = i not in owned
        layout_offload.note(model, (4, 2))
        assert caps._block_swap(model) and not caps._swapped_first(model)
        layout_offload.install(model)
        assert layout_offload.asked(model) is None and layout_offload.installed(model)
        seen += calls.pop()[0]
    assert sorted(seen) == sorted(every)  # together: the layers one process swaps


def test_a_second_request_keeps_the_swap_of_the_stage_load(launch, monkeypatch):
    from unsloth.models import _utils

    calls = _installs(monkeypatch)
    monkeypatch.setattr(_utils, "install_block_swap", lambda *a, **k: calls.append(a))
    for count in (4, "auto"):
        model = Model()
        swapper = types.SimpleNamespace(indices = [1, 3])
        model._unsloth_block_swap = model.model.layers._unsloth_block_swap = swapper
        model.__dict__[layout_offload.INSTALLED] = True
        layout_offload.note(model, (count, 2))
        assert layout_offload.install(model) is swapper and not calls
        assert layout_offload.asked(model) is None


@pytest.mark.parametrize("keep, owned", [(4, 8), ("max", 8), ("max", 4)])
def test_swapped_layers_recompute_whatever_checkpoint_skip_layers_chose(
    launch, monkeypatch, keep, owned
):
    from unsloth.models import _utils

    class Block(Layer):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = True

    def attach(model, indices, depth):
        swapper = types.SimpleNamespace(indices = indices, host_bytes = lambda: 0)
        model._unsloth_block_swap = swapper
        return swapper

    _installs(monkeypatch)
    monkeypatch.setattr(_utils, "_attach_block_swap", attach)
    model = Model()
    layers = model.model.layers = torch.nn.ModuleList(Block() for _ in range(8))
    _utils.skip_checkpointing(model, keep)
    before = [i for i in range(owned) if not layers[i].gradient_checkpointing]
    for i in range(owned, 8):
        layers[i]._unsloth_pipeline_stand_in = True
    layout_offload.note(model, (4, 2))
    layout_offload.install(model)
    swapped = set(model._unsloth_block_swap.indices)
    assert swapped & set(before)
    kept = [i for i in range(owned) if not layers[i].gradient_checkpointing]
    assert kept == [i for i in range(owned) if i not in swapped]
    assert not any(layers[i].gradient_checkpointing for i in range(owned, 8))  # stand-ins untouched


def test_install_needs_checkpointing(launch, monkeypatch):
    calls = _installs(monkeypatch)
    model = Model()
    model.gradient_checkpointing = False
    layout_offload.note(model, (2, 2))
    with pytest.raises(ValueError, match = "use_gradient_checkpointing"):
        layout_offload.install(model)
    assert not calls and layout_offload.install(Model()) is None  # nothing asked, nothing done


def test_vllm_keeps_the_refusal(launch, monkeypatch):
    from unsloth.models import tp_env

    calls = _installs(monkeypatch)
    for count in (2, "auto"):
        model = Model()
        model.vllm_engine = object()
        layout_offload.note(model, (count, 2))
        with pytest.raises(ValueError, match = "fast_inference"):
            layout_offload.install(model)
    assert not calls

    seen = []

    @tp_env.tensor_parallel_env_load
    def from_pretrained(
        model_name,
        fast_inference = False,
        **kwargs,
    ):
        seen.append(kwargs.get("offload_layers"))
        return Model()

    launch("fsdp2")
    for vllm in (True, False):
        model = from_pretrained("m", fast_inference = vllm, offload_layers = 2)
        assert (layout_offload.asked(model) is None) == vllm
    assert seen == [2, None]  # the loader sees it and refuses, as on one GPU


def test_full_finetuning_is_refused_except_under_fsdp2_alone(launch, monkeypatch):
    from unsloth.models import tp_env

    seen = []

    @tp_env.tensor_parallel_env_load
    def from_pretrained(model_name, **kwargs):
        seen.append(kwargs.get("offload_layers"))
        return Model()

    def load(count):
        model = from_pretrained("m", full_finetuning = True, offload_layers = count)
        return layout_offload.asked(model)

    launch("fsdp2")
    assert load(2) == (2, 2)
    for cut in ("pp", "tp", "ep"):
        launch(cut)
        seen.clear()
        with pytest.raises(ValueError, match = "full_finetuning"):
            load(2)
        assert seen == []  # before anything loads
        assert load("auto") is None and seen == [None]
    launch("fsdp2")
    for sizes in (dict(tp = 2, pp = 1), dict(tp = 1, pp = 2)):
        monkeypatch.setattr(tp_env, "env_layout", lambda: types.SimpleNamespace(**sizes))
        with pytest.raises(ValueError, match = "full_finetuning"):
            layout_offload.refuse_trained_layers((2, 2))


def test_fsdp2_leaves_frozen_layers_to_the_swap_or_takes_the_count_itself(monkeypatch):
    from unsloth.models.fsdp2_native import FSDP2Config

    def yes(ok):
        return ok

    model = Model()
    assert layout_offload.fsdp2_config(model, FSDP2Config(), yes) == FSDP2Config()
    fits = []
    monkeypatch.setattr(layout_offload, "_can_swap_frozen", lambda *a: fits[-1])
    for count in (3, "auto"):
        fits.append(True)
        layout_offload.note(model, (count, 2))
        config = layout_offload.fsdp2_config(model, FSDP2Config(), yes)
        assert config == FSDP2Config(shard_frozen = False)
        assert layout_offload.asked(model) == (count, 2)  # install takes it after shard_model
        # Another rank cannot, or this one cannot, or the frozen weights must be sharded: FSDP2 offloads instead.
        for here, agree, given in (
            (True, lambda ok: False, FSDP2Config()),
            (False, yes, FSDP2Config()),
            (True, yes, FSDP2Config(shard_frozen = True)),
        ):
            fits.append(here)
            layout_offload.note(model, (count, 2))
            config = layout_offload.fsdp2_config(model, given, agree)
            assert config.cpu_offload is True and config.cpu_offload_units == count
            assert layout_offload.asked(model) is None
    layout_offload.note(model, (3, 2))  # UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS=5 wins
    explicit = FSDP2Config(cpu_offload = True, cpu_offload_units = 5)
    assert layout_offload.fsdp2_config(model, explicit, yes) == explicit


def test_a_rank_swaps_only_whole_frozen_weights_it_holds(monkeypatch):
    from unsloth.models import fsdp2_native
    from unsloth.models.fsdp2_native import FSDP2Config

    if not fsdp2_native._supports_ignored_params(fsdp2_native._fsdp_api()[2]):
        pytest.skip("this torch cannot leave weights out of FSDP2, so its own CPU offload is used")
    model = Model()
    model.requires_grad_(False)
    ask = lambda count = 2: layout_offload._can_swap_frozen(model, count, FSDP2Config())  # noqa: E731
    assert ask() is False  # on the CPU here

    class Card(torch.nn.Parameter):
        device = torch.device("cuda", 0)

    for layer in model.model.layers:
        layer.up.weight = Card(layer.up.weight.data, requires_grad = False)
    one = max(sum(p.nbytes for p in layer.parameters()) for layer in model.model.layers)
    monkeypatch.setattr(layout_offload.StageHost, "_budget", staticmethod(lambda: 2 * one))
    assert ask() is True and ask("auto") is True and ask(3) is False  # RAM for two layers
    model.requires_grad_(True)
    assert ask() is False  # full finetuning: nothing is frozen


def _stage(
    monkeypatch,
    request,
    owned,
    free = 100,
    budget = 1000,
    layer = 10,
):
    from unsloth.models import _utils

    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: free)
    monkeypatch.setattr(_utils, "host_offload_budget_bytes", lambda: budget)
    monkeypatch.setattr(_utils, "estimate_training_reserve_bytes", lambda *a, **k: 40)
    layers = Model(8).model.layers
    for i, l in enumerate(layers):
        l._unsloth_pipeline_stand_in = False
    monkeypatch.setattr("unsloth_zoo.block_swap.lora_param_count", lambda layers: 0)
    return layout_offload.StageHost(request, layers, owned, layer, torch.device("cuda", 0), None)


def test_a_stage_reads_only_its_own_swapped_layers_into_host_ram(monkeypatch):
    first = _stage(monkeypatch, (4, 2), range(0, 4))
    second = _stage(monkeypatch, (4, 2), range(4, 8))
    from unsloth_zoo.block_swap import swap_indices

    assert sorted(first.indices + second.indices) == sorted(swap_indices(8, 4, "spread"))
    assert first.ids() == {id(p) for i in first.indices for p in first.layers[i].parameters()}
    with pytest.raises(ValueError, match = "more pipeline stages"):
        _stage(monkeypatch, (8, 2), range(0, 4), budget = 30)


def test_a_stage_under_fsdp2_swaps_after_the_shard(launch, monkeypatch):
    monkeypatch.setattr(layout_offload, "StageHost", lambda *a: "host")
    args = (range(8), range(4), lambda: 80, torch.device("cuda", 0), None)
    for cut, host in (("pp", "host"), ("fsdp2", None)):
        launch(cut)
        with layout_offload.stage_loading((4, 2)) as entry:
            assert layout_offload.stage_host(*args) == host and entry[2] == host


@pytest.mark.parametrize("gathered", [0, 1])
def test_a_replica_that_does_not_fit_offloads_the_layers_again(monkeypatch, gathered):
    from unsloth.models import tp_replica

    model = Model()
    shards = [layer.up.weight for layer in model.model.layers]
    mesh = types.SimpleNamespace(get_group = lambda: None, size = lambda: 2)
    monkeypatch.setattr(tp_replica, "_refusal", lambda *a: None)
    monkeypatch.setattr(tp_replica.tpn, "_tp_meshes", lambda root: [mesh])
    monkeypatch.setattr(tp_replica.tpn, "_param_layouts", lambda root: {})
    back = []

    def bring_back(root, group, what):
        root.__dict__[layout_offload._BACK] = ([1], 2)

    def put_back(root):
        del root.__dict__[layout_offload._BACK]
        back.append([layer.up.weight for layer in root.model.layers])

    def plan(*a):
        if not gathered:
            raise RuntimeError("needs a whole replica")
        items = [(layer.up.weight, [(layer.up, "weight")]) for layer in model.model.layers]
        return items, torch.device("cpu"), False

    def full(param, *a):
        if param is shards[gathered]:
            raise RuntimeError("needs a whole replica")
        return torch.nn.Parameter(param.data.clone(), requires_grad = False)

    monkeypatch.setattr(layout_offload, "bring_back", bring_back)
    monkeypatch.setattr(layout_offload, "put_back", put_back)
    monkeypatch.setattr(tp_replica, "_plan", plan)
    monkeypatch.setattr(tp_replica, "_full_params4bit", full)
    with pytest.raises(RuntimeError, match = "whole replica"):
        tp_replica.gather_replica(model)
    assert len(back) == 1 and all(a is b for a, b in zip(back[0], shards))  # onto the shards
    assert tp_replica._REPLICA not in model.__dict__


def test_memory_the_allocator_holds_unused_counts_as_free(monkeypatch):
    import torch.distributed as dist
    from unsloth.models import _utils

    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda data, device = None: tensor(data))
    monkeypatch.setattr(_utils, "_memory_fraction", lambda device: 1.0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (10, 1000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 500)
    for allocated, fits in ((100, True), (450, False)):
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None, a = allocated: a)
        model, removed = Model(), []
        model.__dict__[layout_offload.INSTALLED] = True
        model.__dict__["_unsloth_block_swap"] = types.SimpleNamespace(
            indices = [1],
            depth = 2,
            host_bytes = lambda: 300,
            pool_bytes = lambda: 100,
            remove = lambda: removed.append(1),
        )
        if fits:
            layout_offload.bring_back(model, None, "generate")
        else:
            with pytest.raises(RuntimeError, match = "too large for the free memory"):
                layout_offload.bring_back(model, None, "generate")
        assert bool(removed) is fits


def test_auto_moves_out_what_the_step_needs(monkeypatch):
    # 4 layers of 10 + 40 for the step fit 100 bytes; in 70 bytes 20 are missing: 2 layers, and 3 slots to fetch into.
    assert _stage(monkeypatch, ("auto", 2), range(0, 4)).indices == []
    assert len(_stage(monkeypatch, ("auto", 1), range(0, 8), free = 100).indices) == 4
    assert (
        len(_stage(monkeypatch, ("auto", 2), range(0, 4), free = 70).indices) == 3
    )  # one layer stays


def test_layers_swapped_before_the_layout_are_refused():
    model = Model()
    model._unsloth_block_swap = types.SimpleNamespace(indices = [1])
    assert caps._swapped_first(model)
    for axis in (dict(tp = 2), dict(pp = 2), dict(ep = 2), dict(dp = 2, fsdp2 = True)):
        with pytest.raises(NotImplementedError, match = "UNSLOTH_PARALLEL before from_pretrained"):
            caps.check(caps.Query(block_swap = True, swapped_first = True, **axis), cells = False)
    caps.check(caps.Query(block_swap = True, swapped_first = True, dp = 2), cells = False)
    model._unsloth_offload_layers_layout = True
    assert caps._block_swap(model) and not caps._swapped_first(model)


def test_tensor_parallel_refuses_layers_swapped_before_it():
    """The shape checks reported "expects a Linear (got Linear)" for the empty placeholders."""
    from unsloth.models import tp_native

    model = Model()
    model.model.layers._unsloth_block_swap = types.SimpleNamespace(indices = [1, 2])
    with pytest.raises(NotImplementedError, match = "tensor parallel cannot cut .*UNSLOTH_PARALLEL"):
        tp_native.apply_tensor_parallel(model)


def test_expert_shards_follow_a_swapped_stack():
    """tensor parallel caches a local view of each frozen expert stack: it must read the slot the swap fetched into."""
    import tempfile

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from unsloth.models import tp_native

    with tempfile.NamedTemporaryFile() as store:
        dist.init_process_group("gloo", init_method = f"file://{store.name}", rank = 0, world_size = 1)
        try:
            mesh = init_device_mesh("cpu", (1,))
            leaf = torch.nn.Module()
            leaf.stack = torch.nn.Parameter(
                distribute_tensor(torch.ones(2, 3, 3), mesh, [Shard(0)]), requires_grad = False
            )
            shard = types.SimpleNamespace(swaps = [(leaf, "stack")], frozen = {})
            for value in (1.0, 2.0, 3.0):
                leaf.stack._local_tensor.data = torch.full((2, 3, 3), value)
                with tp_native._expert_locals(shard):
                    assert torch.equal(leaf.stack.data, torch.full((2, 3, 3), value))
        finally:
            dist.destroy_process_group()
