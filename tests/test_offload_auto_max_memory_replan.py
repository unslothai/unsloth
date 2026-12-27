# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast, os, sys, types

import pytest

pytest.importorskip("transformers")
pytest.importorskip("peft")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_offload_auto_adapter_replan as base  # noqa: E402

CAP_NAMES = (
    "remember_offload_max_memory",
    "_offload_device_caps",
    "_capped_usable_bytes",
    "_offload_free_bytes",
)
LOADER_UTILS = os.path.join(base.HERE, "unsloth", "models", "loader_utils.py")


CARD = 10**15


def _harness(layer_bytes, free_after_load):
    ns, state = base._harness(layer_bytes, free_after_load)

    def auto(
        layers,
        reserve,
        depth,
        free_bytes = None,
    ):
        free = state.free if free_bytes is None else min(free_bytes.values())
        need = reserve - free
        n = 0 if need <= 0 else min(len(layers) - 1, -(-need // layer_bytes))
        return list(range(len(layers) - n, len(layers))), 0

    ns["auto_swap_indices"] = auto
    import torch

    ns["torch"] = types.SimpleNamespace(
        cuda = types.SimpleNamespace(
            is_available = lambda: True,
            current_device = lambda: 0,
            memory_allocated = lambda device = None: CARD - state.free,
        ),
        device = torch.device,
    )
    tree = ast.parse(base.SRC)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in CAP_NAMES:
            exec(ast.get_source_segment(base.SRC, node), ns)
    # Re-exec the functions that name the helpers, so they bind the faked torch.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in base.NAMES:
            exec(ast.get_source_segment(base.SRC, node), ns)
    return ns, state


def _plan(cap_room = None):
    """cap_room: bytes left under max_memory once every swapped layer is back."""
    layer_bytes, free_before_swap, dense_reserve = base._sizes()
    huge = 10**12
    ns, state = _harness(layer_bytes, huge)
    model = base._tiny_moe(targets_experts = False)
    base._load_time_plan(ns, model)
    if cap_room is not None:
        restored_free = state.free - base.LOAD_SWAPPED * layer_bytes
        cap = (CARD - restored_free) + cap_room
        model.base_model.model.__dict__["_unsloth_offload_max_memory"] = {0: cap}
    return ns, state, model, layer_bytes, dense_reserve


def test_adapter_replan_stays_inside_the_load_max_memory():
    layer_bytes, _, dense_reserve = base._sizes()
    # The cap is half a layer short of the reserve, so one layer stays in host RAM.
    ns, state, model, _, _ = _plan(cap_room = dense_reserve - layer_bytes // 2)
    swapper = ns["install_block_swap"](model, 0)
    kept = len(getattr(swapper, "indices", None) or ())
    assert kept == 1, kept
    cap = model.base_model.model.__dict__["_unsloth_offload_max_memory"][0]
    assert cap - (CARD - state.free) >= dense_reserve - layer_bytes // 2


def test_a_cap_with_room_brings_every_layer_back():
    _, _, dense_reserve = base._sizes()
    ns, state, model, *_ = _plan(cap_room = dense_reserve * 2)
    swapper = ns["install_block_swap"](model, 0)
    assert len(getattr(swapper, "indices", None) or ()) == 0


def test_no_cap_keeps_the_measured_plan():
    ns, state, model, *_ = _plan()
    swapper = ns["install_block_swap"](model, 0)
    assert len(getattr(swapper, "indices", None) or ()) == 0


def test_capped_usable_bytes_takes_the_smaller_of_card_and_cap():
    ns, state, model, layer_bytes, _ = _plan()
    state.free = 50 * layer_bytes
    held = CARD - state.free
    usable = lambda device, caps: ns["_capped_usable_bytes"](
        device, None if caps is None else {k: held + v for k, v in caps.items()}
    )
    assert usable("cuda:0", None) == 50 * layer_bytes
    assert usable("cuda:0", {0: 7 * layer_bytes}) == 7 * layer_bytes
    assert usable("cuda:0", {0: 100 * layer_bytes}) == 50 * layer_bytes
    assert usable("cuda:0", {1: layer_bytes}) == 50 * layer_bytes
    assert usable("cuda:0", {0: -layer_bytes}) == -layer_bytes


def test_remember_reads_the_load_max_memory(monkeypatch):
    ns, *_ = _plan()
    loader = types.ModuleType("unsloth.models.loader_utils")
    src = open(LOADER_UTILS, encoding = "utf-8").read()
    for node in ast.parse(src).body:
        if (isinstance(node, ast.FunctionDef) and node.name == "_as_bytes") or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "_SIZE_UNITS" for t in node.targets)
        ):
            exec(ast.get_source_segment(src, node), loader.__dict__)
    monkeypatch.setitem(sys.modules, "unsloth.models.loader_utils", loader)
    monkeypatch.setitem(sys.modules, "unsloth.models", types.ModuleType("unsloth.models"))
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    remember = ns["remember_offload_max_memory"]
    model = types.SimpleNamespace()
    caps = remember(model, {"max_memory": {0: "9GiB", 1: 2**30, "cpu": "100GiB", 2: "nonsense"}})
    assert caps == {0: 9 * 2**30, 1: 2**30}
    assert model.__dict__["_unsloth_offload_max_memory"] == caps
    other = types.SimpleNamespace()
    assert remember(other, {}) is None and remember(other, None) is None
    assert "_unsloth_offload_max_memory" not in other.__dict__


@pytest.mark.parametrize("loader", ["llama.py", "vision.py"])
def test_both_loaders_record_the_max_memory(loader):
    src = open(os.path.join(base.HERE, "unsloth", "models", loader), encoding = "utf-8").read()
    calls = [
        node
        for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "remember_offload_max_memory"
    ]
    assert len(calls) == 1
    assert "planner_kwargs_with_max_memory" in ast.get_source_segment(src, calls[0])


def _embedding_check(
    caps,
    held,
    card_free,
    reserve,
    shared = False,
    fraction_free = None,
    table = None,
):
    """shared: device memory is host RAM; table: ask embedding_tight_at_load about that size."""
    import torch

    ns = {"_OFFLOAD_EMBEDDING_AUTO": "auto"}
    tree = ast.parse(base.SRC)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in CAP_NAMES + (
            "_wrapper_chain",
            "_host_embedding_saves_nothing",
            "offload_embedding_if_tight",
            "embedding_tight_at_load",
        ):
            exec(ast.get_source_segment(base.SRC, node), ns)
    moved = []
    ns.update(
        torch = types.SimpleNamespace(
            cuda = types.SimpleNamespace(
                is_available = lambda: True,
                current_device = lambda: 0,
                memory_allocated = lambda device = None: held,
                memory_reserved = lambda device = None: held,
                mem_get_info = lambda device = None: (card_free, CARD),
            ),
            device = torch.device,
        ),
        cuda_mem_get_info = lambda device = None: (card_free, CARD),
        _shares_host_memory = lambda device: shared,
        estimate_training_reserve_bytes = object(),
        usable_cuda_bytes = lambda device: card_free if fraction_free is None else fraction_free,
        _training_reserve_bytes = lambda *a, **k: (reserve, None),
        _offload_embedding_for_room = lambda model, **k: moved.append(model) or True,
    )
    weight = types.SimpleNamespace(device = torch.device("cuda", 0))
    model = types.SimpleNamespace(
        _unsloth_offload_embedding_mode = "auto",
        get_input_embeddings = lambda: types.SimpleNamespace(weight = weight),
    )
    if caps is not None:
        model.__dict__["_unsloth_offload_max_memory"] = caps
    if table is not None:
        return ns["embedding_tight_at_load"](model, table, weight.device)
    return ns["offload_embedding_if_tight"](model), moved


def test_embedding_auto_offload_honours_the_load_max_memory():
    gib = 2**30
    assert _embedding_check(None, 5 * gib, 30 * gib, 4 * gib) == (False, [])
    offloaded, moved = _embedding_check({0: 8 * gib}, 5 * gib, 30 * gib, 4 * gib)
    assert offloaded and len(moved) == 1
    assert _embedding_check({0: 12 * gib}, 5 * gib, 30 * gib, 4 * gib) == (False, [])


def test_embedding_stays_when_the_gpu_shares_its_memory_with_the_cpu():
    gib = 2**30
    tight = (None, 5 * gib, 3 * gib, 4 * gib)
    assert _embedding_check(*tight)[0]
    # The host copy takes the same bytes, and every step would copy the rows across.
    assert _embedding_check(*tight, shared = True) == (False, [])
    assert _embedding_check({0: 8 * gib}, 5 * gib, 30 * gib, 4 * gib, shared = True)[0]
    assert _embedding_check(None, 5 * gib, 30 * gib, 4 * gib, shared = True, fraction_free = gib)[0]


def test_gguf_embedding_goes_to_a_gpu_that_shares_its_memory_with_the_cpu():
    gib = 2**30
    check = lambda free, **kw: _embedding_check(None, 0, free, 4 * gib, table = 2 * gib, **kw)
    assert [check(free) for free in (gib, 5 * gib, 7 * gib)] == [True, True, False]
    assert [check(free, shared = True) for free in (gib, 5 * gib, 7 * gib)] == [True, False, False]
