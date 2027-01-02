# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers with one checkpoint entry per expert: a layer's experts go to host RAM, never through the card."""

import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_packed_expert_loader import _write_checkpoint, pel, transformers

block_swap = pytest.importorskip("unsloth_zoo.block_swap")
if not hasattr(block_swap, "packed_experts_filled"):
    pytest.skip("needs unsloth_zoo that waits for packed experts", allow_module_level = True)

from unsloth.models._utils import begin_block_swap_load

mu = transformers.modeling_utils


def _load(path, layers = None):
    swap = (
        begin_block_swap_load(layers, {"": "cpu"})
        if isinstance(layers, int)
        else block_swap.load_layers_to_host(layers or 0)
    )
    with swap as state:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            path, dtype = torch.bfloat16, device_map = {"": "cpu"}
        )
    return model, state


@pytest.mark.parametrize("packed", ["1", "0"])
@pytest.mark.parametrize("layers", [1, 2, [0], [1]])
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_each_layer_is_filled_and_leaves_before_the_next(
    tmp_path, monkeypatch, fmt, layers, packed
):
    monkeypatch.setenv(pel.PACKED_EXPERTS_ENV, packed)
    assert pel.install_packed_expert_loading()
    _write_checkpoint(str(tmp_path), fmt)
    want, _ = _load(str(tmp_path))

    placed, left, active = {}, [], block_swap._ACTIVE_HOST_LOADS
    moving = mu.PreTrainedModel._move_missing_keys_from_meta_to_device

    def watch_placing(self, *args, **kwargs):
        moving(self, *args, **kwargs)
        placed.update(
            {n: p.device.type for n, p in self.named_parameters() if "unsloth_packed_" in n}
        )

    fill = pel._fill

    def watch_filling(item, *args, **kwargs):
        (state,) = active
        left.append((int(item["name"].split(".")[2]), sorted(state.done)))
        fill(item, *args, **kwargs)

    monkeypatch.setattr(mu.PreTrainedModel, "_move_missing_keys_from_meta_to_device", watch_placing)
    monkeypatch.setattr(pel, "_fill", watch_filling)
    got, state = _load(str(tmp_path), layers)

    chosen = set(state.indices)
    assert chosen and state.done == chosen
    # No stack of a chosen layer was ever created empty, the others were created on their device.
    assert {int(n.split(".")[2]) for n, place in placed.items() if place == "meta"} == chosen
    # When a layer is filled, every chosen layer before it has already moved.
    for layer, done in left:
        assert done == sorted(i for i in chosen if i < layer)
    for (name, a), (other, b) in zip(want.named_parameters(), got.named_parameters(), strict = True):
        assert name == other and type(a) is type(b)
        assert torch.equal(a, b), name
        for part in ("packed_scales", "packed_global"):
            if getattr(a, part, None) is not None:
                assert torch.equal(getattr(a, part), getattr(b, part)), (name, part)


def test_copies_into_ram_stay_within_the_cpu_limit(tmp_path, monkeypatch):
    """A thread per core stalls in a container that may use fewer cores."""
    from unsloth_zoo import dataset_num_proc, host_copy

    for name in getattr(host_copy, "_OMP_BINDING", ()):
        monkeypatch.delenv(name, raising = False)

    _write_checkpoint(str(tmp_path), "nvfp4")
    monkeypatch.setattr(dataset_num_proc, "_usable_cpus", lambda: 4)
    used, fill, before = {}, pel._fill, torch.get_num_threads()

    def watch_filling(item, *args, **kwargs):
        used[int(item["name"].split(".")[2])] = torch.get_num_threads()
        fill(item, *args, **kwargs)

    monkeypatch.setattr(pel, "_fill", watch_filling)
    try:
        torch.set_num_threads(6)
        _, state = _load(str(tmp_path), [1])
        assert set(state.indices) == {1} and used.pop(1) == 4 and set(used.values()) == {6}
        assert torch.get_num_threads() == 6
        torch.set_num_threads(2)
        _load(str(tmp_path), [1])
        assert set(used.values()) == {2} and torch.get_num_threads() == 2

        def fails(*args, **kwargs):
            raise RuntimeError("full disk")

        torch.set_num_threads(6)
        monkeypatch.setattr(pel, "_fill", fails)
        with pytest.raises(RuntimeError, match = "full disk"):
            _load(str(tmp_path), [1, 0])
        assert torch.get_num_threads() == 6
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize(
    "head, rest, want",
    [
        ("cuda:1", ["cuda:0", "cuda:1"], "cuda:1"),
        (None, ["cpu", "cuda:0"], "cuda:0"),
        ("cpu", ["cpu"], None),
    ],
)
def test_the_scales_go_to_the_card_that_runs_the_layers_in_ram(head, rest, want):
    weight = lambda place: types.SimpleNamespace(device = torch.device(place))
    model = types.SimpleNamespace(
        get_output_embeddings = lambda: head and types.SimpleNamespace(weight = weight(head)),
        parameters = lambda: [weight(place) for place in rest],
    )
    card = pel._card_of_host_layers(model)
    assert card == (torch.device(want) if want else None)


@pytest.mark.parametrize("missing", [None, "input_layernorm.weight", "self_attn.q_proj.weight"])
def test_two_cards_load_a_checkpoint_without_one_ordinary_weight(tmp_path, monkeypatch, missing):
    """transformers makes that weight itself, after the layer's last loaded one: nothing had marked the layer as waiting."""
    from accelerate.utils import modeling
    from safetensors.torch import load_file, save_file

    monkeypatch.setenv(pel.PACKED_EXPERTS_ENV, "1")
    assert pel.install_packed_expert_loading()
    _write_checkpoint(str(tmp_path), "nvfp4")
    if missing is not None:
        path = str(tmp_path / "model.safetensors")
        weights = {k: v.clone() for k, v in load_file(path).items()}
        del weights[f"model.layers.1.{missing}"]
        save_file(weights, path, metadata = {"format": "pt"})
    # cpu:0 and cpu:1 stand for two cards; torch calls both "cpu".
    same = modeling.check_device_same
    monkeypatch.setattr(
        modeling, "check_device_same", lambda a, b: a.type == b.type == "cpu" or same(a, b)
    )
    places = {
        "model.embed_tokens": "cpu:0",
        "model.layers.0": "cpu:0",
        "model.layers.1": "cpu:1",
        "model.norm": "cpu:1",
        "lm_head": "cpu:1",
    }
    with begin_block_swap_load([1], places) as state:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(tmp_path), dtype = torch.bfloat16, device_map = places
        )
    assert state.done == {1}
    assert all(p.device.type == "cpu" for p in model.parameters())


def test_without_a_host_load_nothing_changes(tmp_path):
    _write_checkpoint(str(tmp_path), "nvfp4")
    get_device = mu.get_device
    with begin_block_swap_load(0, {"": "cpu"}) as state:
        assert state is None and mu.get_device is get_device
