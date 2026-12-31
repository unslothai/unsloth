# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""offload_layers = "auto" can move layers whose 16-bit weights LoRA's int8 base keeps in RAM."""

import pytest
import torch

pytest.importorskip("unsloth_zoo")
pytest.importorskip("unsloth")

from unsloth.kernels import int8_lora
from unsloth.models import _int8_lora_offload as offload
from unsloth.models import _utils as U

GPU = torch.device("cuda", 0)
WEIGHT, CODES, EXPERTS = 256 * 256 * 2, 256 * 256 + 256 * 4, 1000


class _Layer(torch.nn.Module):
    def __init__(self, int8 = True):
        super().__init__()
        self.linear = torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16)
        self.linear.weight.requires_grad_(False)
        self.experts = torch.nn.Parameter(torch.empty(EXPERTS, dtype = torch.uint8), False)
        if int8:
            state = int8_lora.Int8LoRABaseState.__new__(int8_lora.Int8LoRABaseState)
            state.device, state.offloaded, state.module_methods = GPU, True, {}
            state.wq, state.wqt = torch.empty(256, 256, dtype = torch.int8), None
            state.ws = torch.empty(256, dtype = torch.float32)
            state._key = state._weight_key(self.linear.weight)
            self.linear.__dict__["_unsloth_fp8_lora"] = state


@pytest.fixture(autouse = True)
def moved(monkeypatch):
    """There is no GPU here: the tensor shown there and a weight that goes there stay on the CPU."""
    moved = []
    monkeypatch.setattr(
        offload, "_shown", lambda w, device: torch.empty(1, dtype = w.dtype).expand(w.shape)
    )
    monkeypatch.setattr(offload, "_move", lambda weight, device: moved.append((weight, device)))
    return moved


def _on_gpu(layer):
    weight = layer.linear.weight
    return "_unsloth_fp8_lora" not in layer.linear.__dict__ or weight.stride() == (0, 0)


class _Swap:
    """zoo's rule: only layers with every weight on the GPU can move."""

    def more_layers(self, layers, wanted, free):
        left, picks = min(free.values()), []
        for i in reversed(range(1, len(layers))):
            if left < wanted and _on_gpu(layers[i]):
                picks, left = [i, *picks], left + sum(p.nbytes for p in layers[i].parameters())
        return picks, dict.fromkeys(free, left)


def _model(int8 = True):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(_Layer(int8) for _ in range(6))
    model.__dict__["_unsloth_fp8_lora_bases"] = tuple(m.linear for m in model.layers if int8)
    return model


def test_the_planner_sees_these_layers_on_the_gpu():
    model = _model()
    before = [(m.linear.weight.data_ptr(), m.linear.weight.clone()) for m in model.layers]
    assert _Swap().more_layers(model.layers, 1, {GPU: 0})[0] == []
    with U._gguf_planner_view(model):
        assert _Swap().more_layers(model.layers, 1, {GPU: 0})[0] == [5]
    for layer, (pointer, weight) in zip(model.layers, before):
        assert layer.linear.weight.data_ptr() == pointer
        assert torch.equal(layer.linear.weight, weight)
        state = layer.linear.__dict__["_unsloth_fp8_lora"]
        assert state._key == state._weight_key(layer.linear.weight)  # else the codes are made again


@pytest.mark.parametrize("wanted,count", [(1, 1), (WEIGHT, 2), (3 * CODES, 3), (10**9, 5)])
def test_only_the_codes_count_as_room(wanted, count):
    model = _model()
    with U._gguf_planner_view(model):
        picks, room = offload.more_layers(_Swap(), model.layers, wanted, {GPU: 0})
    assert len(picks) == count
    assert room == {GPU: count * (CODES + EXPERTS)}


def test_other_layers_are_planned_as_before():
    model = _model(int8 = False)
    with U._gguf_planner_view(model):
        found = offload.more_layers(_Swap(), model.layers, 2 * WEIGHT, {GPU: 0})
    assert found == _Swap().more_layers(model.layers, 2 * WEIGHT, {GPU: 0}) and found[0] == [4, 5]


def test_the_codes_go_and_the_swap_takes_the_weights_from_ram(moved):
    model = _model()
    weights = [m.linear.weight.clone() for m in model.layers]
    with offload.without_codes(model, model.layers, [4, 5], GPU):
        for i, layer in enumerate(model.layers):
            assert ("_unsloth_fp8_lora" in layer.linear.__dict__) == (i < 4)
            assert torch.equal(layer.linear.weight, weights[i])
    assert model.__dict__["_unsloth_fp8_lora_bases"] == tuple(m.linear for m in model.layers[:4])
    # Nothing took them here, so they go back to the GPU.
    assert moved == [(model.layers[i].linear.weight, GPU) for i in (4, 5)]


def test_an_error_puts_the_weights_back(moved):
    model = _model()
    with pytest.raises(RuntimeError, match = "no RAM"):
        with offload.without_codes(model, model.layers, [5], GPU):
            raise RuntimeError("no RAM")
    assert moved == [(model.layers[5].linear.weight, GPU)]
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 5


def test_a_layer_of_another_gpu_goes_through_its_own(moved, monkeypatch):
    # The swap would take a weight in RAM for one of its own GPU.
    restored = []
    monkeypatch.setattr(
        int8_lora.Int8LoRABaseState, "restore", lambda self, module: restored.append(module)
    )
    model = _model()
    with offload.without_codes(model, model.layers, [5], torch.device("cuda", 1)):
        assert restored == [model.layers[5].linear]
    assert moved == []


def test_a_layer_with_its_weights_in_ram_lives_on_the_gpu_of_its_codes():
    layer = _Layer()
    assert U._layer_devices([layer]) == {GPU}
    layer.linear.__dict__["_unsloth_fp8_lora"].offloaded = False
    assert U._layer_devices([layer]) == set()
