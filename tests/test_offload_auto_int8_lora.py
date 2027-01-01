# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib

import pytest
import torch
from real_accelerator import has_real_cuda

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
    moved = []
    monkeypatch.setattr(
        offload, "_shown", lambda w, device: torch.empty(1, dtype = w.dtype).expand(w.shape)
    )
    monkeypatch.setattr(offload, "_move", lambda weight, device: moved.append((weight, device)))
    return moved


@pytest.fixture(autouse = True)
def made(monkeypatch):
    made = []

    def attach(module, offload = None):
        made.append((module, offload))
        module.__dict__["_unsloth_fp8_lora"] = _Layer().linear.__dict__["_unsloth_fp8_lora"]

    monkeypatch.setattr(int8_lora, "attach_int8_lora_base", attach)
    return made


def _on_gpu(layer):
    weight = layer.linear.weight
    return "_unsloth_fp8_lora" not in layer.linear.__dict__ or weight.stride() == (0, 0)


class _Swap:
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
        assert state._key == state._weight_key(layer.linear.weight)


@pytest.mark.parametrize("wanted,count", [(1, 1), (WEIGHT, 2), (3 * CODES, 3), (10**9, 5)])
def test_only_the_codes_count_as_room(wanted, count):
    model = _model()
    with U._gguf_planner_view(model):
        picks, room = offload.more_layers(_Swap(), model.layers, wanted, {GPU: 0})
    assert len(picks) == count
    assert room == {GPU: count * (CODES + EXPERTS)}


def _two_gpus():
    other, model = torch.device("cuda", 1), _model()
    for layer in model.layers[3:]:
        layer.linear.__dict__["_unsloth_fp8_lora"].device = other
    return model, other


def test_each_gpu_counts_only_its_own_layers():
    model, other = _two_gpus()

    class Swap:
        def more_layers(self, layers, wanted, free):
            picks, room = [], dict(free)
            for device, mine in ((GPU, (2, 1)), (other, (5, 4))):
                for i in mine:
                    if room[device] < wanted:
                        picks.append(i)
                        room[device] += WEIGHT + EXPERTS
            return picks, room

    found = offload.more_layers(Swap(), model.layers, CODES, {GPU: 0, other: CODES})
    assert found == ([2], {GPU: CODES + EXPERTS, other: CODES})


def test_the_load_time_plan_counts_only_the_codes_of_each_gpu():
    model, other = _two_gpus()
    asked = []

    def plan(layers, wanted, depth, free_bytes):
        asked.append(free_bytes)
        return [5], 0

    free = {GPU: 10 * WEIGHT, other: 10 * WEIGHT}
    assert offload.swap_indices(plan, model.layers, 1, 2, free_bytes = free) == ([5], 0)
    assert asked == [free, {GPU: 10 * WEIGHT, other: 9 * WEIGHT + CODES}]


def test_other_layers_are_planned_as_before():
    model = _model(int8 = False)
    with U._gguf_planner_view(model):
        found = offload.more_layers(_Swap(), model.layers, 2 * WEIGHT, {GPU: 0})
    assert found == _Swap().more_layers(model.layers, 2 * WEIGHT, {GPU: 0}) and found[0] == [4, 5]


def test_the_codes_go_and_the_swap_takes_the_weights_from_ram(moved, made):
    model = _model()
    weights = [m.linear.weight.clone() for m in model.layers]
    with offload.without_codes(model, model.layers, [4, 5], GPU):
        for i, layer in enumerate(model.layers):
            assert ("_unsloth_fp8_lora" in layer.linear.__dict__) == (i < 4)
            assert torch.equal(layer.linear.weight, weights[i])
    assert moved == [(model.layers[i].linear.weight, GPU) for i in (4, 5)]
    assert made == [(model.layers[i].linear, True) for i in (4, 5)]
    assert model.__dict__["_unsloth_fp8_lora_bases"] == tuple(m.linear for m in model.layers)


def test_a_layer_that_the_swap_took_gets_no_codes(moved, made):
    model = _model()
    with offload.without_codes(model, model.layers, [5], GPU):
        model.layers[5].linear.weight.data = torch.empty(0, dtype = torch.bfloat16)
    assert made == [] and len(model.__dict__["_unsloth_fp8_lora_bases"]) == 5


def test_layers_that_return_get_their_codes_one_by_one(made):
    from unsloth.models import _merged_accumulation as merge

    model, log = _model(), []

    class Swap:
        refuses = ()

        def shrink(self, layers, less):
            log.append((less, len(made)))
            return [] if less[0] in self.refuses else less

    codes = offload.codes_in(model.layers, [3, 4, 5])
    with offload.without_codes(model, model.layers, [3, 4, 5], GPU):
        for i in (3, 4, 5):
            model.layers[i].linear.weight.data = torch.empty(0, dtype = torch.bfloat16)
    moved = dict(layers = [3, 4, 5], codes = codes)
    assert merge._shrink(model, Swap(), model.layers, moved) == [3, 4, 5] == moved["layers"]
    assert log == [([3], 0), ([4], 1), ([5], 2)]
    assert [m for m, _ in made] == [model.layers[i].linear for i in (3, 4, 5)]
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 6

    swap, moved = Swap(), dict(layers = [3, 4, 5], codes = codes)
    swap.refuses = (4,)
    assert merge._shrink(model, swap, model.layers, moved) is False and moved["layers"] == [4, 5]


def test_without_the_memory_for_codes_a_layer_trains_in_16_bit(made, monkeypatch):
    model = _model()
    codes = offload.codes_in(model.layers, [5])
    with offload.without_codes(model, model.layers, [5], GPU):
        model.layers[5].linear.weight.data = torch.empty(0, dtype = torch.bfloat16)

    def full(module, offload = None):
        raise torch.OutOfMemoryError("CUDA out of memory")

    offload.codes_again(model, [(i, m, full, o) for i, m, _, o in codes])
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 5


def test_an_error_puts_the_weights_back(moved):
    model = _model()
    with pytest.raises(RuntimeError, match = "no RAM"):
        with offload.without_codes(model, model.layers, [5], GPU):
            raise RuntimeError("no RAM")
    assert moved == [(model.layers[5].linear.weight, GPU)]
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 6


def test_after_an_error_each_layer_gets_its_codes_before_the_next_weight_returns(monkeypatch):
    log = []
    monkeypatch.setattr(offload, "_move", lambda weight, device: log.append(("weight", id(weight))))
    monkeypatch.setattr(
        int8_lora,
        "attach_int8_lora_base",
        lambda module, offload = None: log.append(("codes", id(module.weight))),
    )
    model = _model()
    with pytest.raises(RuntimeError, match = "no RAM"):
        with offload.without_codes(model, model.layers, [3, 4, 5], GPU):
            raise RuntimeError("no RAM")
    weights = [id(model.layers[i].linear.weight) for i in (3, 4, 5)]
    assert log == [(what, w) for w in weights for what in ("weight", "codes")]


def test_layers_return_in_16_bit_to_a_run_that_left_int8(made):
    model = _model()
    codes = offload.codes_in(model.layers, [5])
    with offload.without_codes(model, model.layers, [5], GPU):
        model.layers[5].linear.weight.data = torch.empty(0, dtype = torch.bfloat16)
    model.__dict__.update(_unsloth_fp8_lora_bases = (), _unsloth_int8_lora_auto_small_batch = 64)
    offload.codes_again(model, codes)
    assert made == [] and model.__dict__["_unsloth_fp8_lora_bases"] == ()


@pytest.mark.parametrize("picks,freed", [([5], 1), ([], 0)])
def test_the_old_copies_in_ram_are_freed_after_a_move(monkeypatch, picks, freed):
    calls = []
    monkeypatch.setattr(offload, "_free_pinned_copies", lambda: calls.append(1))
    model = _model()
    with offload.without_codes(model, model.layers, picks, GPU):
        for i in picks:
            model.layers[i].linear.weight.data = torch.empty(0, dtype = torch.bfloat16)
    assert len(calls) == freed


def test_a_layer_of_another_gpu_goes_through_its_own(moved, monkeypatch):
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


def _full_card(monkeypatch, tries):
    """The card has no room for a 16-bit weight, `tries` times per layer."""
    left = {}

    def move(weight, device):
        if left.setdefault(id(weight), tries):
            left[id(weight)] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(offload, "_move", move)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_a_full_card_gets_the_codes_straight_from_ram(made, monkeypatch):
    """Else the weights stayed in host RAM without codes, and the next forward stopped."""
    model, asked = _model(), []

    def attach(
        module,
        offload = None,
        device = None,
    ):
        asked.append((module, offload, device))
        module.__dict__["_unsloth_fp8_lora"] = _Layer().linear.__dict__["_unsloth_fp8_lora"]

    monkeypatch.setattr(int8_lora, "attach_int8_lora_base", attach)
    _full_card(monkeypatch, tries = 9)
    with pytest.raises(ValueError, match = "the swap failed"):
        with offload.without_codes(model, model.layers, [4, 5], GPU):
            raise ValueError("the swap failed")
    assert asked == [(model.layers[i].linear, True, GPU) for i in (4, 5)]
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 6


@pytest.mark.parametrize("tries", [1, 9])
def test_a_layer_that_does_not_fit_is_tried_again_after_the_others(monkeypatch, tries):
    model = _model()
    last = model.layers[5].linear

    def attach(
        module,
        offload = None,
        device = None,
    ):
        if device is not None:
            raise torch.OutOfMemoryError("CUDA out of memory")
        module.__dict__["_unsloth_fp8_lora"] = _Layer().linear.__dict__["_unsloth_fp8_lora"]

    monkeypatch.setattr(int8_lora, "attach_int8_lora_base", attach)
    _full_card(monkeypatch, tries)
    fails = contextlib.nullcontext() if tries == 1 else pytest.raises(offload.LayersLeftInRam)
    with fails:
        with offload.without_codes(model, model.layers, [4, 5], GPU):
            pass
    assert ("_unsloth_fp8_lora" in last.__dict__) == (tries == 1)


@pytest.mark.parametrize("raises", [False, True])
def test_a_layer_that_returned_before_one_that_did_not_keeps_its_activations_again(made, raises):
    from unsloth.models import _merged_accumulation as merge

    model = _model()

    class Swap:
        def shrink(self, layers, less):
            if less[0] == 4:
                if raises:
                    raise torch.OutOfMemoryError("CUDA out of memory")
                return []
            return less

    moved = dict(layers = [3, 4, 5], codes = offload.codes_in(model.layers, [3, 4, 5]), kept = [3, 5])
    with pytest.raises(torch.OutOfMemoryError) if raises else contextlib.nullcontext():
        assert merge._shrink(model, Swap(), model.layers, moved) is False
    assert moved["layers"] == [4, 5]
    marked = [i for i in range(6) if "_unsloth_skip_checkpoint" in model.layers[i].__dict__]
    assert marked == [3]


class _Held:
    def __init__(self, n, device):
        self.n, self.device = n, torch.device(device)

    def numel(self):
        return self.n


@pytest.mark.parametrize(
    "was,left,error",
    [
        ((4, "cuda"), (0, "cuda"), offload.LayersLeftInRam),
        ((4, "cuda"), (4, "cpu"), offload.LayersLeftInRam),
        ((4, "cuda"), (4, "cuda"), ValueError),
        ((4, "cpu"), (4, "cpu"), ValueError),
        ((4, "cpu"), (4, "cuda"), ValueError),
    ],
)
def test_a_failed_move_stops_if_a_weight_did_not_come_back(monkeypatch, was, left, error):
    """Else training went on and stopped in the next forward with an empty weight."""
    layers, held = _model().layers, _Held(*was)
    monkeypatch.setattr(offload, "_tensors_of", lambda weight: [held])

    class Swap:
        indices = [0]

        def extend(self, layers, picks):
            held.__init__(*left)
            raise ValueError("no host RAM")

    with pytest.raises(error):
        offload.grow_swap(Swap(), layers, [4, 5])


@pytest.mark.parametrize("error", [offload.LayersLeftInRam, ValueError])
def test_a_trainer_does_not_start_without_its_weights(monkeypatch, error):
    def replan(trainer):
        raise error("no room")

    monkeypatch.setattr(U, "replan_auto_offload_for_trainer", replan)
    stops = contextlib.nullcontext() if error is ValueError else pytest.raises(error)
    with stops:
        assert U._replan_auto_offload_safely(None) is None


def test_codes_made_from_host_ram_are_the_same(monkeypatch):
    monkeypatch.undo()
    layers = [torch.nn.Linear(256, 256, bias = False, dtype = torch.bfloat16) for _ in range(2)]
    layers[1].load_state_dict(layers[0].state_dict())
    for layer in layers:
        layer.weight.requires_grad_(False)
    device = torch.device("cuda", 0) if has_real_cuda() else torch.device("cpu")
    layers[0].to(device)
    usual = int8_lora.attach_int8_lora_base(layers[0], offload = False)
    direct = int8_lora.attach_int8_lora_base(layers[1], offload = True, device = device)
    assert torch.equal(usual.wq, direct.wq) and torch.equal(usual.ws, direct.ws)
    assert direct.offloaded and direct.device == device and layers[1].weight.device.type == "cpu"
