# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The int8 LoRA base is a speed step: a card without room for a second copy of the weights still trains."""

import types
import weakref

import pytest
import torch
from real_accelerator import has_real_cuda

from unsloth.models import float8_training as f8t

IL = pytest.importorskip("unsloth.kernels.int8_lora")
FL = pytest.importorskip("unsloth.kernels.fp8_lora")
OOM = torch.cuda.OutOfMemoryError


def _layer(
    rows = 1024,
    cols = 256,
    device = "cpu",
):
    torch.manual_seed(0)
    layer = torch.nn.Linear(cols, rows, bias = False, dtype = torch.bfloat16, device = device)
    layer.weight.requires_grad_(False)
    return layer


def test_codes_come_from_host_ram_when_the_card_is_full(monkeypatch):
    monkeypatch.setattr(FL, "_OFFLOAD_CPU_WEIGHTS", True)
    want = IL.attach_int8_lora_base(_layer(), offload = True)
    real, tries = IL.Int8LoRABaseState.__init__, []

    def full(
        self,
        weight,
        device = None,
    ):
        tries.append(device)
        if device is None:
            raise OOM("no room beside the 16-bit weight")
        real(self, weight, device)

    monkeypatch.setattr(IL.Int8LoRABaseState, "__init__", full)
    layer = _layer()
    weight, values = layer.weight, layer.weight.detach().clone()
    state = IL.attach_int8_lora_base(layer, offload = True)
    assert tries == [None, torch.device("cpu")] and state.offloaded
    assert layer.weight is weight and torch.equal(weight, values)
    assert torch.equal(state.wq, want.wq) and torch.equal(state.ws, want.ws)
    # Nothing to give up when the 16-bit weight has to stay on the card.
    with pytest.raises(OOM):
        IL.attach_int8_lora_base(_layer(), offload = False)


def test_a_failed_second_try_frees_its_codes_and_gives_the_weight_back(monkeypatch):
    monkeypatch.setattr(FL, "_OFFLOAD_CPU_WEIGHTS", True)
    codes = []

    def full(
        self,
        weight,
        device = None,
    ):
        self.wq = torch.empty(8)
        codes.append(weakref.ref(self.wq))
        raise OOM("no room at all")

    monkeypatch.setattr(IL.Int8LoRABaseState, "__init__", full)
    layer = _layer()
    values = layer.weight.detach().clone()
    with pytest.raises(OOM) as caught:
        IL.attach_int8_lora_base(layer, offload = True)
    assert len(codes) == 2 and caught.tb is not None
    assert [ref() for ref in codes] == [None, None]
    assert torch.equal(layer.weight, values) and "_unsloth_fp8_lora" not in layer.__dict__


@pytest.mark.parametrize("rows", [16, 100, 4096])
def test_tiles_do_not_change_the_codes(rows):
    weight = _layer(4096, 256).weight.detach()
    want, got = IL.quantize_weight(weight), IL.quantize_weight(weight, rows)
    assert all(torch.equal(a, b) for a, b in zip(want, got))


def test_fp8_layers_stay_fp8_without_room_for_the_largest(monkeypatch, capsys):
    model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.Linear(256, 512))
    for m in model:
        m.weight = torch.nn.Parameter(m.weight.to(torch.float8_e4m3fn), requires_grad = False)
    bases = {id(m): torch.bfloat16 for m in model}
    largest = 512 * 256 * 2
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda device: largest)
    assert f8t._room_beside_fp8(model, bases)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda device: largest - 1)
    assert not f8t._room_beside_fp8(model, bases)

    monkeypatch.setattr(f8t, "_int8_fp8_bases", lambda *a: bases)
    monkeypatch.setattr(f8t, "_fp8_checkpoint_to_16bit", lambda model: pytest.fail("made a copy"))
    for _ in range(2):  # get_peft_model, then the trainer
        assert f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True) == []
    assert all(m.weight.dtype == torch.float8_e4m3fn for m in model)
    assert capsys.readouterr().out.count("so they train in FP8") == 1


@pytest.mark.parametrize("auto", [True, False])
def test_strict_engage_refuses_the_fp8_fallback_of_a_requested_base(monkeypatch, auto):
    model = torch.nn.Sequential(torch.nn.Linear(256, 256))
    model._unsloth_int8_lora_auto = auto
    monkeypatch.setenv("UNSLOTH_STRICT_ENGAGE", "1")
    monkeypatch.setattr(f8t, "_int8_fp8_bases", lambda *a: {id(model[0]): torch.bfloat16})
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda device: 0)
    if auto:
        assert f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True) == []
        return
    with pytest.raises(RuntimeError, match = "no GPU memory left"):
        f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE, allow_cpu = True)


@pytest.mark.parametrize("short", [True, False])
def test_the_last_free_memory_is_left_for_the_answer(monkeypatch, capsys, short):
    monkeypatch.setattr(FL, "_OFFLOAD_CPU_WEIGHTS", True)
    model = torch.nn.Sequential(*[_layer() for _ in range(4)])
    for layer in model:
        IL.attach_int8_lora_base(layer, offload = True)
    model._unsloth_fp8_lora_bases = tuple(model)
    size = 1024 * 256 * 2
    free = [f8t._ANSWER_ROOM + 2 * size + size // 2]

    def detach(module, **kwargs):
        free[0] -= size
        FL.detach_fp8_lora_base(module)

    kernels = types.SimpleNamespace(
        rollout_park_mode = FL.rollout_park_mode, detach_fp8_lora_base = detach
    )
    monkeypatch.setattr(f8t, "_load_fp8_lora_kernels", lambda: kernels)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda device: free[0])
    monkeypatch.setattr(f8t, "_masters_short_of_room", lambda bases, drop_codes: short)
    f8t.restore_fp8_lora_for_inference(model, keep_if_short = True)
    kept = ["_unsloth_fp8_lora" in layer.__dict__ for layer in model]
    assert kept == (
        [False, False, True, True] if short else [False] * 4
    )  # with room for all: as before
    assert ("2 of 4 base layers" in capsys.readouterr().out) is short


@pytest.mark.parametrize("mode, raises", [(f8t.INT8_LORA_NF4_ON, False), (None, True)])
def test_a_second_train_of_a_4bit_model_survives_a_full_card(monkeypatch, capsys, mode, raises):
    model = torch.nn.Module()
    if mode is not None:
        model._unsloth_int8_lora_nf4 = mode
    undone = []

    def full(model):
        raise OOM("full")

    monkeypatch.setattr(f8t, "enable_fp8_lora", full)
    monkeypatch.setattr(f8t, "_undo_int8_lora_conversion", lambda *a: undone.append(a[0]))
    if raises:  # a base the user asked for
        with pytest.raises(OOM):
            f8t.enable_fp8_lora_for_training(model)
        return
    f8t.enable_fp8_lora_for_training(model)
    assert undone == [model]
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_OFF
    assert "stays off the int8" in capsys.readouterr().out


@pytest.mark.skipif(
    not has_real_cuda()
    or not torch.cuda.is_available()
    or IL.int8_lora_supported("cuda") is not None,
    reason = "needs an NVIDIA card with the int8 kernels",
)
def test_a_card_that_is_full_attaches_every_layer():
    layers = [_layer(4096, 2048, "cuda") for _ in range(8)]
    want = [IL.quantize_weight(layer.weight.detach())[0].cpu() for layer in layers]
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    used = torch.cuda.memory_reserved()
    torch.cuda.set_per_process_memory_fraction((used + (4 << 20)) / total)
    try:
        held = []
        with pytest.raises(OOM):  # free tails inside the reserved memory are room too
            while True:
                held.append(torch.empty(2 << 20, dtype = torch.uint8, device = "cuda"))
        with pytest.raises(OOM):
            torch.empty(8 << 20, dtype = torch.uint8, device = "cuda")
        for layer, codes in zip(layers, want):
            state = IL.attach_int8_lora_base(layer, offload = True)
            assert state.offloaded and torch.equal(state.wq.cpu(), codes)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
