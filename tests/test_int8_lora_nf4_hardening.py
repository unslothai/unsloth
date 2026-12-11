# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A 4-bit base on the int8 LoRA kernels across reloads, a failed first-step undo, and a reattach after an
eval-mode generate: every path ends with the layer on int8 codes of its current NF4 weight, or back on 4 bit, or
raises Int8LoRAConversionError; never half switched."""

import types

import pytest
import torch

from unsloth.kernels import int8_lora
from unsloth.models import float8_training as f8t

from tests.test_int8_lora_nf4_auto import GIB, _nf4_linear, _qlora_model
from tests.test_int8_lora_nf4_lifecycle import _attached, _ids


class _HostQuantState:
    """A bitsandbytes-like quant state loaded into host RAM: its scales are CPU tensors until moved."""

    def __init__(self, quant_type = "nf4"):
        self.shape = torch.Size([256, 384])
        self.dtype = torch.bfloat16
        self.quant_type = quant_type
        self.absmax = torch.ones(8)
        self.moved = []

    def to(self, device):
        self.moved.append(torch.device(device))
        self.absmax = torch.empty(0, device = "meta")


def _replacement(fill, quant_state = None):
    weight = _nf4_linear(out = 256, inp = 384).weight
    weight.data.fill_(fill)
    if quant_state is not None:
        weight.quant_state = quant_state
    return weight


def test_a_host_loaded_weight_brings_its_scales_to_the_gpu_before_decoding(monkeypatch):
    base, state = _attached(monkeypatch)
    seen = []
    monkeypatch.setattr(
        int8_lora,
        "_nf4_dense",
        lambda packed, quant_state, device: seen.append(list(quant_state.moved))
        or torch.full((256, 384), 2.0, dtype = torch.bfloat16),
    )
    quant_state = _HostQuantState()
    base.load_state_dict({"weight": _replacement(2, quant_state)}, assign = True)
    assert seen == [[torch.device("cuda", 0)]]
    assert state.quant_state is quant_state and state.wq is not None


def test_an_fp4_weight_loaded_into_a_converted_layer_goes_back_to_4bit(monkeypatch):
    base, state = _attached(monkeypatch)
    state.offloaded = False  # its master on the GPU (a CPU stand-in here)
    quantized = state.quantizations
    base.load_state_dict({"weight": _replacement(2, _HostQuantState("fp4"))}, assign = True)
    assert "_unsloth_fp8_lora" not in base.__dict__
    assert "forward" not in base.__dict__ and "_unsloth_fp8_lora_load_hook" not in base.__dict__
    assert state.quantizations == quantized


def test_an_adapter_only_load_keeps_the_int8_codes(monkeypatch):
    base, state = _attached(monkeypatch)
    codes, quantized = state.wq, state.quantizations
    # PEFT loads adapters with strict=False: PyTorch still runs every visited module's post-load hook.
    base.load_state_dict({}, strict = False)
    assert state.wq is codes and state.quantizations == quantized
    # A real reload still re-quantizes.
    base.load_state_dict({"weight": _replacement(3)}, assign = True)
    assert state.quantizations == quantized + 1


def test_an_inference_mode_weight_loads(monkeypatch):
    base, state = _attached(monkeypatch)
    with torch.inference_mode():
        weight = _replacement(2)
    base.load_state_dict({"weight": weight}, assign = True)
    assert state.wq is not None and state._key[1] is None
    # An inference tensor changes in place under inference_mode() without a version bump: still re-quantized.
    quantized = state.quantizations
    with torch.inference_mode():
        base.load_state_dict({"weight": _replacement(5)})
    assert state.quantizations == quantized + 1


@pytest.fixture
def pending(monkeypatch):
    model = _qlora_model(hidden = 4096)
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    model._unsloth_int8_lora_auto = True
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: 32 * GIB)
    monkeypatch.setattr(f8t, "_int8_revert_reserve_bytes", lambda model, inputs: 4 * GIB)
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 170)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return model


def test_a_cache_release_error_during_the_undo_stops_training(pending, monkeypatch):
    def enable(
        model,
        recipe = None,
        allow_cpu = False,
    ):
        model[0].base_layer.__dict__["_unsloth_fp8_lora"] = types.SimpleNamespace(
            wq = torch.zeros(4), ws = torch.zeros(1), wqt = None, _key = "k"
        )
        raise RuntimeError("triton launch failed")

    def empty_cache():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(f8t, "enable_fp8_lora", enable)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    with pytest.raises(f8t.Int8LoRAConversionError):
        f8t.settle_int8_lora_auto(pending, _ids(4, 2048))
    assert pending._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_OFF


class _State:
    offloaded = False
    device = torch.device("cpu")

    def restore(self, module):
        return False


def _converting(monkeypatch, fail_at = None):
    """The real enable_fp8_lora over stand-in attachments; attaching layer `fail_at` (0-based) runs out of memory
    after the layer is attached."""
    calls = []

    def attach(module, offload = None):
        module.__dict__["_unsloth_fp8_lora"] = _State()
        module.__dict__["forward"] = lambda x: x
        calls.append(module)
        if fail_at is not None and len(calls) == fail_at + 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return module.__dict__["_unsloth_fp8_lora"]

    monkeypatch.setattr(int8_lora, "attach_int8_nf4_base", attach)
    monkeypatch.setattr(int8_lora, "min_hidden", lambda device = None: 0)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_loss", lambda model: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_operators", lambda model: None)
    monkeypatch.setattr(f8t, "_load_fp8_lora_kernels", lambda: int8_lora._fp8)
    monkeypatch.setattr(int8_lora._fp8, "offload_supported", lambda: True)
    enable = f8t.enable_fp8_lora
    # Stand-in layers live on the CPU.
    monkeypatch.setattr(
        f8t, "enable_fp8_lora", lambda model, *a, **k: enable(model, allow_cpu = True)
    )
    return calls


def _converted(model):
    return [m for m in model.modules() if "_unsloth_fp8_lora" in m.__dict__]


def _trainable(pending, layers = 3):
    model = _qlora_model(hidden = 4096, layers = layers)
    for name in ("_unsloth_fp8_lora_recipe", "_unsloth_int8_lora_auto"):
        setattr(model, name, getattr(pending, name))
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_ON
    # Its own class: the train() hook is installed per class.
    model.__class__ = type("Model", (torch.nn.Sequential,), {})
    model.__dict__["_unsloth_int8_lora_nf4_reserve"] = 4 * GIB
    model.__dict__["_unsloth_fp8_lora_bases"] = ()
    return model


def test_a_failure_part_way_still_tracks_every_attached_layer(pending, monkeypatch):
    model = _trainable(pending)
    _converting(monkeypatch, fail_at = 1)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        f8t.enable_fp8_lora(model, allow_cpu = True)
    assert len(_converted(model)) == 2
    assert set(map(id, model.__dict__["_unsloth_fp8_lora_bases"])) == set(
        map(id, _converted(model))
    )
    f8t.restore_fp8_lora_for_inference(model)
    assert _converted(model) == []


def test_a_reattach_that_runs_out_of_memory_goes_back_to_4bit(pending, monkeypatch, capsys):
    model = _trainable(pending)
    calls = _converting(monkeypatch, fail_at = 1)
    f8t.reattach_fp8_lora_on_train(model)
    model.train()
    assert len(calls) == 2 and _converted(model) == []
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_OFF
    assert "rest of training" in capsys.readouterr().out
    # Training goes on in 4 bit: no further attempt.
    model.train()
    assert len(calls) == 2


def test_a_reattach_checks_the_memory_again(pending, monkeypatch, capsys):
    model = _trainable(pending)
    calls = _converting(monkeypatch)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: 1 * GIB)
    f8t.reattach_fp8_lora_on_train(model)
    model.train()
    assert calls == [] and _converted(model) == []
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_OFF
    assert "GPU memory is free" in capsys.readouterr().out


def test_a_reattach_that_fits_converts_every_layer(pending, monkeypatch):
    model = _trainable(pending)
    calls = _converting(monkeypatch)
    f8t.reattach_fp8_lora_on_train(model)
    model.train()
    assert len(calls) == 3 and len(_converted(model)) == 3
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_ON
