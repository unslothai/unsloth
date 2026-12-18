# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth.kernels import int8_lora
from unsloth.models import float8_training as f8t

from tests.test_int8_lora_nf4_auto import GIB, _Lora, _nf4_linear, _qlora_model


def _fill_dense(monkeypatch):
    # The packed byte stands for the whole dense weight: enough to tell old and new codes apart on CPU.
    monkeypatch.setattr(
        int8_lora,
        "_nf4_dense",
        lambda packed, quant_state, device: packed[0, 0]
        .float()
        .expand(256, 384)
        .contiguous()
        .to(torch.bfloat16),
    )


def _attached(monkeypatch, fill = 1):
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    _fill_dense(monkeypatch)
    base = _nf4_linear(out = 256, inp = 384)
    base.weight.data.fill_(fill)
    state = int8_lora.attach_int8_nf4_base(base, offload = False)
    # A CUDA state with its master in host RAM, quantized on CPU here.
    state.device = torch.device("cuda", 0)
    state.offloaded = True
    state._key = None
    state.refresh(base.weight)
    assert state.wq is not None
    return base, state


def test_loaded_weight_requantizes_before_a_compiled_forward(monkeypatch):
    base, state = _attached(monkeypatch)
    x = torch.ones(1, 384, dtype = torch.float32)
    torch._dynamo.reset()
    compiled = torch.compile(base, fullgraph = True, backend = "aot_eager")
    before = compiled(x)
    replacement = _nf4_linear(out = 256, inp = 384).weight
    replacement.data.fill_(2)
    base.load_state_dict({"weight": replacement}, assign = True)
    after = compiled(x)
    torch.testing.assert_close(after, before * 2)
    torch.testing.assert_close(base(x), after)


def test_detach_removes_the_load_hook(monkeypatch):
    base, state = _attached(monkeypatch)
    hook = base.__dict__["_unsloth_fp8_lora_load_hook"]
    assert hook.id in base._load_state_dict_post_hooks
    state.offloaded = False
    int8_lora._fp8.detach_fp8_lora_base(base)
    assert hook.id not in base._load_state_dict_post_hooks
    assert "_unsloth_fp8_lora" not in base.__dict__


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

    def enable(
        model,
        recipe = None,
        allow_cpu = False,
    ):
        model[0].base_layer.__dict__["_unsloth_fp8_lora"] = types.SimpleNamespace(
            wq = torch.zeros(4), ws = torch.zeros(1), wqt = None, _key = "k"
        )
        raise RuntimeError("triton launch failed")

    monkeypatch.setattr(f8t, "enable_fp8_lora", enable)
    return model


def _ids(batch, seq):
    return {"input_ids": torch.zeros(batch, seq, dtype = torch.long)}


def test_a_failed_switch_goes_back_to_4bit(pending, monkeypatch):
    model = pending
    first = model[0].base_layer
    undone = []

    def restore(model):
        undone.append(model.__dict__.get("_unsloth_fp8_lora_bases"))
        for module in undone[-1]:
            module.__dict__.pop("_unsloth_fp8_lora", None)

    monkeypatch.setattr(f8t, "restore_fp8_lora_for_inference", restore)
    assert f8t.settle_int8_lora_auto(model, _ids(4, 2048)) == f8t.INT8_LORA_NF4_OFF
    assert undone == [(first,)]
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_OFF
    assert model._unsloth_int8_lora_auto is False
    assert not any("_unsloth_fp8_lora" in m.__dict__ for m in model.modules())


def test_a_failed_undo_stops_training(pending, monkeypatch):
    def restore(model):
        raise RuntimeError("restore failed")

    monkeypatch.setattr(f8t, "restore_fp8_lora_for_inference", restore)
    with pytest.raises(f8t.Int8LoRAConversionError):
        f8t.settle_int8_lora_auto(pending, _ids(4, 2048))
    assert pending._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_OFF


def test_trainer_reraises_a_half_switched_base(monkeypatch):
    from transformers import Trainer as HFTrainer

    from unsloth.models._utils import patch_gradient_accumulation_fix

    class Trainer(HFTrainer):
        pass

    patch_gradient_accumulation_fix(Trainer)
    assert Trainer.__dict__.get("_unsloth_settles_int8_lora_auto", False)

    def settle(model, inputs):
        raise f8t.Int8LoRAConversionError("half switched")

    monkeypatch.setattr(f8t, "settle_int8_lora_auto", settle)
    trainer = types.SimpleNamespace(model = torch.nn.Linear(2, 2))
    with pytest.raises(f8t.Int8LoRAConversionError):
        Trainer.training_step(trainer, trainer.model, _ids(1, 8))


class _Owner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 2)
        self.layer.gradient_checkpointing = False
        self.__dict__["_unsloth_fp8_lora_bases"] = (self.layer,)


def test_eval_generate_without_checkpointing_reattaches_on_train(monkeypatch):
    from unsloth.models import vision

    model = _Owner()
    model.eval()
    enabled = []
    monkeypatch.setattr(f8t, "enable_fp8_lora", lambda m, *a, **k: enabled.append(m) or [])

    def generate(self, *args, **kwargs):
        self.__dict__["_unsloth_fp8_lora_bases"] = ()
        return "tokens"

    wrapped = vision._generate_restoring_training_mode(generate)
    assert wrapped(model) == "tokens"
    assert enabled == []
    model.train(False)
    assert enabled == []
    model.train()
    assert enabled == [model]
    model.train()
    assert enabled == [model]


def test_eval_generate_that_keeps_the_bases_sets_no_reattach(monkeypatch):
    from unsloth.models import vision

    model = _Owner()
    model.eval()
    enabled = []
    monkeypatch.setattr(f8t, "enable_fp8_lora", lambda m, *a, **k: enabled.append(m) or [])
    wrapped = vision._generate_restoring_training_mode(lambda self, *a, **k: "tokens")
    assert wrapped(model) == "tokens"
    model.train()
    assert enabled == []


def test_fp4_base_keeps_its_4bit_kernels():
    nf4 = _nf4_linear()
    nf4.weight.quant_state.quant_type = "nf4"
    fp4 = _nf4_linear()
    fp4.weight.quant_state.quant_type = "fp4"
    assert f8t._nf4_linear(nf4)
    assert not f8t._nf4_linear(fp4)
    model = torch.nn.Sequential(_Lora(fp4))
    assert not f8t._nf4_base_convertible(model)
    assert f8t._nf4_base_convertible(torch.nn.Sequential(_Lora(nf4)))


def test_train_after_for_training_reattached_does_not_convert_again(monkeypatch):
    from unsloth.models import vision

    model = _Owner()
    model.eval()
    enabled = []
    monkeypatch.setattr(f8t, "enable_fp8_lora", lambda m, *a, **k: enabled.append(m) or [])

    def generate(self, *args, **kwargs):
        self.__dict__["_unsloth_fp8_lora_bases"] = ()
        return "tokens"

    vision._generate_restoring_training_mode(generate)(model)
    # for_training attached the bases without going through the patched train().
    model.__dict__["_unsloth_fp8_lora_bases"] = (model.layer,)
    model.train()
    assert enabled == []
    assert f8t._REATTACH_ON_TRAIN not in model.__dict__
