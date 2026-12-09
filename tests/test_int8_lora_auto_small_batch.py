# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The automatic int8 LoRA base goes back to bfloat16 at the first step when the micro-batch is too small."""

import types

import pytest
import torch

from unsloth.models import float8_training as f8t


class _State:
    def __init__(self):
        self.offloaded = True
        self.restored = 0

    def restore(self, module):
        self.restored += 1
        self.offloaded = False
        return True


class _Lora(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.base_layer = torch.nn.Linear(n, n, bias = False, dtype = torch.bfloat16)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(n, 4, bias = False)})


def _auto_model(hidden, auto = True):
    model = torch.nn.Sequential(_Lora(64), _Lora(64))
    model.config = types.SimpleNamespace(hidden_size = hidden)
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    if auto:
        model._unsloth_int8_lora_auto = True
    states = []
    for lora in model:
        state = _State()
        base = lora.base_layer
        base.__dict__["_unsloth_fp8_lora"] = state
        base.__dict__["forward"] = lambda x: x
        base.__dict__["_unsloth_fused_lora_forward"] = object()
        states.append(state)
    model.__dict__["_unsloth_fp8_lora_bases"] = tuple(lora.base_layer for lora in model)
    return model, states


def _ids(batch, seq):
    return {"input_ids": torch.zeros(batch, seq, dtype = torch.long)}


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)


def test_floor_follows_the_measured_crossovers():
    # Qwen3-1.7B (hidden 2048): 1 x 512 measured 0.89-0.94x bf16, 1 x 1024 1.17-1.25x.
    floor = f8t.int8_lora_auto_min_tokens(2048)
    assert 512 < floor <= 1024
    # Qwen3-8B (hidden 4096): 1 x 256 measured 0.86x, 1 x 512 1.10x.
    floor = f8t.int8_lora_auto_min_tokens(4096)
    assert 256 < floor <= 512
    # Wider models amortize the fixed per-call cost over more columns: a lower floor.
    assert f8t.int8_lora_auto_min_tokens(5120) < f8t.int8_lora_auto_min_tokens(4096)
    assert f8t.int8_lora_auto_min_tokens(None) == f8t.int8_lora_auto_min_tokens(2048)


@pytest.mark.parametrize(
    "sms, hidden, wins, loses",
    [
        # RTX 5090 (170 SMs) / RTX 4090 (128): 1.7B 1 x 512 0.94x / 0.89x, 1 x 1024 1.25x / 1.17x.
        (170, 2048, 1024, 512),
        (128, 2048, 1024, 512),
        # RTX 4090 8B: 1 x 256 0.86x, 1 x 512 1.10x.
        (128, 4096, 512, 256),
        # L4 (58 SMs, slower GEMMs amortize the fixed cost sooner): 1.7B 1 x 256 0.96x, 1 x 512 1.05x.
        (58, 2048, 512, 256),
    ],
)
def test_floor_scales_with_the_cards_sm_count(sms, hidden, wins, loses):
    floor = f8t.int8_lora_auto_min_tokens(hidden, sms)
    assert loses < floor <= wins


def test_floor_env_override(monkeypatch):
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "0")
    assert f8t.int8_lora_auto_min_tokens(2048) == 0
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "4096")
    assert f8t.int8_lora_auto_min_tokens(4096) == 4096


@pytest.mark.parametrize(
    "hidden, batch, seq",
    [(2048, 1, 512), (2048, 1, 256), (4096, 1, 256)],
)
def test_small_micro_batch_goes_back_to_bf16(capsys, hidden, batch, seq):
    model, states = _auto_model(hidden)
    assert f8t.settle_int8_lora_auto(model, _ids(batch, seq)) == "bf16"
    assert all(s.restored == 1 for s in states)
    for lora in model:
        base = lora.base_layer
        assert "_unsloth_fp8_lora" not in base.__dict__
        assert "forward" not in base.__dict__
        assert "_unsloth_fused_lora_forward" not in base.__dict__
    assert model.__dict__["_unsloth_fp8_lora_bases"] == ()
    assert model._unsloth_int8_lora_auto is False
    assert "bfloat16" in capsys.readouterr().out
    # for_training's enable_fp8_lora must not convert it again.
    assert f8t.enable_fp8_lora(model) == []
    assert all("_unsloth_fp8_lora" not in lora.base_layer.__dict__ for lora in model)
    # Settled once: a later call is a no-op.
    assert f8t.settle_int8_lora_auto(model, _ids(batch, seq)) is None


@pytest.mark.parametrize(
    "hidden, inputs",
    [
        (2048, _ids(4, 2048)),
        (2048, _ids(1, 1024)),
        (4096, _ids(1, 512)),
        # padding-free / packed rows: one row of concatenated documents
        (2048, {"input_ids": torch.zeros(1, 4096, dtype = torch.long)}),
    ],
)
def test_large_micro_batch_keeps_int8(hidden, inputs):
    model, states = _auto_model(hidden)
    assert f8t.settle_int8_lora_auto(model, inputs) == "int8"
    assert all(s.restored == 0 and s.offloaded for s in states)
    assert all("_unsloth_fp8_lora" in lora.base_layer.__dict__ for lora in model)
    assert model._unsloth_int8_lora_auto is True


def test_explicit_int8_is_never_reverted():
    # UNSLOTH_LORA_BASE_INT8=1 / load_in_8bit = "int8": the user asked for int8.
    model, states = _auto_model(2048, auto = False)
    assert f8t.settle_int8_lora_auto(model, _ids(1, 128)) is None
    assert all(s.restored == 0 for s in states)


def test_env_zero_keeps_int8_at_any_batch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", "0")
    model, states = _auto_model(2048)
    assert f8t.settle_int8_lora_auto(model, _ids(1, 64)) == "int8"
    assert all(s.restored == 0 for s in states)


@pytest.mark.parametrize(
    "inputs",
    [None, [{"prompt": "hi"}], {"pixel_values": torch.zeros(1, 3, 4, 4)}],
)
def test_unknown_micro_batch_keeps_int8(inputs):
    # GRPO-style raw prompts, or no token ids: nothing to decide from.
    model, states = _auto_model(2048)
    assert f8t.settle_int8_lora_auto(model, inputs) is None
    assert all(s.restored == 0 for s in states)


def test_inputs_embeds_rows():
    assert f8t._micro_batch_tokens({"inputs_embeds": torch.zeros(2, 300, 8)}) == 600


def test_trainer_settles_once_at_the_first_step(monkeypatch):
    from unsloth.models import _utils

    calls = []
    monkeypatch.setattr(
        f8t, "settle_int8_lora_auto", lambda model, inputs: calls.append((model, inputs))
    )

    class Trainer:
        def training_step(
            self,
            model,
            inputs,
            num_items_in_batch = None,
        ):
            return "stepped"

    try:
        _utils.patch_gradient_accumulation_fix(Trainer)
    except Exception:
        pass
    assert getattr(Trainer, "_unsloth_settles_int8_lora_auto", False)
    trainer = Trainer()
    trainer.model = object()
    first, second = _ids(1, 8), _ids(1, 16)
    assert trainer.training_step(trainer.model, first) == "stepped"
    assert trainer.training_step(trainer.model, second) == "stepped"
    assert calls == [(trainer.model, first)]


def test_keeps_int8_when_the_masters_no_longer_fit(monkeypatch):
    class _SizedState(_State):
        def resident_bytes(self, module):
            return {"fp8": 1 << 20, "int8": 1 << 20, "master_device": 0, "master_host": 4 << 30}

    model, states = _auto_model(2048)
    for lora in model:
        lora.base_layer.__dict__["_unsloth_fp8_lora"].__class__ = _SizedState
    bases = model.__dict__["_unsloth_fp8_lora_bases"]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 30, 1 << 34))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)
    assert not f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (16 << 30, 1 << 34))
    assert f8t._int8_masters_fit_on_device(bases, torch.device("cuda", 0))
    # CPU / unknown device: nothing to check.
    assert f8t._int8_masters_fit_on_device(bases, None)
