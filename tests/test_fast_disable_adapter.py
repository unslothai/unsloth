# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PeftModel.disable_adapter() replays PEFT's own round trip from a snapshot for LoRA models whose state PEFT left
(unsloth/models/_fast_disable_adapter.py). Every case runs the same model twice, once through PEFT's original
context manager and once through the patched one, and compares everything observable inside and after the
context: each parameter's requires_grad, each adapter layer's disabled flag and active adapter, the model's
_adapters_disabled flag and the logits."""

import warnings

import pytest
import torch

import unsloth  # noqa: F401
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer

from unsloth.models import _fast_disable_adapter as F

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tiny(**lora_kwargs):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 96,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).float()
    kwargs = dict(r = 4, lora_alpha = 8, lora_dropout = 0.0, target_modules = TARGETS)
    kwargs.update(lora_kwargs)
    model = get_peft_model(model, LoraConfig(**kwargs))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name or "lora_embedding_A" in name:
                param.normal_(0, 0.1)  # trained-looking adapter, so disabling it changes the logits
    return model


def _state(model):
    return (
        tuple((n, p.requires_grad) for n, p in model.named_parameters()),
        tuple(
            (n, m._disable_adapters, repr(m._active_adapter))
            for n, m in model.named_modules()
            if isinstance(m, BaseTunerLayer)
        ),
        getattr(model, "_adapters_disabled", None),
    )


IDS = torch.randint(0, 96, (2, 9), generator = torch.Generator().manual_seed(1))


def _round_trips(
    model,
    context,
    n = 3,
):
    seen = []
    for _ in range(n):
        with context(model):
            with torch.no_grad():
                logits = model(input_ids = IDS).logits
            seen.append(("inside", _state(model), logits))
        seen.append(("after", _state(model)))
    return seen


def _compare(make):
    original = PeftModel.disable_adapter._unsloth_original
    reference = _round_trips(make(), original)
    before = dict(F.STATS)
    patched = _round_trips(make(), PeftModel.disable_adapter)
    for want, got in zip(reference, patched):
        assert want[0] == got[0]
        assert want[1] == got[1]
        if want[0] == "inside":
            assert torch.equal(want[2], got[2])
    return F.STATS["fast"] - before["fast"], F.STATS["peft"] - before["peft"]


@pytest.fixture(autouse = True)
def _fast_on(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FAST_DISABLE_ADAPTER", raising = False)


def test_patch_is_installed():
    assert getattr(PeftModel.disable_adapter, "_unsloth_fast", False)


def test_lora_replays_after_the_first_peft_round_trip():
    fast, peft = _compare(_tiny)
    assert (fast, peft) == (2, 1)


def test_disabled_logits_are_the_base_model():
    model = _tiny()
    with torch.no_grad():
        on = model(input_ids = IDS).logits
        for _ in range(2):
            with model.disable_adapter():
                off = model(input_ids = IDS).logits
        base = model.get_base_model()
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, BaseTunerLayer):
                    m._disable_adapters = True
            plain = base(input_ids = IDS).logits
            for m in model.modules():
                if isinstance(m, BaseTunerLayer):
                    m._disable_adapters = False
    assert not torch.equal(on, off)
    assert torch.equal(off, plain)


def test_frozen_ref_adapter_copy():
    """TRL's DPO reference: a second, frozen adapter next to the trained one."""

    def make():
        model = _tiny()
        model.add_adapter("ref", model.peft_config["default"])
        for name, param in model.named_parameters():
            if ".default." in name:
                model.get_parameter(name.replace(".default.", ".ref.")).data.copy_(param.data)
        return model

    fast, _ = _compare(make)
    assert fast == 2


def test_dora_and_embedding_adapters():
    fast, _ = _compare(lambda: _tiny(use_dora = True))
    assert fast == 2
    fast, _ = _compare(lambda: _tiny(target_modules = TARGETS + ["embed_tokens"]))
    assert fast == 2


def test_state_peft_did_not_produce_goes_through_peft():
    """A user-frozen LoRA weight: PEFT's re-enable turns it trainable again, so the first call must be PEFT's."""

    def make():
        model = _tiny()
        next(p for n, p in model.named_parameters() if "lora_A" in n).requires_grad_(False)
        return model

    fast, peft = _compare(make)
    assert peft >= 1 and fast == 2


def test_saved_modules_and_bias_use_peft():
    fast, peft = _compare(lambda: _tiny(modules_to_save = ["lm_head"]))
    assert (fast, peft) == (0, 3)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        fast, peft = _compare(lambda: _tiny(bias = "all"))
    assert (fast, peft) == (0, 3)
    assert any("bias" in str(w.message) for w in caught)


def test_nested_and_exception_paths():
    model = _tiny()
    with model.disable_adapter():
        pass
    after = _state(model)
    with model.disable_adapter():
        inside = _state(model)
        with model.disable_adapter():  # already disabled: PEFT's own path, which leaves it disabled
            assert _state(model)[1] == inside[1]
        assert _state(model)[1] == inside[1]
    assert _state(model) == after
    with pytest.raises(RuntimeError):
        with model.disable_adapter():
            raise RuntimeError("inside")
    assert _state(model) == after


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FAST_DISABLE_ADAPTER", "0")
    fast, peft = _compare(_tiny)
    assert (fast, peft) == (0, 3)


def _with_ref_adapter():
    model = _tiny()
    model.add_adapter("ref", model.peft_config["default"])
    return model


@pytest.mark.parametrize("inside", ["set_adapter", "requires_grad", "enable_layers"])
def test_changes_inside_a_replayed_context_take_peft_exit(inside):
    """Switching adapters (or flags) inside the context: the exit must be what PEFT's re-enable produces."""

    def run(context):
        model = _with_ref_adapter()
        states = []
        for trip in range(4):
            with context(model):
                if trip == 2:
                    if inside == "set_adapter":
                        model.set_adapter("ref")
                    elif inside == "requires_grad":
                        next(
                            p for n, p in model.named_parameters() if "lora_A" in n
                        ).requires_grad_(True)
                    else:
                        model.base_model.enable_adapter_layers()
                states.append(_state(model))
            states.append(_state(model))
        return states

    before = dict(F.STATS)
    want = run(PeftModel.disable_adapter._unsloth_original)
    got = run(PeftModel.disable_adapter)
    assert want == got
    assert F.STATS["peft_exit"] - before["peft_exit"] == 1
    assert F.STATS["fast"] - before["fast"] >= 2
