# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL >= 0.29 DPOTrainer (and KTOTrainer >= 1.10) with ref_model = None copies the "default" adapter into a
frozen "ref" adapter and scores the reference with it. When the adapter is still untrained (zero lora_B) that copy
computes base + 0 * LoRA, which is exactly the disabled-adapter forward TRL uses when there is no "ref" adapter,
so Unsloth skips the copy: every reference forward loses its LoRA launches and the copy's memory. A trained,
DoRA, trainable-token or changed modules_to_save adapter keeps TRL's copy, and UNSLOTH_DPO_REF_ADAPTER_COPY=1
keeps it always."""

import importlib.util

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import _utils as U

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tiny(**lora_kwargs):
    from peft import LoraConfig, get_peft_model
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
    return get_peft_model(model, LoraConfig(**kwargs))


def _perturb(model, key):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if key in name and ".default" in name:
                param.add_(0.01 * torch.randn_like(param))
                return name
    raise AssertionError(f"no {key} parameter")


@pytest.fixture(autouse = True)
def _no_kill_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DPO_REF_ADAPTER_COPY", raising = False)
    monkeypatch.delenv("UNSLOTH_TP_SIZE", raising = False)


def test_fresh_adapter_is_the_reference():
    model = _tiny()
    assert U._unsloth_fresh_adapter_is_reference(model)
    # The guard TRL's generated __init__ calls skips the copy off tensor parallel too.
    assert U._unsloth_tp_skip_ref_adapter(model, "DPOTrainer") is True
    assert U._unsloth_tp_skip_ref_adapter(model, "KTOTrainer") is True


def test_unchanged_modules_to_save_is_still_fresh():
    model = _tiny(modules_to_save = ["lm_head"])
    assert U._unsloth_fresh_adapter_is_reference(model)


@pytest.mark.parametrize(
    "case", ["trained_lora_B", "dora", "changed_saved_module", "has_ref", "zero3", "kill_switch"]
)
def test_adapter_that_is_not_the_base_keeps_trl_copy(case, monkeypatch):
    if case == "dora":
        model = _tiny(use_dora = True)
    elif case == "changed_saved_module":
        model = _tiny(modules_to_save = ["lm_head"])
        _perturb(model, "modules_to_save")
    else:
        model = _tiny()
    if case == "trained_lora_B":
        _perturb(model, "lora_B")
    elif case == "has_ref":
        model.add_adapter("ref", model.peft_config["default"])
    elif case == "zero3":
        next(model.parameters()).ds_id = 0
    elif case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_DPO_REF_ADAPTER_COPY", "1")
    assert U._unsloth_fresh_adapter_is_reference(model) is False
    assert U._unsloth_tp_skip_ref_adapter(model, "DPOTrainer") is False


def test_disabled_adapter_equals_trl_ref_copy_of_a_fresh_adapter():
    """The equivalence the skip relies on, bit for bit: TRL's ref copy of a zero-B adapter vs disable_adapter."""
    model = _tiny()
    model.add_adapter("ref", model.peft_config["default"])
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".default." in name:
                model.get_parameter(name.replace(".default.", ".ref.")).copy_(param)
    ids = torch.randint(0, 96, (3, 11), generator = torch.Generator().manual_seed(1))
    model.eval()
    with torch.no_grad():
        model.set_adapter("ref")
        ref = model(input_ids = ids).logits
        model.set_adapter("default")
        with model.disable_adapter():
            base = model(input_ids = ids).logits
    assert torch.equal(ref, base)


def _trl_dpo_source():
    """TRL's own dpo_trainer.py text (import unsloth swaps DPOTrainer for a generated subclass)."""
    spec = (
        importlib.util.find_spec("trl.trainer.dpo_trainer")
        if importlib.util.find_spec("trl")
        else None
    )
    if spec is None or not spec.origin:
        return None
    with open(spec.origin, encoding = "utf-8") as f:
        return f.read()


def test_generated_dpo_init_guards_the_ref_copy():
    """TRL >= 0.29 spells the copy the way the guard matches; older TRL has no copy (nothing to do)."""
    source = _trl_dpo_source()
    if source is None or 'add_adapter("ref"' not in source:
        pytest.skip("this TRL scores the DPO reference with the adapter disabled already")
    from unsloth.models import rl

    guarded = rl._guard_ref_adapter_for_tp(source, "DPOTrainer")
    assert guarded.count("_unsloth_tp_skip_ref_adapter(model, 'DPOTrainer')") == 1


@pytest.mark.parametrize("trainer", ["DPOTrainer", "KTOTrainer"])
def test_dora_under_tensor_parallel_is_refused_by_name(trainer, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TP_SIZE", "2")
    with pytest.raises(ValueError, match = "does not support DoRA") as error:
        U._unsloth_tp_skip_ref_adapter(_tiny(use_dora = True), trainer)
    assert "already trained" not in str(error.value)
    assert U._unsloth_tp_skip_ref_adapter(_tiny(), trainer) is True


def test_the_support_table_refuses_dora_under_tensor_parallel():
    import types

    from peft import LoraConfig
    from unsloth import parallel_capabilities as caps

    tp, ddp = types.SimpleNamespace(tp = 2), types.SimpleNamespace(tp = 1, dp = 2)
    dora, plain = _tiny(use_dora = True), _tiny()
    for trainer in ("SFTTrainer", "DPOTrainer", "KTOTrainer", "GRPOTrainer"):
        with pytest.raises(NotImplementedError, match = "tp x adapter.*DoRA.*use_dora = False"):
            caps.check_layout(tp, type(trainer, (), {}), dora, cells = False)
        caps.check_layout(tp, type(trainer, (), {}), plain, cells = False)
        caps.check_layout(ddp, type(trainer, (), {}), dora, cells = False)
    pending = LoraConfig(r = 4, use_dora = True, target_modules = TARGETS)
    assert caps.query_from(tp, None, plain.get_base_model(), peft_config = pending).dora
    head = _tiny(use_dora = True, target_modules = ["lm_head"])
    assert not caps.query_from(tp, None, head).dora  # tensor parallelism leaves lm_head whole
