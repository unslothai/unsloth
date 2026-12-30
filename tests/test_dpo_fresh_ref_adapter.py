# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    """import unsloth swaps DPOTrainer for a generated subclass, so read TRL's own file."""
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
    source = _trl_dpo_source()
    if source is None or 'add_adapter("ref"' not in source:
        pytest.skip("this TRL scores the DPO reference with the adapter disabled already")
    from unsloth.models import rl

    guarded = rl._guard_ref_adapter_for_tp(source, "DPOTrainer")
    assert (
        guarded.count(
            "self._unsloth_base_reference = _unsloth_tp_skip_ref_adapter(model, 'DPOTrainer')"
        )
        == 1
    )
    assert "is_adapter_zero_initialized(" not in guarded


_TRL_1_21_INIT = """
def __init__(self, model, ref_model, peft_config):
        if (
            is_peft_model(model)
            and ref_model is None
            and (
                (peft_config is None and not is_adapter_zero_initialized(model))
                or (isinstance(peft_config, LoraConfig) and peft_config.init_lora_weights == "olora")
            )
        ):
            default_config = model.peft_config["default"]
            if default_config.target_parameters:
                pass
            else:
                ref_config = default_config
                if isinstance(default_config, LoraConfig):
                    # The weights are copied below, so skip the init
                    ref_config = copy.copy(default_config)
                    ref_config.init_lora_weights = True
                model.add_adapter("ref", ref_config)
                for name, param in model.named_parameters():
                    if "default" in name.split("."):
                        ref_param = model.get_parameter(name.replace(".default.", ".ref."))
                        ref_param.data.copy_(param.data)
"""


@pytest.mark.parametrize("trained", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"modules_to_save": ["lm_head"]}])
def test_trl_1_21_init_asks_unsloth_for_the_reference(trained, kwargs):
    import copy
    import types

    import peft
    from unsloth.models import rl

    guarded = rl._guard_ref_adapter_for_tp(_TRL_1_21_INIT, "DPOTrainer")
    names = dict(
        copy = copy,
        LoraConfig = peft.LoraConfig,
        is_peft_model = lambda m: isinstance(m, peft.PeftModel),
        _unsloth_tp_skip_ref_adapter = U._unsloth_tp_skip_ref_adapter,
    )
    exec(guarded, names)
    model, trainer = _tiny(**kwargs), types.SimpleNamespace()
    if trained:
        _perturb(model, "lora_B")
    names["__init__"](trainer, model, None, None)
    assert trainer._unsloth_base_reference is (not trained)
    assert ("ref" in model.peft_config) is trained


def test_an_unknown_reference_block_is_named(caplog, monkeypatch):
    from unsloth.models import rl

    monkeypatch.setattr(rl.logger, "propagate", True)
    source = _trl_dpo_source() or _TRL_1_21_INIT
    rl._guard_ref_adapter_for_tp(source, "DPOTrainer")
    assert "builds the reference" not in caplog.text
    changed = _TRL_1_21_INIT.replace(
        'add_adapter("ref", ref_config)', 'add_adapter("ref", make(ref_config))'
    )
    assert "if not self._unsloth_base_reference:" not in rl._guard_ref_adapter_for_tp(
        changed, "DPOTrainer"
    )
    assert "builds the reference" in caplog.text


@pytest.mark.parametrize("config", ["default_config", "ref_config"])
def test_the_match_stays_inside_the_reference_block(config):
    from unsloth.models import rl

    block = f"""
        if a:
            model.add_adapter("ref", {config})
            for name, param in model.named_parameters():
                ref_param.data.copy_(param.data)
        other()
"""
    match = rl._DPO_REF_ADAPTER_BLOCK.search(block)
    assert match.group(0).count("\n") == 2 and match.group(0).endswith("copy_(param.data)")
    outside = block.replace("ref_param.data.copy_(param.data)", "load(param)") + (
        "        for param in x:\n            ref_param.data.copy_(param.data)\n"
    )
    assert rl._DPO_REF_ADAPTER_BLOCK.search(outside) is None


@pytest.mark.parametrize("trainer", ["DPOTrainer", "KTOTrainer"])
def test_dora_under_tensor_parallel_is_refused_by_name(trainer, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TP_SIZE", "2")
    with pytest.raises(ValueError, match = "does not support DoRA") as error:
        U._unsloth_tp_skip_ref_adapter(_tiny(use_dora = True), trainer)
    assert "already trained" not in str(error.value)
    assert U._unsloth_tp_skip_ref_adapter(_tiny(), trainer) is True


def test_the_support_table_takes_dora_under_tensor_parallel_alone():
    import types

    from peft import LoraConfig
    from unsloth import parallel_capabilities as caps

    tp, ddp = types.SimpleNamespace(tp = 2), types.SimpleNamespace(tp = 1, dp = 2)
    fsdp2 = types.SimpleNamespace(tp = 2, dp = 2, fsdp2 = True)
    dora, plain = _tiny(use_dora = True), _tiny()
    for trainer in ("SFTTrainer", "GRPOTrainer"):
        with pytest.raises(NotImplementedError, match = "tp x adapter.*DoRA.*use_dora = False"):
            caps.check_layout(fsdp2, type(trainer, (), {}), dora, cells = False)
        for layout in (tp, ddp):
            caps.check_layout(layout, type(trainer, (), {}), dora, cells = False)
            caps.check_layout(layout, type(trainer, (), {}), plain, cells = False)
    pending = LoraConfig(r = 4, use_dora = True, target_modules = TARGETS)
    assert caps.query_from(tp, None, plain.get_base_model(), peft_config = pending).dora
    head = _tiny(use_dora = True, target_modules = ["lm_head"])
    assert not caps.query_from(tp, None, head).dora  # tensor parallelism leaves lm_head whole
