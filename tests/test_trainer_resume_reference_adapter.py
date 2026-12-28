# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# If ref/ (any second adapter) exists, Trainer resume skips the root policy adapter.

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_import_fixes():
    # By path: importing unsloth needs an accelerator.
    spec = importlib.util.spec_from_file_location(
        "unsloth_import_fixes_ref_adapter_resume_under_test",
        _REPO_ROOT / "unsloth" / "import_fixes.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import_fixes = _load_import_fixes()
import_fixes.patch_trainer_resume_converted_weights()


def _peft_model(seed, second = "ref"):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    base = LlamaForCausalLM(config)
    base._unsloth_full_finetuning = False
    lora = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    model = peft.get_peft_model(base, lora)
    if second:
        model.add_adapter(second, model.peft_config["default"])
        for name, param in model.named_parameters():
            if ".default." in name:
                model.get_parameter(name.replace(".default.", f".{second}.")).data.copy_(param.data)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".default." in name:
                param.copy_(torch.randn(param.shape, generator = generator))
    model.set_adapter("default")
    return model


def _adapter(model, name):
    return {n: p for n, p in model.named_parameters() if f".{name}." in n}


@pytest.mark.parametrize("second", ["ref", "other", None])
def test_resume_restores_trainable_policy_next_to_reference(tmp_path, second):
    saved = _peft_model(seed = 1, second = second)
    saved.save_pretrained(tmp_path / "checkpoint-1")
    assert (tmp_path / "checkpoint-1" / "adapter_model.safetensors").is_file()
    assert (tmp_path / "checkpoint-1" / str(second)).is_dir() == bool(second)
    expected_policy = {n: p.detach().clone() for n, p in _adapter(saved, "default").items()}
    expected_ref = {n: p.detach().clone() for n, p in _adapter(saved, second).items()}

    model = _peft_model(seed = 2, second = second)
    policy = _adapter(model, "default")
    assert any(not torch.equal(p, expected_policy[n]) for n, p in policy.items())
    args = TrainingArguments(output_dir = str(tmp_path / "out"), use_cpu = True, report_to = "none")
    trainer = Trainer(model = model, args = args)
    trainer._load_from_checkpoint(str(tmp_path / "checkpoint-1"))

    assert model.active_adapters == ["default"]
    after = _adapter(model, "default")
    assert after.keys() == expected_policy.keys() and len(after) == 8
    for name, p in after.items():
        assert p is policy[name], name  # An optimizer built earlier keeps the Parameter objects.
        assert p.requires_grad, name
        assert torch.equal(p.detach(), expected_policy[name]), name
    for name, p in _adapter(model, second).items():
        assert not p.requires_grad, name
        assert torch.equal(p.detach(), expected_ref[name]), name
    assert "load_adapter" not in vars(model)
