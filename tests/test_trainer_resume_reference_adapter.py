# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# DPO with a PEFT policy and no ref_model adds a frozen "ref" adapter (TRL 1.x). PEFT then saves the trainable
# "default" adapter at the checkpoint root and "ref" under ref/. On resume, Trainer._load_from_checkpoint sees
# the ref/ subdirectory and loads only subdirectories, so the policy restarts from its initial weights.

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


def _peft_model(seed, with_ref = True):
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
    base._unsloth_full_finetuning = False  # what an Unsloth load stamps
    lora = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    model = peft.get_peft_model(base, lora)
    if with_ref:
        # What TRL's DPOTrainer does for a PEFT policy without a ref_model.
        model.add_adapter("ref", model.peft_config["default"])
        for name, param in model.named_parameters():
            if ".default." in name:
                model.get_parameter(name.replace(".default.", ".ref.")).data.copy_(param.data)
    # Distinct values per seed: a "trained" policy that differs from its frozen reference.
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".default." in name:
                param.copy_(torch.randn(param.shape, generator = generator))
    model.set_adapter("default")
    return model


def _adapter(model, name):
    return {n: p for n, p in model.named_parameters() if f".{name}." in n}


@pytest.mark.parametrize("with_ref", [True, False])
def test_resume_restores_trainable_policy_next_to_reference(tmp_path, with_ref):
    saved = _peft_model(seed = 1, with_ref = with_ref)
    saved.save_pretrained(tmp_path / "checkpoint-1")
    assert (tmp_path / "checkpoint-1" / "adapter_model.safetensors").is_file()
    assert (tmp_path / "checkpoint-1" / "ref").is_dir() == with_ref
    expected_policy = {n: p.detach().clone() for n, p in _adapter(saved, "default").items()}
    expected_ref = {n: p.detach().clone() for n, p in _adapter(saved, "ref").items()}

    model = _peft_model(seed = 2, with_ref = with_ref)
    policy = _adapter(model, "default")
    assert any(not torch.equal(p, expected_policy[n]) for n, p in policy.items())
    args = TrainingArguments(output_dir = str(tmp_path / "out"), use_cpu = True, report_to = "none")
    trainer = Trainer(model = model, args = args)
    trainer._load_from_checkpoint(str(tmp_path / "checkpoint-1"))

    assert model.active_adapters == ["default"]
    after = _adapter(model, "default")
    assert after.keys() == expected_policy.keys() and len(after) == 8
    for name, p in after.items():
        assert (
            p is policy[name]
        ), name  # same Parameter objects: an optimizer built earlier keeps them
        assert p.requires_grad, name
        assert torch.equal(p.detach(), expected_policy[name]), name
    for name, p in _adapter(model, "ref").items():
        assert not p.requires_grad, name
        assert torch.equal(p.detach(), expected_ref[name]), name
    assert "load_adapter" not in vars(model)
