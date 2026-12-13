# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trainer resume reloads the adapter with PeftModel.load_adapter, whose default dtype upcast swaps bfloat16
LoRA parameters (get_peft_model(lora_dtype = torch.bfloat16)) for new float32 ones: an optimizer passed to the
Trainer kept stepping the old objects, and a Trainer-built one trained float32 adapters."""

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
        "unsloth_import_fixes_bf16_resume_under_test", _REPO_ROOT / "unsloth" / "import_fixes.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import_fixes = _load_import_fixes()
import_fixes.patch_trainer_resume_converted_weights()


def _peft_model(dtype, seed = 0):
    torch.manual_seed(seed)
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
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(
            r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], init_lora_weights = False
        ),
    )
    for name, p in model.named_parameters():
        if ".lora_" in name:
            p.data = p.data.to(dtype)  # in place, as get_peft_model(lora_dtype = ...) does
    return model


def _trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_resume_keeps_lora_parameters_and_dtype(tmp_path, dtype):
    saved = _peft_model(dtype, seed = 1)
    saved.save_pretrained(tmp_path / "checkpoint-2")
    expected = {n: p.detach().clone() for n, p in _trainable(saved).items()}

    model = _peft_model(dtype, seed = 2)
    params = _trainable(model)
    optimizer = torch.optim.AdamW(list(params.values()), lr = 1e-3)
    args = TrainingArguments(output_dir = str(tmp_path / "out"), use_cpu = True, report_to = "none")
    trainer = Trainer(model = model, args = args, optimizers = (optimizer, None))
    trainer._load_from_checkpoint(str(tmp_path / "checkpoint-2"))

    after = _trainable(model)
    assert after.keys() == params.keys() == expected.keys()
    for name, p in after.items():
        assert p is params[name], name  # the optimizer still owns the live parameter
        assert p.dtype == dtype, name
        assert torch.equal(p.detach(), expected[name]), name
    assert "load_adapter" not in vars(model)


def test_existing_load_adapter_wrapper_gets_the_default_and_is_restored(tmp_path):
    saved = _peft_model(torch.bfloat16, seed = 1)
    saved.save_pretrained(tmp_path / "checkpoint-2")
    model = _peft_model(torch.bfloat16, seed = 2)
    seen = []
    original = model.load_adapter

    def load_adapter(*args, **kwargs):
        seen.append(kwargs.get("autocast_adapter_dtype", "unset"))
        return original(*args, **{**kwargs, "autocast_adapter_dtype": True})

    model.load_adapter = load_adapter
    args = TrainingArguments(output_dir = str(tmp_path / "out"), use_cpu = True, report_to = "none")
    trainer = Trainer(model = model, args = args)
    trainer._load_from_checkpoint(str(tmp_path / "checkpoint-2"))
    assert seen == [False]
    assert vars(model)["load_adapter"] is load_adapter  # a wrapper already on the model is put back
