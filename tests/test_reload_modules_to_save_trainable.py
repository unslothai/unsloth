# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A reloaded adapter keeps training its modules_to_save after kbit prep froze them (#3108)."""

import ast
import pathlib

import pytest
import torch

peft = pytest.importorskip("peft")
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils.other import ModulesToSaveWrapper


_NAMES = {"_unfreeze_modules_to_save", "_match_promoted_copies", "_cast_inputs_to_weight_dtype"}


def _load_helper():
    """Exec the helpers from source: importing llama.py would pull hardware probes."""
    root = pathlib.Path(__file__).resolve().parents[1]
    src = (root / "unsloth" / "models" / "llama.py").read_text(encoding = "utf-8")
    fns = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in _NAMES]
    ns = {"torch": torch, "ModulesToSaveWrapper": ModulesToSaveWrapper}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body = fns, type_ignores = [])), "<llama>", "exec"
        ),
        ns,
    )
    return ns["_unfreeze_modules_to_save"]


unfreeze = _load_helper()


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(32, 8)
        self.q_proj = torch.nn.Linear(8, 8)
        self.lm_head = torch.nn.Linear(8, 32, bias = False)

    def forward(self, x):
        return self.lm_head(self.q_proj(self.embed_tokens(x)))


def _freeze_like_kbit_prep(model):
    # prepare_model_for_training(full_finetuning=False): only LoRA weights keep requires_grad.
    for name, param in model.named_parameters():
        param.requires_grad_(".lora_A." in name or ".lora_B." in name)


def _trainable(model):
    return sorted(n for n, p in model.named_parameters() if p.requires_grad)


def _peft(dtype = torch.float32):
    torch.manual_seed(0)
    config = LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["embed_tokens", "lm_head"])
    return get_peft_model(_Tiny().to(dtype), config)


def test_reloaded_adapter_trains_modules_to_save(tmp_path):
    fresh = _peft()
    expected = _trainable(fresh)
    assert any("modules_to_save.default" in n for n in expected)
    fresh.save_pretrained(tmp_path)

    torch.manual_seed(0)
    reloaded = PeftModel.from_pretrained(_Tiny(), tmp_path, is_trainable = True, torch_device = "cpu")
    _freeze_like_kbit_prep(reloaded)
    assert _trainable(reloaded) != expected

    unfreeze(reloaded)
    assert _trainable(reloaded) == expected
    assert not any("original_module" in n for n in _trainable(reloaded))


def test_float16_copy_is_upcast_and_original_untouched():
    model = _peft(torch.float16)
    _freeze_like_kbit_prep(model)
    unfreeze(model)
    for module in model.modules():
        if isinstance(module, ModulesToSaveWrapper):
            assert module.modules_to_save["default"].weight.dtype == torch.float32
            assert module.modules_to_save["default"].weight.requires_grad
            assert module.original_module.weight.dtype == torch.float16
            assert not module.original_module.weight.requires_grad


def test_float16_composite_saved_module_is_upcast():
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Sequential(torch.nn.Linear(8, 8)))
    model = get_peft_model(
        base.to(torch.float16), LoraConfig(r = 4, target_modules = ["0"], modules_to_save = ["1"])
    )
    _freeze_like_kbit_prep(model)
    unfreeze(model)
    saved = [p for n, p in model.named_parameters() if "modules_to_save" in n]
    assert saved and all(p.dtype == torch.float32 and p.requires_grad for p in saved)


def test_idempotent_and_skips_disabled_adapters():
    model = _peft()
    _freeze_like_kbit_prep(model)
    unfreeze(model)
    once = _trainable(model)
    unfreeze(model)
    assert _trainable(model) == once

    _freeze_like_kbit_prep(model)
    with model.disable_adapter():
        unfreeze(model)
        assert not any("modules_to_save" in n for n in _trainable(model))


def _scoring_model(task_type):
    from transformers import (
        LlamaConfig,
        LlamaForSequenceClassification,
        LlamaForTokenClassification,
    )

    model_class = {
        "SEQ_CLS": LlamaForSequenceClassification,
        "TOKEN_CLS": LlamaForTokenClassification,
    }

    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        vocab_size = 32,
        num_labels = 1,
        pad_token_id = 0,
    )
    base = model_class[task_type](config).to(torch.float16).eval()
    return base, get_peft_model(
        base, LoraConfig(task_type = task_type, r = 4, target_modules = ["q_proj"])
    )


@pytest.mark.parametrize("task_type", ["SEQ_CLS", "TOKEN_CLS"])
def test_float16_scoring_model_runs_without_autocast(tmp_path, task_type):
    """Reward / classifier and process reward / token models: float16 hidden states, float32 trained head."""
    ids = torch.arange(1, 9).view(2, 4)
    _, model = _scoring_model(task_type)
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    _freeze_like_kbit_prep(model)
    unfreeze(model)
    unfreeze(model)
    head = model.base_model.model.score.modules_to_save["default"]
    assert head.weight.dtype == torch.float32
    with torch.no_grad():
        scores = model(input_ids = ids).logits
    assert scores.dtype == torch.float32 and len(head._forward_pre_hooks) == 1
    torch.testing.assert_close(scores, expected.float(), atol = 1e-3, rtol = 1e-3)

    model.save_pretrained(tmp_path)
    reloaded = PeftModel.from_pretrained(_scoring_model(task_type)[0], tmp_path, torch_device = "cpu")
    unfreeze(reloaded)
    with torch.no_grad():
        assert torch.equal(reloaded.eval()(input_ids = ids).logits, scores)


@pytest.mark.parametrize("task_type", ["SEQ_CLS", "TOKEN_CLS"])
def test_float16_scoring_model_runs_without_autocast_through_fastmodel(monkeypatch, task_type):
    """FastModel promotes the head in post_patch_model, not in _unfreeze_modules_to_save."""
    from transformers import Trainer
    from unsloth.models.vision import FastBaseModel

    def _fast_inner_training_loop(*args, **kwargs):
        raise AssertionError("no training here")

    # Only patched in on a GPU; post_patch_model checks the name.
    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    ids = torch.arange(1, 9).view(2, 4)
    _, model = _scoring_model(task_type)
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    for _ in range(2):  # get_peft_model, then for a reloaded adapter once more
        model = FastBaseModel.post_patch_model(model, use_gradient_checkpointing = False)
    head = model.base_model.model.score.modules_to_save["default"]
    assert head.weight.dtype == torch.float32 and head.weight.requires_grad
    with torch.no_grad():
        scores = model.eval()(input_ids = ids).logits
    assert scores.dtype == torch.float32 and len(head._forward_pre_hooks) == 1
    torch.testing.assert_close(scores, expected.float(), atol = 1e-3, rtol = 1e-3)


def test_language_model_heads_get_no_hook():
    """The fused losses decline an lm_head that has hooks."""
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        vocab_size = 32,
    )
    model = get_peft_model(
        LlamaForCausalLM(config).to(torch.float16),
        LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["embed_tokens", "lm_head"]),
    )
    unfreeze(model)
    saved = [m for m in model.modules() if isinstance(m, ModulesToSaveWrapper)]
    assert len(saved) == 2
    for module in saved:
        copy = module.modules_to_save["default"]
        assert copy.weight.dtype == torch.float32 and not copy._forward_pre_hooks
