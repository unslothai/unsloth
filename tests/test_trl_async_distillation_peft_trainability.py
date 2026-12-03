# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's AsyncDistillationTrainer must not unfreeze a PEFT VLM student's base text model or lm_head. CPU only.

TRL >= 1.19 runs `model.requires_grad_(False); text_model.requires_grad_(True); lm_head.requires_grad_(True)` on a VLM
student. A fake trainer module reproduces that block verbatim, so the test runs on any installed TRL.
"""

import ast
import functools
import importlib
import importlib.machinery
import importlib.util
import sys
import types
import warnings
from pathlib import Path

import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
RL_PY = ROOT / "unsloth" / "models" / "rl.py"
MODULE = "trl.experimental.async_distillation.async_distillation_trainer"


class _Logger:
    def __init__(self):
        self.messages = []

    def warning_once(self, message):
        self.messages.append(message)

    info = warning_once


def _lift_patch():
    tree = ast.parse(RL_PY.read_text(encoding = "utf-8"))
    names = (
        "patch_trl_async_distillation",
        "_align_vlm_text_config",
        "_async_grpo_gguf_merged_sync",
        "_async_grpo_ga_window_tokens",
    )
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert body, "rl.py has no patch_trl_async_distillation guard"
    logger = _Logger()
    namespace = {
        # The packed GGUF sync helper imports unsloth.models.rl_replacements, only for a packed student.
        "__package__": "unsloth.models",
        "importlib": importlib,
        "warnings": warnings,
        "functools": functools,
        "torch": torch,
        "logger": logger,
    }
    exec(compile(ast.Module(body = body, type_ignores = []), str(RL_PY), "exec"), namespace)
    return namespace["patch_trl_async_distillation"], logger


class AsyncDistillationTrainer:
    def __init__(
        self,
        model,
        args = None,
        peft_config = None,
    ):
        # Verbatim from TRL v1.19.0 AsyncDistillationTrainer.__init__ (the VLM block).
        PreTrainedModel = transformers.PreTrainedModel
        text_config = model.config.get_text_config()
        self._is_vlm = text_config is not model.config
        if self._is_vlm:
            text_model = next(
                module
                for module in model.modules()
                if isinstance(module, PreTrainedModel)
                and module is not model
                and module.config is text_config
            )
            model.requires_grad_(False)
            text_model.requires_grad_(True)
            model.get_output_embeddings().requires_grad_(True)
        if peft_config is not None:
            model = peft.get_peft_model(model, peft_config)
        self.model = model


@pytest.fixture
def fake_trl(monkeypatch):
    if (
        importlib.util.find_spec("trl") is None
        or importlib.util.find_spec("trl.experimental") is None
    ):
        pytest.skip(reason = "trl.experimental not installed: the patch is a no-op without it")
    package = types.ModuleType("trl.experimental.async_distillation")
    package.__spec__ = importlib.machinery.ModuleSpec(package.__name__, None, is_package = True)
    package.__path__ = []
    module = types.ModuleType(MODULE)
    module.__spec__ = importlib.machinery.ModuleSpec(MODULE, None)
    trainer_class = type("AsyncDistillationTrainer", (AsyncDistillationTrainer,), {})
    trainer_class.__init__ = AsyncDistillationTrainer.__init__
    module.AsyncDistillationTrainer = trainer_class
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, MODULE, module)
    return trainer_class


def _vlm():
    torch.manual_seed(0)
    config = transformers.Qwen2VLConfig(
        text_config = dict(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 64,
            rope_scaling = {"type": "mrope", "mrope_section": [1, 1, 2]},
        ),
        vision_config = dict(depth = 1, embed_dim = 32, hidden_size = 32, num_heads = 4, mlp_ratio = 2),
    )
    return transformers.Qwen2VLForConditionalGeneration(config)


def _lora():
    return peft.LoraConfig(r = 4, target_modules = r".*language_model.*\.(q_proj|v_proj)")


def _trainable(model):
    return {name for name, param in model.named_parameters() if param.requires_grad}


def test_fake_reproduces_trl_unfreeze(fake_trl):
    # Control: without Unsloth's guard the block makes every base text weight and the head trainable.
    model = peft.get_peft_model(_vlm(), _lora())
    before = _trainable(model)
    fake_trl(model)
    after = _trainable(model)
    assert before and all("lora_" in name for name in before)
    assert any("lora_" not in name and "language_model" in name for name in after)


def test_peft_student_keeps_adapter_only_training(fake_trl):
    patch, logger = _lift_patch()
    patch()
    patch()  # idempotent
    assert fake_trl.__init__._unsloth_peft_trainability
    model = peft.get_peft_model(_vlm(), _lora())
    before = _trainable(model)
    trainer = fake_trl(model)
    assert trainer._is_vlm
    assert _trainable(model) == before
    assert not any(name for name in model.__dict__ if name == "requires_grad_")
    assert all("requires_grad_" not in m.__dict__ for m in model.modules())
    assert len(logger.messages) == 1 and "PEFT adapters" in logger.messages[0]


def test_quantized_peft_student_does_not_raise(fake_trl):
    # A 4-bit base stores packed integer weights, which cannot require grad.
    patch, _ = _lift_patch()
    patch()
    model = peft.get_peft_model(_vlm(), _lora())
    model.base_model.model.model.language_model.layers[0].mlp.down_proj.register_parameter(
        "packed", torch.nn.Parameter(torch.zeros(4, dtype = torch.uint8), requires_grad = False)
    )
    before = _trainable(model)
    fake_trl(model)
    assert _trainable(model) == before


def test_full_finetune_and_peft_config_keep_trl_behaviour(fake_trl):
    patch, logger = _lift_patch()
    patch()
    model = _vlm()
    fake_trl(model)
    trainable = _trainable(model)
    assert any("language_model" in name for name in trainable)
    assert not any("visual" in name for name in trainable)
    trainer = fake_trl(_vlm(), peft_config = _lora())
    assert all("lora_" in name for name in _trainable(trainer.model))
    assert logger.messages == []


def test_missing_module_is_a_noop(monkeypatch):
    patch, _ = _lift_patch()
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None
        if name.startswith("trl.experimental.async_distillation")
        else real_find_spec(name, *a),
    )
    assert patch() is None


def test_patch_is_wired_into_patch_fast_rl():
    source = RL_PY.read_text(encoding = "utf-8")
    start = source.index("def PatchFastRL(")
    end = source.find("\ndef ", start + 1)
    assert "patch_trl_async_distillation()" in source[start : end if end != -1 else None]
