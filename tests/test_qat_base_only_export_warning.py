# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""save_pretrained_torchao of a base-only QAT-LoRA model warns that its merged export is not the trained model;
merged QAT-LoRA (whose export is the trained model) and plain LoRA stay silent."""

import warnings

import pytest
import torch
import transformers

pytest.importorskip("torchao.quantization.qat")
peft = pytest.importorskip("peft")

import unsloth  # noqa: F401,E402
from unsloth import save as unsloth_save  # noqa: E402
from unsloth.models._utils import _prepare_model_for_qat  # noqa: E402


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.up_proj = torch.nn.Linear(128, 256, bias = False)
        self.down_proj = torch.nn.Linear(256, 128, bias = False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)))


def _model(mode, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    model = peft.get_peft_model(
        _Block(), peft.LoraConfig(r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"])
    )
    if mode is None:
        return model
    try:
        return _prepare_model_for_qat(model, "int8", lora_mode = mode)
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"int8 QAT unavailable here: {exc}")


def _export_warnings(model, monkeypatch):
    # Only the warning is under test: the real quantization and save are stubbed out.
    for name in ("_unsloth_save_torchao_with_given_config", "_strip_torchao_fake_quantization"):
        monkeypatch.setattr(unsloth_save, name, lambda *a, **k: None)
    monkeypatch.setattr(unsloth_save, "_merged_torchao_config_for_peft_qat", lambda m: None)
    monkeypatch.setattr(unsloth_save, "_peft_untied_lm_head", lambda m: None)
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        unsloth_save._unsloth_save_torchao_with_attached_config(model, "unused", tokenizer = None)
    return [str(w.message) for w in caught if "base-only QAT" in str(w.message)]


def test_base_only_export_warns(monkeypatch):
    messages = _export_warnings(_model("base", monkeypatch), monkeypatch)
    assert len(messages) == 1 and "2 LoRA layers" in messages[0], messages


@pytest.mark.parametrize("mode", ["merged", None])
def test_merged_or_plain_lora_export_is_silent(mode, monkeypatch):
    assert _export_warnings(_model(mode, monkeypatch), monkeypatch) == []
