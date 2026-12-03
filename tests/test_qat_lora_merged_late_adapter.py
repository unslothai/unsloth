# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged QAT-LoRA checks every adapter it trains, not only those present at install: an adapter added later with
add_adapter (DoRA, lora_dropout > 0, lora_bias) would have its magnitude, dropout or bias left out of the merged
weight Q(W + s B A) while PEFT still adds them on top, so it raises instead of training silently."""

import pytest
import torch
import transformers

pytest.importorskip("torchao.quantization.qat")
peft = pytest.importorskip("peft")

import unsloth  # noqa: F401
from unsloth.models._utils import _prepare_model_for_qat


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.up_proj = torch.nn.Linear(64, 96, bias = False)
        self.down_proj = torch.nn.Linear(96, 64, bias = False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)))


def _model(monkeypatch):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    torch.manual_seed(0)
    model = peft.get_peft_model(
        _Block(),
        peft.LoraConfig(
            r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    try:
        return _prepare_model_for_qat(model, "int8", lora_mode = "merged")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(reason = f"torchao int8 QAT cannot install on this host: {exc}")


@pytest.mark.parametrize(
    "extra,reason",
    [
        ({"use_dora": True}, "DoRA"),
        ({"lora_dropout": 0.5}, "lora_dropout"),
        ({"lora_bias": True}, "lora_bias"),
    ],
)
def test_unmergeable_adapter_added_after_install_raises(extra, reason, monkeypatch):
    model = _model(monkeypatch)
    model.add_adapter(
        "late",
        peft.LoraConfig(r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"], **extra),
    )
    model.set_adapter("late")
    with pytest.raises(RuntimeError, match = reason):
        model(torch.randn(2, 5, 64))


def test_plain_adapter_added_after_install_trains(monkeypatch):
    model = _model(monkeypatch)
    model.add_adapter(
        "late",
        peft.LoraConfig(
            r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    model.set_adapter("late")
    model(torch.randn(2, 5, 64)).square().sum().backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_" in n and ".late." in n]
    assert grads and all(g is not None for g in grads)
    model.set_adapter("default")
    model(torch.randn(2, 5, 64))


def test_dropout_adapter_added_after_install_runs_in_eval(monkeypatch):
    model = _model(monkeypatch)
    model.add_adapter(
        "late",
        peft.LoraConfig(
            r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.5
        ),
    )
    model.set_adapter("late")
    model.eval()
    with torch.no_grad():
        model(torch.randn(2, 5, 64))
    model.train()
    with pytest.raises(RuntimeError, match = "lora_dropout"):
        model(torch.randn(2, 5, 64))


def test_readded_adapter_is_checked_again(monkeypatch):
    model = _model(monkeypatch)
    plain = dict(r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"])
    model.add_adapter("late", peft.LoraConfig(lora_dropout = 0.0, **plain))
    model.set_adapter("late")
    model(torch.randn(2, 5, 64))
    model.set_adapter("default")
    model.delete_adapter("late")
    model.add_adapter("late", peft.LoraConfig(use_dora = True, **plain))
    model.set_adapter("late")
    with pytest.raises(RuntimeError, match = "DoRA"):
        model(torch.randn(2, 5, 64))
