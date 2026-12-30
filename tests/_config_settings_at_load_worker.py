# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def _load(monkeypatch, loader, **kwargs):
    import unsloth
    from unsloth.models import llama

    monkeypatch.setattr(llama, "get_current_device", lambda: "cpu")
    return getattr(unsloth, loader).from_pretrained(
        TINY,
        max_seq_length = 64,
        dtype = torch.float32,
        load_in_4bit = False,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
        **kwargs,
    )


@pytest.mark.parametrize("task", [{}, {"num_labels": 1}])
@pytest.mark.parametrize("loader", ["FastLanguageModel", "FastModel"])
def test_config_settings_reach_the_model(loader, task, monkeypatch):
    settings = {"attention_dropout": 0.1, "use_cache": False, "pad_token_id": 5}
    model, _ = _load(monkeypatch, loader, **task, **settings)
    assert {name: getattr(model.config, name) for name in settings} == settings
    assert {layer.self_attn.attention_dropout for layer in model.model.layers} == {0.1}
    with pytest.raises(TypeError, match = "not_a_setting"):
        _load(monkeypatch, loader, **task, not_a_setting = 1)


@pytest.mark.parametrize("loader", ["FastLanguageModel", "FastModel"])
def test_a_yes_or_no_classifier_trains_with_its_loss(loader, monkeypatch):
    # One score without problem_type means regression, so mean squared error.
    model, tokenizer = _load(
        monkeypatch, loader, num_labels = 1, problem_type = "multi_label_classification"
    )
    batch = tokenizer(["good", "bad"], return_tensors = "pt")
    labels = torch.tensor([[1.0], [0.0]])
    out = model(**batch, labels = labels)
    want = torch.nn.functional.binary_cross_entropy_with_logits(out.logits.float(), labels)
    torch.testing.assert_close(out.loss, want)
