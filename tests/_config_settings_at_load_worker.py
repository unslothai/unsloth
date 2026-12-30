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
COMPOSITE = [
    "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
]


def _load(
    monkeypatch,
    loader,
    name = TINY,
    **kwargs,
):
    import unsloth
    from unsloth.models import llama

    monkeypatch.setattr(llama, "get_current_device", lambda: "cpu")
    return getattr(unsloth, loader).from_pretrained(
        name,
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


def _text_dropouts(model):
    layers = model.get_decoder().layers
    return {layer.self_attn.attention_dropout for layer in layers}


@pytest.mark.parametrize(
    "settings", [{"attention_dropout": 0.1}, {"text_config": {"attention_dropout": 0.1}}]
)
@pytest.mark.parametrize("name", COMPOSITE)
def test_settings_reach_the_text_model_of_a_composite_model(name, settings, monkeypatch):
    plain, _ = _load(monkeypatch, "FastModel", name)
    assert _text_dropouts(plain) == {0.0}
    model, _ = _load(monkeypatch, "FastModel", name, use_cache = False, **settings)
    text_config = model.config.get_text_config()
    assert (text_config.attention_dropout, text_config.use_cache) == (0.1, False)
    assert _text_dropouts(model) == {0.1}
    with pytest.raises(TypeError, match = "not_a_setting"):
        _load(monkeypatch, "FastModel", name, not_a_setting = 1)


@pytest.mark.parametrize("text_only", [True, False])
def test_dropout_keeps_gemma3_off_flex_attention(text_only, monkeypatch):
    from unsloth.models import _utils

    # What an Ampere or newer card answers.
    monkeypatch.setattr(_utils, "_flex_attention_gpu_is_supported", lambda: True)
    monkeypatch.setattr(_utils, "_flex_float32_compile_too_slow", lambda *a, **k: False)

    def attention(**settings):
        model, _ = _load(monkeypatch, "FastModel", COMPOSITE[0], text_only = text_only, **settings)
        return model, model.config.get_text_config()._attn_implementation

    assert attention()[1] == "flex_attention"
    nested = [] if text_only else [{"text_config": {"attention_dropout": 0.1}}]
    for settings in [{"attention_dropout": 0.1}, *nested]:
        model, chosen = attention(**settings)
        assert chosen != "flex_attention"
        ids = torch.arange(3, 15)[None]
        model.train()(input_ids = ids, labels = ids).loss.backward()


def test_lora_training_drops_attention_and_the_setting_is_saved(tmp_path, monkeypatch):
    from unsloth import FastModel
    from unsloth.utils import attention_dispatch

    def refuse(*args, **kwargs):
        raise AssertionError("xFormers was used")

    monkeypatch.setattr(attention_dispatch, "xformers_attention", refuse, raising = False)
    seen = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def spy(
        *args,
        dropout_p = 0.0,
        **kwargs,
    ):
        seen.append(dropout_p)
        return sdpa(*args, dropout_p = dropout_p, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    model, tokenizer = _load(monkeypatch, "FastModel", attention_dropout = 0.1)
    model = FastModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False)
    ids = torch.arange(3, 15)[None]
    model.train()(input_ids = ids, labels = ids).loss.backward()
    assert seen and set(seen) == {0.1}
    seen.clear()
    model.eval()(input_ids = ids)
    assert set(seen) == {0.0}

    model.save_pretrained(tmp_path / "lora")
    again, _ = _load(monkeypatch, "FastModel", str(tmp_path / "lora"), attention_dropout = 0.1)
    assert again.config.attention_dropout == 0.1
    torch.testing.assert_close(again.eval()(input_ids = ids).logits, model(input_ids = ids).logits)
    merged = tmp_path / "merged"
    model.merge_and_unload().save_pretrained(merged)
    tokenizer.save_pretrained(merged)
    model, _ = _load(monkeypatch, "FastModel", str(merged))
    assert model.config.attention_dropout == 0.1


def test_dtype_stays_an_argument_when_from_pretrained_is_replaced(monkeypatch):
    from transformers import PreTrainedModel

    from unsloth.models import modelopt_fp8

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", classmethod(lambda cls, *a, **k: None))
    modelopt_fp8._from_pretrained_own_kwargs.cache_clear()
    try:
        own = modelopt_fp8._from_pretrained_own_kwargs()
    finally:
        modelopt_fp8._from_pretrained_own_kwargs.cache_clear()
    assert {"dtype", "torch_dtype"} <= own
