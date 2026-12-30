# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("unsloth_zoo")

_STANDARD = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_SIZES = dict(
    vocab_size = 128,
    hidden_size = 32,
    intermediate_size = 16,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 4,
    head_dim = 8,
    pad_token_id = 0,
)


def _attach(
    name,
    target_modules,
    monkeypatch,
    api = "FastBaseModel",
    **kwargs,
):
    from transformers.trainer import Trainer

    from unsloth.models import _utils, llama, vision

    def _fast_inner_training_loop(self):
        pass

    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    records = []
    monkeypatch.setattr(_utils.logger, "warning", lambda message, *a, **k: records.append(message))
    experts = {} if name == "Llama" else dict(num_local_experts = 4, num_experts_per_tok = 2)
    config = getattr(transformers, f"{name}Config")(**_SIZES, **experts)
    model = getattr(transformers, f"{name}ForCausalLM")(config)
    model.max_seq_length = 32
    model._saved_temp_tokenizer = SimpleNamespace()
    module = llama if api == "FastLlamaModel" else vision
    model = getattr(module, api).get_peft_model(
        model, r = 2, target_modules = target_modules, use_gradient_checkpointing = False, **kwargs
    )
    trained = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trained
    return trained, [message for message in records if "match nothing" in message]


def _warnings(*args, **kwargs):
    return _attach(*args, **kwargs)[1]


@pytest.mark.parametrize("name", ["Llama", "GptOss", "Qwen3Moe"])
def test_a_misspelt_name_is_named_once_with_the_real_one(name, monkeypatch):
    (message,) = _warnings(name, ["gate_proj", "up_porj", "down_proj"], monkeypatch)
    assert "'up_porj' (close: up_proj)" in message
    assert "'gate_proj'" not in message and "'down_proj'" not in message


@pytest.mark.parametrize(
    "name, target_modules, kwargs",
    [
        ("Llama", None, {}),
        ("Llama", _STANDARD, {}),
        ("Llama", ["q_proj", "up_proj"], {"finetune_mlp_modules": False}),
        ("Llama", ["model.layers.0.self_attn.q_proj", "layers.1.mlp.up_proj"], {}),
        ("Llama", r".*\.(q_proj|up_porj)", {}),
        ("GptOss", _STANDARD, {}),
        ("GptOss", ["q_proj", "gate_up_proj"], {}),
        ("GptOss", ["q_proj", "up_proj"], {}),
    ],
)
def test_names_that_are_there_stay_silent(name, target_modules, kwargs, monkeypatch):
    assert _warnings(name, target_modules, monkeypatch, **kwargs) == []


def test_mixtral_expert_names_are_reported_only_where_they_train_nothing(monkeypatch):
    # PEFT < 0.19 does not map them to the stacked experts of transformers 5.
    trained, messages = _attach("Mixtral", ["q_proj", "w1", "w2", "w3"], monkeypatch)
    assert any("experts" in name for name in trained) == (messages == [])


def test_a_right_name_at_a_wrong_path(monkeypatch):
    (message,) = _warnings("Llama", ["q_proj", "layers.9.mlp.up_proj"], monkeypatch)
    assert "'layers.9.mlp.up_proj' (close: up_proj)" in message


def test_fast_language_model_warns_too(monkeypatch):
    api = "FastLlamaModel"
    (message,) = _warnings("Llama", ["q_proj", "up_porj"], monkeypatch, api = api)
    assert "'up_porj' (close: up_proj)" in message
    assert _warnings("Llama", _STANDARD, monkeypatch, api = api) == []


@pytest.mark.parametrize("extra", [["out_proj"], ["fc1", "fc2"], ["in_proj", "gate_up_proj"]])
def test_a_notebook_list_with_names_of_another_family(extra, monkeypatch):
    assert _warnings("Llama", _STANDARD + extra, monkeypatch) == []
    (message,) = _warnings("Llama", _STANDARD + extra + ["up_porj"], monkeypatch)
    assert message.count("'") == 2 and "'up_porj'" in message


def test_the_notebook_list_on_a_model_without_these_names():
    from unsloth.models._utils import warn_unmatched_lora_targets

    model = torch.nn.ModuleDict(
        {"qkv_proj": torch.nn.Linear(2, 2), "o_proj": torch.nn.Linear(2, 2)}
    )
    assert warn_unmatched_lora_targets(model, _STANDARD) == []
    assert warn_unmatched_lora_targets(model, tuple(_STANDARD) + ("qkv_porj",)) == [
        "'qkv_porj' (close: qkv_proj)"
    ]
    assert warn_unmatched_lora_targets(model, ["o_proj", "lm_head", "model.embed_tokens"]) == []
    assert warn_unmatched_lora_targets(model, {"o_proj", "qkv_porj"}) == [
        "'qkv_porj' (close: qkv_proj)"
    ]
    assert len(warn_unmatched_lora_targets(model, ["o_proj", "qkv_porj", "qkv_porj"])) == 1
