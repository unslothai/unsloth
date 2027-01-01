# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pickle

import pytest
import torch
from packaging.version import Version
from safetensors.torch import load_file

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

import unsloth  # noqa: E402, F401

if Version(transformers.__version__) in (Version("5.0.0"), Version("5.1.0")):
    pytest.skip("Unsloth does not support this version", allow_module_level = True)

if Version(transformers.__version__) >= Version("5.15.1"):
    pytest.importorskip("peft.utils.transformers_weight_conversion", reason = "PEFT is too old")

IDS = torch.arange(1, 9)[None]
CONFIGS = {
    "lora": dict(),
    "dora": dict(use_dora = True),
    "head": dict(modules_to_save = ["classifier"]),
    "dora_and_head": dict(use_dora = True, modules_to_save = ["classifier"]),
    "trained_layer": dict(modules_to_save = ["pooler"]),
    "trained_linear": dict(modules_to_save = ["key"]),
    "token_rows": dict(trainable_token_indices = {"word_embeddings": [2, 5]}),
}


def _trained(base, kind, **more):
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size = 32,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        max_position_embeddings = 32,
        num_labels = 3,
        initializer_range = 0.3,
    )
    transformers.BertForSequenceClassification(config).save_pretrained(base)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(base)
    model = peft.get_peft_model(
        model, peft.LoraConfig(r = 2, target_modules = ["query", "value"], **CONFIGS[kind], **more)
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(torch.randn_like(parameter) * 0.3)
    return model.eval()


def _logits(model):
    with torch.no_grad():
        return model.eval()(input_ids = IDS).logits


@pytest.mark.parametrize("kind", CONFIGS)
def test_auto_model_computes_what_was_trained(tmp_path, kind):
    trained = _trained(tmp_path / "base", kind)
    trained.save_pretrained(tmp_path / "lora")

    loaded = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "lora")

    plain = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "base")
    assert not torch.allclose(_logits(trained), _logits(plain), atol = 1e-3)
    torch.testing.assert_close(_logits(loaded), _logits(trained))


def _peft_is_old_for_adding():
    from transformers.integrations import peft as integration
    needed = getattr(integration, "MIN_PEFT_VERSION", "0")
    return Version(peft.__version__) < Version(needed)


needs_newer_peft = pytest.mark.skipif(
    _peft_is_old_for_adding(), reason = "Transformers adds no second adapter with this PEFT"
)


@needs_newer_peft
@pytest.mark.parametrize("kind", ["dora", "head"])
def test_a_named_adapter_beside_another(tmp_path, kind):
    trained = _trained(tmp_path / "base", kind)
    trained.save_pretrained(tmp_path / "lora")
    model = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "base")
    model.add_adapter(peft.LoraConfig(r = 1, target_modules = ["query"]), adapter_name = "first")

    model.load_adapter(str(tmp_path / "lora"), adapter_name = "second")
    model.set_adapter("second")

    torch.testing.assert_close(_logits(model), _logits(trained))


@needs_newer_peft
@pytest.mark.skipif(Version(transformers.__version__).major < 5, reason = "no names are added")
def test_a_later_save_does_not_write_the_added_names(tmp_path):
    _trained(tmp_path / "base", "dora").save_pretrained(tmp_path / "lora")
    model = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "lora")

    model = pickle.loads(pickle.dumps(model))
    model.delete_adapter("default")
    model.save_pretrained(tmp_path / "again")

    names = load_file(tmp_path / "again" / "model.safetensors").keys()
    assert not [name for name in names if "magnitude" in name]


@pytest.mark.skipif(Version(transformers.__version__).major < 5, reason = "no names are added")
def test_a_wrapper_that_passes_by_position(tmp_path, monkeypatch):
    trained = _trained(tmp_path / "base", "dora")
    trained.save_pretrained(tmp_path / "lora")
    inner = transformers.PreTrainedModel._load_pretrained_model

    def outer(model, state_dict, checkpoint_files, load_config, *args, **kwargs):
        return inner(model, state_dict, checkpoint_files, load_config, *args, **kwargs)

    monkeypatch.setattr(transformers.PreTrainedModel, "_load_pretrained_model", staticmethod(outer))
    loaded = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "lora")
    torch.testing.assert_close(_logits(loaded), _logits(trained))


@pytest.mark.skipif(Version(transformers.__version__).major < 5, reason = "no names are added")
def test_only_the_adapter_load_gets_the_names(tmp_path, monkeypatch):
    _trained(tmp_path / "base", "dora").save_pretrained(tmp_path / "lora")
    from transformers import core_model_loading

    seen = []
    read = core_model_loading.convert_and_load_state_dict_in_model

    def spy(*args, **kwargs):
        config = next(v for v in (*args, *kwargs.values()) if hasattr(v, "weight_mapping"))
        names = [n for entry in config.weight_mapping for n in entry.source_patterns]
        seen.append(sum("lora_magnitude_vector" in name for name in names))
        return read(*args, **kwargs)

    for module in (core_model_loading, transformers.modeling_utils):
        if hasattr(module, "convert_and_load_state_dict_in_model"):
            monkeypatch.setattr(module, "convert_and_load_state_dict_in_model", spy)
    auto = transformers.AutoModelForSequenceClassification
    model = auto.from_pretrained(tmp_path / "lora")
    with pytest.raises(Exception):
        model.load_adapter(str(tmp_path / "missing"), adapter_name = "other")
    auto.from_pretrained(tmp_path / "base")
    assert seen == [0, 1, 0]


@pytest.mark.skipif(Version(transformers.__version__).major < 5, reason = "no names are added")
@pytest.mark.parametrize("bits", [4, 8])
def test_a_trained_head_over_a_quantized_base(tmp_path, bits):
    pytest.importorskip("bitsandbytes")
    trained = _trained(tmp_path / "base", "dora_and_head")
    trained.save_pretrained(tmp_path / "lora")
    config = transformers.BitsAndBytesConfig(load_in_4bit = bits == 4, load_in_8bit = bits == 8)

    loaded = transformers.AutoModelForSequenceClassification.from_pretrained(
        tmp_path / "lora", device_map = "cpu", quantization_config = config
    )

    assert type(loaded.bert.encoder.layer[0].output.dense).__name__.startswith(f"Linear{bits}bit")
    want = trained.base_model.model.classifier.modules_to_save["default"].state_dict()
    got = loaded.classifier.modules_to_save["default"].state_dict()
    torch.testing.assert_close(got, want)
    assert torch.isfinite(_logits(loaded)).all()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("way", ["PeftModel", "AutoModel"])
def test_a_trained_layer_over_a_quantized_base(tmp_path, bits, way):
    pytest.importorskip("bitsandbytes")
    trained = _trained(tmp_path / "base", "trained_linear")
    trained.save_pretrained(tmp_path / "lora")
    config = transformers.BitsAndBytesConfig(load_in_4bit = bits == 4, load_in_8bit = bits == 8)
    auto = transformers.AutoModelForSequenceClassification

    def load(folder):
        return auto.from_pretrained(folder, device_map = "cpu", quantization_config = config)

    if way == "PeftModel":
        loaded = peft.PeftModel.from_pretrained(load(tmp_path / "base"), tmp_path / "lora")
        layer = loaded.base_model.model.bert.encoder.layer[0]
    else:
        loaded = load(tmp_path / "lora")
        layer = loaded.bert.encoder.layer[0]

    key = layer.attention.self.key
    assert type(key.original_module).__name__.startswith(f"Linear{bits}bit")
    want = trained.base_model.model.bert.encoder.layer[0].attention.self.key
    want = want.modules_to_save["default"].state_dict()
    torch.testing.assert_close(key.modules_to_save["default"].state_dict(), want, check_dtype = False)
    assert torch.isfinite(_logits(loaded)).all()
