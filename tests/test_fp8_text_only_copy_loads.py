# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""load_in_fp8 with text_only: the FP8 copy of a VLM's text part must load again."""

import os
import types
from pathlib import Path

import pytest
import torch

pytest.importorskip("torchao.quantization", exc_type = ImportError)

from unsloth.kernels import utils as kernel_utils
from unsloth.models import loader_utils

if kernel_utils.Float8Tensor is type(None):
    pytest.skip("this torchao has no Float8Tensor", allow_module_level = True)

TEXT = dict(
    vocab_size = 64,
    hidden_size = 256,
    intermediate_size = 256,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 4,
    head_dim = 64,
)
VISION = dict(
    hidden_size = 32,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    head_dim = 16,
)
GEMMA4 = dict(
    hidden_size_per_layer_input = 0,
    vocab_size_per_layer_input = 64,
    num_kv_shared_layers = 0,
    layer_types = ["full_attention"] * 2,
)
FAMILIES = {
    "gemma3": ("Gemma3", TEXT, {**VISION, "image_size": 28, "patch_size": 14}),
    "gemma4": ("Gemma4", {**TEXT, **GEMMA4}, VISION),
}


@pytest.fixture
def on_cpu(monkeypatch, tmp_path):
    import torchao.float8.inference as inference
    import torchao.quantization.quant_api as quant_api
    from transformers import AutoProcessor, AutoTokenizer

    # Converting runs on the CPU here; only torchao's hardware checks need an answer.
    for module in (inference, quant_api):
        for check in ("is_sm_at_least_89", "is_MI300", "is_MI350"):
            if hasattr(module, check):
                monkeypatch.setattr(module, check, lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(loader_utils, "clean_gpu_cache", lambda: None)
    tokenizer = types.SimpleNamespace(save_pretrained = lambda path: None)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **k: tokenizer)


def _source(family, folder):
    import transformers

    name, text, vision = FAMILIES[family]
    if not hasattr(transformers, name + "ForConditionalGeneration"):
        pytest.skip(f"this Transformers has no {name}")
    config = getattr(transformers, name + "Config")(text_config = text, vision_config = vision)
    config.architectures = [name + "ForConditionalGeneration"]
    torch.manual_seed(0)
    whole = getattr(transformers, name + "ForConditionalGeneration")(config).to(torch.bfloat16)
    whole.save_pretrained(folder)
    return name, whole


@pytest.mark.parametrize("family", FAMILIES)
def test_the_fp8_copy_holds_every_weight_of_the_text_model(on_cpu, tmp_path, family):
    import transformers

    source = tmp_path / "source"
    name, whole = _source(family, source)
    # A copy from an earlier release holds the whole model's names: it is not read again.
    folder = f"source-fp8-row-{loader_utils._fp8_source_digest(str(source))}-text-only"
    (tmp_path / folder).mkdir()
    copy = loader_utils._offline_quantize_to_fp8(str(source), "row", text_only = True)
    assert os.path.basename(copy) == folder and os.path.dirname(copy) != str(tmp_path)
    assert loader_utils.fp8_source_checkpoint(copy) == str(source)  # what a merged save reads
    model, info = transformers.AutoModelForCausalLM.from_pretrained(copy, output_loading_info = True)
    assert type(model).__name__ == name + "ForCausalLM"
    assert set(info["missing_keys"]) <= {"lm_head.weight"} and not info["unexpected_keys"], info
    layers = whole.model.language_model.layers
    for got, want in zip(model.model.layers, layers, strict = True):
        got, want = got.mlp.down_proj.weight, want.mlp.down_proj.weight.detach().float()
        assert isinstance(got, kernel_utils.Float8Tensor), type(got)
        assert (got.dequantize().float() - want).norm() < 0.04 * want.norm()
    embed = model.model.embed_tokens.weight
    assert torch.equal(embed, whole.model.language_model.embed_tokens.weight.to(embed.dtype))


@pytest.mark.parametrize("version", ["5.5.0", "5.5.4"])
def test_the_fp8_copy_of_a_qwen3_5_with_nested_names_holds_its_weights(on_cpu, tmp_path, version):
    import json

    import transformers
    from safetensors.torch import load_file, save_file

    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("this Transformers has no Qwen3.5")
    vision = dict(hidden_size = 32, intermediate_size = 32, depth = 1, num_heads = 2)
    vision.update(out_hidden_size = 256, num_position_embeddings = 16)
    config = transformers.Qwen3_5Config(text_config = TEXT, vision_config = vision)
    config.architectures = ["Qwen3_5ForConditionalGeneration"]
    source = tmp_path / "source"
    model = transformers.Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16)
    model.save_pretrained(source)
    parts = ("model.visual.", "model.language_model.")[: 2 if version == "5.5.0" else 1]
    tensors = {
        "model.language_model." + name[len("model.") :] if name.startswith(parts) else name: tensor
        for name, tensor in load_file(source / "model.safetensors").items()
    }
    save_file(tensors, source / "model.safetensors", {"format": "pt"})
    saved = json.loads((source / "config.json").read_text())
    (source / "config.json").write_text(json.dumps({**saved, "transformers_version": version}))
    copy = loader_utils._offline_quantize_to_fp8(str(source), "row")
    loaded, info = transformers.AutoModelForImageTextToText.from_pretrained(
        copy, output_loading_info = True
    )
    assert set(info["missing_keys"]) <= {"lm_head.weight"} and not info["unexpected_keys"], info
    state = loaded.state_dict()
    for name, want in model.state_dict().items():
        got = state[name]
        got = got.dequantize() if isinstance(got, kernel_utils.Float8Tensor) else got
        assert (got.float() - want.float()).norm() <= 0.05 * want.float().norm(), name


def _split(tensors, prefix = ""):
    out = {}
    for name, tensor in tensors.items():
        head, stacked, kind = name.partition(".mlp.experts.")
        if not stacked or kind[0].isdigit():
            out[name] = tensor
            continue
        for index, expert in enumerate(tensor):
            parts = {kind: expert}
            if kind == "gate_up_proj":
                parts = dict(zip(("gate_proj", "up_proj"), expert.chunk(2)))
            for part, value in parts.items():
                out[f"{prefix}{head}.mlp.experts.{index}.{part}.weight"] = value.clone()
    return out


def _qwen3_5_moe(source, how, split):
    import transformers
    from safetensors.torch import save_file

    if not hasattr(transformers, "Qwen3_5MoeForConditionalGeneration"):
        pytest.skip(reason = "this Transformers has no Qwen3.5 MoE")
    vision = dict(hidden_size = 32, intermediate_size = 32, depth = 1, num_heads = 2)
    vision.update(out_hidden_size = 256, num_position_embeddings = 16)
    text = dict(TEXT, moe_intermediate_size = 32, num_experts = 3, num_experts_per_tok = 2)
    config = transformers.Qwen3_5MoeConfig(text_config = text, vision_config = vision)
    name = "ForConditionalGeneration"
    if how == "text":
        config, name = config.text_config, "ForCausalLM"
    config.architectures = ["Qwen3_5Moe" + name]
    model = getattr(transformers, "Qwen3_5Moe" + name)(config).to(torch.bfloat16)
    config.save_pretrained(source)
    tensors = {n: t.clone() for n, t in model.state_dict().items() if n != "lm_head.weight"}
    if split:
        tensors = _split(tensors)
        assert sum(".mlp.experts.0." in name for name in tensors) == 6
    else:
        extra = {n: t for n, t in tensors.items() if "layers.0.mlp.experts." in n}
        tensors.update(_split(extra, "mtp."))
    save_file(tensors, source / "model.safetensors", {"format": "pt"})
    return config, model


def _old_copy(tmp_path, source, how):
    name = f"source-fp8-row-{loader_utils._fp8_source_digest(str(source))}"
    old = tmp_path / (f"text/{name}-text-only" if how == "text_only" else name)
    old.mkdir(mode = 0o700, parents = True)
    old.parent.chmod(0o700)
    return old


@pytest.mark.parametrize("how", ["whole", "text_only", "text"])
def test_the_fp8_copy_of_a_qwen3_5_moe_with_split_experts_holds_its_weights(on_cpu, tmp_path, how):
    import transformers
    from unsloth.models._utils import _qwen3_5_split_experts

    source = tmp_path / "source"
    config, model = _qwen3_5_moe(source, how, split = True)
    old = _old_copy(tmp_path, source, how)
    copy = loader_utils._offline_quantize_to_fp8(str(source), "row", text_only = how == "text_only")
    assert copy != str(old)
    auto = "AutoModelForImageTextToText" if how == "whole" else "AutoModelForCausalLM"
    with _qwen3_5_split_experts(config, copy):
        loaded, info = getattr(transformers, auto).from_pretrained(copy, output_loading_info = True)
    assert set(info["missing_keys"]) <= {"lm_head.weight"} and not info["unexpected_keys"], info
    whole = model.model.language_model if how == "text_only" else model.model
    state = loaded.model.state_dict()
    for name, want in whole.state_dict().items():
        got = state[name]
        got = got.dequantize() if isinstance(got, kernel_utils.Float8Tensor) else got
        assert (got.float() - want.float()).norm() <= 0.05 * want.float().norm(), name


@pytest.mark.parametrize("how", ["whole", "text_only", "text"])
def test_an_fp8_copy_with_stacked_experts_is_used_again(on_cpu, tmp_path, monkeypatch, how):
    from safetensors.torch import load_file

    source = tmp_path / "source"
    _qwen3_5_moe(source, how, split = False)
    assert any(".mlp.experts.0." in name for name in load_file(source / "model.safetensors"))
    old = _old_copy(tmp_path, source, how)
    for name in ("config.json", "model.safetensors"):
        (old / name).write_text("{}")
    copy = loader_utils._offline_quantize_to_fp8(str(source), "row", text_only = how == "text_only")
    assert copy == str(old) and (old / "config.json").read_text() == "{}"


@pytest.mark.parametrize("cached", [True, False])
def test_the_names_come_from_the_cache_when_the_hub_is_out_of_reach(monkeypatch, cached):
    from unsloth.models import _utils

    names = {
        "model.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.0.gate_proj.weight",
    }

    def read(
        name,
        local_files_only = False,
        **where,
    ):
        return names if cached and local_files_only else None

    monkeypatch.setattr(_utils, "_checkpoint_weight_names", read)
    config = types.SimpleNamespace(model_type = "qwen3_5_moe")
    found = _utils._has_split_qwen3_5_experts(config, "org/model", token = None)
    assert found is (False if cached else None)


@pytest.mark.parametrize("family", ["gemma3", "qwen3_5_moe"])
def test_a_checkpoint_with_missing_weights_is_not_converted(on_cpu, tmp_path, family):
    from safetensors.torch import load_file, save_file

    source = tmp_path / "source"
    _source(family, source) if family in FAMILIES else _qwen3_5_moe(source, "whole", split = True)
    lost = "input_layernorm" if family in FAMILIES else ".mlp.experts."
    tensors = load_file(source / "model.safetensors")
    tensors = {name: tensor for name, tensor in tensors.items() if lost not in name}
    save_file(tensors, source / "model.safetensors", {"format": "pt"})
    with pytest.raises(Exception, match = "input_layernorm|gate_up_proj"):
        loader_utils._offline_quantize_to_fp8(str(source), "row")
    assert not [name for name in os.listdir(tmp_path) if "fp8" in name]


def test_a_tensor_that_the_model_does_not_use_is_no_reason_to_stop(on_cpu, tmp_path):
    from safetensors.torch import load_file, save_file

    source = tmp_path / "source"
    _source("gemma3", source)
    tensors = {**load_file(source / "model.safetensors"), "mtp.norm.weight": torch.zeros(4)}
    save_file(tensors, source / "model.safetensors", {"format": "pt"})
    assert os.path.isdir(loader_utils._offline_quantize_to_fp8(str(source), "row"))


@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "no-lora"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_16bit_save_takes_the_16bit_source_not_the_rounded_copy(
    on_cpu, tmp_path, monkeypatch, family, lora
):
    import transformers

    peft = pytest.importorskip("peft")
    save = pytest.importorskip("unsloth.save", exc_type = ImportError)
    zoo_saving = pytest.importorskip("unsloth_zoo.saving_utils", exc_type = ImportError)
    from safetensors.torch import load_file

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NoGPU")
    monkeypatch.setattr(zoo_saving, "_active_merge_device", lambda: "cpu")
    _, whole = _source(family, tmp_path / "source")
    copy = loader_utils._offline_quantize_to_fp8(str(tmp_path / "source"), "row", text_only = True)
    model = transformers.AutoModelForCausalLM.from_pretrained(copy, dtype = torch.bfloat16)
    if lora:
        config = peft.LoraConfig(r = 4, lora_alpha = 4, target_modules = ["q_proj"])
        model = peft.get_peft_model(model, config)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.fill_(0.05)
    save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = "merged_16bit")
    written = {}
    for file in (tmp_path / "out").glob("*.safetensors"):
        written.update(load_file(file))
    text = whole.model.language_model.state_dict()
    assert any(name.endswith("q_proj.weight") for name in text)
    for name, want in text.items():
        got = next(value for key, value in written.items() if key.endswith("." + name))
        if lora and name.endswith("q_proj.weight"):  # FP8 rounds by 2 to 3%
            want = want.float() + 4 * 0.05 * 0.05
            assert (got.float() - want).norm() < 0.005 * want.norm(), name
        else:
            assert torch.equal(got, want), name


@pytest.mark.parametrize("kind", ["backbone", "tied", "untied"])
def test_the_fp8_copy_of_a_checkpoint_without_lm_head_loads_as_a_classifier(on_cpu, tmp_path, kind):
    import transformers

    config = transformers.Qwen3Config(**TEXT, tie_word_embeddings = kind == "tied")
    name = "Qwen3Model" if kind == "backbone" else "Qwen3ForCausalLM"
    source = tmp_path / "source"
    model = getattr(transformers, name)(config).to(torch.bfloat16)
    model.save_pretrained(source)
    copy = loader_utils._offline_quantize_to_fp8(str(source), "row")
    loaded, info = transformers.AutoModelForSequenceClassification.from_pretrained(
        copy, num_labels = 3, output_loading_info = True
    )
    assert set(info["missing_keys"]) == {"score.weight"}
    want = model.get_submodule("layers" if kind == "backbone" else "model.layers")
    for got, layer in zip(loaded.model.layers, want, strict = True):
        got, layer = got.mlp.down_proj.weight, layer.mlp.down_proj.weight.detach().float()
        assert (got.dequantize().float() - layer).norm() < 0.04 * layer.norm()
    if kind != "backbone":
        writer = transformers.AutoModelForCausalLM.from_pretrained(copy)
        assert torch.equal(
            writer.lm_head.weight, model.lm_head.weight.to(writer.lm_head.weight.dtype)
        )


HEADS = {
    "Qwen3": dict(TEXT),
    "Qwen3Moe": dict(TEXT, moe_intermediate_size = 128, num_experts = 2, num_experts_per_tok = 1),
    "Phi": {k: v for k, v in TEXT.items() if k != "head_dim"},
    "GPTNeoX": {k: v for k, v in TEXT.items() if k not in ("head_dim", "num_key_value_heads")},
    "Blip2": None,
}


def _without_head(
    family,
    folder,
    lost = (),
):
    import transformers
    from safetensors.torch import load_file, save_file

    if family == "Blip2":
        text = dict(model_type = "opt", vocab_size = 64, hidden_size = 256, ffn_dim = 256)
        text.update(num_hidden_layers = 1, num_attention_heads = 4, word_embed_proj_dim = 256)
        small = dict(hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1)
        small.update(num_attention_heads = 2)
        config = transformers.Blip2Config(
            text_config = dict(text, tie_word_embeddings = False),
            vision_config = dict(small, image_size = 28, patch_size = 14),
            qformer_config = dict(small, vocab_size = 64, encoder_hidden_size = 32),
            tie_word_embeddings = False,
        )
        model = transformers.Blip2ForConditionalGeneration(config)
    else:
        config = getattr(transformers, family + "Config")(
            **HEADS[family], tie_word_embeddings = False
        )
        model = getattr(transformers, family + "ForCausalLM")(config)
    model.to(torch.bfloat16).save_pretrained(folder)
    file = folder / "model.safetensors"
    tensors = load_file(file)
    drop = ("lm_head.", "embed_out.", *lost)
    kept = {n: t for n, t in tensors.items() if not any(part in n for part in drop)}
    assert len(kept) < len(tensors)
    save_file(kept, file, {"format": "pt"})


def _tensor_names(folder):
    from safetensors import safe_open

    names = []
    for file in folder.glob("*.safetensors"):
        with safe_open(file, "pt") as f:
            names += f.keys()
    for file in folder.glob("*.bin"):
        names += torch.load(file, weights_only = False)
    return names


@pytest.mark.parametrize("family", HEADS)
def test_the_fp8_copy_reports_a_missing_head_like_its_checkpoint(on_cpu, tmp_path, capsys, family):
    import transformers
    from unsloth.models._utils import RaiseUninitialized

    source = tmp_path / "source"
    _without_head(family, source)
    copy = loader_utils._offline_quantize_to_fp8(str(source), "row")
    assert "random values" not in capsys.readouterr().out
    names = _tensor_names(Path(copy))
    assert names and not [name for name in names if "lm_head" in name or "embed_out" in name]
    if family == "Blip2":
        return
    _, info = transformers.AutoModelForSequenceClassification.from_pretrained(
        copy, num_labels = 3, output_loading_info = True
    )
    assert set(info["missing_keys"]) == {"score.weight"}

    for name in (str(source), copy, copy):
        check = RaiseUninitialized()
        try:
            if transformers.__version__.startswith("4."):
                with pytest.raises(Exception, match = r"(lm_head|embed_out)\.weight"):
                    transformers.AutoModelForCausalLM.from_pretrained(name)
            else:
                transformers.AutoModelForCausalLM.from_pretrained(name)
        finally:
            check.remove()
        if not transformers.__version__.startswith("4."):
            out = capsys.readouterr().out
            assert out.count("Unsloth: Warning:") == 1 and "random values" in out, out


def test_a_missing_head_does_not_hide_another_missing_weight(on_cpu, tmp_path):
    _without_head("Qwen3", tmp_path / "source", lost = ["input_layernorm"])
    with pytest.raises(Exception, match = "input_layernorm"):
        loader_utils._offline_quantize_to_fp8(str(tmp_path / "source"), "row")
    assert not [name for name in os.listdir(tmp_path) if "fp8" in name]


@pytest.mark.parametrize("mode", ["row", "block"])
@pytest.mark.parametrize(
    "task, labels",
    [
        ("SequenceClassification", 3),
        ("SequenceClassification", 1),
        ("TokenClassification", 3),
        ("TokenClassification", 128),
    ],
)
def test_the_fp8_copy_of_a_classifier_keeps_its_trained_head(on_cpu, tmp_path, task, labels, mode):
    import transformers

    source = tmp_path / "source"
    config = transformers.Qwen3Config(**TEXT, num_labels = labels)
    model = getattr(transformers, "Qwen3For" + task)(config).to(torch.bfloat16)
    model.save_pretrained(source)
    copy = loader_utils._offline_quantize_to_fp8(str(source), mode)
    loader_utils._allow_torchao_perblock_safetensors()
    loaded, info = getattr(transformers, "AutoModelFor" + task).from_pretrained(
        copy, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    assert loaded.config.num_labels == labels
    assert type(loaded.score.weight) is torch.nn.Parameter  # not FP8: it is trained further
    assert torch.equal(loaded.score.weight.float(), model.score.weight.float())
    quantized = loaded.model.layers[0].mlp.down_proj.weight
    assert isinstance(quantized, kernel_utils.Float8Tensor), type(quantized)


def test_a_classifier_with_another_number_of_labels_gets_a_new_head(on_cpu, tmp_path):
    import transformers

    source = tmp_path / "source"
    config = transformers.Qwen3Config(**TEXT, num_labels = 3)
    transformers.Qwen3ForSequenceClassification(config).to(torch.bfloat16).save_pretrained(source)
    copies = {
        labels: loader_utils._offline_quantize_to_fp8(str(source), "row", num_labels = labels)
        for labels in (None, 3, 5)
    }
    assert copies[None] == copies[3] != copies[5]
    model, info = transformers.AutoModelForSequenceClassification.from_pretrained(
        copies[5], num_labels = 5, output_loading_info = True
    )
    assert model.score.weight.shape[0] == 5
    assert set(info["missing_keys"]) == {"score.weight"}


def _roberta(folder):
    import transformers

    small = dict(vocab_size = 64, hidden_size = 256, intermediate_size = 256, num_hidden_layers = 2)
    config = transformers.RobertaConfig(**small, num_attention_heads = 4, num_labels = 3)
    model = transformers.RobertaForSequenceClassification(config).to(torch.bfloat16)
    model.save_pretrained(folder)
    return model


@pytest.mark.parametrize("mode", ["row", "block"])
def test_every_layer_of_a_classifier_head_stays_in_16bit(on_cpu, tmp_path, mode):
    import transformers

    model = _roberta(tmp_path / "source")
    copy = loader_utils._offline_quantize_to_fp8(str(tmp_path / "source"), mode)
    loader_utils._allow_torchao_perblock_safetensors()
    loaded = transformers.AutoModelForSequenceClassification.from_pretrained(copy)
    for got, want in zip(
        loaded.classifier.parameters(), model.classifier.parameters(), strict = True
    ):
        assert type(got) is torch.nn.Parameter and torch.equal(got.float(), want.float())
    quantized = loaded.roberta.encoder.layer[0].output.dense.weight
    assert isinstance(quantized, kernel_utils.Float8Tensor), type(quantized)


def test_the_copy_reports_the_head_that_a_classifier_checkpoint_lacks(on_cpu, tmp_path):
    import transformers
    from safetensors.torch import load_file, save_file

    source = tmp_path / "source"
    config = transformers.Qwen3Config(**TEXT, num_labels = 3)
    transformers.Qwen3ForSequenceClassification(config).to(torch.bfloat16).save_pretrained(source)
    tensors = load_file(source / "model.safetensors")
    del tensors["score.weight"]
    save_file(tensors, source / "model.safetensors", {"format": "pt"})
    copy = loader_utils._offline_quantize_to_fp8(str(source), "row")
    _, info = transformers.AutoModelForSequenceClassification.from_pretrained(
        copy, output_loading_info = True
    )
    assert set(info["missing_keys"]) == {"score.weight"}


@pytest.mark.parametrize("text_only", [False, True])
def test_the_fp8_copy_of_a_vision_classifier_keeps_its_trained_head(on_cpu, tmp_path, text_only):
    import transformers

    if not hasattr(transformers, "Gemma3ForSequenceClassification"):
        pytest.skip("this Transformers has no Gemma 3 classifier")
    if text_only and transformers.__version__.startswith("4."):
        pytest.skip("Transformers 4 cannot load the text part as a classifier, not even in 16 bit")
    vision = FAMILIES["gemma3"][2]
    config = transformers.Gemma3Config(text_config = TEXT, vision_config = vision, num_labels = 3)
    model = transformers.Gemma3ForSequenceClassification(config).to(torch.bfloat16)
    model.save_pretrained(tmp_path / "source")
    copy = loader_utils._offline_quantize_to_fp8(
        str(tmp_path / "source"), "row", text_only = text_only
    )
    loaded, info = transformers.AutoModelForSequenceClassification.from_pretrained(
        copy, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    assert loaded.config.num_labels == 3
    assert torch.equal(loaded.score.weight.float(), model.score.weight.float())


def test_the_label_count_is_read_however_the_caller_gives_it():
    import transformers
    from unsloth.models.loader import _wanted_labels

    five = {i: str(i) for i in range(5)}
    assert _wanted_labels({}) == {}
    assert _wanted_labels({"num_labels": 3}) == {"num_labels": 3}
    assert _wanted_labels({"id2label": five}) == {"num_labels": 5}
    config = transformers.Qwen3Config(**TEXT, num_labels = 5)
    assert _wanted_labels({}, config) == {"num_labels": 5}
    assert _wanted_labels({"num_labels": 3}, config) == {"num_labels": 3}
    assert _wanted_labels({}, transformers.Qwen3Config(**TEXT)) == {}
