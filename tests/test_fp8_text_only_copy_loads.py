# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""load_in_fp8 with text_only: the FP8 copy of a vision-language model's text part loads again. Transformers saved it
under the weight names of the whole model, which the text-only class does not know."""

import os
import types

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
    from transformers import AutoTokenizer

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
    # A copy that an earlier release left behind holds the whole model's names: it is not read again.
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
