# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""merge_and_unload() on 4/8-bit leaves bitsandbytes codes that 16-bit and GGUF exports must decode."""

import glob
import json
import os

import pytest
import torch

pytest.importorskip("bitsandbytes")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
save = pytest.importorskip("unsloth.save", exc_type = ImportError)

from safetensors.torch import load_file  # noqa: E402

zoo_saving = pytest.importorskip("unsloth_zoo.saving_utils", exc_type = ImportError)

Q_PROJ = "model.layers.0.self_attn.q_proj.weight"


@pytest.fixture(autouse = True)
def _no_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "NoGPU")
    monkeypatch.setattr(zoo_saving, "_active_merge_device", lambda: "cpu")


@pytest.fixture(params = ["4bit", "8bit"])
def loaded(request, tmp_path):
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 4,
    )  # fmt: skip
    torch.manual_seed(0)
    source = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    folder = str(tmp_path / "source")
    source.save_pretrained(folder)
    quant = (
        {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": torch.bfloat16,
        }
        if request.param == "4bit"
        else {"load_in_8bit": True}
    )
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            folder,
            quantization_config = transformers.BitsAndBytesConfig(**quant),
            dtype = torch.bfloat16,
            device_map = {"": "cpu"},
        )
    except (RuntimeError, ImportError, ValueError) as error:
        pytest.skip(f"bitsandbytes does not load on CPU here: {error}")
    assert not model.model.layers[0].self_attn.q_proj.weight.is_floating_point()
    return model, {name: value.float().clone() for name, value in source.state_dict().items()}


def _merge(model, want):
    lora = peft.get_peft_model(model, peft.LoraConfig(r = 4, lora_alpha = 4, target_modules = ["q_proj"]))
    with torch.no_grad():
        for name, param in lora.named_parameters():
            if "lora_" in name:
                param.fill_(0.05)
    want[Q_PROJ] = want[Q_PROJ] + 4 * 0.05 * 0.05
    merged = lora.merge_and_unload()
    # The first forward moves an 8-bit layer's scales from its weight to the layer.
    with torch.no_grad():
        merged(input_ids = torch.tensor([[1, 2, 3]]))
    return merged


def _check(
    folder,
    want,
    limit = 0.2,
):
    written = {}
    for file in glob.glob(os.path.join(folder, "*.safetensors")):
        written.update(load_file(file))
    assert set(written) == set(want)
    for name, value in want.items():
        assert written[name].dtype == torch.bfloat16, name
        error = (written[name].float() - value).norm() / value.norm()
        assert error <= limit, (name, float(error))
    with open(os.path.join(folder, "config.json"), encoding = "utf-8") as file:
        assert "quantization_config" not in json.load(file)


@pytest.mark.parametrize("merged", [True, False])
def test_merged_16bit_writes_16bit_weights(loaded, merged, tmp_path):
    model, want = loaded
    if merged:
        model = _merge(model, want)
    save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = "merged_16bit")
    # Quantized while loading and not trained: the 16-bit checkpoint itself.
    _check(str(tmp_path / "out"), want, limit = 0.2 if merged else 0)
    assert model.config.quantization_config is not None
    assert not model.model.layers[0].self_attn.q_proj.weight.is_floating_point()


@pytest.mark.parametrize("merged", [True, False])
def test_the_gguf_converter_gets_16bit_weights(loaded, merged, tmp_path, monkeypatch):
    model, want = loaded
    if merged:
        model = _merge(model, want)
    seen = []

    class Tokenizer:
        chat_template = bos_token = eos_token = None

        def save_pretrained(self, *args, **kwargs):
            pass

    def convert(model_directory = None, **kwargs):
        _check(model_directory, want, limit = 0.2 if merged else 0)
        seen.append(model_directory)
        raise KeyboardInterrupt

    monkeypatch.setattr(save, "save_to_gguf", convert)
    monkeypatch.setattr(save, "fix_tokenizer_bos_token", lambda tokenizer: (False, None))
    monkeypatch.setattr(
        save, "_preflight_gguf_disk", lambda **kwargs: (kwargs["save_directory"], True)
    )
    with pytest.raises(KeyboardInterrupt):
        save.unsloth_save_pretrained_gguf(
            model, str(tmp_path / "gguf"), Tokenizer(), quantization_method = "q8_0"
        )
    assert seen


@pytest.mark.parametrize("left", ["bin", "nothing"])
def test_without_safetensors_the_loaded_weights_are_decoded(loaded, left, tmp_path):
    from unsloth.models.quantized_base_export import write_base_checkpoint_16bit

    model, want = loaded
    source = tmp_path / "source" / "model.safetensors"
    if left == "bin":
        torch.save(load_file(source), source.with_name("pytorch_model.bin"))
    os.remove(source)
    out = str(tmp_path / "out")
    assert not write_base_checkpoint_16bit(model, None, out, local_only = True)
    if left == "bin":
        save.unsloth_generic_save(model, None, out, save_method = "merged_16bit")
        _check(out, want)


def test_a_4bit_checkpoint_is_decoded_for_the_gguf_converter(loaded, tmp_path):
    model, want = loaded
    folder = str(tmp_path / "quantized")
    model.save_pretrained(folder)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder, dtype = torch.bfloat16, device_map = {"": "cpu"}
    )
    assert save._gguf_reused_checkpoint_dir(model) is None
    save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = "merged_16bit")
    _check(str(tmp_path / "out"), want)


def test_a_layer_shared_under_two_names_is_decoded_under_both(loaded):
    from unsloth.models.quantized_base_export import dense_state_dict

    model, want = loaded
    model.alias = model.model.layers[0].self_attn.q_proj
    dense = dense_state_dict(model)
    assert set(dense) == set(want) | {"alias.weight"}
    assert dense["alias.weight"].dtype == torch.bfloat16
    assert torch.equal(dense["alias.weight"], dense[Q_PROJ])


def test_a_torchao_config_quantizes_the_16bit_weights(loaded, tmp_path, monkeypatch):
    model, want = loaded
    model = _merge(model, want)
    staged = []

    class Tokenizer:
        padding_side = "left"

        def save_pretrained(self, *args, **kwargs):
            pass

    def reload(cls, folder, **kwargs):
        _check(folder, want)
        staged.append(folder)
        raise KeyboardInterrupt

    class TorchAoConfig:
        pass

    monkeypatch.setattr(transformers, "TorchAoConfig", TorchAoConfig)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer()
    )
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(reload))
    monkeypatch.setattr(save, "_offload_model_for_quantize_subprocess", lambda model: None)
    monkeypatch.setattr(
        save, "_restore_model_after_quantize_subprocess", lambda model, restore: None
    )
    with pytest.raises(KeyboardInterrupt):
        save.unsloth_save_pretrained_torchao(
            model, str(tmp_path / "out"), Tokenizer(), torchao_config = TorchAoConfig()
        )
    assert staged
