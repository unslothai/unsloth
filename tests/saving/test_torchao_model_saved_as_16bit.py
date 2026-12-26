# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import glob
import json
import os
import shutil

import pytest
import torch

pytest.importorskip("torchao")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
save = pytest.importorskip("unsloth.save", exc_type = ImportError)

from safetensors.torch import load_file, save_file  # noqa: E402
from unsloth.kernels import fp8, utils  # noqa: E402
from unsloth.models import loader_utils  # noqa: E402

zoo_saving = pytest.importorskip("unsloth_zoo.saving_utils", exc_type = ImportError)

Q_PROJ = "model.layers.0.self_attn.q_proj.weight"


class Tokenizer:
    chat_template = bos_token = eos_token = None
    padding_side = "left"

    def save_pretrained(self, *args, **kwargs):
        pass


@pytest.fixture(autouse = True)
def _no_card(monkeypatch, tmp_path):
    import torchao.float8.inference as inference
    import torchao.quantization.quant_api as quant_api

    for module in (inference, quant_api):
        for check in ("is_sm_at_least_89", "is_MI300"):
            monkeypatch.setattr(module, check, lambda: True, raising = False)
    monkeypatch.setattr(fp8, "_fp8_kernel_unsupported", lambda *args, **kwargs: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "NoGPU")
    monkeypatch.setattr(zoo_saving, "_active_merge_device", lambda: "cpu")
    (tmp_path / "fp8").mkdir()
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path / "fp8"))
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer()
    )


@pytest.fixture(params = ["row", "block"])
def loaded(request, tmp_path):
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 256, intermediate_size = 512, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 4,
    )  # fmt: skip
    torch.manual_seed(0)
    source = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    folder = str(tmp_path / "source")
    source.save_pretrained(folder)
    loader_utils._allow_torchao_perblock_safetensors()
    copy = loader_utils._offline_quantize_to_fp8(folder, request.param)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        copy, dtype = torch.bfloat16, device_map = {"": "cpu"}
    )
    assert isinstance(model.model.layers[0].self_attn.q_proj.weight, utils.Float8Tensor)
    return model, {name: value.float().clone() for name, value in source.state_dict().items()}


def _merge(model, want):
    lora = peft.get_peft_model(model, peft.LoraConfig(r = 4, lora_alpha = 4, target_modules = ["q_proj"]))
    with torch.no_grad():
        for name, param in lora.named_parameters():
            if "lora_" in name:
                param.fill_(0.05)
    try:
        merged = lora.merge_and_unload()
        want[Q_PROJ] = want[Q_PROJ] + 4 * 0.05 * 0.05
    except NotImplementedError:  # PEFT 0.18 cannot merge into a Float8Tensor
        merged = lora.unload()
    merged._unsloth_peft_unloaded = True  # as Unsloth's own PEFT wrapper sets it
    return merged


def _check(
    folder,
    want,
    limit = 0.05,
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
    _check(str(tmp_path / "out"), want, limit = 0.05 if merged else 0)
    assert model.config.quantization_config is not None
    assert isinstance(model.model.layers[0].self_attn.q_proj.weight, utils.Float8Tensor)


@pytest.mark.parametrize("merged", [True, False])
def test_the_gguf_converter_gets_16bit_weights(loaded, merged, tmp_path, monkeypatch):
    model, want = loaded
    if merged:
        model = _merge(model, want)
    seen = []

    def convert(model_directory = None, **kwargs):
        _check(model_directory, want, limit = 0.05 if merged else 0)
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


def test_a_torchao_config_quantizes_the_16bit_weights(loaded, tmp_path, monkeypatch):
    model, want = loaded
    model = _merge(model, want)
    staged = []

    def reload(cls, folder, **kwargs):
        _check(folder, want)
        staged.append(folder)
        raise KeyboardInterrupt

    class TorchAoConfig:
        pass

    monkeypatch.setattr(transformers, "TorchAoConfig", TorchAoConfig)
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


@pytest.mark.parametrize("record", [None, "pinned", "deleted", "changed"])
def test_a_copy_without_a_readable_source_is_decoded_from_the_loaded_weights(
    loaded, record, tmp_path
):
    model, want = loaded
    path = os.path.join(model.config._name_or_path, loader_utils.FP8_SOURCE_FILE)
    source = tmp_path / "source"
    if record == "deleted":
        shutil.rmtree(source)
    elif record == "changed":
        file = str(source / "model.safetensors")
        save_file({k: v + 1 for k, v in load_file(file).items()}, file, metadata = {"format": "pt"})
    else:
        os.remove(path)
    if record == "pinned":
        with open(path, "w", encoding = "utf-8") as file:
            json.dump({"model_name": "org/model", "revision": "v1"}, file)
    save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = "merged_16bit")
    _check(str(tmp_path / "out"), want)


def test_each_shared_name_is_decoded_on_the_cpu_in_inference_mode(loaded):
    from unsloth.models.quantized_base_export import dense_state_dict

    model, want = loaded
    model.alias = model.model.layers[0].self_attn.q_proj
    with torch.inference_mode():
        dense = dense_state_dict(model)
    assert set(dense) == set(want) | {"alias.weight"}
    assert type(dense["alias.weight"]) is torch.Tensor
    assert torch.equal(dense["alias.weight"], dense[Q_PROJ])


def test_no_nested_config_keeps_a_dtype_that_is_not_json(loaded):
    from unsloth.models.quantized_base_export import saved_as_dense

    model, _ = loaded
    configs = [model.config, transformers.LlamaConfig(), transformers.LlamaConfig()]
    model.config.vision_config, configs[1].audio_config = configs[1:]
    for config in configs:
        config._pre_quantization_dtype = torch.bfloat16
    with saved_as_dense(model):
        assert not any("_pre_quantization_dtype" in vars(config) for config in configs)
        model.config.to_json_string()
    assert all(config._pre_quantization_dtype == torch.bfloat16 for config in configs)


def _plain_save_patched(monkeypatch):
    from unsloth.models.quantized_base_export import patch_packed_experts_save

    base = transformers.PreTrainedModel
    monkeypatch.setattr(base, "save_pretrained", base.save_pretrained)
    patch_packed_experts_save()


@pytest.mark.parametrize("merged", [True, False])
def test_plain_save_pretrained_works(loaded, merged, tmp_path, monkeypatch):
    model, want = loaded
    _plain_save_patched(monkeypatch)
    if merged:
        model = _merge(model, want)
    model.save_pretrained(str(tmp_path / "out"))
    if transformers.__version__.startswith("4."):  # writes the FP8 weights itself
        with open(tmp_path / "out" / "config.json", encoding = "utf-8") as file:
            assert json.load(file)["quantization_config"]["quant_method"] == "torchao"
        return
    _check(str(tmp_path / "out"), want)
    assert isinstance(model.model.layers[0].self_attn.q_proj.weight, utils.Float8Tensor)


@pytest.mark.skipif(
    transformers.__version__.startswith("4."),
    reason = "transformers 4 writes the FP8 weights itself",
)
@pytest.mark.parametrize("pass_state_dict", [True, False])
def test_plain_save_pretrained_writes_the_model_in_memory(
    loaded, pass_state_dict, tmp_path, monkeypatch
):
    model, want = loaded
    _plain_save_patched(monkeypatch)
    model = _merge(model, want)
    del model._unsloth_peft_unloaded  # merged by PEFT itself
    with torch.no_grad():
        model.model.norm.weight.fill_(3)
    want["model.norm.weight"].fill_(3)
    model.config.note = "edited"
    kwargs = {"state_dict": model.state_dict()} if pass_state_dict else {}
    model.save_pretrained(str(tmp_path / "out"), **kwargs)
    _check(str(tmp_path / "out"), want)
    with open(tmp_path / "out" / "config.json", encoding = "utf-8") as file:
        assert json.load(file)["note"] == "edited"


def test_a_model_quantized_while_loading_keeps_its_format(loaded, tmp_path, monkeypatch):
    """load_in_fp8 writes its own converted copy this way."""
    _plain_save_patched(monkeypatch)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(tmp_path / "source"),
        quantization_config = transformers.TorchAoConfig(loader_utils._get_torchao_fp8_config("row")),
        dtype = torch.bfloat16,
        device_map = {"": "cpu"},
    )
    model.save_pretrained(str(tmp_path / "out"))
    with open(tmp_path / "out" / "config.json", encoding = "utf-8") as file:
        assert json.load(file)["quantization_config"]["quant_method"] == "torchao"


@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("how", ["merged_16bit", "gguf", "torchao", "plain"])
def test_fp8_layers_and_packed_experts_in_one_model(how, merged, tmp_path, monkeypatch):
    if transformers.__version__.startswith("4."):
        pytest.skip(reason = "transformers 4 has no expert stacks to pack")
    from unsloth.models.packed_expert_loader import quantize_moe_experts_if_requested
    from unsloth_zoo.packed_experts import is_packed_expert_param

    _plain_save_patched(monkeypatch)
    monkeypatch.setenv("UNSLOTH_MOE_EXPERTS_QUANTIZE", "fp8_block")
    config = transformers.Qwen3MoeConfig(
        vocab_size = 64, hidden_size = 256, moe_intermediate_size = 256, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 4, head_dim = 64, num_experts = 4, num_experts_per_tok = 2,
    )  # fmt: skip
    torch.manual_seed(0)
    source, out = str(tmp_path / "source"), str(tmp_path / "out")
    transformers.Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(source)
    want = {name: value.float() for name, value in load_file(source + "/model.safetensors").items()}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        loader_utils._offline_quantize_to_fp8(source, "row"),
        dtype = torch.bfloat16,
        device_map = {"": "cpu"},
    )
    assert quantize_moe_experts_if_requested(model, load_in_fp8 = True) == 2
    if merged:
        model = _merge(model, want)
    seen = []

    def stop(folder = None, **kwargs):
        _check(kwargs.get("model_directory", folder), want, limit = 0.05 if merged else 0)
        seen.append(folder)
        raise KeyboardInterrupt

    if how == "merged_16bit":
        save.unsloth_generic_save(model, None, out, save_method = "merged_16bit")
    elif how == "plain":
        model.save_pretrained(out)
    elif how == "gguf":
        monkeypatch.setattr(save, "save_to_gguf", stop)
        monkeypatch.setattr(save, "fix_tokenizer_bos_token", lambda tokenizer: (False, None))
        monkeypatch.setattr(
            save, "_preflight_gguf_disk", lambda **kwargs: (kwargs["save_directory"], True)
        )
        with pytest.raises(KeyboardInterrupt):
            save.unsloth_save_pretrained_gguf(model, out, Tokenizer(), quantization_method = "q8_0")
    else:
        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", stop)
        monkeypatch.setattr(save, "_offload_model_for_quantize_subprocess", lambda model: None)
        monkeypatch.setattr(
            save, "_restore_model_after_quantize_subprocess", lambda model, restore: None
        )
        with pytest.raises(KeyboardInterrupt):
            save.unsloth_save_pretrained_torchao(
                model,
                out,
                Tokenizer(),
                torchao_config = transformers.TorchAoConfig(
                    loader_utils._get_torchao_fp8_config("row")
                ),
            )
    if how in ("merged_16bit", "plain"):
        _check(out, want, limit = 0.05 if merged or how == "plain" else 0)
    else:
        assert seen
    experts = model.model.layers[0].mlp.experts
    assert all(is_packed_expert_param(p) for p in experts.parameters())
    assert isinstance(model.model.layers[0].self_attn.q_proj.weight, utils.Float8Tensor)
