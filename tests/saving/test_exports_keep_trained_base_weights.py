# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
save = pytest.importorskip("unsloth.save", exc_type = ImportError)
zoo_saving = pytest.importorskip("unsloth_zoo.saving_utils", exc_type = ImportError)

from unsloth import _loaded_weights as files  # noqa: E402

TEXT = dict(
    vocab_size = 96,
    hidden_size = 32,
    intermediate_size = 48,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    max_position_embeddings = 64,
)


@pytest.fixture(autouse = True)
def _no_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "NoGPU")
    monkeypatch.setattr(zoo_saving, "_active_merge_device", lambda: "cpu")


def _loaded(folder, family = "llama"):
    torch.manual_seed(0)
    if family == "llama":
        config = transformers.LlamaConfig(**TEXT, pad_token_id = 0, tie_word_embeddings = False)
        auto = transformers.AutoModelForCausalLM
    elif family == "mixtral":
        config = transformers.MixtralConfig(**TEXT, num_local_experts = 4, num_experts_per_tok = 2)
        auto = transformers.AutoModelForCausalLM
    else:
        vision = dict(hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2)
        vision.update(num_attention_heads = 2, image_size = 28, patch_size = 14, projection_dim = 16)
        config = transformers.LlavaConfig(
            text_config = transformers.LlamaConfig(**TEXT),
            vision_config = transformers.CLIPVisionConfig(**vision),
            image_token_index = 60,
        )
        auto = transformers.AutoModelForImageTextToText
    auto.from_config(config).to(torch.bfloat16).save_pretrained(folder)
    model = auto.from_pretrained(folder, dtype = torch.bfloat16)
    model.config._name_or_path = str(folder)
    return model


def _train(model, name):
    model.requires_grad_(False)
    found = [p for n, p in model.named_parameters() if n.endswith(name)]
    assert found
    with torch.no_grad():
        for parameter in found:
            parameter.requires_grad_(True).add_(torch.randn_like(parameter) * 0.3)


@pytest.mark.parametrize("family", ["llama", "llava", "mixtral"])
def test_gguf_converts_the_loaded_files_only_while_nothing_was_trained(tmp_path, family):
    model = _loaded(tmp_path, family)
    assert all(p.requires_grad for p in model.parameters())
    assert save._gguf_reused_checkpoint_dir(model) == str(tmp_path)
    with torch.no_grad():
        next(p for n, p in model.named_parameters() if n.endswith("norm.weight")).mul_(1.5)
    assert save._gguf_reused_checkpoint_dir(model) is None


@pytest.mark.parametrize(
    "name", ["lm_head.weight", "embed_tokens.weight", "layers.1.mlp.up_proj.weight"]
)
def test_one_trained_weight_is_found(tmp_path, name):
    model = _loaded(tmp_path)
    _train(model, name)
    assert save._gguf_reused_checkpoint_dir(model) is None
    # Frozen again: nothing of it trains, so the files are not compared.
    model.requires_grad_(False)
    assert save._gguf_reused_checkpoint_dir(model) == str(tmp_path)


def test_a_cleared_padding_row_is_no_training(tmp_path):
    model = _loaded(tmp_path)
    table = model.get_input_embeddings().weight
    with torch.no_grad():
        table[0] = 0
    assert not files.trained_since_load(model, str(tmp_path))
    with torch.no_grad():
        table[5, 3] += 1
    assert files.trained_since_load(model, str(tmp_path))


def test_a_large_matrix_is_sampled(tmp_path):
    model = torch.nn.Module()
    model.config = transformers.LlamaConfig(**TEXT)
    model.big = torch.nn.Parameter(torch.randn(3000, 1000))
    save_file({"big": model.big.detach().clone()}, tmp_path / "model.safetensors")
    assert not files.trained_since_load(model, str(tmp_path))
    with torch.no_grad():
        model.big.add_(1e-3)
    assert files.trained_since_load(model, str(tmp_path))


def test_experts_are_sampled_and_not_read_whole():
    expert, experts = (768, 2048), 18432
    rows = files._rows_to_compare(expert, False, experts)
    assert 0 < sum(stop - start for start, stop in rows) <= expert[0] // 16
    assert files._rows_to_compare(expert, False) == [(0, 768)]


def test_a_checkpoint_without_the_model_prefix_is_found(tmp_path):
    model = _loaded(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = {n.removeprefix("model."): w for n, w in load_file(path).items()}
    save_file(tensors, path, metadata = {"format": "pt"})
    assert not files.trained_since_load(model, str(tmp_path))
    with torch.no_grad():
        model.model.norm.weight.mul_(1.5)
    assert files.trained_since_load(model, str(tmp_path))


def test_shards_that_only_the_index_names_are_read(tmp_path):
    model = _loaded(tmp_path)
    shard = "weights-1.safetensors"
    os.rename(tmp_path / "model.safetensors", tmp_path / shard)
    index = {"weight_map": dict.fromkeys(load_file(tmp_path / shard), shard)}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    assert not files.trained_since_load(model, str(tmp_path))
    with torch.no_grad():
        model.model.norm.weight.mul_(1.5)
    assert files.trained_since_load(model, str(tmp_path))


def test_only_the_sampled_rows_are_read_from_disk(tmp_path):
    save_file({"big": torch.zeros(3000, 1000)}, tmp_path / "model.safetensors")
    saved = files._SavedWeights(str(tmp_path), ["model.safetensors"])
    (handle,), read = saved.files, []
    saved.of["big"].file = type(
        "File",
        (),
        {
            "seek": handle.seek,
            "readinto": lambda _, raw: read.append(len(raw)) or handle.readinto(raw),
        },
    )()
    assert not files._differs(torch.zeros(3000, 1000), "big", saved, False, 1)
    saved.close()
    assert 0 < sum(read) < 3000 * 1000 * 4 // 5


def test_a_bin_checkpoint_and_a_scalar_are_compared(tmp_path):
    model = torch.nn.Module()
    model.config = transformers.LlamaConfig(**TEXT)
    model.gate = torch.nn.Parameter(torch.tensor(0.5))
    model.weight = torch.nn.Parameter(torch.randn(4, 3))
    torch.save(dict(model.state_dict()), tmp_path / "pytorch_model.bin")
    assert not files.trained_since_load(model, str(tmp_path))
    save_file({n: w.clone() for n, w in model.state_dict().items()}, tmp_path / "model.safetensors")
    assert not files.trained_since_load(model, str(tmp_path))
    with torch.no_grad():
        model.gate.add_(1)
    assert files.trained_since_load(model, str(tmp_path))
    os.remove(tmp_path / "model.safetensors")
    assert files.trained_since_load(model, str(tmp_path))


def _export(model, folder):
    save.unsloth_generic_save(model, None, str(folder), save_method = "merged_16bit")
    tensors = {}
    for file in os.listdir(folder):
        if file.endswith(".safetensors"):
            tensors.update(load_file(os.path.join(folder, file)))
    return tensors


@pytest.mark.parametrize(
    "family, trained",
    [
        ("llama", "norm.weight"),
        ("llama", "mlp.up_proj.weight"),
        ("llama", "q_proj.base_layer.weight"),
        ("llava", "layer_norm1.bias"),
        ("llava", "linear_1.weight"),
        ("mixtral", "experts.down_proj"),
    ],
)
def test_a_merge_keeps_what_was_trained_beside_the_lora(tmp_path, family, trained):
    model = _loaded(tmp_path / "base", family)
    if trained == "experts.down_proj" and not any(
        n.endswith(trained) for n, _ in model.named_parameters()
    ):
        pytest.skip("this Transformers has no stacked experts")
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj", "v_proj"], init_lora_weights = False)
    model = peft.get_peft_model(model, config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(trained):
                parameter.requires_grad_(True).add_(torch.randn_like(parameter) * 0.3)
    merged = copy.deepcopy(model).merge_and_unload()
    merged.save_pretrained(tmp_path / "want")
    want = load_file(tmp_path / "want" / "model.safetensors")
    got = _export(model, tmp_path / "out")
    assert got.keys() == want.keys()
    for name, weight in want.items():
        torch.testing.assert_close(
            got[name].float(), weight.float(), rtol = 2**-6, atol = 3e-3, msg = name
        )


@pytest.mark.parametrize("trained", ["lm_head.weight", "norm.weight"])
def test_an_fp8_base_keeps_what_was_trained_without_a_lora(tmp_path, trained):
    from test_quantized_base_16bit_export import _model_on_checkpoint

    model, decoded = _model_on_checkpoint(str(tmp_path / "base"), "fp8")
    _train(model, trained)
    want = {**decoded, **{n: p for n, p in model.named_parameters() if p.requires_grad}}
    got = _export(model, tmp_path / "out")
    assert got.keys() == want.keys()
    assert all(torch.equal(got[name], weight) for name, weight in want.items())
