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

TINY = dict(
    vocab_size = 32,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    max_position_embeddings = 32,
)


def _model(kind):
    torch.manual_seed(0)
    if kind == "bert":
        return transformers.BertModel(transformers.BertConfig(**TINY))
    config = transformers.LlamaConfig(**TINY, num_key_value_heads = 2)
    if kind == "llama":
        return transformers.LlamaModel(config)
    return transformers.LlamaForCausalLM(config)


@pytest.mark.parametrize(
    "kind, targets",
    [
        ("bert", ["query", "value"]),
        ("llama", ["q_proj", "v_proj"]),
        ("llama_causal", ["q_proj", "v_proj"]),
    ],
)
def test_auto_model_applies_the_lora_of_its_folder(tmp_path, kind, targets):
    base, folder = tmp_path / "base", tmp_path / "lora"
    _model(kind).save_pretrained(base)
    auto = transformers.AutoModelForCausalLM if kind == "llama_causal" else transformers.AutoModel
    config = peft.LoraConfig(r = 2, target_modules = targets, init_lora_weights = False)
    trained = peft.get_peft_model(auto.from_pretrained(base), config).eval()
    trained.save_pretrained(folder)
    ids = torch.arange(1, 9)[None]

    loaded = auto.from_pretrained(folder).eval()

    with torch.no_grad():
        wanted, given = trained(input_ids = ids)[0], loaded(input_ids = ids)[0]
        plain = auto.from_pretrained(base).eval()(input_ids = ids)[0]
    assert not torch.allclose(wanted, plain, atol = 1e-3)
    torch.testing.assert_close(given, wanted)


@pytest.mark.skipif(
    not Version("5.0") <= Version(transformers.__version__) < Version("5.6"),
    reason = "only these versions get the added name",
)
def test_a_save_after_deleting_the_lora_does_not_add_the_prefix(tmp_path):
    base, folder, again = tmp_path / "base", tmp_path / "lora", tmp_path / "again"
    _model("llama").save_pretrained(base)
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], init_lora_weights = False)
    peft.get_peft_model(transformers.AutoModel.from_pretrained(base), config).save_pretrained(
        folder
    )

    model = transformers.AutoModel.from_pretrained(folder)
    try:
        model = pickle.loads(pickle.dumps(model))
    except AttributeError as error:
        if "_create_func_module" not in str(error):
            raise
        pytest.skip("with `kernels` installed, this transformers' models do not pickle")
    model.delete_adapter("default")
    model.save_pretrained(again)

    assert load_file(again / "model.safetensors").keys() == model.state_dict().keys()
