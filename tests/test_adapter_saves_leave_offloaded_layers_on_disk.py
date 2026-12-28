# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
block_swap = pytest.importorskip("unsloth_zoo.block_swap")

from safetensors.torch import load_file

import unsloth.kernels.int4_packed as int4_kernels
from unsloth.models import compressed_tensors_int4 as int4
from unsloth.models._utils import (
    lora_saved_relative_to_original_base,
    save_lora_adapter,
    snapshot_residual_lora_init,
)


def _model(init = True, prepare = lambda base: None):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    base = transformers.LlamaForCausalLM(config)
    prepare(base)
    model = peft.get_peft_model(
        base,
        peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = init),
    )
    snapshot_residual_lora_init(model, init)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_()
    return model


def _save_plain(model, folder, **kwargs):
    model.save_pretrained(folder, **kwargs)


def _save_lora(model, folder, **kwargs):
    save_lora_adapter(model, folder, **kwargs)


def _save_converted(model, folder, **kwargs):
    with lora_saved_relative_to_original_base(model) as converted:
        assert converted
        model.save_pretrained(folder, **kwargs)


@pytest.mark.parametrize("save, init", [(_save_lora, True), (_save_converted, "pissa")])
def test_the_save_asks_for_a_state_dict_without_the_offloaded_layers(
    tmp_path, monkeypatch, save, init
):
    monkeypatch.delattr(block_swap, "adapter_state_dict", raising = False)  # an older unsloth_zoo
    model = _model(init)
    save(model, str(tmp_path / "whole"))
    asked = []

    def adapter_state_dict(model):
        asked.append(model)
        return {k: v if "lora_" in k else v[:0] for k, v in model.state_dict().items()}

    monkeypatch.setattr(block_swap, "adapter_state_dict", adapter_state_dict, raising = False)
    save(model, str(tmp_path / "light"))
    assert asked == [model]
    whole, light = (
        load_file(tmp_path / name / "adapter_model.safetensors") for name in ("whole", "light")
    )
    assert whole.keys() == light.keys() and len(whole) == 8
    assert all(torch.equal(whole[k], light[k]) for k in whole)


@pytest.mark.parametrize(
    "save, init", [(_save_plain, True), (_save_lora, True), (_save_converted, "pissa")]
)
def test_a_packed_output_layer_that_peft_keeps_is_saved_in_the_checkpoint_layout(
    tmp_path, monkeypatch, save, init
):
    unpacked = []

    def repack(words, state):
        words.data += 1
        state.layout = "repacked"
        return True

    def unpack(words, state):
        unpacked.append(words)
        return words - 1

    monkeypatch.setattr(int4_kernels, "int4_repack_", repack)
    monkeypatch.setattr(int4_kernels, "int4_unpack", unpack)
    monkeypatch.setattr(int4_kernels, "int4_fast_self_check", lambda *args: None)
    monkeypatch.setattr(
        int4.Int4PackedLinear,
        "quant_state",
        property(lambda self: types.SimpleNamespace(layout = None)),
    )
    int4.patch_peft_merge_for_int4_packed_linears()
    words = torch.arange(64 * 4, dtype = torch.int32).reshape(64, 4)

    def pack(base):
        for parent, name in ((base, "lm_head"), (base.model.layers[0].mlp, "down_proj")):
            old = getattr(parent, name)
            new = int4.Int4PackedLinear.__new__(int4.Int4PackedLinear)
            torch.nn.Module.__init__(new)
            new.in_features, new.out_features = old.in_features, old.out_features
            new.register_parameter("bias", None)
            new.weight_packed = torch.nn.Parameter(words.clone(), requires_grad = False)
            setattr(parent, name, new)
        assert int4.finalize_int4_packed_linears(base) == 2

    model = _model(init, pack)
    save(model, str(tmp_path), save_embedding_layers = True)
    saved = load_file(tmp_path / "adapter_model.safetensors")
    kept = [value for key, value in saved.items() if key.endswith("weight_packed")]
    assert len(kept) == 1 and torch.equal(kept[0], words)
    assert {id(w) for w in unpacked} == {id(model.get_output_embeddings().weight_packed)}
