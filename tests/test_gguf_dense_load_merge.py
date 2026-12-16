# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""A GGUF loaded dense (gguf_packed = False) has its 16-bit weights only in memory: the folder or repo it came from
holds no safetensors. A merged_16bit export must merge onto those weights, as it does for a packed load, instead of
looking for a 16-bit checkpoint that does not exist."""

import copy

import pytest
import torch

from unsloth.models import gguf_packed as gp
from tests.test_gguf_packed_lora import _new_gguf_path, _write_llama_gguf

peft = pytest.importorskip("peft")


def _dense_lora(tmp_path, record = True):
    from transformers import AutoModelForCausalLM

    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    model = AutoModelForCausalLM.from_pretrained(
        tmp_path, gguf_file = "tiny.gguf", dtype = torch.float32
    )
    if record:
        # What the GGUF loader wrapper records on every load (here gguf_packed is False).
        gp._remember_gguf_load(model, "tiny.gguf")
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "down_proj"])
    model = peft.get_peft_model(model, config)
    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.05)
    return model


def _expected(model):
    reference = copy.deepcopy(model)
    if reference.base_model.model.model.layers[0].self_attn.q_proj.merged:
        reference.unmerge_adapter()
    return {k: v.detach().clone() for k, v in reference.merge_and_unload().state_dict().items()}


def _merged_export(model, tmp_path, monkeypatch):
    from safetensors.torch import load_file
    from unsloth_zoo.saving_utils import merge_and_overwrite_lora

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    out = tmp_path / "merged"
    with gp.gguf_dense_base_for_merge(model, out, dtype = torch.float32) as resolver:
        assert resolver is not None, "a dense GGUF load gave the merge no base to read"
        merge_and_overwrite_lora(
            resolver, model = model, save_directory = str(out), output_dtype = torch.float32
        )
    tensors = {}
    for f in out.glob("*.safetensors"):
        tensors.update(load_file(f))
    return tensors


def test_dense_gguf_load_is_recognised(tmp_path):
    model = _dense_lora(tmp_path)
    assert not gp.is_gguf_packed_model(model)
    assert gp.is_gguf_dense_load(model)


@pytest.mark.parametrize("merge_adapter", [False, True])
def test_dense_gguf_load_merges_onto_its_loaded_weights(tmp_path, monkeypatch, merge_adapter):
    model = _dense_lora(tmp_path)
    if merge_adapter:
        # Base + delta in place under the wrapper: the export must still add the delta exactly once.
        model.merge_adapter()
    expected = _expected(model)
    tensors = _merged_export(model, tmp_path, monkeypatch)
    for name in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight"):
        delta = (
            (
                expected[name]
                - model.get_base_model().state_dict()[
                    name.replace("q_proj.", "q_proj.base_layer.").replace(
                        "down_proj.", "down_proj.base_layer."
                    )
                ]
            )
            .abs()
            .max()
        )
        if not merge_adapter:
            assert (
                delta > 1e-3
            ), name  # the adapter moves this weight, so a dropped delta would show
        torch.testing.assert_close(
            tensors[name],
            expected[name],
            rtol = 0,
            atol = 1e-5,
            msg = lambda m, name = name: f"{name}: {m}",
        )
    # The live model is left as it was.
    assert model.base_model.model.model.layers[0].self_attn.q_proj.merged == merge_adapter


def test_models_not_loaded_from_a_gguf_keep_the_checkpoint_merge(tmp_path):
    model = _dense_lora(tmp_path, record = False)
    with gp.gguf_dense_base_for_merge(model, tmp_path / "merged") as resolver:
        assert resolver is None


@pytest.mark.parametrize("init", ["pissa", "olora"])
def test_residual_init_on_a_dense_gguf_load_exports_the_trained_weights(
    tmp_path, monkeypatch, init
):
    # PiSSA / OLoRA rewrote the live base to W - D0. The merge reads that live base, so it must add the plain
    # adapter delta, not the delta relative to the original checkpoint (which would subtract D0 twice).
    from transformers import AutoModelForCausalLM
    from safetensors.torch import load_file
    from unsloth.models._utils import snapshot_residual_lora_init
    from unsloth.save import unsloth_generic_save

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    model = AutoModelForCausalLM.from_pretrained(
        tmp_path, gguf_file = "tiny.gguf", dtype = torch.float32
    )
    gp._remember_gguf_load(model, "tiny.gguf")
    config = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "down_proj"], init_lora_weights = init
    )
    model = peft.get_peft_model(model, config)
    snapshot_residual_lora_init(model, init)
    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.add_(torch.randn_like(param) * 0.05)
    expected = _expected(model)
    out = tmp_path / "merged"
    unsloth_generic_save(model, None, str(out), save_method = "merged_16bit", dtype = torch.float32)
    tensors = {}
    for f in out.glob("*.safetensors"):
        tensors.update(load_file(f))
    for name in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight"):
        torch.testing.assert_close(tensors[name], expected[name], rtol = 0, atol = 1e-4)


@pytest.mark.parametrize("record", [True, False])
def test_dense_gguf_load_is_not_a_reusable_gguf_export_checkpoint(tmp_path, record):
    # The non-PEFT save_pretrained_gguf path converts the loaded folder when it can reuse it. A dense GGUF load's
    # folder holds only the .gguf, so the export must write the in-memory weights (and size that write) instead.
    from transformers import AutoModelForCausalLM
    from unsloth import save as unsloth_save

    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    model = AutoModelForCausalLM.from_pretrained(
        tmp_path, gguf_file = "tiny.gguf", dtype = torch.float32
    )
    assert not list(tmp_path.glob("*.safetensors"))
    if record:
        gp._remember_gguf_load(model, "tiny.gguf")
        assert gp.is_gguf_dense_load(model)
    # Control: without the GGUF load record the local folder is still treated as the loaded checkpoint.
    assert unsloth_save._gguf_reuses_loaded_checkpoint(model) is (not record)
    assert unsloth_save._gguf_writes_16bit_checkpoint(model) is record


def test_non_peft_gguf_export_of_a_dense_gguf_load_writes_its_weights(tmp_path, monkeypatch):
    # transformers keeps its GGUF quantizer on a dense load and refuses save_pretrained; the converter must instead
    # get the loaded weights with a config free of the GGUF quantization_config, and the live model stays as it was.
    import json
    import os

    from safetensors.torch import load_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    from unsloth import save as unsloth_save

    _new_gguf_path()
    source = tmp_path / "source"
    source.mkdir()
    _write_llama_gguf(source / "tiny.gguf")
    model = AutoModelForCausalLM.from_pretrained(
        source, gguf_file = "tiny.gguf", dtype = torch.bfloat16
    )
    gp._remember_gguf_load(model, "tiny.gguf")
    quantizer = getattr(model, "hf_quantizer", None)
    vocab = {f"t{i}": i for i in range(model.config.vocab_size)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "t0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = backend, bos_token = "t1", eos_token = "t2", unk_token = "t0"
    )

    class Converted(Exception):
        pass

    seen = {}

    def fake_save_to_gguf(**kwargs):
        seen["dir"] = kwargs["model_directory"]
        seen["config"] = json.load(open(os.path.join(seen["dir"], "config.json")))
        seen["weights"] = load_file(os.path.join(seen["dir"], "model.safetensors"))
        raise Converted()

    monkeypatch.setattr(unsloth_save, "save_to_gguf", fake_save_to_gguf)
    with pytest.raises(RuntimeError, match = "Converted"):
        unsloth_save.unsloth_save_pretrained_gguf(
            model, str(tmp_path / "out"), tokenizer = tokenizer, quantization_method = "f16"
        )
    assert os.path.realpath(seen["dir"]) == os.path.realpath(tmp_path / "out")
    assert "quantization_config" not in seen["config"]
    live = model.state_dict()
    for name in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight"):
        assert torch.equal(seen["weights"][name], live[name])
    assert getattr(model, "hf_quantizer", None) is quantizer
