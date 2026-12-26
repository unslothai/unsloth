# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`unsloth_save_model(save_method="merged_16bit")` on a bitsandbytes 4-bit LoRA model must write the
16-bit merged weights it builds, not the live 4-bit `state_dict()`: `save_pretrained` replaces a
caller-supplied `state_dict` whenever the model carries an `hf_quantizer`. Runs on CPU."""

import glob
import json
import os

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")
pytest.importorskip("unsloth", reason = "unsloth is not importable on this runner")
try:
    import unsloth.save as S
except ImportError as error:  # pragma: no cover
    pytest.skip(f"unsloth.save is not importable: {error}", allow_module_level = True)

from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _cpu_dequantize(
    W,
    quant_state,
    dtype = None,
    **kwargs,
):
    # The fused dequant kernel is CUDA only; bitsandbytes' own dequant is the same math on CPU.
    return bnb.functional.dequantize_4bit(W, quant_state).to(dtype or quant_state.dtype)


@pytest.fixture
def nf4_lora(tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 256,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    base = tmp_path / "base"
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
    quant = BitsAndBytesConfig(
        load_in_4bit = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = torch.bfloat16,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base, quantization_config = quant, device_map = "cpu", dtype = torch.bfloat16
        )
    except Exception as error:
        pytest.skip(f"bitsandbytes 4-bit does not load on CPU here: {error}")
    model = get_peft_model(
        model,
        LoraConfig(task_type = "CAUSAL_LM", r = 8, lora_alpha = 16, target_modules = TARGETS),
    )
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std = 0.05)
    monkeypatch.setattr(S, "fast_dequantize", _cpu_dequantize)
    return model


def _saved(directory):
    tensors = {}
    for file in glob.glob(os.path.join(directory, "*.safetensors")):
        with safe_open(file, "pt") as handle:
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
    return tensors


def test_legacy_merged_16bit_writes_merged_16bit_weights(nf4_lora, tmp_path):
    model = nf4_lora
    quantizer = model.base_model.model.hf_quantizer
    ids = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        reference = model(ids).logits.float()

    out = tmp_path / "merged"
    # None: also with two CPU cores or fewer, where the default writes pytorch_model.bin under transformers 4.
    S.unsloth_save_model(model, None, str(out), save_method = "merged_16bit", safe_serialization = None)

    tensors = _saved(out)
    packed = [
        k for k in tensors if "absmax" in k or "quant" in k or "base_layer" in k or "lora_" in k
    ]
    assert not packed, f"4-bit / adapter tensors written by a 16-bit merge: {packed[:4]}"
    weight = tensors["model.layers.0.self_attn.q_proj.weight"]
    assert weight.dtype == torch.bfloat16 and tuple(weight.shape) == (128, 128)
    with open(out / "config.json") as handle:
        assert "quantization_config" not in json.load(handle)

    # The quantizer is restored on the live model.
    assert model.base_model.model.hf_quantizer is quantizer

    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype = torch.bfloat16)
    with torch.no_grad():
        logits = reloaded(ids).logits.float()
    p, q = reference.log_softmax(-1), logits.log_softmax(-1)
    kld = (p.exp() * (p - q)).sum(-1).mean().item()
    assert kld < 1e-3, kld
    assert (reference.argmax(-1) == logits.argmax(-1)).float().mean().item() > 0.9


@pytest.mark.parametrize("short_disk", [False, True])
def test_cache_purge_only_when_the_destination_is_short(
    nf4_lora, tmp_path, monkeypatch, short_disk
):
    purged = []
    monkeypatch.setattr(S, "IS_COLAB_ENVIRONMENT", True)
    monkeypatch.setattr(S, "_free_cached_model", lambda model: purged.append(model))
    if short_disk:
        monkeypatch.setattr(S, "free_bytes", lambda path: 1)
    S.unsloth_save_model(nf4_lora, None, str(tmp_path / "merged"), save_method = "merged_16bit")
    assert bool(purged) is short_disk


def test_merge_needs_cache_purge(monkeypatch):
    monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10)
    monkeypatch.setattr(S, "free_bytes", lambda path: 20)
    assert S._merge_needs_cache_purge(object(), ".") is False
    monkeypatch.setattr(S, "free_bytes", lambda path: 19)
    assert S._merge_needs_cache_purge(object(), ".") is True
    # Unmeasurable keeps the purge.
    monkeypatch.setattr(S, "free_bytes", lambda path: None)
    assert S._merge_needs_cache_purge(object(), ".") is True
    monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 0)
    monkeypatch.setattr(S, "free_bytes", lambda path: 20)
    assert S._merge_needs_cache_purge(object(), ".") is True
    # A roomy destination does not hide a short spill disk.
    monkeypatch.setattr(S, "model_16bit_bytes", lambda model: 10)
    monkeypatch.setattr(S, "free_bytes", lambda path: 100 if path == "dest" else 19)
    assert S._merge_needs_cache_purge(object(), "dest", "spill") is True
    monkeypatch.setattr(S, "free_bytes", lambda path: 100)
    assert S._merge_needs_cache_purge(object(), "dest", "spill") is False


@pytest.mark.parametrize("shared", [True, False])
def test_a_merge_leaves_the_files_of_other_runs_alone(nf4_lora, tmp_path, monkeypatch, shared):
    scratch = tmp_path / "scratch"
    if shared:
        scratch.mkdir()
        (scratch / "model.layers.0.self_attn.q_proj.weight.pt").write_bytes(b"another run")
    made_in = []
    make = S.tempfile.TemporaryDirectory

    def record(*args, **kwargs):
        made_in.append(kwargs.get("dir"))
        return make(*args, **kwargs)

    monkeypatch.setattr(S.tempfile, "TemporaryDirectory", record)
    S.unsloth_save_model(
        nf4_lora,
        None,
        str(tmp_path / "merged"),
        save_method = "merged_16bit",
        temporary_location = str(scratch),
    )
    assert str(scratch) in made_in
    left = sorted(p.name for p in tmp_path.iterdir() if p.name != "base")
    if shared:
        assert [p.name for p in scratch.iterdir()] == ["model.layers.0.self_attn.q_proj.weight.pt"]
        assert left == ["merged", "scratch"]
    else:
        assert left == ["merged"]
