# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Packed GGUF MoE: a merged export after merge_adapter() on expert LoRA (target_parameters) adds the delta once."""

import numpy as np
import pytest
import torch

from unsloth.models import gguf_packed as gp

_C = dict(hidden = 64, layers = 1, heads = 2, kv = 1, head_dim = 32, experts = 4, used = 2, expert_ffn = 64)
_VOCAB = 128


def _hf_model():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size = _VOCAB,
        hidden_size = _C["hidden"],
        intermediate_size = 128,
        moe_intermediate_size = _C["expert_ffn"],
        num_hidden_layers = _C["layers"],
        num_attention_heads = _C["heads"],
        num_key_value_heads = _C["kv"],
        head_dim = _C["head_dim"],
        num_experts = _C["experts"],
        num_experts_per_tok = _C["used"],
        norm_topk_prob = True,
        rms_norm_eps = 1e-6,
        rope_theta = 1e6,
        max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    return model


def _write_gguf(model, path):
    gguf = pytest.importorskip("gguf")
    c, arch = _C, "qwen3moe"
    q8 = gguf.GGMLQuantizationType.Q8_0

    def quantized(name, array):
        blocks = gguf.quants.quantize(np.ascontiguousarray(array, dtype = np.float32), q8)
        writer.add_tensor(name, blocks, raw_dtype = q8)

    writer = gguf.GGUFWriter(str(path), arch)
    for key, value in {
        "context_length": 64,
        "embedding_length": c["hidden"],
        "block_count": c["layers"],
        "feed_forward_length": 128,
        "attention.head_count": c["heads"],
        "attention.head_count_kv": c["kv"],
        "attention.key_length": c["head_dim"],
        "attention.value_length": c["head_dim"],
        "expert_count": c["experts"],
        "expert_used_count": c["used"],
        "expert_feed_forward_length": c["expert_ffn"],
    }.items():
        writer.add_uint32(f"{arch}.{key}", value)
    writer.add_float32(f"{arch}.rope.freq_base", 1e6)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(_VOCAB)])
    state = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    writer.add_tensor("token_embd.weight", state["model.embed_tokens.weight"])
    writer.add_tensor("output.weight", state["lm_head.weight"])
    writer.add_tensor("output_norm.weight", state["model.norm.weight"])
    leaves = {
        "attn_q": "self_attn.q_proj.weight",
        "attn_k": "self_attn.k_proj.weight",
        "attn_v": "self_attn.v_proj.weight",
        "attn_output": "self_attn.o_proj.weight",
        "attn_q_norm": "self_attn.q_norm.weight",
        "attn_k_norm": "self_attn.k_norm.weight",
        "attn_norm": "input_layernorm.weight",
        "ffn_norm": "post_attention_layernorm.weight",
        "ffn_gate_inp": "mlp.gate.weight",
    }
    for layer in range(c["layers"]):
        p = f"model.layers.{layer}."
        for leaf, name in leaves.items():
            writer.add_tensor(f"blk.{layer}.{leaf}.weight", np.ascontiguousarray(state[p + name]))
        gate_up = state[p + "mlp.experts.gate_up_proj"]
        quantized(f"blk.{layer}.ffn_gate_exps.weight", gate_up[:, : c["expert_ffn"]])
        quantized(f"blk.{layer}.ffn_up_exps.weight", gate_up[:, c["expert_ffn"] :])
        quantized(f"blk.{layer}.ffn_down_exps.weight", state[p + "mlp.experts.down_proj"])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _load_packed(tmp_path):
    from transformers import AutoModelForCausalLM

    _write_gguf(_hf_model(), tmp_path / "tiny-moe.gguf")
    with gp.gguf_packed_load(str(tmp_path / "tiny-moe.gguf")):
        model = AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "tiny-moe.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    model.config._name_or_path = str(tmp_path / "tiny-moe.gguf")
    return model


_EXPERTS = "model.layers.0.mlp.experts"


@pytest.mark.parametrize("targets", (["gate_up_proj"], ["gate_up_proj", "down_proj"]))
def test_merge_adapter_then_merged_export_adds_the_expert_delta_once(
    tmp_path, monkeypatch, targets
):
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    pytest.importorskip("transformers.models.qwen3_moe")
    peft = pytest.importorskip("peft")
    from safetensors.torch import load_file

    from unsloth.save import unsloth_generic_save

    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "")
    model = _load_packed(tmp_path)
    experts = model.get_submodule(_EXPERTS)
    assert all(
        getattr(getattr(experts, n), "packed_format", None) == "gguf"
        for n in ("gate_up_proj", "down_proj")
    )
    bases = {
        n: getattr(experts, n).dequantize(dtype = torch.float32)
        for n in ("gate_up_proj", "down_proj")
    }
    lora = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = [],
            target_parameters = [f"experts.{n}" for n in targets],
        ),
    )
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in lora.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.1)
    # The reference merge: the adapter delta on the dequantized base, once (what merge_adapter() holds in memory).
    lora.merge_adapter()
    live = lora.get_base_model().get_submodule(_EXPERTS)
    while hasattr(live, "base_layer"):
        live = live.base_layer
    want = {
        n: getattr(live, n).detach().float().clone() if n in targets else bases[n] for n in bases
    }
    for n in targets:
        assert not torch.allclose(
            want[n], bases[n], atol = 1e-4
        ), n  # the merge really wrote the delta in
    assert gp.is_gguf_packed_model(lora)
    out = tmp_path / "out"
    unsloth_generic_save(lora, None, str(out), save_method = "merged_16bit", dtype = torch.float32)
    saved = {}
    for file in out.glob("*.safetensors"):
        saved.update(load_file(str(file)))
    for n in ("gate_up_proj", "down_proj"):
        key = f"{_EXPERTS}.{n}"
        if key not in saved:
            # Per-expert layout: rebuild the stacked view the model holds.
            pytest.fail(f"{key} not in export: {sorted(k for k in saved if 'experts' in k)[:8]}")
        got = saved[key].float()
        err = (got - want[n]).abs().max().item()
        delta = (want[n] - bases[n]).abs().max().item()
        print(f"{n}: max|export - (base + delta)| = {err:.6f}, max|delta| = {delta:.6f}")
        torch.testing.assert_close(got, want[n], atol = 1e-4, rtol = 1e-4)
    lora.unmerge_adapter()
    assert getattr(live.gate_up_proj, "packed_format", None) == "gguf"
