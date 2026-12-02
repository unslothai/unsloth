# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Qwen3-MoE (`qwen3moe`) GGUFs take their expert width from the file. transformers' legacy GGUF config reader drops
`qwen3moe.expert_feed_forward_length`, so every file got Qwen3MoeConfig's default 768: right for Qwen3-30B-A3B and
Qwen3-Coder-30B-A3B, a size mismatch for Qwen3-235B-A22B (1536), Qwen3-Coder-480B (2560) or any other width.
CPU, a tiny GGUF written from a random transformers model."""

import numpy as np
import pytest
import torch

from unsloth.models import gguf_packed as gp

_C = dict(hidden = 256, layers = 2, heads = 2, kv = 1, head_dim = 128, experts = 4, used = 2, expert_ffn = 256)
_VOCAB = 512


def _hf_model():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size = _VOCAB,
        hidden_size = _C["hidden"],
        intermediate_size = 512,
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
        max_position_embeddings = 256,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    return model


def _write_gguf(model, path):
    gguf = pytest.importorskip("gguf")
    c, arch = _C, "qwen3moe"
    writer = gguf.GGUFWriter(str(path), arch)
    for key, value in {
        "context_length": 256,
        "embedding_length": c["hidden"],
        "block_count": c["layers"],
        "feed_forward_length": 512,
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
        "ffn_down_exps": "mlp.experts.down_proj",
    }
    for layer in range(c["layers"]):
        p = f"model.layers.{layer}."
        for leaf, name in leaves.items():
            writer.add_tensor(f"blk.{layer}.{leaf}.weight", np.ascontiguousarray(state[p + name]))
        gate_up = state[p + "mlp.experts.gate_up_proj"]
        writer.add_tensor(
            f"blk.{layer}.ffn_gate_exps.weight", np.ascontiguousarray(gate_up[:, : c["expert_ffn"]])
        )
        writer.add_tensor(
            f"blk.{layer}.ffn_up_exps.weight", np.ascontiguousarray(gate_up[:, c["expert_ffn"] :])
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_expert_width_comes_from_the_gguf(tmp_path):
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    pytest.importorskip("transformers.models.qwen3_moe")
    from transformers import AutoModelForCausalLM

    reference = _hf_model()
    _write_gguf(reference, tmp_path / "tiny-qwen3moe.gguf")
    with gp.gguf_packed_load(str(tmp_path / "tiny-qwen3moe.gguf")):
        packed = AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "tiny-qwen3moe.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    config = packed.config
    assert type(packed).__name__ == "Qwen3MoeForCausalLM"
    assert config.moe_intermediate_size == _C["expert_ffn"] != 768
    assert (config.num_experts, config.num_experts_per_tok) == (_C["experts"], _C["used"])
    assert config.norm_topk_prob is True and config.head_dim == _C["head_dim"]
    assert config.tie_word_embeddings is False and config.vocab_size == _VOCAB
    want = reference.state_dict()
    got = packed.state_dict()
    assert set(got) == set(want), sorted(set(got) ^ set(want))[:10]
    for key, value in want.items():
        assert torch.equal(got[key], value), key
    ids = torch.randint(0, _VOCAB, (2, 13), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(
            packed.eval()(input_ids = ids).logits, reference(input_ids = ids).logits
        )


def test_config_of_the_published_qwen3_coder_30b_header():
    # unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF UD-IQ1_S metadata (the 768-wide file the default happened to fit).
    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS

    metadata = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": 48,
        "qwen3moe.context_length": 262144,
        "qwen3moe.embedding_length": 2048,
        "qwen3moe.feed_forward_length": 5472,
        "qwen3moe.attention.head_count": 32,
        "qwen3moe.attention.head_count_kv": 4,
        "qwen3moe.rope.freq_base": 10000000.0,
        "qwen3moe.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen3moe.expert_used_count": 8,
        "qwen3moe.attention.key_length": 128,
        "qwen3moe.attention.value_length": 128,
        "qwen3moe.expert_count": 128,
        "qwen3moe.expert_feed_forward_length": 768,
        "qwen3moe.expert_shared_feed_forward_length": 0,
        "tokenizer.ggml.tokens": 151936,
        "tokenizer.ggml.eos_token_id": 151645,
        "tokenizer.ggml.padding_token_id": 151654,
    }
    config = EXTRA_GGUF_CONFIG_ARCHS["qwen3moe"](metadata, ("output.weight", "token_embd.weight"))
    assert config["model_type"] == "qwen3_moe" and config["architectures"] == [
        "Qwen3MoeForCausalLM"
    ]
    assert config["moe_intermediate_size"] == 768 and config["intermediate_size"] == 5472
    assert (config["num_experts"], config["num_experts_per_tok"], config["num_hidden_layers"]) == (
        128,
        8,
        48,
    )
    assert (config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]) == (
        32,
        4,
        128,
    )
    assert config["rope_parameters"] == {"rope_type": "default", "rope_theta": 10000000.0}
    assert config["vocab_size"] == 151936 and config["tie_word_embeddings"] is False
    assert config["eos_token_id"] == 151645 and config["bos_token_id"] is None
    from transformers import Qwen3MoeConfig

    built = Qwen3MoeConfig(
        **{k: v for k, v in config.items() if k not in ("model_type", "architectures")}
    )
    assert built.moe_intermediate_size == 768 and built.max_position_embeddings == 262144
