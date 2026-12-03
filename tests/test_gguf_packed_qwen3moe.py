# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import numpy as np
import pytest
import torch

from unsloth.models import gguf_packed as gp

_C = dict(hidden = 256, layers = 2, heads = 2, kv = 1, head_dim = 128, experts = 4, used = 2, expert_ffn = 256)
_VOCAB = 512


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")


_YARN = {"factor": 4.0, "original_max_position_embeddings": 64}


def _hf_model(yarn = False):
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
    if yarn:
        config.rope_parameters = {"rope_type": "yarn", "rope_theta": 1e6, **_YARN}
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    return model


def _write_gguf(
    model,
    path,
    yarn = False,
    gate_up_types = None,
):
    gguf = pytest.importorskip("gguf")
    c, arch = _C, "qwen3moe"

    def experts(name, array, type_name):
        if type_name is None:
            return writer.add_tensor(name, np.ascontiguousarray(array))
        if type_name == "F16":
            return writer.add_tensor(name, np.ascontiguousarray(array).astype(np.float16))
        qtype = getattr(gguf.GGMLQuantizationType, type_name)
        blocks = gguf.quants.quantize(np.ascontiguousarray(array, dtype = np.float32), qtype)
        return writer.add_tensor(name, blocks, raw_dtype = qtype)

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
    if yarn:
        writer.add_string(f"{arch}.rope.scaling.type", "yarn")
        writer.add_float32(f"{arch}.rope.scaling.factor", _YARN["factor"])
        writer.add_uint32(
            f"{arch}.rope.scaling.original_context_length",
            _YARN["original_max_position_embeddings"],
        )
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
        gate_type, up_type = gate_up_types or (None, None)
        experts(f"blk.{layer}.ffn_gate_exps.weight", gate_up[:, : c["expert_ffn"]], gate_type)
        experts(f"blk.{layer}.ffn_up_exps.weight", gate_up[:, c["expert_ffn"] :], up_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_expert_width_comes_from_the_gguf(tmp_path):
    if gp.gguf_packed_supported() is not None:
        pytest.skip(
            reason = f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}"
        )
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


@pytest.mark.parametrize("gate_up_types", [("Q8_0", "F16"), ("F16", "Q8_0"), ("Q8_0", "F32")])
def test_float_and_quantized_gate_up_experts_load(tmp_path, gate_up_types):
    # A packed source beside a float one can't be row-concatenated packed: both are dequantized.
    _skip_unless_supported()
    pytest.importorskip("transformers.models.qwen3_moe")
    from transformers import AutoModelForCausalLM

    reference = _hf_model()
    _write_gguf(reference, tmp_path / "mixed.gguf", gate_up_types = gate_up_types)
    with gp.gguf_packed_load(str(tmp_path / "mixed.gguf")):
        packed = AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "mixed.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    got = packed.state_dict()["model.layers.0.mlp.experts.gate_up_proj"]
    want = reference.state_dict()["model.layers.0.mlp.experts.gate_up_proj"]
    assert got.dtype == torch.float32 and got.shape == want.shape
    torch.testing.assert_close(got, want, atol = 0.02, rtol = 0)
    ids = torch.randint(0, _VOCAB, (2, 13), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(
            packed.eval()(input_ids = ids).logits,
            reference(input_ids = ids).logits,
            atol = 0.1,
            rtol = 0,
        )


def test_config_of_the_published_qwen3_coder_30b_header():
    _skip_unless_supported()
    # Real header: unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF UD-IQ1_S.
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


def test_yarn_rope_scaling_comes_from_the_gguf(tmp_path):
    if gp.gguf_packed_supported() is not None:
        pytest.skip(
            reason = f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}"
        )
    pytest.importorskip("transformers.models.qwen3_moe")
    from transformers import AutoModelForCausalLM

    reference = _hf_model(yarn = True)
    _write_gguf(reference, tmp_path / "tiny-qwen3moe-yarn.gguf", yarn = True)
    with gp.gguf_packed_load(str(tmp_path / "tiny-qwen3moe-yarn.gguf")):
        packed = AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "tiny-qwen3moe-yarn.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    rope = packed.config.rope_parameters
    assert rope["rope_type"] == "yarn" and rope["factor"] == _YARN["factor"]
    assert rope["original_max_position_embeddings"] == _YARN["original_max_position_embeddings"]
    ids = torch.randint(0, _VOCAB, (1, 200), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(
            packed.eval()(input_ids = ids).logits, reference(input_ids = ids).logits
        )


@pytest.mark.parametrize(
    "scaling, want",
    [
        ({}, {"rope_type": "default", "rope_theta": 1e6}),
        (
            {"type": "linear", "factor": 2.0},
            {"rope_type": "linear", "rope_theta": 1e6, "factor": 2.0},
        ),
        (
            {"type": "yarn", "factor": 4.0, "original_context_length": 32768},
            {
                "rope_type": "yarn",
                "rope_theta": 1e6,
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
            },
        ),
    ],
)
def test_config_reads_the_rope_scaling(scaling, want):
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS

    metadata = {f"qwen3moe.rope.scaling.{k}": v for k, v in scaling.items()}
    metadata |= {
        f"qwen3moe.{k}": v
        for k, v in {
            "block_count": 2,
            "context_length": 131072,
            "embedding_length": 256,
            "attention.head_count": 2,
            "attention.head_count_kv": 1,
            "rope.freq_base": 1e6,
            "attention.layer_norm_rms_epsilon": 1e-6,
            "expert_count": 4,
            "expert_used_count": 2,
            "expert_feed_forward_length": 128,
        }.items()
    }
    config = EXTRA_GGUF_CONFIG_ARCHS["qwen3moe"](metadata, ("output.weight",))
    assert config["rope_parameters"] == want


def test_config_ignores_the_yarn_attn_factor_like_llama_cpp():
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import _gguf_rope_parameters

    metadata = {
        "gpt-oss.rope.scaling.type": "yarn",
        "gpt-oss.rope.scaling.factor": 32.0,
        "gpt-oss.rope.scaling.original_context_length": 4096,
    }
    want = _gguf_rope_parameters(metadata, "gpt-oss", 150000.0, "gpt-oss", truncate = False)
    # llama_model_saver writes the 1.0 default, which llama.cpp never reads for YaRN.
    metadata["gpt-oss.rope.scaling.yarn_attn_factor"] = 1.0
    assert _gguf_rope_parameters(metadata, "gpt-oss", 150000.0, "gpt-oss", truncate = False) == want
    assert "attention_factor" not in want


def test_config_refuses_an_unknown_rope_scaling():
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import _gguf_rope_parameters
    with pytest.raises(NotImplementedError, match = "longrope"):
        _gguf_rope_parameters(
            {"qwen3moe.rope.scaling.type": "longrope"}, "qwen3moe", 1e6, "Qwen3-MoE"
        )


def _expert_width_metadata(**keys):
    metadata = {
        "qwen3moe.block_count": 2,
        "qwen3moe.context_length": 4096,
        "qwen3moe.embedding_length": 256,
        "qwen3moe.attention.head_count": 2,
        "qwen3moe.attention.head_count_kv": 1,
        "qwen3moe.rope.freq_base": 1e6,
        "qwen3moe.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen3moe.expert_count": 4,
        "qwen3moe.expert_used_count": 8,
        "qwen3moe.feed_forward_length": 6144,
    }
    return metadata | {f"qwen3moe.{k}": v for k, v in keys.items()}


def test_config_expert_width_follows_llama_cpp():
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS

    read = lambda **keys: EXTRA_GGUF_CONFIG_ARCHS["qwen3moe"](_expert_width_metadata(**keys), ())  # noqa: E731
    assert read(expert_feed_forward_length = 768)["moe_intermediate_size"] == 768
    assert read(expert_feed_forward_length = [768, 768])["moe_intermediate_size"] == 768
    assert read()["moe_intermediate_size"] == 6144 // 8
    with pytest.raises(NotImplementedError, match = "per-layer expert widths"):
        read(expert_feed_forward_length = [768, 512])
