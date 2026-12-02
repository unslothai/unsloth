# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""GLM-5.3-Flash (`glm5-next`) GGUFs through gguf_packed. The tiny GGUFs are written the way llama.cpp's
conversion/glm.py (Glm5NextModel) writes the real ones: MLA kv_b split into k_b (transposed) / v_b, the KDA
conv kernel split into q / k / v, ssm_a = -exp(A_log), and an MTP block appended after the trunk."""

import math
import os

import pytest
import torch

from unsloth.models import gguf_packed as gp

gguf = pytest.importorskip("gguf")

_TYPES = {
    "F32": 0,
    "Q8_0": 8,
    "Q5_K": 13,
    "Q6_K": 14,
    "IQ2_XXS": 16,
    "IQ3_XXS": 18,
    "IQ1_S": 19,
}
_A = "glm5-next"
_VOCAB = 512
_LAYERS = 3
_MTP = _LAYERS  # block index of the MTP (NextN) block


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    try:
        import transformers.models.glm5_next.modeling_glm5_next  # noqa: F401
    except Exception:
        pytest.skip("this transformers has no glm5_next")
    if gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")


def _config():
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    return Glm5NextTextConfig(
        vocab_size = _VOCAB,
        hidden_size = 256,
        intermediate_size = 512,
        moe_intermediate_size = 256,
        num_hidden_layers = _LAYERS,
        layer_types = ["linear_attention"] * 2 + ["indexed_attention"],
        mlp_layer_types = ["dense"] + ["sparse"] * 2,
        indexer_types = ["full"] * _LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        n_shared_experts = 1,
        routed_scaling_factor = 2.5,
        kv_lora_rank = 64,
        q_lora_rank = 128,
        qk_rope_head_dim = 0,
        qk_nope_head_dim = 64,
        v_head_dim = 64,
        linear_num_heads = 4,
        linear_head_dim = 64,
        linear_conv_kernel_dim = 4,
        linear_lower_bound = -5.0,
        index_n_heads = 2,
        index_head_dim = 32,
        index_topk = 8,
        index_kpool = 4,
        hc_mult = 4,
        hc_sinkhorn_iters = 20,
        hc_eps = 1e-6,
        # Small enough that the SwiGLU clamps fire on random weights.
        swiglu_limit = 0.75,
        rms_norm_eps = 1e-5,
        max_position_embeddings = 512,
        tie_word_embeddings = False,
        bos_token_id = 0,
        eos_token_id = 1,
        pad_token_id = 2,
    )


def _reference_state(model):
    """Every float tensor re-randomised, so each mapping is observable (init leaves norms at 1, A_log at 0, ...)."""
    g = torch.Generator().manual_seed(1)
    state = {}
    for name, value in model.state_dict().items():
        if not value.is_floating_point():
            state[name] = value.clone()
            continue
        shape = value.shape
        if name.endswith("A_log"):
            new = torch.empty(shape).uniform_(-1, 1, generator = g)
        elif "norm" in name and name.endswith(".bias"):
            new = torch.randn(shape, generator = g) * 0.1
        elif "norm" in name:
            new = 1 + torch.randn(shape, generator = g) * 0.2
        elif name.endswith((".scale", "dt_bias", "conv1d.weight", "compress_ape")) or name.endswith(
            (".base", "e_score_correction_bias")
        ):
            new = torch.randn(shape, generator = g) * 0.3 + (1 if name.endswith(".scale") else 0)
        elif "embed" in name:
            new = torch.randn(shape, generator = g)
        else:
            new = torch.randn(shape, generator = g) / shape[-1] ** 0.5
        state[name] = new.float()
    return state


def _build():
    from unsloth.models.gguf_packed_archs import glm5_next_causal_lm

    config = _config()
    torch.manual_seed(0)
    model = glm5_next_causal_lm()(config).float()
    return config, _reference_state(model)


def _quant(kind, value, seed):
    """`value` stored as `kind`: (packed tensor for the writer, what the file decodes to)."""
    import numpy as np
    from unsloth_zoo.gguf_kernels import dequantize_reference
    from unsloth_zoo.gguf_kernels.testing import random_packed

    rows, cols = value.numel() // value.shape[-1], value.shape[-1]
    if kind == "Q8_0":
        blocks = gguf.quants.quantize(value.float().numpy(), gguf.GGMLQuantizationType.Q8_0)
        packed = torch.from_numpy(np.ascontiguousarray(blocks)).view(torch.uint8).reshape(rows, -1)
    else:
        # k / i-quants: random blocks (gguf-py cannot write them); the reference takes what they decode to.
        packed = random_packed(_TYPES[kind], rows, cols, seed = seed, special = False)
    dense = dequantize_reference(packed.reshape(-1), _TYPES[kind], (rows, cols), torch.float32)
    return packed.view(*value.shape[:-1], -1).contiguous(), dense.view(value.shape)


# Quantized in the split file. Every other one keeps F32: on CPU each packed linear is dequantized by the reference
# on every call, so the file packs one or two of each kind (KDA, MLA, dense FFN, shared expert, routed experts) plus
# the tensors dequantized once at load (embeddings, mHC, MLA k_b / v_b, indexer).
_PACKED = {
    "token_embd.weight", "output.weight",
    "blk.0.attn_q.weight", "blk.0.ssm_f_b.weight", "blk.0.ffn_down.weight", "blk.1.ssm_beta.weight",
    "blk.2.attn_q_a.weight", "blk.2.attn_kv_a_mqa.weight", "blk.2.attn_k_b.weight", "blk.2.attn_v_b.weight",
    "blk.2.indexer.attn_k.weight", "blk.2.indexer.attn_q_b.weight", "blk.2.indexer_compressor_gate.weight",
    "blk.2.ffn_down_shexp.weight", f"blk.{_MTP}.nextn.eh_proj.weight",
}  # fmt: skip


def _gguf_tensors(config, state, quantized):
    """The file llama.cpp writes from `state`; with `quantized`, the tensors in `_PACKED` (and every mHC and expert
    tensor) take a type of the published UD-IQ1_S and `state` what the file decodes to. Returns
    {gguf name: (type, tensor)} and the matching state."""
    state = dict(state)
    out = {}
    seed = [100]

    def put(
        name,
        value,
        kind = "F32",
    ):
        seed[0] += 1
        packed = name in _PACKED or "_exps." in name or "hc_attn_fn" in name or "hc_ffn_fn" in name
        if not quantized or kind == "F32" or not packed:
            out[name] = ("F32", value.float().contiguous())
            return value.float()
        packed, dense = _quant(kind, value, seed[0])
        out[name] = (kind, packed)
        return dense

    def linear(name, hf, kind):
        state[hf] = put(name, state[hf], kind)

    linear("token_embd.weight", "model.embed_tokens.weight", "Q8_0")
    linear("output.weight", "lm_head.weight", "Q8_0")
    state["model.norm.weight"] = put("output_norm.weight", state["model.norm.weight"])
    heads, nope, v_dim = config.num_attention_heads, config.qk_nope_head_dim, config.v_head_dim
    expert_types = {1: ("IQ2_XXS", "IQ3_XXS"), 2: ("IQ1_S", "Q8_0")}
    for i, kind in enumerate(config.layer_types):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        state[p + "input_layernorm.weight"] = put(
            b + "attn_norm.weight", state[p + "input_layernorm.weight"]
        )
        state[p + "post_attention_layernorm.weight"] = put(
            b + "ffn_norm.weight", state[p + "post_attention_layernorm.weight"]
        )
        for gl, hl in (("hc_attn", "attn_hc"), ("hc_ffn", "ffn_hc")):
            linear(b + f"{gl}_fn.weight", p + f"{hl}.fn", "Q8_0")
            for leaf in ("base", "scale"):
                state[p + f"{hl}.{leaf}"] = put(
                    b + f"{gl}_{leaf}.weight", state[p + f"{hl}.{leaf}"]
                )
        sa = p + "self_attn."
        if kind == "linear_attention":
            for leaf, hf, t in (
                ("attn_q", "q_proj", "Q5_K"),
                ("attn_k", "k_proj", "Q5_K"),
                ("attn_v", "v_proj", "Q5_K"),
                ("attn_output", "o_proj", "Q5_K"),
                ("ssm_f_a", "forget_gate.f_a_proj", "Q8_0"),
                ("ssm_f_b", "forget_gate.f_b_proj", "Q8_0"),
                ("ssm_g_a", "g_a_proj", "Q8_0"),
                ("ssm_g_b", "g_b_proj", "Q8_0"),
                ("ssm_beta", "b_proj", "Q8_0"),
            ):
                linear(b + f"{leaf}.weight", sa + f"{hf}.weight", t)
            # llama.cpp: one (C, K) kernel per q / k / v, ssm_a = -exp(A_log), dt_bias -> ssm_dt.bias.
            q, k, v = state[sa + "conv1d.weight"].chunk(3, dim = 0)
            parts = [put(b + f"ssm_conv1d_{n}.weight", t) for n, t in zip("qkv", (q, k, v))]
            state[sa + "conv1d.weight"] = torch.cat(parts)
            a = put(b + "ssm_a", -torch.exp(state[sa + "forget_gate.A_log"]))
            state[sa + "forget_gate.A_log"] = torch.log(-a)
            state[sa + "forget_gate.dt_bias"] = put(
                b + "ssm_dt.bias", state[sa + "forget_gate.dt_bias"]
            )
            state[sa + "o_norm.weight"] = put(b + "ssm_norm.weight", state[sa + "o_norm.weight"])
        else:
            linear(b + "attn_q_a.weight", sa + "q_a_proj.weight", "Q5_K")
            linear(b + "attn_q_b.weight", sa + "q_b_proj.weight", "Q8_0")
            linear(b + "attn_kv_a_mqa.weight", sa + "kv_a_proj_with_mqa.weight", "Q8_0")
            linear(b + "attn_output.weight", sa + "o_proj.weight", "Q5_K")
            for leaf, hf in (
                ("attn_q_a_norm", "q_a_layernorm"),
                ("attn_kv_a_norm", "kv_a_layernorm"),
            ):
                state[sa + f"{hf}.weight"] = put(b + f"{leaf}.weight", state[sa + f"{hf}.weight"])
            # llama.cpp's MLA absorption: kv_b per head -> k_b (transposed) and v_b.
            kv_b = state[sa + "kv_b_proj.weight"].view(heads, nope + v_dim, -1)
            k_b = put(b + "attn_k_b.weight", kv_b[:, :nope].transpose(1, 2).contiguous(), "Q8_0")
            v_b = put(b + "attn_v_b.weight", kv_b[:, nope:].contiguous(), "Q8_0")
            state[sa + "kv_b_proj.weight"] = torch.cat([k_b.transpose(1, 2), v_b], 1).reshape(
                heads * (nope + v_dim), -1
            )
            ix = sa + "indexer."
            linear(b + "indexer.attn_k.weight", ix + "wk.weight", "Q8_0")
            linear(b + "indexer.attn_q_b.weight", ix + "wq_b.weight", "Q8_0")
            linear(b + "indexer_compressor_gate.weight", ix + "index_kpool_compress_gate", "Q8_0")
            state[ix + "weights_proj.weight"] = put(
                b + "indexer.proj.weight", state[ix + "weights_proj.weight"]
            )
            state[ix + "index_kpool_compress_ape"] = put(
                b + "indexer_compressor_ape.weight", state[ix + "index_kpool_compress_ape"]
            )
            for leaf in ("weight", "bias"):
                state[ix + f"k_norm.{leaf}"] = put(
                    b + f"indexer.k_norm.{leaf}", state[ix + f"k_norm.{leaf}"]
                )
        mlp = p + "mlp."
        if config.mlp_layer_types[i] == "dense":
            for leaf, t in (("gate", "Q5_K"), ("up", "Q5_K"), ("down", "Q6_K")):
                linear(b + f"ffn_{leaf}.weight", mlp + f"{leaf}_proj.weight", t)
            continue
        state[mlp + "gate.weight"] = put(b + "ffn_gate_inp.weight", state[mlp + "gate.weight"])
        state[mlp + "gate.e_score_correction_bias"] = put(
            b + "exp_probs_b.bias", state[mlp + "gate.e_score_correction_bias"]
        )
        for leaf, t in (("gate", "Q5_K"), ("up", "Q5_K"), ("down", "Q6_K")):
            linear(b + f"ffn_{leaf}_shexp.weight", mlp + f"shared_experts.{leaf}_proj.weight", t)
        gate_up_type, down_type = expert_types[i]
        gate_up = state[mlp + "experts.gate_up_proj"]
        half = gate_up.shape[1] // 2
        gate = put(b + "ffn_gate_exps.weight", gate_up[:, :half].contiguous(), gate_up_type)
        up = put(b + "ffn_up_exps.weight", gate_up[:, half:].contiguous(), gate_up_type)
        state[mlp + "experts.gate_up_proj"] = torch.cat([gate, up], dim = 1)
        state[mlp + "experts.down_proj"] = put(
            b + "ffn_down_exps.weight", state[mlp + "experts.down_proj"], down_type
        )
    # The MTP block (as the published file's blk.45): NextN projection + norms + an MLA / MoE layer without mHC.
    g = torch.Generator().manual_seed(7)
    b, hidden = f"blk.{_MTP}.", config.hidden_size
    put(b + "nextn.eh_proj.weight", torch.randn(hidden, 2 * hidden, generator = g) * 0.05, "Q8_0")
    for leaf in ("nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm", "attn_norm", "ffn_norm"):
        put(b + f"{leaf}.weight", torch.ones(hidden))
    for leaf in out.copy():
        if leaf.startswith("blk.2.") and ".hc_" not in leaf:
            kind, data = out[leaf]
            out[b + leaf[len("blk.2.") :]] = (kind, data.clone())
    return out, state


def _metadata(config):
    layers = config.num_hidden_layers
    return {
        f"{_A}.block_count": ("u32", layers + 1),
        f"{_A}.context_length": ("u32", config.max_position_embeddings),
        f"{_A}.embedding_length": ("u32", config.hidden_size),
        f"{_A}.feed_forward_length": ("u32", config.intermediate_size),
        f"{_A}.attention.head_count": ("u32", config.num_attention_heads),
        f"{_A}.attention.head_count_kv": ("ai32", [0, 0, 1, 1]),
        f"{_A}.attention.layer_norm_rms_epsilon": ("f32", config.rms_norm_eps),
        f"{_A}.attention.layer_norm_epsilon": ("f32", 1e-6),
        f"{_A}.expert_count": ("u32", config.n_routed_experts),
        f"{_A}.expert_used_count": ("u32", config.num_experts_per_tok),
        f"{_A}.expert_group_count": ("u32", 1),
        f"{_A}.expert_group_used_count": ("u32", 1),
        f"{_A}.expert_gating_func": ("u32", 2),
        f"{_A}.vocab_size": ("u32", _VOCAB),
        f"{_A}.nextn_predict_layers": ("u32", 1),
        f"{_A}.ssm.conv_kernel": ("u32", config.linear_conv_kernel_dim),
        f"{_A}.kda.head_dim": ("u32", config.linear_head_dim),
        f"{_A}.kda.gate_lower_bound": ("f32", config.linear_lower_bound),
        f"{_A}.attention.q_lora_rank": ("u32", config.q_lora_rank),
        f"{_A}.attention.kv_lora_rank": ("u32", config.kv_lora_rank),
        f"{_A}.rope.dimension_count": ("u32", 0),
        f"{_A}.attention.key_length": ("u32", config.kv_lora_rank),
        f"{_A}.attention.value_length": ("u32", config.kv_lora_rank),
        f"{_A}.attention.key_length_mla": ("u32", config.qk_nope_head_dim),
        f"{_A}.attention.value_length_mla": ("u32", config.v_head_dim),
        f"{_A}.attention.indexer.head_count": ("u32", config.index_n_heads),
        f"{_A}.attention.indexer.key_length": ("u32", config.index_head_dim),
        f"{_A}.attention.indexer.top_k": ("u32", config.index_topk),
        f"{_A}.attention.indexer.kpool": ("u32", config.index_kpool),
        f"{_A}.hyper_connection.count": ("u32", config.hc_mult),
        f"{_A}.hyper_connection.sinkhorn_iterations": ("u32", config.hc_sinkhorn_iters),
        f"{_A}.hyper_connection.epsilon": ("f32", config.hc_eps),
        f"{_A}.leading_dense_block_count": ("u32", 1),
        f"{_A}.expert_feed_forward_length": ("u32", config.moe_intermediate_size),
        f"{_A}.expert_shared_count": ("u32", 1),
        f"{_A}.expert_weights_scale": ("f32", config.routed_scaling_factor),
        f"{_A}.expert_weights_norm": ("bool", True),
        f"{_A}.swiglu_clamp_exp": ("af32", [config.swiglu_limit] * (layers + 1)),
        f"{_A}.swiglu_clamp_shexp": ("af32", [config.swiglu_limit] * (layers + 1)),
        "tokenizer.ggml.model": ("str", "gpt2"),
        "tokenizer.ggml.tokens": ("astr", [f"<t{i}>" for i in range(_VOCAB)]),
        "tokenizer.ggml.bos_token_id": ("u32", 0),
        "tokenizer.ggml.eos_token_id": ("u32", 1),
        "tokenizer.ggml.padding_token_id": ("u32", 2),
    }


def _write_one(
    path,
    kv,
    tensors,
    split = None,
):
    T = gguf.GGUFValueType
    w = gguf.GGUFWriter(str(path), _A)
    for key, (kind, value) in kv.items():
        if kind == "u32":
            w.add_uint32(key, int(value))
        elif kind == "f32":
            w.add_float32(key, float(value))
        elif kind == "bool":
            w.add_bool(key, bool(value))
        elif kind == "str":
            w.add_string(key, value)
        elif kind == "astr":
            w.add_array(key, list(value))
        else:
            sub = {"ai32": T.INT32, "af32": T.FLOAT32}[kind]
            w.add_key_value(key, list(value), T.ARRAY, sub)
    if split is not None:
        shard, count, total = split
        if shard:
            # gguf-split writes general.* into the first shard only.
            w.kv_data[0].pop("general.architecture", None)
        w.add_uint16("split.no", shard)
        w.add_uint16("split.count", count)
        w.add_int32("split.tensors.count", total)
    for name, (kind, data) in tensors.items():
        w.add_tensor(name, data.numpy(), raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_split(tmp_path, kv, tensors, stem):
    """The published layout: shard 1 metadata only, the trunk in shard 2, the last block and MTP in shard 3."""
    names = list(tensors)
    tail = [n for n in names if n.startswith(("blk.2.", f"blk.{_MTP}."))]
    shards = [{}, {n: tensors[n] for n in names if n not in tail}, {n: tensors[n] for n in tail}]
    paths = [str(tmp_path / f"{stem}-0000{i + 1}-of-00003.gguf") for i in range(3)]
    for i, (path, part) in enumerate(zip(paths, shards)):
        _write_one(path, kv if i == 0 else {}, part, split = (i, 3, len(tensors)))
    return paths


def _gguf_load(path, dtype = torch.float32):
    from transformers import AutoModelForCausalLM
    with gp.gguf_packed_load():
        model = AutoModelForCausalLM.from_pretrained(
            os.path.dirname(path),
            gguf_file = os.path.basename(path),
            dtype = dtype,
            quantization_config = gp.gguf_packed_quantization_config(),
            attn_implementation = "sdpa",
        )
    return model.eval()


def _reference(config, state):
    from unsloth.models.gguf_packed_archs import glm5_next_causal_lm

    model = glm5_next_causal_lm()(config).float()
    missing, unexpected = model.load_state_dict(state, strict = False)
    assert not missing and not unexpected, (missing, unexpected)
    return model.eval()


def _loaded_weights(model):
    got = {}
    for name, module in model.named_modules():
        if type(module).__name__ == "UnslothGGUFLinear":
            got[name + ".weight"] = module.dequantize_weight(torch.float32)
    for name, value in model.state_dict().items():
        if name not in got:
            got[name] = (
                value.dequantize(dtype = torch.float32)
                if getattr(value, "packed_format", None) == "gguf"
                else value
            )
    return got


def _dense_experts(model):
    """Packed expert stacks as float32 dense copies, for an exact check (the packed MoE path runs in bf16)."""
    for module in model.modules():
        for name in ("gate_up_proj", "down_proj"):
            param = module._parameters.get(name) if hasattr(module, "_parameters") else None
            if getattr(param, "packed_format", None) == "gguf":
                module._parameters[name] = torch.nn.Parameter(
                    param.dequantize(dtype = torch.float32), requires_grad = False
                )
    return model


def _ids():
    # Longer than the indexer budget (top_k 8 over k-pools of 4), so the DSA indexer selects.
    return torch.randint(3, _VOCAB, (1, 16), generator = torch.Generator().manual_seed(1))


@pytest.fixture(scope = "module")
def fixture(tmp_path_factory):
    _skip_unless_supported()
    import unsloth  # noqa: F401

    tmp = tmp_path_factory.mktemp("glm5_next_gguf")
    config, state = _build()
    kv = _metadata(config)
    f32, _ = _gguf_tensors(config, state, quantized = False)
    f32_path = str(tmp / "tiny-F32.gguf")
    _write_one(f32_path, kv, f32)
    quant, quant_state = _gguf_tensors(config, state, quantized = True)
    paths = _write_split(tmp, kv, quant, stem = "tiny-UD-IQ1_S")
    return tmp, config, state, f32_path, quant_state, paths


@pytest.fixture(scope = "module")
def f32_model(fixture):
    """The F32 GGUF loaded once; the LoRA training test (last to use it) wraps it."""
    return _gguf_load(fixture[3])


def test_config_from_the_gguf_metadata(fixture):
    tmp, config, state, f32_path, quant_state, paths = fixture
    from transformers import AutoConfig

    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(
            os.path.dirname(paths[0]), gguf_file = os.path.basename(paths[0])
        )
    assert type(got).__name__ == "Glm5NextTextConfig"
    for key in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "moe_intermediate_size",
        "num_hidden_layers",
        "layer_types",
        "mlp_layer_types",
        "indexer_types",
        "num_attention_heads",
        "n_routed_experts",
        "num_experts_per_tok",
        "n_shared_experts",
        "routed_scaling_factor",
        "norm_topk_prob",
        "kv_lora_rank",
        "q_lora_rank",
        "qk_nope_head_dim",
        "v_head_dim",
        "linear_num_heads",
        "linear_head_dim",
        "linear_conv_kernel_dim",
        "linear_lower_bound",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "index_kpool",
        "index_kpool_always_select_tail",
        "hc_mult",
        "hc_sinkhorn_iters",
        "swiglu_limit",
        "tie_word_embeddings",
    ):
        want, have = getattr(config, key), getattr(got, key)
        assert (
            math.isclose(want, have, rel_tol = 1e-6) if isinstance(want, float) else want == have
        ), key


def test_absent_or_zero_swiglu_clamp_means_no_clamp():
    # llama.cpp clamps only when the limit is > 1e-6 and writes no key without `swiglu_limit`.
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import _glm5_next_config

    metadata = {key: value for key, (_, value) in _metadata(_config()).items()}
    absent = {k: v for k, v in metadata.items() if "swiglu_clamp" not in k}
    assert _glm5_next_config(absent, [])["swiglu_limit"] == float("inf")
    zero = dict(
        metadata, **{f"{_A}.swiglu_clamp_exp": [0.0] * 4, f"{_A}.swiglu_clamp_shexp": [0.0] * 4}
    )
    assert _glm5_next_config(zero, [])["swiglu_limit"] == float("inf")
    assert _glm5_next_config(metadata, [])["swiglu_limit"] == pytest.approx(_config().swiglu_limit)


def test_f32_gguf_matches_the_dense_reference_exactly(fixture, f32_model):
    tmp, config, state, f32_path, quant_state, paths = fixture
    packed = f32_model
    assert type(packed).__name__ == "Glm5NextForCausalLM"
    got = _loaded_weights(packed)
    # The router bias is a buffer: no parameter check would notice it left at its zero init.
    for i in (1, 2):
        name = f"model.layers.{i}.mlp.gate.e_score_correction_bias"
        assert state[name].abs().min() > 0 and torch.equal(got[name], state[name]), name
    for name, want in state.items():
        have = got[name].to(want.dtype).reshape(want.shape)
        if name.endswith("A_log"):
            # Stored as -exp(A_log): log(-(-exp(x))) is x to a float32 ulp.
            torch.testing.assert_close(have, want, rtol = 1e-6, atol = 1e-7)
        else:
            assert torch.equal(have, want), name
    reference = _reference(config, state)
    ids = _ids()
    with torch.no_grad():
        torch.testing.assert_close(
            packed(input_ids = ids).logits, reference(input_ids = ids).logits, rtol = 1e-5, atol = 1e-5
        )


def test_quantized_split_gguf_loads_packed_trains_and_matches(fixture):
    """The 3-shard file (shard 1 metadata only) loads packed, matches the reference, and backpropagates into LoRA
    on its packed linears (one step: on CPU every packed weight is dequantized by the reference on each call)."""
    import peft

    tmp, config, state, f32_path, quant_state, paths = fixture
    packed = _gguf_load(paths[0])
    census = packed._unsloth_gguf_packed_census
    assert census["packed_experts"] == 2 * 2, census
    layers = packed.model.layers
    for module in (
        layers[0].self_attn.q_proj,
        layers[0].self_attn.forget_gate.f_b_proj,
        layers[0].mlp.down_proj,
        layers[1].self_attn.b_proj,
        layers[2].self_attn.q_a_proj,
        layers[2].self_attn.kv_a_proj_with_mqa,
        layers[2].mlp.shared_experts.down_proj,
    ):
        assert type(module).__name__ == "UnslothGGUFLinear", module
    assert layers[2].mlp.experts.gate_up_proj.packed_format == "gguf"
    # k_b / v_b are rejoined into kv_b_proj, which keeps no packed form.
    assert type(layers[2].self_attn.kv_b_proj).__name__ == "Linear"
    got = _loaded_weights(packed)
    for name, want in quant_state.items():
        have = got[name].to(want.dtype).reshape(want.shape)
        if name.endswith("A_log"):
            torch.testing.assert_close(have, want, rtol = 1e-6, atol = 1e-7)
        else:
            assert torch.equal(have, want), name
    reference = _reference(config, quant_state)
    ids = _ids()
    with torch.no_grad():
        want = reference(input_ids = ids).logits
    # LoRA on the packed base: lora_B starts at zero, so only it gets a gradient, and the outputs stay the base's.
    lora = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = _LORA_TARGETS)
    model = peft.get_peft_model(packed, lora)
    assert type(layers[0].self_attn.q_proj.base_layer).__name__ == "UnslothGGUFLinear"
    out = model(input_ids = ids, labels = ids)
    # The packed expert stacks compute in bf16.
    assert (out.logits.detach() - want).abs().max() < 0.05 * want.abs().max()
    out.loss.backward()
    lora_b = {n: p for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n}
    assert any("kv_b_proj" in n for n in lora_b) and any(
        "forget_gate.f_b_proj" in n for n in lora_b
    )
    _check_grads(lora_b)
    with torch.no_grad():
        exact = _dense_experts(model)(input_ids = ids).logits
    torch.testing.assert_close(exact, want, rtol = 1e-5, atol = 1e-5)


def test_mtp_block_stays_out_of_the_load(fixture):
    tmp, config, state, f32_path, quant_state, paths = fixture
    from transformers.integrations.gguf.reader import read_gguf_metadata

    from unsloth.models.gguf_packed_archs import GGUF_ARCH_DROPPED_TENSORS

    header = gp._merged_header(paths[0])[0]
    names = [info.name for info in header.tensors]
    mtp = [n for n in names if n.startswith(f"blk.{_MTP}.")]
    assert mtp and f"blk.{_MTP}.ffn_gate_exps.weight" in mtp
    metadata = read_gguf_metadata(paths[0])[0]
    assert GGUF_ARCH_DROPPED_TENSORS[_A](metadata, names) == set(mtp)
    kept = [info.name for info in gp._drop_unmodelled_tensors(header, paths[0]).tensors]
    assert kept == [n for n in names if n not in mtp]


_LORA_TARGETS = [
    # KDA
    "q_proj", "k_proj", "v_proj", "o_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj",
    # MLA
    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
    # dense FFN and shared expert
    "gate_proj", "up_proj", "down_proj",
]  # fmt: skip


def _check_grads(trainable):
    for name, param in trainable.items():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        # The SwiGLU clamps (0.75 here) can saturate a random gate / up projection on every token.
        if not (".mlp." in name and ("gate_proj" in name or "up_proj" in name)):
            assert param.grad.abs().sum() > 0, name


def test_lora_trains_and_adapter_reloads(fixture, f32_model):
    import peft

    tmp, config, state, f32_path, quant_state, paths = fixture
    torch.manual_seed(3)
    lora = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = _LORA_TARGETS, init_lora_weights = False)
    model = peft.get_peft_model(f32_model, lora).train()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.SGD(trainable.values(), lr = 0.05)
    ids = _ids()
    losses = []
    for step in range(2):
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        if step == 0:
            _check_grads(trainable)
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        losses.append(float(loss))
    model.eval()
    with torch.no_grad():
        out = model(input_ids = ids, labels = ids)
    want = out.logits
    losses.append(float(out.loss))
    assert losses[-1] < losses[0], losses
    model.save_pretrained(tmp / "adapter")
    reloaded = peft.PeftModel.from_pretrained(model.unload(), tmp / "adapter").eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, want, rtol = 0, atol = 0)


def test_lora_gguf_export_inputs_match_llama_cpp(tmp_path):
    """What save_pretrained_gguf(save_method = "lora") hands llama.cpp's convert_lora_to_gguf.py: the original
    model's config, the original forget gate names, and kv_b_proj's LoRA as the attn_k_b / attn_v_b LoRAs
    llama.cpp applies (the converter's own kv_b split cannot transpose a LoRA per head)."""
    _skip_unless_supported()
    import json
    import shutil
    import types

    from safetensors.torch import load_file, save_file

    from unsloth.models.gguf_packed_archs import glm5_next_lora_gguf_adapter
    from unsloth.save import _live_base_config_dir

    config = _config()
    base_dir = _live_base_config_dir(types.SimpleNamespace(config = config))
    try:
        with open(os.path.join(base_dir, "config.json"), encoding = "utf-8") as f:
            base = json.load(f)
    finally:
        shutil.rmtree(base_dir, ignore_errors = True)
    assert base["architectures"] == ["Glm5NextForConditionalGeneration"]
    assert base["linear_attn_config"] == {
        "num_heads": 4, "head_dim": 64, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0,
    }  # fmt: skip
    assert (
        base["first_k_dense_replace"] == 1
        and base["mla_use_nope"]
        and base["num_nextn_predict_layers"] == 0
    )

    heads, nope, v_dim, kv_lora, rank = 4, 64, 64, 64, 3
    g = torch.Generator().manual_seed(0)
    prefix = "base_model.model.model.layers."
    weights = {
        prefix + "3.self_attn.kv_b_proj.lora_A.weight": torch.randn(rank, kv_lora, generator = g),
        prefix + "3.self_attn.kv_b_proj.lora_B.weight": torch.randn(
            heads * (nope + v_dim), rank, generator = g
        ),
        prefix + "0.self_attn.forget_gate.f_a_proj.lora_A.weight": torch.randn(
            rank, 256, generator = g
        ),
        prefix + "0.self_attn.forget_gate.f_a_proj.lora_B.weight": torch.randn(
            64, rank, generator = g
        ),
        prefix + "0.self_attn.q_proj.lora_A.weight": torch.randn(rank, 256, generator = g),
        prefix + "0.self_attn.q_proj.lora_B.weight": torch.randn(256, rank, generator = g),
    }
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    save_file(weights, str(adapter / "adapter_model.safetensors"))
    (adapter / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 2 * rank}))
    out = glm5_next_lora_gguf_adapter(str(adapter), config, str(tmp_path / "converted"))
    got = load_file(os.path.join(out, "adapter_model.safetensors"))
    assert not any("kv_b_proj" in k or "forget_gate" in k for k in got)
    assert torch.equal(
        got[prefix + "0.self_attn.f_a_proj.lora_B.weight"],
        weights[prefix + "0.self_attn.forget_gate.f_a_proj.lora_B.weight"],
    )
    assert torch.equal(
        got[prefix + "0.self_attn.q_proj.lora_A.weight"],
        weights[prefix + "0.self_attn.q_proj.lora_A.weight"],
    )
    delta = (
        weights[prefix + "3.self_attn.kv_b_proj.lora_B.weight"]
        @ weights[prefix + "3.self_attn.kv_b_proj.lora_A.weight"]
    )
    delta = delta.view(heads, nope + v_dim, kv_lora)
    k_b = (
        got[prefix + "3.self_attn.k_b_proj.lora_B.weight"]
        @ got[prefix + "3.self_attn.k_b_proj.lora_A.weight"]
    )
    v_b = (
        got[prefix + "3.self_attn.v_b_proj.lora_B.weight"]
        @ got[prefix + "3.self_attn.v_b_proj.lora_A.weight"]
    )
    # llama.cpp: attn_k_b is (n_head, kv_lora, nope) = kv_b[:, :nope].T per head, attn_v_b is kv_b[:, nope:].
    torch.testing.assert_close(k_b, delta[:, :nope].transpose(1, 2), rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(v_b, delta[:, nope:], rtol = 1e-5, atol = 1e-5)
    # Same rank, so llama.cpp's alpha / rank scale is unchanged.
    assert got[prefix + "3.self_attn.k_b_proj.lora_A.weight"].shape == (heads, rank, nope)
    assert got[prefix + "3.self_attn.v_b_proj.lora_A.weight"].shape == (heads, rank, kv_lora)


def test_glm_tokenizer_splits_like_llama_cpp(fixture):
    """`tokenizer.ggml.pre = glm4` splits with the llama-3 regex in llama.cpp (and GLM's tokenizer.json), not
    GPT-2's byte-level one: ":\\n" is a single pre-token."""
    tmp, config, state, f32_path, quant_state, paths = fixture
    from transformers.integrations.gguf import gguf_tokenizer_mapping as mapping

    if not hasattr(mapping, "GGUF_PRE_TOKENIZER_SPLITS"):
        pytest.skip("this transformers has no GGUF pre-tokenizer table")
    before = dict(mapping.GGUF_PRE_TOKENIZER_SPLITS)
    with gp._extra_gguf_config_archs():
        assert (
            mapping.GGUF_PRE_TOKENIZER_SPLITS["glm4"] == mapping.GGUF_PRE_TOKENIZER_SPLITS["llama3"]
        )
        assert (
            mapping.GGUF_PRE_TOKENIZER_SPLITS["glm5"] == mapping.GGUF_PRE_TOKENIZER_SPLITS["llama3"]
        )
    assert mapping.GGUF_PRE_TOKENIZER_SPLITS == before


def test_real_ud_iq1_s_names_all_map():
    """Every tensor of the published GLM-5.3-Flash UD-IQ1_S lands on a parameter, and every parameter is fed."""
    _skip_unless_supported()
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

    from unsloth.models.gguf_packed_archs import (
        EXTRA_GGUF_ARCHS,
        EXTRA_GGUF_CONFIG_ARCHS,
        GGUF_ARCH_DROPPED_TENSORS,
        glm5_next_causal_lm,
    )

    metadata = {f"{_A}.{k}": v for k, v in _REAL_METADATA.items()}
    metadata["tokenizer.ggml.eos_token_id"] = 154820
    config_dict = EXTRA_GGUF_CONFIG_ARCHS[_A](metadata, ())
    assert config_dict["num_hidden_layers"] == 45
    assert config_dict["layer_types"][:4] == ["linear_attention"] * 3 + ["indexed_attention"]
    assert config_dict["mlp_layer_types"][:4] == ["dense"] * 3 + ["sparse"]
    assert config_dict["swiglu_limit"] == 10.0 and config_dict["index_kpool"] == 4
    config_dict.pop("model_type")
    config = Glm5NextTextConfig(**config_dict)
    with torch.device("meta"):
        model = glm5_next_causal_lm()(config)
    params = dict(model.named_parameters())
    names = list(_REAL_GLOBAL)
    for i in range(46):
        if i == 45:
            leaves = _REAL_MLA + _REAL_MOE + _REAL_MTP
        else:
            leaves = (_REAL_KDA if i % 4 != 3 else _REAL_MLA) + (
                _REAL_DENSE if i < 3 else _REAL_MOE
            )
            leaves = leaves + _REAL_HC
        names += [f"blk.{i}.{leaf}" for leaf in leaves]
    assert len(names) == 1412
    dropped = GGUF_ARCH_DROPPED_TENSORS[_A](metadata, names)
    assert dropped == {n for n in names if n.startswith("blk.45.")}
    mapping = copy.deepcopy(EXTRA_GGUF_ARCHS[_A](config))
    renamings = [e for e in mapping if isinstance(e, WeightRenaming)]
    converters = [e for e in mapping if isinstance(e, WeightConverter)]
    fed = set()
    for name in names:
        if name in dropped:
            continue
        target = rename_source_key(name, renamings, converters)[0]
        assert target in params or target.endswith("e_score_correction_bias"), (name, target)
        fed.add(target)
    unfed = [n for n in params if n not in fed]
    assert not unfed, unfed[:5]


# The published UD-IQ1_S (unsloth/GLM-5.3-Flash-GGUF): its glm5-next.* metadata and tensor leaves.
_REAL_METADATA = {
    "block_count": 46,
    "context_length": 1048576,
    "embedding_length": 4096,
    "feed_forward_length": 12288,
    "attention.head_count": 64,
    "attention.layer_norm_rms_epsilon": 1e-5,
    "expert_count": 288,
    "expert_used_count": 8,
    "expert_group_count": 1,
    "expert_group_used_count": 1,
    "expert_gating_func": 2,
    "vocab_size": 154880,
    "attention.head_count_kv": [0, 0, 0, 1] * 11 + [0, 1],
    "attention.q_lora_rank": 1536,
    "attention.kv_lora_rank": 512,
    "rope.dimension_count": 0,
    "attention.key_length": 512,
    "attention.value_length": 512,
    "attention.key_length_mla": 256,
    "attention.value_length_mla": 256,
    "attention.layer_norm_epsilon": 1e-6,
    "ssm.conv_kernel": 4,
    "kda.head_dim": 128,
    "kda.gate_lower_bound": -5.0,
    "attention.indexer.head_count": 32,
    "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048,
    "attention.indexer.kpool": 4,
    "hyper_connection.count": 4,
    "hyper_connection.sinkhorn_iterations": 20,
    "hyper_connection.epsilon": 1e-6,
    "expert_feed_forward_length": 2048,
    "expert_shared_feed_forward_length": 2048,
    "expert_shared_count": 1,
    "leading_dense_block_count": 3,
    "expert_weights_scale": 2.5,
    "expert_weights_norm": True,
    "swiglu_clamp_exp": [10.0] * 46,
    "swiglu_clamp_shexp": [10.0] * 46,
    "nextn_predict_layers": 1,
    "attention.indexer.index_share_mtp": True,
}
_REAL_GLOBAL = ["output.weight", "output_norm.weight", "token_embd.weight"]
_REAL_HC = [
    f"hc_{kind}_{leaf}.weight" for kind in ("attn", "ffn") for leaf in ("base", "fn", "scale")
]
_REAL_KDA = [
    "attn_k.weight",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_v.weight",
    "ssm_a",
    "ssm_beta.weight",
    "ssm_conv1d_k.weight",
    "ssm_conv1d_q.weight",
    "ssm_conv1d_v.weight",
    "ssm_dt.bias",
    "ssm_f_a.weight",
    "ssm_f_b.weight",
    "ssm_g_a.weight",
    "ssm_g_b.weight",
    "ssm_norm.weight",
]
_REAL_MLA = [
    "attn_k_b.weight",
    "attn_kv_a_mqa.weight",
    "attn_kv_a_norm.weight",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q_a.weight",
    "attn_q_a_norm.weight",
    "attn_q_b.weight",
    "attn_v_b.weight",
    "indexer.attn_k.weight",
    "indexer.attn_q_b.weight",
    "indexer.k_norm.bias",
    "indexer.k_norm.weight",
    "indexer.proj.weight",
    "indexer_compressor_ape.weight",
    "indexer_compressor_gate.weight",
]
_REAL_DENSE = ["ffn_down.weight", "ffn_gate.weight", "ffn_norm.weight", "ffn_up.weight"]
_REAL_MOE = [
    "exp_probs_b.bias",
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_shexp.weight",
    "ffn_norm.weight",
    "ffn_up_exps.weight",
    "ffn_up_shexp.weight",
]
_REAL_MTP = [
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.shared_head_norm.weight",
]
