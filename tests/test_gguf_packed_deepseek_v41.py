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

import copy
import os
import sys
import tempfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "_shared"))

from unsloth.models import gguf_packed as gp  # noqa: E402

gguf = pytest.importorskip("gguf")

_TYPES = {
    "F32": 0,
    "BF16": 30,
    "Q8_0": 8,
    "Q5_K": 13,
    "Q6_K": 14,
    "IQ2_XXS": 16,
    "IQ1_S": 19,
    "IQ4_NL": 20,
}
_VOCAB = 512
_TOKEN_MAP = [i % 97 for i in range(_VOCAB)]


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    if gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")
    from unsloth_zoo import frozen_table_store

    if not hasattr(frozen_table_store.FrozenTableStore, "from_gguf"):
        pytest.skip("this unsloth_zoo has no GGUF frozen table reader")
    from unsloth.models.deepseek_v41 import register_deepseek_v41, transformers_has_deepseek_v41

    if transformers_has_deepseek_v41():
        pytest.skip("transformers ships deepseek_v41; the native classes are not registered")
    register_deepseek_v41()


def _config():
    from unsloth.models.deepseek_v41 import modeling as dsv41
    from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig

    text = dict(
        vocab_size = _VOCAB,
        hidden_size = 256,
        moe_intermediate_size = 256,
        num_hidden_layers = 6,
        num_attention_heads = 2,
        head_dim = 64,
        qk_rope_head_dim = 16,
        q_lora_rank = 256,
        o_groups = 2,
        o_lora_rank = 32,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        sliding_window = 8,
        compress_ratios = [0, 0, 2, 2, 1, 1],
        kv_source_layer_ids = [2, 4],
        index_source_layer_ids = [2, 3, 4, 5],
        candidate_source_layer_id = 4,
        candidate_topk_blocks = 2,
        candidate_block_size = 2,
        index_n_heads = 2,
        index_head_dim = 16,
        index_topk = 3,
        engram_layer_ids = [1, 4],
        engram_vocab_size = 101,
        engram_max_ngram_size = 3,
        engram_n_heads = 2,
        engram_head_dim = 64,
        engram_compressed_vocab_size = 97,
        num_nextn_predict_layers = 0,
        max_position_embeddings = 1024,
        rms_norm_eps = 1e-6,
        rope_scaling = {
            "rope_type": "yarn",
            "factor": 4,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 64,
        },
        bos_token_id = 0,
        eos_token_id = 1,
        pad_token_id = 2,
    )
    primes, offsets = dsv41.engram_layout(
        tuple(text["engram_layer_ids"]),
        text["engram_max_ngram_size"],
        text["engram_n_heads"],
        text["engram_vocab_size"],
    )
    text["engram_num_embeddings"] = [o[-1] + p[-1][-1] for o, p in zip(offsets, primes)]
    return DeepseekV41TextConfig(**text), primes, offsets


_WEIGHT_STD = 0.05
# Relative to the largest entry; fp32 sits within 4e-6 (logits) / 3e-5 (grads) of the fp64 reference.
_LOGIT_TOL = 5e-5
_GRAD_TOL = 2e-4


def _assert_grad_close(got, want, name):
    scale = float(want.abs().max())
    torch.testing.assert_close(
        got,
        want,
        rtol = 1e-4,
        atol = _GRAD_TOL * scale,
        msg = lambda m: f"{name} (max |grad| {scale:.3g}): {m}",
    )


def _packed(type_name, rows, cols, seed):
    from unsloth_zoo.gguf_kernels.testing import GGML_BLOCK, SCALE_FIELDS, random_packed

    packed = random_packed(_TYPES[type_name], rows, cols, seed = seed, special = False)
    # Random blocks decode to std 0.1..25, so fp32 rounding order decided the gradients; a power-of-two shift of the
    # float16 scales brings std to ~0.05 (the dense reference decodes the same bytes).
    std = float(_dequant(type_name, packed, (rows, cols)).std())
    shift = max(0, round(np.log2(std / _WEIGHT_STD)))
    block_bytes = GGML_BLOCK[_TYPES[type_name]][1]
    blocks = packed.reshape(-1, block_bytes).clone()
    for offset in SCALE_FIELDS[_TYPES[type_name]]:
        scale = blocks[:, offset : offset + 2].contiguous().view(torch.float16).float()
        scaled = (scale * 2.0**-shift).to(torch.float16)
        blocks[:, offset : offset + 2] = scaled.view(torch.uint8).reshape(-1, 2)
    return blocks.reshape(packed.shape)


def _dequant(type_name, packed, shape):
    from unsloth_zoo.gguf_kernels import dequantize_reference
    return dequantize_reference(packed.reshape(-1), _TYPES[type_name], shape, torch.float32)


_LINEARS = {
    "self_attn.q_a_proj.weight": ("attn_q_a.weight", "Q5_K"),
    "self_attn.q_b_proj.weight": ("attn_q_b.weight", "Q6_K"),
    "self_attn.kv_proj.weight": ("attn_kv.weight", "Q6_K"),
    "self_attn.o_a_proj.weight": ("attn_output_a.weight", "Q8_0"),
    "self_attn.o_b_proj.weight": ("attn_output_b.weight", "Q8_0"),
    "mlp.shared_experts.gate_proj.weight": ("ffn_gate_shexp.weight", "Q6_K"),
    "mlp.shared_experts.up_proj.weight": ("ffn_up_shexp.weight", "Q6_K"),
    "mlp.shared_experts.down_proj.weight": ("ffn_down_shexp.weight", "Q8_0"),
    "engram.wkv.weight": ("engram_kv.weight", "Q6_K"),
}
_FLOATS = {
    "self_attn.sinks": ("attn_sinks.weight", "F32"),
    "self_attn.q_a_norm.weight": ("attn_q_a_norm.weight", "F32"),
    "self_attn.kv_norm.weight": ("attn_kv_a_norm.weight", "F32"),
    "self_attn.compressor.kv_proj.weight": ("attn_compressor_kv.weight", "BF16"),
    "self_attn.compressor.gate_proj.weight": ("attn_compressor_gate.weight", "BF16"),
    "self_attn.compressor.kv_norm.weight": ("attn_compressor_norm.weight", "F32"),
    "self_attn.indexer.k_proj.weight": ("indexer.attn_k.weight", "BF16"),
    "self_attn.indexer.q_b_proj.weight": ("indexer.attn_q_b.weight", "BF16"),
    "self_attn.indexer.k_norm.weight": ("indexer.k_norm.weight", "F32"),
    "self_attn.indexer.weights_proj.weight": ("indexer.proj.weight", "BF16"),
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", "F32"),
    "attn_hc.fn": ("hc_attn_fn.weight", "F32"),
    "attn_hc.base": ("hc_attn_base.weight", "F32"),
    "attn_hc.scale": ("hc_attn_scale.weight", "F32"),
    "ffn_hc.fn": ("hc_ffn_fn.weight", "F32"),
    "ffn_hc.base": ("hc_ffn_base.weight", "F32"),
    "ffn_hc.scale": ("hc_ffn_scale.weight", "F32"),
    "mlp.gate.weight": ("ffn_gate_inp.weight", "F32"),
    "mlp.gate.e_score_correction_bias": ("exp_probs_b.bias", "F32"),
    "mlp.gate.e_score_correction_bias_vl": ("exp_probs_b_vl.bias", "F32"),
}
_EXPERT_TYPES = ["IQ1_S", "IQ2_XXS", "IQ1_S", "IQ1_S", "IQ2_XXS", "IQ1_S"]


def _build(tmp_path):
    config, primes, offsets = _config()
    from unsloth.models.deepseek_v41 import modeling as dsv41

    torch.manual_seed(0)
    model = dsv41.DeepseekV41TextForCausalLM(config).float()
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    tensors = {}
    dense = {}
    seed = [1]

    def nxt():
        seed[0] += 1
        return seed[0]

    def put_float(gguf_name, native_name, kind, value):
        value = value.float()
        if kind == "BF16":
            value = value.to(torch.bfloat16)
            tensors[gguf_name] = (
                "BF16",
                value.contiguous().view(torch.int16).numpy(),
                tuple(value.shape),
            )
        else:
            tensors[gguf_name] = ("F32", value.contiguous().numpy(), tuple(value.shape))
        dense[native_name] = value.float()

    def put_packed(
        gguf_name,
        native_name,
        kind,
        rows,
        cols,
        lead = (),
    ):
        n = int(np.prod(lead)) * rows if lead else rows
        packed = _packed(kind, n, cols, nxt())
        shape = (*lead, rows, cols)
        tensors[gguf_name] = (kind, packed.reshape(*lead, rows, -1).numpy(), shape)
        values = _dequant(kind, packed, shape)
        if native_name is not None:
            dense[native_name] = values
        return values

    H = config.hidden_size
    put_packed("token_embd.weight", "model.embed_tokens.weight", "Q6_K", _VOCAB, H)
    put_packed("output.weight", "lm_head.weight", "Q6_K", _VOCAB, H)
    put_float("output_norm.weight", "model.norm.weight", "F32", 1 + 0.1 * torch.randn(H))
    for layer in range(config.num_hidden_layers):
        p = f"model.layers.{layer}."
        for leaf, (gguf_leaf, kind) in _LINEARS.items():
            if p + leaf not in sd:
                continue
            rows, cols = sd[p + leaf].shape
            put_packed(f"blk.{layer}.{gguf_leaf}", p + leaf, kind, rows, cols)
        for leaf, (gguf_leaf, kind) in _FLOATS.items():
            if p + leaf not in sd:
                continue
            ref = sd[p + leaf]
            if leaf.endswith("norm.weight"):
                value = 1 + 0.1 * torch.randn_like(ref)
            elif leaf.endswith(".scale") or leaf.endswith(".base"):
                value = 0.5 * torch.randn_like(ref)
            elif "e_score_correction_bias" in leaf:
                value = 0.1 * torch.randn_like(ref)
            else:
                value = 0.05 * torch.randn_like(ref)
            put_float(f"blk.{layer}.{gguf_leaf}", p + leaf, kind, value)
        E, two_i, _ = sd[p + "mlp.experts.gate_up_proj"].shape
        I = two_i // 2
        kind = _EXPERT_TYPES[layer]
        down_kind = "IQ2_XXS" if kind == "IQ1_S" else "IQ1_S"
        gate = put_packed(f"blk.{layer}.ffn_gate_exps.weight", None, kind, I, H, lead = (E,))
        up = put_packed(f"blk.{layer}.ffn_up_exps.weight", None, kind, I, H, lead = (E,))
        dense[p + "mlp.experts.gate_up_proj"] = torch.cat([gate, up], dim = 1)
        put_packed(
            f"blk.{layer}.ffn_down_exps.weight",
            p + "mlp.experts.down_proj",
            down_kind,
            H,
            I,
            lead = (E,),
        )
        if p + "engram.q_weight" in sd:
            q = 1 + 0.1 * torch.randn_like(sd[p + "engram.q_weight"])
            k = 1 + 0.1 * torch.randn_like(sd[p + "engram.k_weight"])
            put_float(f"blk.{layer}.engram_gate.weight", p + "engram.q_weight", "F32", q * k)
            dense[p + "engram.k_weight"] = torch.ones_like(k)
    rows = sum(config.engram_num_embeddings)
    table = _packed("IQ4_NL", rows, config.engram_head_dim, 7)
    tensors["per_layer_token_embd.weight"] = (
        "IQ4_NL",
        table.numpy(),
        (rows, config.engram_head_dim),
    )
    decoded = _dequant("IQ4_NL", table, (rows, config.engram_head_dim))
    engram_rows, start = {}, 0
    for layer_id, n in zip(config.engram_layer_ids, config.engram_num_embeddings):
        engram_rows[layer_id] = decoded[start : start + n].clone()
        start += n
    missing = sorted(set(sd) - set(dense))
    assert not missing, missing
    paths = _write_split(tmp_path, config, primes, offsets, tensors)
    return paths, dense, engram_rows, config


def _metadata(config, primes, offsets):
    sizes = [p for layer in primes for per in layer for p in per]
    absolute, start = [], 0
    for layer_offsets, n in zip(offsets, config.engram_num_embeddings):
        absolute += [start + o for o in layer_offsets]
        start += n
    a = "deepseek41"
    L = config.num_hidden_layers
    return {
        f"{a}.block_count": ("u32", L),
        f"{a}.context_length": ("u32", config.max_position_embeddings),
        f"{a}.embedding_length": ("u32", config.hidden_size),
        f"{a}.attention.head_count": ("u32", config.num_attention_heads),
        f"{a}.attention.head_count_kv": ("u32", 1),
        f"{a}.rope.scaling.type": ("str", "yarn"),
        f"{a}.rope.scaling.factor": ("f32", config.rope_yarn_factor),
        f"{a}.rope.scaling.original_context_length": (
            "u32",
            config.rope_yarn_original_max_position_embeddings,
        ),
        f"{a}.rope.scaling.yarn_beta_fast": ("f32", config.rope_yarn_beta_fast),
        f"{a}.rope.scaling.yarn_beta_slow": ("f32", config.rope_yarn_beta_slow),
        f"{a}.rope.freq_base": ("f32", config.rope_theta),
        f"{a}.attention.layer_norm_rms_epsilon": ("f32", config.rms_norm_eps),
        f"{a}.expert_count": ("u32", config.n_routed_experts),
        f"{a}.expert_used_count": ("u32", config.num_experts_per_tok),
        f"{a}.expert_gating_func": ("u32", 4),
        f"{a}.attention.key_length": ("u32", config.head_dim),
        f"{a}.attention.value_length": ("u32", config.head_dim),
        f"{a}.rope.dimension_count": ("u32", config.qk_rope_head_dim),
        f"{a}.attention.q_lora_rank": ("u32", config.q_lora_rank),
        f"{a}.attention.sliding_window": ("u32", config.sliding_window),
        f"{a}.expert_feed_forward_length": ("u32", config.moe_intermediate_size),
        f"{a}.expert_shared_count": ("u32", 1),
        f"{a}.expert_weights_scale": ("f32", config.routed_scaling_factor),
        f"{a}.expert_weights_norm": ("bool", True),
        f"{a}.swiglu_clamp_exp": ("af32", [config.swiglu_limit] * L),
        f"{a}.swiglu_clamp_shexp": ("af32", [config.swiglu_limit] * L),
        f"{a}.attention.indexer.head_count": ("u32", config.index_n_heads),
        f"{a}.attention.indexer.key_length": ("u32", config.index_head_dim),
        f"{a}.attention.indexer.top_k": ("u32", config.index_topk),
        f"{a}.attention.output_group_count": ("u32", config.o_groups),
        f"{a}.attention.output_lora_rank": ("u32", config.o_lora_rank),
        # llama.cpp appends two zeros for the DSpark stages
        f"{a}.attention.compress_ratios": ("au32", list(config.compress_ratios) + [0, 0]),
        f"{a}.attention.compress_rope_freq_base": ("f32", config.compress_rope_theta),
        f"{a}.hyper_connection.count": ("u32", config.hc_mult),
        f"{a}.hyper_connection.sinkhorn_iterations": ("u32", config.hc_sinkhorn_iters),
        f"{a}.hyper_connection.epsilon": ("f32", config.hc_eps),
        f"{a}.attention.kv_source_layers": ("au32", list(config.kv_source_layer_ids)),
        f"{a}.attention.indexer.source_layers": ("au32", list(config.index_source_layer_ids)),
        f"{a}.attention.indexer.candidate_source_layer": ("u32", config.candidate_source_layer_id),
        f"{a}.attention.indexer.candidate_top_k_blocks": ("u32", config.candidate_topk_blocks),
        f"{a}.attention.indexer.candidate_block_size": ("u32", config.candidate_block_size),
        f"{a}.ple.layers": ("au32", list(config.engram_layer_ids)),
        f"{a}.ple.ngram_size": ("u32", config.engram_max_ngram_size),
        f"{a}.ple.heads_per_ngram": ("u32", config.engram_n_heads),
        f"{a}.embedding_length_per_layer_input": ("u32", config.engram_head_dim),
        f"{a}.ple.head_offsets": ("au64", absolute),
        f"{a}.ple.head_vocab_sizes": ("au64", sizes),
        f"{a}.engram.vocab_size": ("u32", config.engram_vocab_size),
        f"{a}.engram.pad_token_id": ("u32", config.engram_pad_token_id),
        f"{a}.engram.compressed_vocab_size": ("u32", config.engram_compressed_vocab_size),
        f"{a}.engram.token_map": ("au32", _TOKEN_MAP),
        "tokenizer.ggml.model": ("str", "gpt2"),
        "tokenizer.ggml.tokens": ("astr", [f"<t{i}>" for i in range(_VOCAB)]),
        "tokenizer.ggml.bos_token_id": ("u32", 0),
        "tokenizer.ggml.eos_token_id": ("u32", 1),
        "tokenizer.ggml.padding_token_id": ("u32", 2),
    }


def _write_one(path, kv, tensors, shard, count, total):
    w = gguf.GGUFWriter(str(path), "deepseek41")
    T = gguf.GGUFValueType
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
            sub = {"af32": T.FLOAT32, "au32": T.UINT32, "au64": T.UINT64}[kind]
            w.add_key_value(key, list(value), T.ARRAY, sub)
    if shard:
        # gguf-split writes general.* into the first shard only.
        w.kv_data[0].pop("general.architecture", None)
    w.add_uint16("split.no", shard)
    w.add_uint16("split.count", count)
    w.add_int32("split.tensors.count", total)
    for name, (kind, raw, shape) in tensors.items():
        w.add_tensor(name, raw, raw_shape = None, raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_split(tmp_path, config, primes, offsets, tensors):
    kv = _metadata(config, primes, offsets)
    table = {"per_layer_token_embd.weight": tensors.pop("per_layer_token_embd.weight")}
    shards = [{}, tensors, table]
    paths = [str(tmp_path / f"tiny-0000{i + 1}-of-00003.gguf") for i in range(3)]
    total = len(tensors) + 1
    for i, (path, part) in enumerate(zip(paths, shards)):
        _write_one(path, kv if i == 0 else {}, part, i, 3, total)
    return paths


def _gguf_load(paths, dtype = torch.float32):
    from transformers import AutoModelForCausalLM
    with gp.gguf_packed_load():
        model = AutoModelForCausalLM.from_pretrained(
            os.path.dirname(paths[0]),
            gguf_file = os.path.basename(paths[0]),
            dtype = dtype,
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    return model.eval()


def _reference(
    tmp_path,
    dense,
    engram_rows,
    config,
    dtype = torch.float32,
):
    from transformers import AutoModelForCausalLM
    from unsloth.models.deepseek_v41 import modeling as dsv41

    model = dsv41.DeepseekV41TextForCausalLM(config).float()
    missing, unexpected = model.load_state_dict(dense, strict = False)
    assert not missing and not unexpected, (missing, unexpected)
    for layer_id, rows in engram_rows.items():
        model.model.set_engram_table(layer_id, rows)
    # Earlier references keep their model.safetensors mapped; Windows refuses to overwrite it (os error 5).
    out = tempfile.mkdtemp(prefix = "dense_", dir = tmp_path)
    model.save_pretrained(out)
    loaded = AutoModelForCausalLM.from_pretrained(out, dtype = dtype).eval()
    loaded.bind_token_map(_TOKEN_MAP)
    return loaded


@pytest.fixture(scope = "module")
def fixture(tmp_path_factory):
    _skip_unless_supported()
    tmp = tmp_path_factory.mktemp("dsv41_gguf")
    return (tmp, *_build(tmp))


def test_reference_saves_while_an_earlier_reference_is_loaded(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    first = _reference(tmp, dense, engram_rows, config)
    second = _reference(tmp, dense, engram_rows, config)
    assert first is not second
    ids = torch.randint(3, _VOCAB, (1, 8), generator = torch.Generator().manual_seed(7))
    with torch.no_grad():
        torch.testing.assert_close(first(input_ids = ids).logits, second(input_ids = ids).logits)


def test_real_ud_iq1_s_names_all_map():
    _skip_unless_supported()
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_ARCHS, GGUF_ARCH_LOAD_HOOKS

    real = [
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "per_layer_token_embd.weight",
        "blk.0.attn_kv.weight",
        "blk.0.attn_kv_a_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_output_a.weight",
        "blk.0.attn_output_b.weight",
        "blk.0.attn_q_a.weight",
        "blk.0.attn_q_a_norm.weight",
        "blk.0.attn_q_b.weight",
        "blk.0.attn_sinks.weight",
        "blk.0.exp_probs_b.bias",
        "blk.0.exp_probs_b_vl.bias",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.hc_attn_base.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.0.hc_attn_scale.weight",
        "blk.0.hc_ffn_base.weight",
        "blk.0.hc_ffn_fn.weight",
        "blk.0.hc_ffn_scale.weight",
        "blk.1.engram_gate.weight",
        "blk.1.engram_kv.weight",
        "blk.2.attn_compressor_gate.weight",
        "blk.2.attn_compressor_kv.weight",
        "blk.2.attn_compressor_norm.weight",
        "blk.2.indexer.attn_k.weight",
        "blk.2.indexer.attn_q_b.weight",
        "blk.2.indexer.k_norm.weight",
        "blk.2.indexer.proj.weight",
    ]
    config, _, _ = _config()
    from unsloth.models.deepseek_v41 import modeling as dsv41

    params = set(dict(dsv41.DeepseekV41TextForCausalLM(config).named_parameters()))
    mapping = copy.deepcopy(EXTRA_GGUF_ARCHS["deepseek41"](config))
    renamings = [m for m in mapping if isinstance(m, WeightRenaming)]
    converters = [m for m in mapping if isinstance(m, WeightConverter)]
    kept_out = GGUF_ARCH_LOAD_HOOKS["deepseek41"][0]
    for name in real:
        if name in kept_out:
            continue
        target = rename_source_key(name, renamings, converters)[0]
        assert target in params, (name, target)


def test_config_from_the_gguf_metadata(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    from transformers import AutoConfig

    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(
            os.path.dirname(paths[0]), gguf_file = os.path.basename(paths[0])
        )
    assert got.model_type == "deepseek_v41_text"
    for field in (
        "vocab_size",
        "hidden_size",
        "moe_intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "head_dim",
        "qk_rope_head_dim",
        "q_lora_rank",
        "o_lora_rank",
        "o_groups",
        "n_routed_experts",
        "num_experts_per_tok",
        "sliding_window",
        "compress_ratios",
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "index_n_heads",
        "index_head_dim",
        "index_topk",
        "candidate_source_layer_id",
        "candidate_topk_blocks",
        "candidate_block_size",
        "hc_mult",
        "hc_sinkhorn_iters",
        "engram_layer_ids",
        "engram_num_embeddings",
        "engram_max_ngram_size",
        "engram_vocab_size",
        "engram_n_heads",
        "engram_head_dim",
        "engram_compressed_vocab_size",
        "scoring_func",
        "norm_topk_prob",
        "rope_yarn_factor",
        "rope_yarn_original_max_position_embeddings",
    ):
        assert getattr(got, field) == getattr(config, field), field
    for field in (
        "rms_norm_eps",
        "hc_eps",
        "routed_scaling_factor",
        "rope_theta",
        "compress_rope_theta",
        "swiglu_limit",
    ):
        assert getattr(got, field) == pytest.approx(getattr(config, field), rel = 1e-6), field


def test_packed_load_matches_the_dense_checkpoint(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    from unsloth.models.deepseek_v41 import modeling as dsv41

    model = _gguf_load(paths)
    census = model._unsloth_gguf_packed_census
    L = config.num_hidden_layers
    assert census["packed_experts"] == 2 * L
    assert census["types"]["IQ1_S"] + census["types"]["IQ2_XXS"] == 2 * L
    for layer in model.model.layers:
        assert type(layer.self_attn.o_a_proj) is dsv41.DeepseekV41GroupedLinear
        assert type(layer.self_attn.q_b_proj).__name__ == "UnslothGGUFLinear"
        assert layer.mlp.experts.gate_up_proj.packed_format == "gguf"
    got = dict(model.named_parameters())
    checked = set()
    for name, module in model.named_modules():
        if getattr(type(module), "_unsloth_gguf_packed_linear", False):
            assert torch.equal(
                module.dequantize_weight(torch.float32), dense[name + ".weight"]
            ), name
            checked.add(name + ".weight")
    for name, want in dense.items():
        if name in checked:
            continue
        param = got[name]
        if getattr(param, "packed_format", None) == "gguf":
            value = param.dequantize(dtype = torch.float32)
        else:
            value = param.float()
        assert torch.equal(value, want), name
        checked.add(name)
    assert checked == set(dense)
    for layer_id, rows in engram_rows.items():
        table = model.model.engram_tables[str(layer_id)]
        store = table.frozen_table_store
        assert store.planes["weight"].st_dtype == "GGUF_IQ4_NL"
        ids = torch.tensor([0, rows.shape[0] - 1, 5, 5])
        assert torch.equal(store.gather(ids), rows[ids])
    reference = _reference(tmp, dense, engram_rows, config)
    ids = torch.randint(3, _VOCAB, (2, 24), generator = torch.Generator().manual_seed(1))
    before = dict(dsv41.DSV41_STATS)
    with torch.no_grad():
        want = reference(input_ids = ids).logits
        got_logits = model(input_ids = ids).logits
    assert (
        dsv41.DSV41_STATS["experts_packed_grouped"] > before["experts_packed_grouped"]
        or model.model.layers[0].mlp.experts.__class__.forward
        is not dsv41._DeepseekV41Experts.forward
    )
    torch.testing.assert_close(
        got_logits, want, rtol = 1e-5, atol = _LOGIT_TOL * float(want.abs().max())
    )


def _lora(model):
    import peft

    torch.manual_seed(3)
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = [
            "q_a_proj",
            "q_b_proj",
            "kv_proj",
            "o_b_proj",
            "wkv",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        init_lora_weights = False,
    )
    return peft.get_peft_model(model, config)


def test_lora_grads_match_and_adapter_reloads(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    import peft

    packed = _lora(_gguf_load(paths)).train()
    reference = _lora(_reference(tmp, dense, engram_rows, config)).train()
    ids = torch.randint(3, _VOCAB, (2, 20), generator = torch.Generator().manual_seed(2))
    losses = []
    for model in (packed, reference):
        out = model(input_ids = ids, labels = ids)
        out.loss.backward()
        losses.append(out.loss.detach())
    torch.testing.assert_close(losses[0], losses[1], rtol = 1e-5, atol = 1e-5)
    grads = {n: p.grad for n, p in reference.named_parameters() if p.requires_grad}
    assert {n for n, g in grads.items() if g is None} == {n for n in grads if ".indexer." in n}
    nonzero = 0
    for name, param in packed.named_parameters():
        if not param.requires_grad:
            continue
        want = grads[name]
        if want is None:
            assert param.grad is None, name
            continue
        assert param.grad is not None and param.grad.abs().sum() > 0, name
        nonzero += 1
        _assert_grad_close(param.grad, want, name)
    assert nonzero == sum(g is not None for g in grads.values()) >= 30
    packed.eval()
    with torch.no_grad():
        want = packed(input_ids = ids).logits
    packed.save_pretrained(tmp / "adapter")
    assert os.path.exists(tmp / "adapter" / "adapter_model.safetensors")
    reloaded = peft.PeftModel.from_pretrained(
        _gguf_load(paths), tmp / "adapter", torch_device = "cpu"
    ).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, want, rtol = 0, atol = 0)


def test_dense_reference_tracks_float64(fixture):
    """The fp32 dense reference must stay within half the tolerances of fp64, else rounding order steers the fixture."""
    tmp, paths, dense, engram_rows, config = fixture
    ids = torch.randint(3, _VOCAB, (2, 20), generator = torch.Generator().manual_seed(2))
    logits, grads = [], []
    for dtype in (torch.float32, torch.float64):
        model = _lora(_reference(tmp, dense, engram_rows, config)).to(dtype).train()
        out = model(input_ids = ids, labels = ids)
        out.loss.backward()
        logits.append(out.logits.detach().double())
        grads.append(
            {n: p.grad.double() for n, p in model.named_parameters() if p.grad is not None}
        )
    gap = float((logits[0] - logits[1]).abs().max() / logits[1].abs().max())
    assert gap < _LOGIT_TOL / 2, gap
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) >= 30
    for name, want in grads[1].items():
        gap = float((grads[0][name] - want).abs().max() / want.abs().max())
        assert gap < _GRAD_TOL / 2, (name, gap)


def test_engram_table_is_never_loaded(fixture, monkeypatch):
    tmp, paths, dense, engram_rows, config = fixture
    import transformers.integrations.gguf.reader as reader

    original, read = reader.load_gguf_state_dict, []

    def spy(header, *args, **kwargs):
        read.extend(info.name for info in header.tensors)
        return original(header, *args, **kwargs)

    monkeypatch.setattr(reader, "load_gguf_state_dict", spy)
    model = _gguf_load(paths)
    assert "blk.0.ffn_gate_exps.weight" in read
    assert "per_layer_token_embd.weight" not in read
    assert model.model.engram_tables["1"].is_bound


def test_folded_engram_key_is_one(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    from unsloth.models.gguf_packed_archs import deepseek41_after_gguf_load

    from transformers import AutoModelForCausalLM

    with gp.gguf_packed_load():
        model, info = AutoModelForCausalLM.from_pretrained(
            os.path.dirname(paths[0]),
            gguf_file = os.path.basename(paths[0]),
            dtype = torch.float32,
            quantization_config = gp.gguf_packed_quantization_config(),
            output_loading_info = True,
        )
    assert not [k for k in info["missing_keys"] if k.endswith(".engram.k_weight")], info[
        "missing_keys"
    ]
    keys = [p for n, p in model.named_parameters() if n.endswith(".engram.k_weight")]
    assert len(keys) == len(config.engram_layer_ids)
    assert all(torch.equal(k, torch.ones_like(k)) for k in keys)
    with torch.no_grad():
        for k in keys:
            k.fill_(2.0)
    deepseek41_after_gguf_load(model)
    assert all(torch.equal(k, torch.ones_like(k)) for k in keys)


def test_engram_layout_mismatch_is_refused(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    from unsloth.models.gguf_packed_archs import deepseek41_finish_gguf_load
    from transformers.integrations.gguf.reader import read_gguf_metadata

    model = _gguf_load(paths)
    metadata = read_gguf_metadata(paths[0])[0]
    metadata["deepseek41.ple.head_offsets"] = [
        o + 1 for o in metadata["deepseek41.ple.head_offsets"]
    ]
    with pytest.raises(ValueError, match = "engram head layout"):
        deepseek41_finish_gguf_load(model, paths, metadata)


def test_grouped_expert_route_matches_the_per_expert_loop(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    from unsloth.models.deepseek_v41 import modeling as dsv41

    model = _gguf_load(paths)
    experts = model.model.layers[0].mlp.experts
    x = torch.randn(7, config.hidden_size, requires_grad = True)
    idx = torch.randint(
        0, config.n_routed_experts, (7, 2), generator = torch.Generator().manual_seed(4)
    )
    w = torch.rand(7, 2)
    out = dsv41._DeepseekV41Experts.forward(experts, x, idx, w)
    out.sum().backward()
    gx = x.grad.clone()
    x.grad = None
    gate_up = experts.gate_up_proj.dequantize(dtype = torch.float32)
    down = experts.down_proj.dequantize(dtype = torch.float32)
    want = torch.zeros_like(out)
    for t in range(7):
        for k in range(2):
            e = int(idx[t, k])
            act = experts._apply_gate(x[t] @ gate_up[e].t())
            want[t] += w[t, k] * (act @ down[e].t())
    assert dsv41.DSV41_STATS["experts_packed_grouped"] > 0
    torch.testing.assert_close(out, want, rtol = 1e-5, atol = 1e-6 * float(want.abs().max()))
    want.sum().backward()
    torch.testing.assert_close(gx, x.grad, rtol = 1e-5, atol = 1e-6 * float(x.grad.abs().max()))


def test_evicted_packed_weights_keep_their_shape(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    model = _gguf_load(paths)
    attn = model.model.layers[0].self_attn.q_b_proj
    experts = model.model.layers[0].mlp.experts
    shape, dims = attn.shape, experts.gate_up_proj.packed_dims()
    attn.weight_packed.data = torch.empty(0, dtype = torch.uint8)
    experts.gate_up_proj.data = torch.empty(0, dtype = torch.uint8)
    assert attn.shape == shape
    assert attn.weight.device.type == "meta" and tuple(attn.weight.shape) == tuple(shape)
    assert experts.gate_up_proj.packed_dims() == dims
    # Trainer's model.to(device) reaches evicted stacks; a copy forces the rebuild path a device move takes.
    assert experts.gate_up_proj.to(torch.device("cpu"), copy = True) is experts.gate_up_proj
    experts.to(torch.device("cpu"))
    assert experts.gate_up_proj.numel() == 0 and experts.gate_up_proj.packed_dims() == dims
    state = experts.state_dict()
    assert state["gate_up_proj"].numel() == 0 and state["gate_up_proj"].packed_dims() == dims
    clone = copy.deepcopy(experts.gate_up_proj)
    assert (
        clone.numel() == 0
        and clone.packed_dims() == dims
        and clone.ggml_type == experts.gate_up_proj.ggml_type
        and clone.packed_scales is not experts.gate_up_proj.packed_scales
    )
    resident = model.model.layers[1].mlp.experts.down_proj
    assert torch.equal(
        resident.detach().as_subclass(torch.Tensor), resident.as_subclass(torch.Tensor)
    )
    moved = resident.to(torch.device("cpu"), copy = True)
    assert type(moved) is type(resident) and moved.data_ptr() != resident.data_ptr()
    assert torch.equal(moved.as_subclass(torch.Tensor), resident.as_subclass(torch.Tensor))


def test_offload_load_keeps_packed_layers_off_the_disk_tier(monkeypatch):
    disk = pytest.importorskip("unsloth_zoo.block_swap_disk")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK", "auto")
    with gp.gguf_packed_no_disk_spill():
        assert disk.disk_tier_reason() == "UNSLOTH_OFFLOAD_DISK=0"
    assert os.environ["UNSLOTH_OFFLOAD_DISK"] == "auto"
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK")
    with gp.gguf_packed_no_disk_spill():
        pass
    assert "UNSLOTH_OFFLOAD_DISK" not in os.environ
    with gp.gguf_packed_no_disk_spill(False):
        assert "UNSLOTH_OFFLOAD_DISK" not in os.environ


def test_routed_expert_lora_on_packed_stacks_matches_dense(fixture):
    tmp, paths, dense, engram_rows, config = fixture
    import peft

    def wrap(model):
        torch.manual_seed(5)
        return peft.get_peft_model(
            model,
            peft.LoraConfig(
                r = 4,
                lora_alpha = 8,
                target_modules = ["q_a_proj"],
                init_lora_weights = False,
                target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            ),
        ).train()

    packed = wrap(_gguf_load(paths))
    reference = wrap(_reference(tmp, dense, engram_rows, config))
    ids = torch.randint(3, _VOCAB, (2, 16), generator = torch.Generator().manual_seed(6))
    losses = []
    for model in (packed, reference):
        out = model(input_ids = ids, labels = ids)
        out.loss.backward()
        losses.append(out.loss.detach())
    torch.testing.assert_close(losses[0], losses[1], rtol = 1e-5, atol = 1e-5)
    want = {n: p.grad for n, p in reference.named_parameters() if p.requires_grad}
    experts = 0
    for name, param in packed.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None and want[name] is not None, name
        experts += ".experts." in name
        _assert_grad_close(param.grad, want[name], name)
    assert experts == 4 * config.num_hidden_layers


def test_config_reads_the_optional_keys_like_llama_cpp():
    from unsloth.models.gguf_packed_archs import _deepseek41_config

    config, primes, offsets = _config()
    kv = {k: v for k, (_, v) in _metadata(config, primes, offsets).items()}
    want = _deepseek41_config(kv, ())
    assert want["swiglu_limit"] == config.swiglu_limit
    del kv["deepseek41.swiglu_clamp_shexp"]
    assert _deepseek41_config(kv, ()) == want
    kv["deepseek41.expert_weights_scale"] = 0.0
    assert _deepseek41_config(kv, ())["routed_scaling_factor"] == 1.0


def test_config_rope_scaling_is_optional_like_llama_cpp():
    from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig
    from unsloth.models.gguf_packed_archs import _deepseek41_config

    config, primes, offsets = _config()
    kv = {k: v for k, (_, v) in _metadata(config, primes, offsets).items()}
    want = _deepseek41_config(kv, ())["rope_scaling"]
    # llama.cpp defaults the YaRN betas to 32 / 1 when the file omits them.
    for key in ("yarn_beta_fast", "yarn_beta_slow"):
        del kv[f"deepseek41.rope.scaling.{key}"]
    assert _deepseek41_config(kv, ())["rope_scaling"] == want
    # No RoPE scaling: plain RoPE on every layer, not the config's 16x YaRN default.
    for key in ("type", "factor", "original_context_length"):
        del kv[f"deepseek41.rope.scaling.{key}"]
    scaling = _deepseek41_config(kv, ())["rope_scaling"]
    got = DeepseekV41TextConfig(rope_scaling = scaling)
    assert got.rope_yarn_factor == 1.0 and got.rope_yarn_original_max_position_embeddings == 0
    kv["deepseek41.rope.scaling.type"] = "none"
    assert _deepseek41_config(kv, ())["rope_scaling"] == scaling
    kv["deepseek41.rope.scaling.type"] = "linear"
    with pytest.raises(NotImplementedError, match = "linear"):
        _deepseek41_config(kv, ())
