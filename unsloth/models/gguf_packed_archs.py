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

"""GGUF -> transformers weight mappings for architectures transformers' GGUF quantizer does not map itself
(it maps qwen35, qwen35moe and lfm2), in its own WeightRenaming / WeightConverter terms. Each mirrors what
transformers' legacy loader does to the same file (`modeling_gguf_pytorch_utils` TENSOR_PROCESSORS), with
row permutations kept on the packed blocks. Imported only on transformers >= 5.18."""

import torch
from transformers.core_model_loading import ConversionOps, WeightConverter, WeightRenaming
from transformers.integrations.gguf.gguf_conversion_mapping import (
    DENSE_DECODER_RENAMINGS,
    ConcatenateRows,
    PermuteRows,
    SubtractOne,
    Unsqueeze,
)

__all__ = [
    "EXTRA_GGUF_ARCHS",
    "EXTRA_GGUF_CONFIG_ARCHS",
    "EXTRA_GGUF_IGNORE_MERGES",
    "EXTRA_GGUF_NFC",
    "EXTRA_GGUF_PREPENDED_BOS",
    "EXTRA_GGUF_PRE_TOKENIZER_SPLITS",
    "EXTRA_GGUF_PRE_TOKENIZER_SPLIT_SEQUENCES",
    "GGUF_PRE_TOKENIZER_CORRECTIONS",
    "GPT2_SPLIT_GGUF_PRE_TOKENIZERS",
    "gguf_stripped_specials",
    "GGUF_ARCH_LOAD_HOOKS",
    "GGUF_ARCH_DROPPED_TENSORS",
]

_NORMS = [
    WeightRenaming(r"^output_norm\.", "model.norm."),
    WeightRenaming(r"\.attn_norm\.", ".input_layernorm."),
]
_QK_NORMS = [
    WeightRenaming(r"\.attn_q_norm\.", ".self_attn.q_norm."),
    WeightRenaming(r"\.attn_k_norm\.", ".self_attn.k_norm."),
]


def _text(config):
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def _rope_unpermute(rows, n_head):
    """Row order that undoes llama.cpp's q / k interleave (legacy `_reverse_permute_weights`)."""
    dim = rows // n_head // 2
    return torch.arange(rows, device = "cpu").reshape(n_head, dim, 2).transpose(1, 2).reshape(-1)


def _permuted_qk(heads, kv_heads, head_dim):
    return [
        WeightConverter(
            source_patterns = rf"self_attn\.{leaf}\.weight",
            target_patterns = f"self_attn.{leaf}.weight",
            operations = [PermuteRows(_rope_unpermute(n_head * head_dim, n_head))],
        )
        for leaf, n_head in (("q_proj", heads), ("k_proj", kv_heads))
    ]


def _llama(config):
    text = _text(config)
    heads, kv_heads = text.num_attention_heads, text.num_key_value_heads
    head_dim = getattr(text, "head_dim", None) or text.hidden_size // heads
    renamings = (
        DENSE_DECODER_RENAMINGS
        + _NORMS
        + [WeightRenaming(r"\.ffn_norm\.", ".post_attention_layernorm.")]
    )
    return renamings + _permuted_qk(heads, kv_heads, head_dim)


def _plain_decoder(config):
    """qwen2 / mistral: llama.cpp only renames (no q / k interleave)."""
    return (
        DENSE_DECODER_RENAMINGS
        + _NORMS
        + [WeightRenaming(r"\.ffn_norm\.", ".post_attention_layernorm.")]
    )


def _qwen3(config):
    return _plain_decoder(config) + _QK_NORMS


def _routed_experts(shared = False):
    renamings = [
        WeightRenaming(r"\.ffn_gate_inp\.", ".mlp.gate."),
        WeightRenaming(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
    ]
    converters = [
        # gate first, up second, as transformers chunks gate_up_proj.
        WeightConverter(
            source_patterns = [r"\.ffn_gate_exps\.weight", r"\.ffn_up_exps\.weight"],
            target_patterns = ".mlp.experts.gate_up_proj",
            operations = [ConcatenateRows(dim = 1)],
        )
    ]
    if shared:
        renamings += [
            WeightRenaming(r"\.ffn_gate_inp_shexp\.", ".mlp.shared_expert_gate."),
            WeightRenaming(r"\.ffn_gate_shexp\.", ".mlp.shared_expert.gate_proj."),
            WeightRenaming(r"\.ffn_up_shexp\.", ".mlp.shared_expert.up_proj."),
            WeightRenaming(r"\.ffn_down_shexp\.", ".mlp.shared_expert.down_proj."),
        ]
        converters.append(
            WeightConverter(
                source_patterns = "mlp.shared_expert_gate.weight",
                target_patterns = "mlp.shared_expert_gate.weight",
                operations = [Unsqueeze(0, expected_ndim = 2)],
            )
        )
    return renamings, converters


def _qwen3moe(config):
    renamings, converters = _routed_experts()
    return _qwen3(config) + renamings + converters


def _gguf_rope_parameters(
    metadata,
    prefix,
    theta,
    arch,
    truncate = None,
):
    kind = str(metadata.get(f"{prefix}.rope.scaling.type", "none") or "none").lower()
    if kind == "none":
        return {"rope_type": "default", "rope_theta": theta}

    def get(name, default = None):
        value = metadata.get(f"{prefix}.rope.scaling.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has {kind} RoPE scaling but no `{prefix}.rope.scaling.{name}`."
            )
        return value

    if kind == "linear":
        return {"rope_type": "linear", "rope_theta": theta, "factor": float(get("factor"))}
    if kind != "yarn":
        raise NotImplementedError(f"Unsloth: {arch} GGUF with RoPE scaling {kind!r}.")
    rope = {
        "rope_type": "yarn",
        "rope_theta": theta,
        "factor": float(get("factor")),
        "original_max_position_embeddings": int(get("original_context_length")),
        "beta_fast": float(get("yarn_beta_fast", 32.0)),
        "beta_slow": float(get("yarn_beta_slow", 1.0)),
    }
    # No yarn_attn_factor: llama.cpp recomputes the YaRN scale from `factor` for these archs.
    truncate = metadata.get(f"{prefix}.rope.scaling.yarn_truncate", truncate)
    if truncate is not None:
        rope["truncate"] = bool(truncate)
    return rope


def _qwen3moe_config(metadata, tensor_names):
    """Reads expert_feed_forward_length itself: transformers' legacy GGUF reader drops it."""
    prefix = "qwen3moe"

    def get(name, default = None):
        value = metadata.get(f"{prefix}.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has no `{prefix}.{name}`, which the Qwen3-MoE config needs."
            )
        return value

    vocab = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, int):
        vocab = len(vocab) if isinstance(vocab, (list, tuple)) else None
    heads = get("attention.head_count")
    layers = int(get("block_count"))
    widths = metadata.get(f"{prefix}.expert_feed_forward_length")
    if widths is None:
        widths = [
            int(width) // int(get("expert_used_count"))
            for width in _per_layer(get("feed_forward_length"), layers)
        ]
    widths = {int(width) for width in _per_layer(widths, layers)[:layers]}
    if len(widths) != 1:
        raise NotImplementedError(
            f"Unsloth: Qwen3-MoE GGUF with per-layer expert widths {sorted(widths)}."
        )
    config = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": get("embedding_length"),
        "num_hidden_layers": layers,
        "max_position_embeddings": get("context_length"),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "num_attention_heads": heads,
        "num_key_value_heads": get("attention.head_count_kv"),
        "head_dim": get("attention.key_length", get("embedding_length") // heads),
        "rope_parameters": _gguf_rope_parameters(
            metadata, prefix, get("rope.freq_base"), "Qwen3-MoE"
        ),
        "num_experts": get("expert_count"),
        "num_experts_per_tok": get("expert_used_count"),
        "moe_intermediate_size": widths.pop(),
        # llama.cpp renormalizes selected expert weights for qwen3moe.
        "norm_topk_prob": True,
        # Metadata-only first shard has no tensor names: assume untied.
        "tie_word_embeddings": bool(tensor_names) and "output.weight" not in tensor_names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    if vocab is None:
        config.pop("vocab_size")
    if (feed_forward := metadata.get(f"{prefix}.feed_forward_length")) is not None:
        config["intermediate_size"] = feed_forward
    return config


def _qwen2moe(config):
    renamings, converters = _routed_experts(shared = True)
    return _plain_decoder(config) + renamings + converters


def _gemma(config):
    """gemma2 / gemma3 text: llama.cpp stores every norm as `w + 1`."""
    renamings = DENSE_DECODER_RENAMINGS + [
        WeightRenaming(r"\.post_attention_norm\.", ".post_attention_layernorm."),
        WeightRenaming(r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
        WeightRenaming(r"\.post_ffw_norm\.", ".post_feedforward_layernorm."),
    ]
    offset = [
        WeightConverter(
            source_patterns = r"^output_norm\.weight",
            target_patterns = "model.norm.weight",
            operations = [SubtractOne()],
        )
    ]
    for gguf_leaf, hf_leaf in (
        ("attn_norm", "input_layernorm"),
        ("attn_q_norm", "self_attn.q_norm"),
        ("attn_k_norm", "self_attn.k_norm"),
    ):
        offset.append(
            WeightConverter(
                source_patterns = rf"\.{gguf_leaf}\.weight",
                target_patterns = f".{hf_leaf}.weight",
                operations = [SubtractOne()],
            )
        )
    for hf_leaf in (
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ):
        offset.append(
            WeightConverter(
                source_patterns = rf"{hf_leaf}\.weight",
                target_patterns = f"{hf_leaf}.weight",
                operations = [SubtractOne()],
            )
        )
    return renamings + offset


# ----------------------------------------------------------------------------------------------------------
# Inkling 2 (`inkling2` = Small, `inkling2_loop` = Mini): llama.cpp's conversion/inkling2.py writes the text
# backbone under ggml leaf names. Beyond the renames it changes four things, each undone here on the values it
# stores (every one of them F32 in the file, or rows only, so the quantized linears and expert stacks stay packed):
#   1. the dynamic short convolutions of the full-attention layers store `static_weight` (K, C) as its flipped
#      transpose; the static ones store `conv1d.weight` (C, 1, K) squeezed to (C, K);
#   2. `relative_position_bias.proj` (d_rel, extent) is stored transposed;
#   3. the unembedding keeps the padded vocabulary rows, which transformers' lm_head drops;
#   4. the loop model's message queries, one (L, 4, H) parameter, are stored per loop layer as (4, H).
# ----------------------------------------------------------------------------------------------------------


def _one(input_dict):
    tensor = next(iter(input_dict.values()))
    return tensor[0] if isinstance(tensor, list) else tensor


class _TransposeFlip(ConversionOps):
    """`t.T.flip(0)`: undoes the `flip(0).T` llama.cpp applies to a dynamic short convolution's static kernel."""

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        return {target_patterns[0]: _one(input_dict).t().flip(0).contiguous()}


class _Transpose(ConversionOps):
    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        return {target_patterns[0]: _one(input_dict).t().contiguous()}


class _KeepRows(ConversionOps):
    """The first `rows` rows; safe on packed blocks (a block never spans two rows)."""

    supports_packed = True

    def __init__(self, rows):
        self.rows = int(rows)

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        return {target_patterns[0]: _one(input_dict)[: self.rows].contiguous()}


class _StackSources(ConversionOps):
    """One tensor per source pattern, stacked on a new leading axis in pattern order."""

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        tensors = []
        for pattern in source_patterns:
            value = input_dict[pattern]
            tensors.append(value[0] if isinstance(value, list) else value)
        return {target_patterns[0]: torch.stack(tensors, dim = 0).contiguous()}


def _inkling2(config):
    # Packed weight loads only (GPU and CPU; the tokenizer reads the config builder alone): older transformers
    # lack the 5.24 layout and would fail later on shape mismatches.
    from .inkling2 import raise_if_inkling2_unsupported

    raise_if_inkling2_unsupported()
    text = _text(config)
    renamings = [
        WeightRenaming(r"^token_embd_norm\.", "model.embed_tokens.embed_norm."),
        WeightRenaming(r"^token_embd\.", "model.embed_tokens."),
        WeightRenaming(r"^output_norm\.", "model.norm."),
        WeightRenaming(r"^output_res_query\.weight", "model.final_input.query"),
        WeightRenaming(r"^blk\.", "model.layers."),
        WeightRenaming(r"\.attn_q\.", ".self_attn.q_proj.linear."),
        WeightRenaming(r"\.attn_k\.", ".self_attn.k_proj.linear."),
        WeightRenaming(r"\.attn_v\.", ".self_attn.v_proj.linear."),
        WeightRenaming(r"\.attn_output\.", ".self_attn.o_proj.linear."),
        WeightRenaming(r"\.attn_gate\.", ".self_attn.o_proj.gate_proj."),
        WeightRenaming(r"\.attn_sink_proj\.", ".self_attn.sink_proj."),
        WeightRenaming(r"\.attn_rel\.", ".self_attn.relative_position_bias.linear."),
        WeightRenaming(r"\.attn_q_clip\.weight", ".self_attn.q_proj.norm.scale"),
        WeightRenaming(r"\.attn_rel_clip\.weight", ".self_attn.relative_position_bias.norm.scale"),
        WeightRenaming(r"\.attn_k_conv_proj\.", ".self_attn.k_proj.sconv.weight_proj."),
        WeightRenaming(r"\.attn_v_conv_proj\.", ".self_attn.v_proj.sconv.weight_proj."),
        WeightRenaming(r"\.attn_norm\.", ".input_layernorm."),
        WeightRenaming(r"\.attn_q_inp_norm\.", ".q_input_layernorm."),
        WeightRenaming(r"\.attn_k_inp_norm\.", ".k_input_layernorm."),
        WeightRenaming(r"\.attn_v_inp_norm\.", ".v_input_layernorm."),
        WeightRenaming(r"\.ffn_norm\.", ".post_attention_layernorm."),
        WeightRenaming(r"\.attn_res_query\.weight", ".attention_input.query"),
        WeightRenaming(r"\.ffn_res_query\.weight", ".mlp_input.query"),
        WeightRenaming(r"\.ffn_gate_inp\.", ".mlp.gate."),
        WeightRenaming(r"\.exp_probs_b\.bias", ".mlp.gate.e_score_correction_bias"),
        WeightRenaming(r"\.ffn_gate_up_exps\.weight", ".mlp.experts.gate_up_proj"),
        WeightRenaming(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
    ]
    converters = [
        WeightConverter(
            source_patterns = r"^output\.weight",
            target_patterns = "lm_head.weight",
            operations = [_KeepRows(text.unpadded_vocab_size)],
        ),
        WeightConverter(
            source_patterns = r"\.attn_rel_bias\.weight",
            target_patterns = ".self_attn.relative_position_bias.proj",
            operations = [_Transpose()],
        ),
        WeightConverter(
            source_patterns = r"\.attn_post_conv\.weight",
            target_patterns = ".post_attention_convolution.conv1d.weight",
            operations = [Unsqueeze(1)],
        ),
        WeightConverter(
            source_patterns = r"\.ffn_post_conv\.weight",
            target_patterns = ".post_mlp_convolution.conv1d.weight",
            operations = [Unsqueeze(1)],
        ),
    ]
    # Sliding-window layers hold a static short convolution, the full-attention ones a dynamic one.
    for layer, kind in enumerate(text.layer_types):
        for proj in ("k", "v"):
            source = rf"\.layers\.{layer}\.attn_{proj}_conv\.weight"
            if kind == "hybrid_sliding":
                target, operations = (
                    f".layers.{layer}.self_attn.{proj}_proj.sconv.conv1d.weight",
                    [Unsqueeze(1)],
                )
            else:
                target, operations = (
                    f".layers.{layer}.self_attn.{proj}_proj.sconv.static_weight",
                    [_TransposeFlip()],
                )
            converters.append(
                WeightConverter(
                    source_patterns = source, target_patterns = target, operations = operations
                )
            )
    return renamings + converters


def _inkling2_loop(config):
    from .inkling2 import raise_if_inkling2_unsupported

    raise_if_inkling2_unsupported()  # before reading the 5.24 loop config fields
    text = _text(config)
    renamings = []
    for gguf_leaf, hf_leaf in (("q", "q"), ("k", "k"), ("v", "v"), ("ffn", "mlp")):
        renamings += [
            WeightRenaming(
                rf"\.loop_{gguf_leaf}_ctrl_down\.", f".{hf_leaf}_message_gate.down_proj."
            ),
            WeightRenaming(
                rf"\.loop_{gguf_leaf}_ctrl_forget\.", f".{hf_leaf}_message_gate.forget_gate_proj."
            ),
            WeightRenaming(
                rf"\.loop_{gguf_leaf}_ctrl_gain\.", f".{hf_leaf}_message_gate.message_gate_proj."
            ),
        ]
    loop_layers = range(text.loop_layer_index_start, text.loop_layer_index_end)
    queries = WeightConverter(
        source_patterns = [
            rf"^model\.layers\.{layer}\.loop_msg_query\.weight" for layer in loop_layers
        ],
        target_patterns = "model.message_input.query",
        operations = [_StackSources()],
    )
    return _inkling2(config) + renamings + [queries]


def _gguf_values(
    metadata,
    prefix,
    name,
    default = None,
):
    value = metadata.get(f"{prefix}.{name}", default)
    if value is None:
        raise KeyError(
            f"Unsloth: the GGUF has no `{prefix}.{name}`, which the {prefix} config needs."
        )
    return value


def _per_layer(value, layers):
    return list(value) if isinstance(value, (list, tuple)) else [value] * layers


def _inkling2_config(
    metadata,
    tensor_names,
    prefix = "inkling2",
):
    """transformers' Inkling 2 text config from the GGUF metadata llama.cpp writes (conversion/inkling2.py)."""
    get = lambda name, default = None: _gguf_values(metadata, prefix, name, default)  # noqa: E731
    layers = get("block_count")
    sliding = [bool(v) for v in _per_layer(get("attention.sliding_window_pattern"), layers)]
    heads = _per_layer(get("attention.head_count"), layers)
    kv_heads = _per_layer(get("attention.head_count_kv"), layers)

    def pick(values, want_sliding):
        chosen = {v for v, s in zip(values, sliding) if s == want_sliding}
        if len(chosen) > 1:
            raise NotImplementedError(
                f"Unsloth: Inkling 2 GGUF with mixed per-layer head counts {values}."
            )
        return chosen.pop() if chosen else values[0]

    if int(metadata.get(f"{prefix}.expert_gating_func", 2)) != 2:
        raise NotImplementedError(
            "Unsloth: Inkling 2 GGUFs route with sigmoid scores; this file does not."
        )
    head_dim = get("attention.key_length")
    softcap = float(get("final_logit_softcapping"))
    if not softcap:
        raise NotImplementedError(
            "Unsloth: Inkling 2 GGUF without a final logit softcap; transformers' Inkling 2 always applies one."
        )
    config = {
        "model_type": f"{prefix}_text",
        "architectures": [
            "Inkling2LoopForCausalLM" if prefix == "inkling2_loop" else "Inkling2ForCausalLM"
        ],
        "vocab_size": get("vocab_size"),
        "unpadded_vocab_size": get("vocab_size_unpadded"),
        "hidden_size": get("embedding_length"),
        "num_hidden_layers": layers,
        "num_attention_heads": pick(heads, False),
        "num_key_value_heads": pick(kv_heads, False),
        "head_dim": head_dim,
        "swa_num_attention_heads": pick(heads, True),
        "swa_num_key_value_heads": pick(kv_heads, True),
        "swa_head_dim": get("attention.key_length_swa", head_dim),
        "sliding_window_size": get("attention.sliding_window"),
        "layer_types": ["hybrid_sliding" if s else "hybrid" for s in sliding],
        "d_rel": get("attention.relative_length"),
        "rel_extent": get("attention.relative_extent"),
        "log_scaling_n_floor": get("attention.log_scale_floor"),
        "log_scaling_alpha": get("attention.log_scale_alpha"),
        "qk_l2_clip_threshold": get("attention.qk_clip"),
        "rel_l2_clip_threshold": get("attention.relative_clip"),
        "max_position_embeddings": get("context_length"),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "conv_kernel_size": get("shortconv.l_cache"),
        "n_layers_per_attn_res_block": get("attn_res.block_size"),
        "n_routed_experts": get("expert_count"),
        "num_experts_per_tok": get("expert_used_count"),
        "moe_intermediate_size": get("expert_feed_forward_length"),
        "route_scale": float(metadata.get(f"{prefix}.expert_weights_scale", 0.0) or 0.0) or 1.0,
        "mlp_gate_softcap": get("activation.situ_beta"),
        "mlp_up_softcap": get("activation.situ_linear_beta"),
        "final_logit_softcapping": softcap,
        # lm_head drops the padded vocabulary rows, so it is never the embedding; the tensor names may not be at
        # hand either (the first shard of a split file holds metadata only).
        "tie_word_embeddings": False,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    if prefix == "inkling2_loop":
        if metadata.get("inkling2_loop.loop.varying", False):
            raise NotImplementedError(
                "Unsloth: variable-pass Inkling 2 loop GGUFs are not supported."
            )
        config |= {
            "loop_layer_index_start": get("loop.start"),
            "loop_layer_index_end": get("loop.end"),
            "loop_num_passes": get("loop.count"),
            "loop_gate_rank": get("loop.gate_rank"),
        }
    return config


def _inkling2_loop_config(metadata, tensor_names):
    return _inkling2_config(metadata, tensor_names, prefix = "inkling2_loop")


def _deepseek41(config):
    renamings = [
        WeightRenaming(r"^token_embd\.", "model.embed_tokens."),
        WeightRenaming(r"^output_norm\.", "model.norm."),
        WeightRenaming(r"^output\.", "lm_head."),
        WeightRenaming(r"^blk\.", "model.layers."),
        # Indexer leaves first: `indexer.attn_q_b` would otherwise match `attn_q_b`.
        WeightRenaming(r"\.indexer\.attn_k\.", ".self_attn.indexer.k_proj."),
        WeightRenaming(r"\.indexer\.attn_q_b\.", ".self_attn.indexer.q_b_proj."),
        WeightRenaming(r"\.indexer\.k_norm\.", ".self_attn.indexer.k_norm."),
        WeightRenaming(r"\.indexer\.proj\.", ".self_attn.indexer.weights_proj."),
        WeightRenaming(r"\.attn_norm\.", ".input_layernorm."),
        WeightRenaming(r"\.ffn_norm\.", ".post_attention_layernorm."),
        WeightRenaming(r"\.attn_sinks\.weight", ".self_attn.sinks"),
        WeightRenaming(r"\.attn_q_a\.", ".self_attn.q_a_proj."),
        WeightRenaming(r"\.attn_q_a_norm\.", ".self_attn.q_a_norm."),
        WeightRenaming(r"\.attn_q_b\.", ".self_attn.q_b_proj."),
        WeightRenaming(r"\.attn_kv\.", ".self_attn.kv_proj."),
        WeightRenaming(r"\.attn_kv_a_norm\.", ".self_attn.kv_norm."),
        WeightRenaming(r"\.attn_output_a\.", ".self_attn.o_a_proj."),
        WeightRenaming(r"\.attn_output_b\.", ".self_attn.o_b_proj."),
        WeightRenaming(r"\.attn_compressor_kv\.", ".self_attn.compressor.kv_proj."),
        WeightRenaming(r"\.attn_compressor_gate\.", ".self_attn.compressor.gate_proj."),
        WeightRenaming(r"\.attn_compressor_norm\.", ".self_attn.compressor.kv_norm."),
        WeightRenaming(r"\.hc_attn_(fn|base|scale)\.weight", r".attn_hc.\1"),
        WeightRenaming(r"\.hc_ffn_(fn|base|scale)\.weight", r".ffn_hc.\1"),
        WeightRenaming(r"\.ffn_gate_inp\.", ".mlp.gate."),
        WeightRenaming(r"\.exp_probs_b\.bias", ".mlp.gate.e_score_correction_bias"),
        WeightRenaming(r"\.exp_probs_b_vl\.bias", ".mlp.gate.e_score_correction_bias_vl"),
        WeightRenaming(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
        WeightRenaming(r"\.ffn_gate_shexp\.", ".mlp.shared_experts.gate_proj."),
        WeightRenaming(r"\.ffn_up_shexp\.", ".mlp.shared_experts.up_proj."),
        WeightRenaming(r"\.ffn_down_shexp\.", ".mlp.shared_experts.down_proj."),
        WeightRenaming(r"\.engram_kv\.", ".engram.wkv."),
        # Folded: engram_gate = q_weight * k_weight; k_weight is reset to 1 after load.
        WeightRenaming(r"\.engram_gate\.weight", ".engram.q_weight"),
    ]
    converters = [
        WeightConverter(
            source_patterns = [r"\.ffn_gate_exps\.weight", r"\.ffn_up_exps\.weight"],
            target_patterns = ".mlp.experts.gate_up_proj",
            operations = [ConcatenateRows(dim = 1)],
        ),
    ]
    return renamings + converters


def _deepseek41_rope_scaling(metadata, prefix):
    """YaRN of compressing layers; betas as in llama.cpp. "none" sets original_max = 0, not the 16x default."""
    kind = metadata.get(f"{prefix}.rope.scaling.type")
    if kind is None:
        kind = "yarn" if f"{prefix}.rope.scaling.factor" in metadata else "none"
    kind = str(kind).lower()
    scaling = {"rope_type": kind, "beta_fast": 32.0, "beta_slow": 1.0}
    if kind == "none":
        return scaling | {
            "rope_type": "default",
            "factor": 1.0,
            "original_max_position_embeddings": 0,
        }
    if kind != "yarn":
        raise NotImplementedError(f"Unsloth: DeepSeek-V4.1 GGUF with RoPE scaling {kind!r}.")
    get = lambda name, default = None: _gguf_values(metadata, prefix, name, default)  # noqa: E731
    return scaling | {
        "factor": get("rope.scaling.factor"),
        "original_max_position_embeddings": get("rope.scaling.original_context_length"),
        "beta_fast": get("rope.scaling.yarn_beta_fast", 32.0),
        "beta_slow": get("rope.scaling.yarn_beta_slow", 1.0),
    }


def _deepseek41_config(metadata, tensor_names):
    prefix = "deepseek41"
    get = lambda name, default = None: _gguf_values(metadata, prefix, name, default)  # noqa: E402,E731
    layers = int(get("block_count"))
    gating = {1: "softmax", 2: "sigmoid", 4: "sqrtsoftplus"}.get(int(get("expert_gating_func", 4)))
    if gating is None:
        raise NotImplementedError(
            f"Unsloth: DeepSeek-V4.1 GGUF with expert gating function {get('expert_gating_func')}."
        )
    clamps = {float(v) for v in _per_layer(get("swiglu_clamp_exp"), layers)[:layers]}
    shared_clamp = metadata.get(f"{prefix}.swiglu_clamp_shexp")
    if shared_clamp is not None:
        clamps |= {float(v) for v in _per_layer(shared_clamp, layers)[:layers]}
    if len(clamps) != 1:
        raise NotImplementedError(
            f"Unsloth: DeepSeek-V4.1 GGUF with per-layer SwiGLU clamps {sorted(clamps)}."
        )
    vocab = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, int):
        vocab = len(vocab) if isinstance(vocab, (list, tuple)) else None
    token_map = metadata.get(f"{prefix}.engram.token_map")
    if vocab is None and isinstance(token_map, (list, tuple)):
        vocab = len(token_map)
    if vocab is None:
        raise KeyError(
            "Unsloth: the DeepSeek-V4.1 GGUF has no vocabulary to size the embeddings from."
        )
    from .deepseek_v41 import register_deepseek_v41

    register_deepseek_v41()  # a tokenizer read before any model needs the config class
    config = {
        "model_type": "deepseek_v41_text",
        "architectures": ["DeepseekV41TextForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": get("embedding_length"),
        "moe_intermediate_size": get("expert_feed_forward_length"),
        "num_hidden_layers": layers,
        "num_attention_heads": get("attention.head_count"),
        "num_key_value_heads": get("attention.head_count_kv", 1),
        "head_dim": get("attention.key_length"),
        "qk_rope_head_dim": get("rope.dimension_count"),
        "q_lora_rank": get("attention.q_lora_rank"),
        "o_lora_rank": get("attention.output_lora_rank"),
        "o_groups": get("attention.output_group_count"),
        "swiglu_limit": clamps.pop(),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": get("context_length"),
        "rope_theta": get("rope.freq_base"),
        "compress_rope_theta": get("attention.compress_rope_freq_base"),
        "rope_scaling": _deepseek41_rope_scaling(metadata, prefix),
        "n_routed_experts": get("expert_count"),
        "n_shared_experts": get("expert_shared_count"),
        "num_experts_per_tok": get("expert_used_count"),
        "scoring_func": gating,
        "norm_topk_prob": bool(get("expert_weights_norm")),
        "routed_scaling_factor": float(get("expert_weights_scale")) or 1.0,
        "sliding_window": get("attention.sliding_window"),
        "compress_ratios": list(get("attention.compress_ratios"))[:layers],
        "kv_source_layer_ids": list(get("attention.kv_source_layers")),
        "index_source_layer_ids": list(get("attention.indexer.source_layers")),
        "index_n_heads": get("attention.indexer.head_count"),
        "index_head_dim": get("attention.indexer.key_length"),
        "index_topk": get("attention.indexer.top_k"),
        "candidate_source_layer_id": metadata.get(
            f"{prefix}.attention.indexer.candidate_source_layer", -1
        ),
        "candidate_topk_blocks": metadata.get(
            f"{prefix}.attention.indexer.candidate_top_k_blocks", 0
        ),
        "candidate_block_size": metadata.get(f"{prefix}.attention.indexer.candidate_block_size", 1),
        "hc_mult": get("hyper_connection.count"),
        "hc_sinkhorn_iters": get("hyper_connection.sinkhorn_iterations"),
        "hc_eps": get("hyper_connection.epsilon"),
        "num_nextn_predict_layers": 0,
        "tie_word_embeddings": False,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    engram_layers = list(metadata.get(f"{prefix}.ple.layers") or [])
    if engram_layers:
        n_ngram, n_heads = get("ple.ngram_size"), get("ple.heads_per_ngram")
        sizes = list(get("ple.head_vocab_sizes"))
        per_layer = (n_ngram - 1) * n_heads
        if len(sizes) != per_layer * len(engram_layers):
            raise ValueError(
                f"Unsloth: the DeepSeek-V4.1 GGUF has {len(sizes)} engram heads, expected {per_layer} for each of "
                f"its {len(engram_layers)} engram layers."
            )
        config |= {
            "engram_layer_ids": engram_layers,
            "engram_num_embeddings": [
                sum(sizes[i * per_layer : (i + 1) * per_layer]) for i in range(len(engram_layers))
            ],
            "engram_max_ngram_size": n_ngram,
            "engram_vocab_size": get("engram.vocab_size"),
            "engram_n_heads": n_heads,
            "engram_head_dim": get("embedding_length_per_layer_input"),
            "engram_pad_token_id": get("engram.pad_token_id"),
            "engram_compressed_vocab_size": get("engram.compressed_vocab_size"),
        }
    else:
        config["engram_layer_ids"] = []
        config["engram_num_embeddings"] = []
    return config


DEEPSEEK41_TABLE_TENSOR = "per_layer_token_embd.weight"


def deepseek41_finish_gguf_load(model, tensor_paths, metadata):
    from unsloth_zoo.frozen_table_store import FrozenTableStore

    text_model = getattr(model, "model", model)
    tables = getattr(text_model, "engram_tables", None)
    text = (
        model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    )
    layer_ids = list(getattr(text, "engram_layer_ids", None) or [])
    if not layer_ids:
        return 0
    from .deepseek_v41.modeling import engram_layout, is_parameter_free_table

    sizes = list(metadata.get("deepseek41.ple.head_vocab_sizes") or [])
    offsets = list(metadata.get("deepseek41.ple.head_offsets") or [])
    primes, local = engram_layout(
        tuple(layer_ids), text.engram_max_ngram_size, text.engram_n_heads, text.engram_vocab_size
    )
    start, expected_sizes, expected_offsets = 0, [], []
    for layer_primes, layer_offsets, rows in zip(primes, local, text.engram_num_embeddings):
        expected_sizes += [p for per in layer_primes for p in per]
        expected_offsets += [start + int(o) for o in layer_offsets]
        start += int(rows)
    if sizes and (sizes != expected_sizes or offsets != expected_offsets):
        raise ValueError(
            "Unsloth: the DeepSeek-V4.1 GGUF's engram head layout (deepseek41.ple.head_offsets / head_vocab_sizes) "
            "does not match the model's engram hashing; the lookups would read the wrong rows."
        )
    start = 0
    bound = 0
    for layer_id, rows in zip(layer_ids, text.engram_num_embeddings):
        table = tables[str(layer_id)]
        if not is_parameter_free_table(table):
            raise RuntimeError(
                "Unsloth: `gguf_packed = True` keeps DeepSeek-V4.1's engram tables in the GGUF file; this "
                "unsloth_zoo has no frozen engram table (set UNSLOTH_DSV41_FROZEN_ENGRAM=1 and update unsloth_zoo)."
            )
        store = FrozenTableStore.from_gguf(
            list(tensor_paths),
            DEEPSEEK41_TABLE_TENSOR,
            row_start = start,
            num_rows = int(rows),
            name = f"deepseek_v41 engram layer {layer_id}",
        )
        table.bind(store)
        table.table_dtype = torch.float32
        table.export_decoded = "weight"
        start += int(rows)
        bound += 1
    token_map = metadata.get("deepseek41.engram.token_map")
    if token_map is not None and getattr(text_model, "ngram_hash", None) is not None:
        text_model.bind_token_map(list(token_map))
    return bound


def deepseek41_after_gguf_load(model):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".engram.k_weight"):
                param.fill_(1.0)


# Delta net, experts and attention map as qwen35moe (llama.cpp's conversion/qwen4exp.py writes them that way).

QWEN4EXP_TABLE_TENSOR = "per_layer_token_embd.weight"


def _qwen4exp(config):
    from transformers.integrations.gguf.gguf_conversion_mapping import GGUF_ARCHS

    base = GGUF_ARCHS["qwen35moe"](config)
    renamings = []
    offset_norms = []
    for gguf_leaf, hf_module in (
        ("hc_attn", "attn_hyper_connection"),
        ("hc_ffn", "mlp_hyper_connection"),
    ):
        renamings += [
            WeightRenaming(rf"\.{gguf_leaf}_down\.", f".{hf_module}.input_mix_weight_down."),
            WeightRenaming(rf"\.{gguf_leaf}_up\.", f".{hf_module}.input_mix_weight_up."),
            WeightRenaming(rf"\.{gguf_leaf}_inject\.", f".{hf_module}.block_inject_weight."),
        ]
        offset_norms.append((rf"\.{gguf_leaf}_norm\.weight", f".{hf_module}.hc_norm.weight"))
    renamings += [
        WeightRenaming(r"^output_hc_down\.", "model.hyper_connection_mixer.input_mix_weight_down."),
        WeightRenaming(r"^output_hc_up\.", "model.hyper_connection_mixer.input_mix_weight_up."),
        WeightRenaming(r"\.ple_key\.", ".ple.key_proj."),
        WeightRenaming(r"\.ple_value\.", ".ple.value_proj."),
    ]
    offset_norms += [
        (r"^output_hc_norm\.weight", "model.hyper_connection_mixer.hc_norm.weight"),
        (r"\.indexer\.q_norm\.weight", ".self_attn.indexer.q_layernorm.weight"),
        (r"\.indexer\.k_norm\.weight", ".self_attn.indexer.k_layernorm.weight"),
        (r"\.ple_norm_key\.weight", ".ple.norm_key.weight"),
        (r"\.ple_norm_query\.weight", ".ple.norm_query.weight"),
        (r"\.ple_norm_conv\.weight", ".ple.norm_conv.weight"),
    ]
    converters = [
        WeightConverter(source_patterns = source, target_patterns = target, operations = [SubtractOne()])
        for source, target in offset_norms
    ]
    converters += [
        # Query rows first, then the key head, as `index_qk_proj` splits them.
        WeightConverter(
            source_patterns = [r"\.indexer\.q_proj\.weight", r"\.indexer\.k_proj\.weight"],
            target_patterns = ".self_attn.indexer.index_qk_proj.weight",
            operations = [ConcatenateRows(dim = 0)],
        ),
        WeightConverter(
            source_patterns = r"\.ple_conv1d\.weight",
            target_patterns = ".ple.conv1d.weight",
            operations = [Unsqueeze(1)],
        ),
    ]
    return base + renamings + converters


def _qwen4exp_config(metadata, tensor_names):
    prefix = "qwen4exp"

    def get(name, default = None):
        value = metadata.get(f"{prefix}.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has no `{prefix}.{name}`, which the Qwen3.8-Flash-Next config needs."
            )
        return value

    head_dim = get("attention.key_length")
    value_heads = get("ssm.time_step_rank")
    layers = int(get("block_count")) - int(metadata.get(f"{prefix}.nextn_predict_layers", 0) or 0)
    ratios = [int(r) for r in _per_layer(get("attention.compress_ratios"), layers)[:layers]]
    compress = {r for r in ratios if r}
    if len(compress) != 1:
        raise NotImplementedError(
            f"Unsloth: Qwen3.8-Flash-Next GGUF with QSA compress ratios {sorted(compress)}; expected one."
        )
    vocab = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, int):
        vocab = len(vocab) if isinstance(vocab, (list, tuple)) else None
    if vocab is None:
        raise KeyError(
            "Unsloth: the Qwen3.8-Flash-Next GGUF has no vocabulary to size the embeddings from."
        )
    eos = metadata.get("tokenizer.ggml.eos_token_id")
    config = {
        "model_type": "qwen4_exp_text",
        "architectures": ["Qwen4ExpForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": get("embedding_length"),
        "num_hidden_layers": layers,
        "layer_types": ["full_attention" if r else "linear_attention" for r in ratios],
        # Optional in llama.cpp (default 4); layer_types don't use it.
        "full_attention_interval": int(metadata.get(f"{prefix}.full_attention_interval", 4) or 4),
        "max_position_embeddings": get("context_length"),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "num_attention_heads": get("attention.head_count"),
        "num_key_value_heads": get("attention.head_count_kv"),
        "head_dim": head_dim,
        "linear_conv_kernel_dim": get("ssm.conv_kernel"),
        "linear_key_head_dim": get("ssm.state_size"),
        "linear_num_key_heads": get("ssm.group_count"),
        "linear_num_value_heads": value_heads,
        "linear_value_head_dim": get("ssm.inner_size") // value_heads,
        # Not in the metadata: llama.cpp always sigmoid-gates the delta net output (the config would default to silu).
        "output_gate_type": "sigmoid",
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": get("rope.freq_base"),
            "mrope_section": [s for s in get("rope.dimension_sections") if s],
            "mrope_interleaved": True,
            "partial_rotary_factor": get("rope.dimension_count") / head_dim,
        },
        "num_experts": get("expert_count"),
        "num_experts_per_tok": get("expert_used_count"),
        "moe_intermediate_size": get("expert_feed_forward_length"),
        "shared_expert_intermediate_size": get("expert_shared_feed_forward_length"),
        "hc_count": get("hyper_connection.count"),
        "hc_lowrank": get("hyper_connection.low_rank"),
        "indexer_n_heads": get("attention.indexer.head_count"),
        "indexer_kv_heads": 1,
        "indexer_head_dim": get("attention.indexer.key_length"),
        "indexer_budget": get("attention.indexer.top_k"),
        "indexer_compress_ratio": compress.pop(),
        # A metadata-only first shard has no tensor names: assume untied then.
        "tie_word_embeddings": bool(tensor_names) and "output.weight" not in tensor_names,
        "eos_token_id": eos,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    ple_layers = list(metadata.get(f"{prefix}.ple.layers") or [])
    if not ple_layers:
        config["ple_layer_ids"] = []
        return config
    if len(ple_layers) != 1:
        raise NotImplementedError(
            f"Unsloth: Qwen3.8-Flash-Next GGUF with PLE on layers {ple_layers}; one PLE layer is supported."
        )
    n_gram, per_gram = int(get("ple.ngram_size")), int(get("ple.heads_per_ngram"))
    sizes = [int(s) for s in get("ple.head_vocab_sizes")]
    if len(sizes) != (n_gram - 1) * per_gram:
        raise ValueError(
            f"Unsloth: the Qwen3.8-Flash-Next GGUF has {len(sizes)} n-gram heads, expected {(n_gram - 1) * per_gram}."
        )
    ple_eos = int(get("ple.eos_token_id"))
    config |= {
        "ple_layer_ids": [int(i) + 1 for i in ple_layers],  # 1-based in transformers
        "ngram_size": n_gram,
        "heads_per_ngram": per_gram,
        "ple_conv_kernel_size": get("ple.conv_kernel"),
        "ple_embed_dim": int(get("embedding_length_per_layer_input")) * len(sizes),
        # The first head's table size is the first prime >= the base, so the model rebuilds the same primes.
        "ngram_vocab_size_base": sizes[0],
        # The n-gram hash resets on the first eos id, which the GGUF states separately from the tokenizer's.
        "eos_token_id": ple_eos if eos in (None, ple_eos) else [ple_eos, eos],
    }
    return config


def _qwen4exp_ngram_modules(model):
    return [
        (name, module)
        for name, module in model.named_modules()
        if hasattr(module, "ngram_heads_offsets") and hasattr(module, "ngram_embedding")
    ]


def qwen4exp_finish_gguf_load(model, tensor_paths, metadata):
    modules = _qwen4exp_ngram_modules(model)
    if not modules:
        return 0
    from unsloth_zoo.frozen_table_store import FrozenTableStore, UnslothFrozenTableEmbedding

    prefix = "qwen4exp.ple."
    sizes = [int(s) for s in metadata.get(prefix + "head_vocab_sizes") or []]
    offsets = [int(s) for s in metadata.get(prefix + "head_offsets") or []]
    multipliers = [int(s) for s in metadata.get(prefix + "layer_multipliers") or []]
    if len(modules) != 1:
        raise NotImplementedError("Unsloth: Qwen3.8-Flash-Next GGUFs hold one PLE n-gram table.")
    name, module = modules[0]
    if sizes != list(module.head_vocab_sizes) or offsets != list(module.head_offsets):
        raise ValueError(
            "Unsloth: the Qwen3.8-Flash-Next GGUF's n-gram heads (qwen4exp.ple.head_vocab_sizes / head_offsets) do "
            "not match the model's n-gram hashing; the lookups would read the wrong rows."
        )
    if len(multipliers) != module.ngram_size:
        raise ValueError(
            f"Unsloth: the Qwen3.8-Flash-Next GGUF has {len(multipliers)} n-gram hash multipliers, expected "
            f"{module.ngram_size}."
        )
    store = FrozenTableStore.from_gguf(
        list(tensor_paths), QWEN4EXP_TABLE_TENSOR, name = f"qwen4_exp {name}"
    )
    if store.num_rows < module.total_vocab_size:
        store.close()
        raise ValueError(
            f"Unsloth: the Qwen3.8-Flash-Next GGUF's n-gram table has {store.num_rows} rows, the hashing needs "
            f"{module.total_vocab_size}."
        )
    old = module.ngram_embedding
    dtype = getattr(old, "table_dtype", None) or old.weight.dtype
    table = UnslothFrozenTableEmbedding(
        store.num_rows, old.embedding_dim, dtype = dtype, table_name = f"qwen4_exp {name}"
    )
    table.bind(store)
    # A full save writes the decoded rows: the GGUF planes would not reload under the module's own name.
    table.export_decoded = "weight"
    # Read-ahead (unsloth_zoo.frozen_table_store) calls ids_of_tokens, which must hash with these multipliers.
    ids_of_tokens = getattr(old, "_unsloth_ids_of_tokens", None)
    if ids_of_tokens is not None:
        ids_of_tokens.multipliers = multipliers
        table._unsloth_ids_of_tokens = ids_of_tokens
    module.ngram_embedding = table
    module._unsloth_gguf_layer_multipliers = multipliers
    return 1


def qwen4exp_after_gguf_load(model):
    with torch.no_grad():
        for _, module in _qwen4exp_ngram_modules(model):
            multipliers = getattr(module, "_unsloth_gguf_layer_multipliers", None)
            if multipliers is None:
                continue
            for buffer, values in (
                (module.layer_multipliers, multipliers),
                (module.ngram_heads_vocab_sizes, module.head_vocab_sizes),
                (module.ngram_heads_offsets, module.head_offsets),
            ):
                buffer.copy_(torch.tensor(values, dtype = buffer.dtype, device = "cpu"))


def _lfm2moe(config):
    """LFM2 MoE per llama.cpp conversion/lfm2.py `LFM2MoeModel`. LFM2 renamings are spelled out because
    transformers 5.18 (the gguf_packed floor) has no `lfm2` GGUF mapping."""
    renamings = [
        WeightRenaming(r"^token_embd\.", "model.embed_tokens."),
        WeightRenaming(r"^token_embd_norm\.", "model.embedding_norm."),
        WeightRenaming(r"^output\.", "lm_head."),
        WeightRenaming(r"^blk\.", "model.layers."),
        WeightRenaming(r"\.attn_norm\.", ".operator_norm."),
        WeightRenaming(r"\.attn_q\.", ".self_attn.q_proj."),
        WeightRenaming(r"\.attn_k\.", ".self_attn.k_proj."),
        WeightRenaming(r"\.attn_v\.", ".self_attn.v_proj."),
        WeightRenaming(r"\.attn_output\.", ".self_attn.out_proj."),
        WeightRenaming(r"\.attn_q_norm\.", ".self_attn.q_layernorm."),
        WeightRenaming(r"\.attn_k_norm\.", ".self_attn.k_layernorm."),
        WeightRenaming(r"\.ffn_gate\.", ".feed_forward.w1."),
        WeightRenaming(r"\.ffn_up\.", ".feed_forward.w3."),
        WeightRenaming(r"\.ffn_down\.", ".feed_forward.w2."),
        WeightRenaming(r"\.shortconv\.in_proj\.", ".conv.in_proj."),
        WeightRenaming(r"\.shortconv\.out_proj\.", ".conv.out_proj."),
        WeightRenaming(r"\.ffn_gate_inp\.", ".feed_forward.gate."),
        WeightRenaming(r"\.exp_probs_b\.bias", ".feed_forward.expert_bias"),
        WeightRenaming(r"\.ffn_down_exps\.weight", ".feed_forward.experts.down_proj"),
    ]
    converters = [
        WeightConverter(
            source_patterns = r"\.shortconv\.conv\.weight",
            target_patterns = ".conv.conv.weight",
            operations = [Unsqueeze(1)],
        ),
        # gate (w1) first, up (w3) second, as `Lfm2MoeExperts` chunks gate_up_proj.
        WeightConverter(
            source_patterns = [r"\.ffn_gate_exps\.weight", r"\.ffn_up_exps\.weight"],
            target_patterns = ".feed_forward.experts.gate_up_proj",
            operations = [ConcatenateRows(dim = 1)],
        ),
    ]
    return renamings + converters


def _lfm2moe_config(metadata, tensor_names):
    """Routing mirrors llama.cpp src/models/lfm-base.cpp `build_lfm_moe_ffn`."""
    prefix = "lfm2moe"

    def get(name, default = None):
        value = metadata.get(f"{prefix}.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has no `{prefix}.{name}`, which the LFM2 MoE config needs."
            )
        return value

    layers = int(get("block_count"))
    # zero on short-convolution layers
    kv_heads = [int(h) for h in _per_layer(get("attention.head_count_kv"), layers)]
    dense = int(get("leading_dense_block_count", 0))
    moe_widths = {int(w) for w in _per_layer(get("expert_feed_forward_length"), layers)[dense:]}
    if len(moe_widths) != 1:
        raise NotImplementedError(
            f"Unsloth: LFM2 MoE GGUF with per-layer expert widths {sorted(moe_widths)}."
        )
    if int(get("expert_gating_func", 2)) != 2:
        raise NotImplementedError(
            "Unsloth: LFM2 MoE GGUFs route with sigmoid scores; this file does not."
        )
    scale = float(metadata.get(f"{prefix}.expert_weights_scale", 0.0) or 0.0)
    # transformers' metadata reader leaves the token list as its length unless asked for the strings
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, int):
        tokens = len(tokens) if isinstance(tokens, (list, tuple)) else None
    config = {
        "model_type": "lfm2_moe",
        "architectures": ["Lfm2MoeForCausalLM"],
        "vocab_size": get("vocab_size", tokens),
        "hidden_size": get("embedding_length"),
        "intermediate_size": get("feed_forward_length"),
        "moe_intermediate_size": moe_widths.pop(),
        "num_hidden_layers": layers,
        "num_dense_layers": dense,
        "num_attention_heads": get("attention.head_count"),
        "num_key_value_heads": max(kv_heads),
        "layer_types": ["full_attention" if h else "conv" for h in kv_heads],
        "norm_eps": get("attention.layer_norm_rms_epsilon"),
        "conv_L_cache": get("shortconv.l_cache"),
        # llama.cpp's graph has no conv bias and always adds the selection bias
        "conv_bias": False,
        "use_expert_bias": True,
        "num_experts": get("expert_count"),
        "num_experts_per_tok": get("expert_used_count"),
        # build_moe_ffn: norm_w = true, w_scale 0 means none
        "norm_topk_prob": True,
        "routed_scaling_factor": scale if scale else 1.0,
        "max_position_embeddings": get("context_length"),
        "rope_parameters": _gguf_rope_parameters(
            metadata, prefix, get("rope.freq_base"), "LFM2 MoE"
        ),
        # llama.cpp writes the output projection only when it is not the embedding matrix
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    head_dim = metadata.get(f"{prefix}.attention.key_length")
    if (
        head_dim is not None
        and int(head_dim) != config["hidden_size"] // config["num_attention_heads"]
    ):
        raise NotImplementedError(
            f"Unsloth: LFM2 MoE GGUF with head width {head_dim}, not hidden / heads."
        )
    return config


# gpt-oss: re-interleave llama.cpp's gate/up rows and leave packed blocks untransposed, so MXFP4 experts stay packed.
class _InterleaveGateUp(ConversionOps):
    supports_packed = True

    def __init__(self, transpose = True):
        self.transpose = transpose

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        gate, up = (
            (lambda v: v[0] if isinstance(v, list) else v)(input_dict[pattern])
            for pattern in source_patterns
        )
        if gate.shape != up.shape:
            raise ValueError(
                f"Unsloth: gpt-oss expert gate {tuple(gate.shape)} and up {tuple(up.shape)} differ in shape."
            )
        joined = torch.stack((gate, up), dim = 2).reshape(
            *gate.shape[:1], 2 * gate.shape[1], *gate.shape[2:]
        )
        if self.transpose and joined.dtype != torch.uint8:
            joined = joined.transpose(1, 2)
        return {target_patterns[0]: joined.contiguous()}


class _TransposeDense(ConversionOps):
    supports_packed = True

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        tensor = _one(input_dict)
        if tensor.dtype != torch.uint8:
            tensor = tensor.transpose(1, 2)
        return {target_patterns[0]: tensor.contiguous()}


def _gpt_oss(config):
    renamings = (
        DENSE_DECODER_RENAMINGS
        + _NORMS
        + [
            WeightRenaming(r"\.post_attention_norm\.", ".post_attention_layernorm."),
            WeightRenaming(r"\.attn_sinks\.weight", ".self_attn.sinks"),
            WeightRenaming(r"\.ffn_gate_inp\.", ".mlp.router."),
            WeightRenaming(r"\.ffn_down_exps\.bias", ".mlp.experts.down_proj_bias"),
        ]
    )
    converters = [
        WeightConverter(
            source_patterns = [r"\.ffn_gate_exps\.weight", r"\.ffn_up_exps\.weight"],
            target_patterns = ".mlp.experts.gate_up_proj",
            operations = [_InterleaveGateUp()],
        ),
        WeightConverter(
            source_patterns = [r"\.ffn_gate_exps\.bias", r"\.ffn_up_exps\.bias"],
            target_patterns = ".mlp.experts.gate_up_proj_bias",
            operations = [_InterleaveGateUp(transpose = False)],
        ),
        WeightConverter(
            source_patterns = r"\.ffn_down_exps\.weight",
            target_patterns = ".mlp.experts.down_proj",
            operations = [_TransposeDense()],
        ),
    ]
    return renamings + converters


def _gpt_oss_layer_types(pattern, layers):
    """llama.cpp's reading of `attention.sliding_window_pattern`: a per-layer flag array, else a period (default 2)
    whose last layer is full attention; period 0 makes every layer sliding."""
    if isinstance(pattern, (list, tuple)):
        if len(pattern) < layers:
            raise ValueError(
                f"Unsloth: the gpt-oss GGUF's sliding_window_pattern has {len(pattern)} entries for {layers} layers."
            )
        sliding = [bool(v) for v in pattern[:layers]]
    else:
        period = int(pattern)
        sliding = [period == 0 or layer % period < period - 1 for layer in range(layers)]
    return ["sliding_attention" if s else "full_attention" for s in sliding]


def _gpt_oss_config(metadata, tensor_names):
    """transformers' GptOss config from llama.cpp's gpt-oss metadata; the literals are what llama.cpp hardcodes."""
    prefix = "gpt-oss"

    def get(name, default = None):
        value = metadata.get(f"{prefix}.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has no `{prefix}.{name}`, which the gpt-oss config needs."
            )
        return value

    layers = int(get("block_count"))
    vocab = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, int):
        vocab = len(vocab) if isinstance(vocab, (list, tuple)) else None
    if vocab is None:
        raise KeyError("Unsloth: the gpt-oss GGUF has no vocabulary to size the embeddings from.")
    # Older files omit yarn_truncate; gpt-oss ships False.
    rope = _gguf_rope_parameters(metadata, prefix, get("rope.freq_base"), "gpt-oss", truncate = False)
    experts_per_token = get("expert_used_count")
    return {
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": get("embedding_length"),
        "intermediate_size": get("expert_feed_forward_length"),
        "num_hidden_layers": layers,
        "num_attention_heads": get("attention.head_count"),
        "num_key_value_heads": get("attention.head_count_kv"),
        "head_dim": get("attention.key_length"),
        "attention_bias": True,
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": get("context_length"),
        "sliding_window": get("attention.sliding_window"),
        "layer_types": _gpt_oss_layer_types(
            metadata.get(f"{prefix}.attention.sliding_window_pattern", 2), layers
        ),
        "rope_parameters": rope,
        "num_local_experts": get("expert_count"),
        "num_experts_per_tok": experts_per_token,
        "experts_per_token": experts_per_token,
        "swiglu_alpha": 1.702,
        "swiglu_limit": 7.0,
        # No tensor names (metadata-only first shard): assume untied.
        "tie_word_embeddings": bool(tensor_names) and "output.weight" not in tensor_names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


GEMMA4_ROPE_FREQS_TENSOR = "rope_freqs.weight"
_GEMMA4_PARTIAL_ROTARY_FACTOR = 0.25


# Gemma 4 text: norms are plain weights here (no `w + 1`, unlike gemma2 / gemma3).
def _gemma4(config):
    renamings = (
        DENSE_DECODER_RENAMINGS
        + [
            WeightRenaming(r"^output_norm\.", "model.norm."),
            WeightRenaming(r"^per_layer_token_embd\.", "model.embed_tokens_per_layer."),
            WeightRenaming(r"^per_layer_model_proj\.", "model.per_layer_model_projection."),
            WeightRenaming(r"^per_layer_proj_norm\.", "model.per_layer_projection_norm."),
            # Must precede the router renames, which produce `.router.proj.weight`.
            WeightRenaming(r"\.proj\.weight$", ".per_layer_projection.weight"),
            WeightRenaming(r"\.inp_gate\.", ".per_layer_input_gate."),
            WeightRenaming(r"\.post_norm\.", ".post_per_layer_input_norm."),
            WeightRenaming(r"\.attn_norm\.", ".input_layernorm."),
            WeightRenaming(r"\.post_attention_norm\.", ".post_attention_layernorm."),
            WeightRenaming(r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
            WeightRenaming(r"\.post_ffw_norm\.", ".post_feedforward_layernorm."),
            WeightRenaming(r"\.pre_ffw_norm_2\.", ".pre_feedforward_layernorm_2."),
            WeightRenaming(r"\.post_ffw_norm_1\.", ".post_feedforward_layernorm_1."),
            WeightRenaming(r"\.post_ffw_norm_2\.", ".post_feedforward_layernorm_2."),
            WeightRenaming(r"\.layer_output_scale\.weight$", ".layer_scalar"),
            WeightRenaming(r"\.ffn_gate_inp\.scale$", ".router.scale"),
            WeightRenaming(r"\.ffn_gate_inp\.weight$", ".router.proj.weight"),
            WeightRenaming(r"\.ffn_down_exps\.scale$", ".router.per_expert_scale"),
            WeightRenaming(r"\.ffn_gate_up_exps\.weight$", ".experts.gate_up_proj"),
            WeightRenaming(r"\.ffn_down_exps\.weight$", ".experts.down_proj"),
        ]
        + _QK_NORMS
    )
    converters = [
        WeightConverter(
            source_patterns = [r"\.ffn_gate_exps\.weight", r"\.ffn_up_exps\.weight"],
            target_patterns = ".experts.gate_up_proj",
            operations = [ConcatenateRows(dim = 1)],
        ),
    ]
    return renamings + converters


def _gemma4_config(metadata, tensor_names):
    prefix = "gemma4"

    def get(name, default = None):
        value = metadata.get(f"{prefix}.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has no `{prefix}.{name}`, which the Gemma 4 config needs."
            )
        return value

    def single(name, values):
        values = set(values)
        if len(values) != 1:
            raise NotImplementedError(
                f"Unsloth: Gemma 4 GGUF with per-layer {name} {sorted(values)}."
            )
        return values.pop()

    layers = int(get("block_count"))
    sliding = [bool(v) for v in _per_layer(get("attention.sliding_window_pattern"), layers)][
        :layers
    ]
    heads = single("head counts", _per_layer(get("attention.head_count"), layers)[:layers])
    kv_heads = [int(v) for v in _per_layer(get("attention.head_count_kv"), layers)[:layers]]
    kv_sliding = single(
        "sliding kv head counts", [k for k, s in zip(kv_heads, sliding) if s] or kv_heads
    )
    kv_full = single(
        "global kv head counts", [k for k, s in zip(kv_heads, sliding) if not s] or kv_heads
    )
    shared_kv = int(metadata.get(f"{prefix}.attention.shared_kv_layers", 0) or 0)
    owners = [i for i in range(layers - shared_kv) if not sliding[i]]
    names = set(tensor_names or ())
    # Only global layers whose attention lives in this shard can tell k == v apart.
    present = [i for i in owners if f"blk.{i}.attn_k.weight" in names]
    if present:
        k_eq_v = all(f"blk.{i}.attn_v.weight" not in names for i in present)
    else:
        # Published k == v files have fewer global than sliding kv heads.
        k_eq_v = kv_full != kv_sliding
    if kv_full != kv_sliding and not k_eq_v:
        raise NotImplementedError(
            "Unsloth: Gemma 4 GGUF with separate global kv heads but no shared key / value projection."
        )
    head_dim, head_dim_swa = int(get("attention.key_length")), int(get("attention.key_length_swa"))
    if int(metadata.get(f"{prefix}.rope.dimension_count_swa", head_dim_swa)) != head_dim_swa:
        raise NotImplementedError("Unsloth: Gemma 4 GGUF with partial rope on the sliding layers.")
    feed_forward = [int(v) for v in _per_layer(get("feed_forward_length"), layers)[:layers]]
    intermediate = feed_forward[0]
    double_wide = any(v != intermediate for v in feed_forward)
    if double_wide and feed_forward != [
        intermediate * (2 if i >= layers - shared_kv else 1) for i in range(layers)
    ]:
        raise NotImplementedError(f"Unsloth: Gemma 4 GGUF with feed forward widths {feed_forward}.")
    vocab = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, int):
        vocab = len(vocab) if isinstance(vocab, (list, tuple)) else None
    if vocab is None:
        raise KeyError("Unsloth: the Gemma 4 GGUF has no vocabulary to size the embeddings from.")
    experts = int(metadata.get(f"{prefix}.expert_count", 0) or 0)
    config = {
        "model_type": "gemma4_text",
        "architectures": ["Gemma4ForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": get("embedding_length"),
        "intermediate_size": intermediate,
        "use_double_wide_mlp": double_wide,
        "num_hidden_layers": layers,
        "layer_types": ["sliding_attention" if s else "full_attention" for s in sliding],
        "num_attention_heads": heads,
        "num_key_value_heads": kv_sliding,
        "head_dim": head_dim_swa,
        "global_head_dim": head_dim,
        "attention_k_eq_v": k_eq_v,
        "num_kv_shared_layers": shared_kv,
        "sliding_window": get("attention.sliding_window"),
        "max_position_embeddings": get("context_length"),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "final_logit_softcapping": metadata.get(f"{prefix}.final_logit_softcapping"),
        # Not in the metadata: llama.cpp's Gemma 4 graph always uses the tanh GELU.
        "hidden_activation": "gelu_pytorch_tanh",
        "rope_parameters": {
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": _GEMMA4_PARTIAL_ROTARY_FACTOR,
                "rope_theta": get("rope.freq_base"),
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": get("rope.freq_base_swa")},
        },
        "hidden_size_per_layer_input": int(
            metadata.get(f"{prefix}.embedding_length_per_layer_input", 0) or 0
        ),
        "vocab_size_per_layer_input": vocab,
        "enable_moe_block": experts > 0,
        "tie_word_embeddings": "output.weight" not in names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    if k_eq_v:
        config["num_global_key_value_heads"] = kv_full
    if experts:
        config |= {
            "num_experts": experts,
            "top_k_experts": get("expert_used_count"),
            "moe_intermediate_size": get("expert_feed_forward_length"),
        }
    return config


def gemma4_finish_gguf_load(model, tensor_paths, metadata):
    from .gguf_packed import _merged_header, _split_state_dict

    text = (
        model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    )
    full = (getattr(text, "rope_parameters", None) or {}).get("full_attention") or {}
    factor = float(full.get("partial_rotary_factor", 1.0))
    header, owners = _merged_header(tensor_paths[0])
    infos = tuple(i for i in header.tensors if i.name == GEMMA4_ROPE_FREQS_TENSOR)
    if not infos:
        return 0
    freqs = _split_state_dict(owners, header._replace(tensors = infos))[GEMMA4_ROPE_FREQS_TENSOR]
    freqs = torch.as_tensor(freqs[...] if not isinstance(freqs, torch.Tensor) else freqs)
    freqs = freqs.float().reshape(-1)
    rotated = int((freqs == 1).sum())
    head_dim = next(
        (
            int(m.head_dim)
            for m in model.modules()
            if hasattr(m, "is_sliding") and not m.is_sliding and hasattr(m, "head_dim")
        ),
        None,
    )
    if head_dim is None:
        return 0
    want = int(head_dim * factor / 2)
    if (
        freqs.numel() != head_dim // 2
        or rotated != want
        or not bool((freqs[:rotated] == 1).all() and (freqs[rotated:] > 1e20).all())
    ):
        raise NotImplementedError(
            f"Unsloth: this Gemma 4 GGUF's {GEMMA4_ROPE_FREQS_TENSOR} rotates {rotated} of {freqs.numel()} "
            f"global rope pairs; the config's partial_rotary_factor {factor} rotates {want}."
        )
    return 1


class _JoinKB_VB(ConversionOps):
    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        k_b, v_b = (_one({p: input_dict[p]}) for p in source_patterns)
        kv_b = torch.cat([k_b.transpose(1, 2), v_b], dim = 1)
        return {target_patterns[0]: kv_b.reshape(-1, kv_b.shape[-1]).contiguous()}


class _JoinConvQKV(ConversionOps):
    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        parts = [_one({p: input_dict[p]}) for p in source_patterns]
        parts = [p.reshape(-1, p.shape[-1]) for p in parts]
        return {target_patterns[0]: torch.cat(parts, dim = 0).unsqueeze(1).contiguous()}


class _LogNegated(ConversionOps):
    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        return {target_patterns[0]: torch.log(-_one(input_dict).float()).reshape(-1).contiguous()}


def _glm5_next(config):
    renamings = [
        WeightRenaming(r"^token_embd\.", "model.embed_tokens."),
        WeightRenaming(r"^output_norm\.", "model.norm."),
        WeightRenaming(r"^output\.", "lm_head."),
        WeightRenaming(r"^blk\.", "model.layers."),
        # Indexer leaves first: `indexer.attn_k` / `indexer.attn_q_b` would otherwise match `attn_k` / `attn_q_b`.
        WeightRenaming(r"\.indexer\.attn_k\.", ".self_attn.indexer.wk."),
        WeightRenaming(r"\.indexer\.attn_q_b\.", ".self_attn.indexer.wq_b."),
        WeightRenaming(r"\.indexer\.k_norm\.", ".self_attn.indexer.k_norm."),
        WeightRenaming(r"\.indexer\.proj\.", ".self_attn.indexer.weights_proj."),
        WeightRenaming(
            r"\.indexer_compressor_ape\.weight", ".self_attn.indexer.index_kpool_compress_ape"
        ),
        WeightRenaming(
            r"\.indexer_compressor_gate\.weight", ".self_attn.indexer.index_kpool_compress_gate"
        ),
        WeightRenaming(r"\.attn_norm\.", ".input_layernorm."),
        WeightRenaming(r"\.ffn_norm\.", ".post_attention_layernorm."),
        WeightRenaming(r"\.attn_q_a\.", ".self_attn.q_a_proj."),
        WeightRenaming(r"\.attn_q_a_norm\.", ".self_attn.q_a_layernorm."),
        WeightRenaming(r"\.attn_q_b\.", ".self_attn.q_b_proj."),
        WeightRenaming(r"\.attn_kv_a_mqa\.", ".self_attn.kv_a_proj_with_mqa."),
        WeightRenaming(r"\.attn_kv_a_norm\.", ".self_attn.kv_a_layernorm."),
        WeightRenaming(r"\.attn_q\.", ".self_attn.q_proj."),
        WeightRenaming(r"\.attn_k\.", ".self_attn.k_proj."),
        WeightRenaming(r"\.attn_v\.", ".self_attn.v_proj."),
        WeightRenaming(r"\.attn_output\.", ".self_attn.o_proj."),
        WeightRenaming(r"\.ssm_f_a\.", ".self_attn.forget_gate.f_a_proj."),
        WeightRenaming(r"\.ssm_f_b\.", ".self_attn.forget_gate.f_b_proj."),
        WeightRenaming(r"\.ssm_dt\.bias", ".self_attn.forget_gate.dt_bias"),
        WeightRenaming(r"\.ssm_g_a\.", ".self_attn.g_a_proj."),
        WeightRenaming(r"\.ssm_g_b\.", ".self_attn.g_b_proj."),
        WeightRenaming(r"\.ssm_beta\.", ".self_attn.b_proj."),
        WeightRenaming(r"\.ssm_norm\.", ".self_attn.o_norm."),
        WeightRenaming(r"\.hc_attn_(fn|base|scale)\.weight", r".attn_hc.\1"),
        WeightRenaming(r"\.hc_ffn_(fn|base|scale)\.weight", r".ffn_hc.\1"),
        WeightRenaming(r"\.ffn_gate_inp\.", ".mlp.gate."),
        WeightRenaming(r"\.exp_probs_b\.bias", ".mlp.gate.e_score_correction_bias"),
        WeightRenaming(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
        WeightRenaming(r"\.ffn_(gate|up|down)_shexp\.", r".mlp.shared_experts.\1_proj."),
        WeightRenaming(r"\.ffn_(gate|up|down)\.", r".mlp.\1_proj."),
    ]
    converters = [
        WeightConverter(
            source_patterns = [r"\.ffn_gate_exps\.weight", r"\.ffn_up_exps\.weight"],
            target_patterns = ".mlp.experts.gate_up_proj",
            operations = [ConcatenateRows(dim = 1)],
        ),
        WeightConverter(
            source_patterns = [r"\.attn_k_b\.weight", r"\.attn_v_b\.weight"],
            target_patterns = ".self_attn.kv_b_proj.weight",
            operations = [_JoinKB_VB()],
        ),
        WeightConverter(
            source_patterns = [
                r"\.ssm_conv1d_q\.weight",
                r"\.ssm_conv1d_k\.weight",
                r"\.ssm_conv1d_v\.weight",
            ],
            target_patterns = ".self_attn.conv1d.weight",
            operations = [_JoinConvQKV()],
        ),
        WeightConverter(
            source_patterns = r"\.ssm_a$",
            target_patterns = ".self_attn.forget_gate.A_log",
            operations = [_LogNegated()],
        ),
    ]
    return renamings + converters


_GLM5_NEXT_CAUSAL_LM = None


def glm5_next_causal_lm():
    global _GLM5_NEXT_CAUSAL_LM
    if _GLM5_NEXT_CAUSAL_LM is not None:
        return _GLM5_NEXT_CAUSAL_LM
    from torch import nn
    from transformers import AutoModelForCausalLM, GenerationMixin
    from transformers.modeling_outputs import MoeCausalLMOutputWithPast
    from transformers.models.glm5_next import modeling_glm5_next as glm

    class Glm5NextForCausalLM(glm.Glm5NextPreTrainedModel, GenerationMixin):
        config_class = glm.Glm5NextTextConfig
        _tp_plan = {"lm_head": "colwise_gather_output"}
        _keys_to_ignore_on_load_unexpected = [r"^model\.visual\.", r"\.shared_head\."]

        def __init__(self, config):
            super().__init__(config)
            self.model = glm.Glm5NextTextModel(config)
            self.vocab_size = config.vocab_size
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias = False)
            self.post_init()

        def forward(
            self,
            input_ids = None,
            attention_mask = None,
            position_ids = None,
            inputs_embeds = None,
            labels = None,
            use_cache = None,
            logits_to_keep = 0,
            **kwargs,
        ):
            outputs = self.model(
                input_ids = input_ids,
                attention_mask = attention_mask,
                position_ids = position_ids,
                inputs_embeds = inputs_embeds,
                use_cache = use_cache,
                **kwargs,
            )
            hidden_states = outputs.last_hidden_state
            if isinstance(logits_to_keep, int):
                hidden_states = (
                    hidden_states[:, -logits_to_keep:, :] if logits_to_keep else hidden_states
                )
            else:
                hidden_states = hidden_states[:, logits_to_keep, :]
            logits = self.lm_head(hidden_states)
            loss = None
            if labels is not None:
                loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)
            cache_field = (
                "cache"
                if "cache" in getattr(MoeCausalLMOutputWithPast, "__dataclass_fields__", {})
                else "past_key_values"
            )
            return MoeCausalLMOutputWithPast(
                loss = loss,
                logits = logits,
                hidden_states = outputs.hidden_states,
                attentions = outputs.attentions,
                **{cache_field: getattr(outputs, cache_field, None)},
            )

    # Unsloth's MoE backends call `_apply_gate` (clamps gate and up) only for experts flagged here, else eager.
    glm.Glm5NextTextExperts._unsloth_own_apply_gate = True
    AutoModelForCausalLM.register(glm.Glm5NextTextConfig, Glm5NextForCausalLM, exist_ok = True)
    mapping = AutoModelForCausalLM._model_mapping
    if glm.Glm5NextTextConfig not in mapping:
        # Some transformers 5.x register() skips native configs; none maps a causal LM to this one.
        mapping._extra_content[glm.Glm5NextTextConfig] = Glm5NextForCausalLM
    _GLM5_NEXT_CAUSAL_LM = Glm5NextForCausalLM
    return Glm5NextForCausalLM


def _glm5_next_config(metadata, tensor_names):
    prefix = "glm5-next"

    def get(name, default = None):
        value = metadata.get(f"{prefix}.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has no `{prefix}.{name}`, which the GLM-5.3-Flash config needs."
            )
        return value

    # Registers the text-only causal LM the config names (also on config-only reads).
    glm5_next_causal_lm()
    nextn = int(metadata.get(f"{prefix}.nextn_predict_layers", 0) or 0)
    layers = int(get("block_count")) - nextn
    if int(get("expert_gating_func", 2)) != 2:
        raise NotImplementedError(
            "Unsloth: GLM-5.3-Flash GGUFs route with sigmoid scores; this file does not."
        )
    rope = int(get("rope.dimension_count", 0))
    if rope:
        raise NotImplementedError(
            f"Unsloth: GLM-5.3-Flash GGUF with {rope} rotary MLA dims; transformers' glm5_next is NoPE only."
        )
    clamps = {float(v) for v in _per_layer(get("swiglu_clamp_exp", 0.0), layers)[:layers]}
    clamps |= {
        float(v) for v in _per_layer(get("swiglu_clamp_shexp", sorted(clamps)[0]), layers)[:layers]
    }
    if len(clamps) != 1:
        raise NotImplementedError(
            f"Unsloth: GLM-5.3-Flash GGUF with per-layer SwiGLU clamps {sorted(clamps)}."
        )
    kv_heads = _per_layer(get("attention.head_count_kv"), layers)[:layers]
    dense = int(get("leading_dense_block_count", 0))
    indexer_types = metadata.get(f"{prefix}.attention.indexer.types")
    indexer_types = (
        ["full" if v else "shared" for v in _per_layer(indexer_types, layers)[:layers]]
        if indexer_types is not None
        else ["full"] * layers
    )
    heads = int(get("attention.head_count"))
    vocab = metadata.get(f"{prefix}.vocab_size")
    if vocab is None:
        tokens = metadata.get("tokenizer.ggml.tokens")
        vocab = tokens if isinstance(tokens, int) else len(tokens or ()) or None
    if vocab is None:
        raise KeyError(
            "Unsloth: the GLM-5.3-Flash GGUF has no vocabulary to size the embeddings from."
        )
    return {
        "model_type": "glm5_next_text",
        "architectures": ["Glm5NextForCausalLM"],
        "vocab_size": int(vocab),
        "hidden_size": get("embedding_length"),
        "intermediate_size": get("feed_forward_length"),
        "moe_intermediate_size": get("expert_feed_forward_length"),
        "num_hidden_layers": layers,
        "layer_types": ["linear_attention" if not kv else "indexed_attention" for kv in kv_heads],
        "mlp_layer_types": ["dense" if i < dense else "sparse" for i in range(layers)],
        "indexer_types": indexer_types,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "n_routed_experts": get("expert_count"),
        "n_shared_experts": get("expert_shared_count", 1),
        "num_experts_per_tok": get("expert_used_count"),
        "n_group": get("expert_group_count", 1),
        "topk_group": get("expert_group_used_count", 1),
        # llama.cpp: both optional; absent norm is off, and a scale of 0 (its default) means no scaling.
        "norm_topk_prob": bool(get("expert_weights_norm", False)),
        "routed_scaling_factor": float(get("expert_weights_scale", 0.0)) or 1.0,
        "kv_lora_rank": get("attention.kv_lora_rank"),
        "q_lora_rank": get("attention.q_lora_rank"),
        "qk_rope_head_dim": 0,
        "qk_nope_head_dim": get("attention.key_length_mla"),
        "v_head_dim": get("attention.value_length_mla"),
        "linear_num_heads": heads,
        "linear_head_dim": get("kda.head_dim"),
        "linear_conv_kernel_dim": get("ssm.conv_kernel"),
        "linear_lower_bound": metadata.get(f"{prefix}.kda.gate_lower_bound"),
        "index_n_heads": get("attention.indexer.head_count"),
        "index_head_dim": get("attention.indexer.key_length"),
        "index_topk": get("attention.indexer.top_k"),
        "index_kpool": get("attention.indexer.kpool"),
        "index_kpool_always_select_tail": bool(get("attention.indexer.kpool_select_tail", True)),
        "hc_mult": get("hyper_connection.count"),
        "hc_sinkhorn_iters": get("hyper_connection.sinkhorn_iterations"),
        "hc_eps": get("hyper_connection.epsilon"),
        # llama.cpp clamps only above 1e-6 and reads an absent key as 0.0.
        "swiglu_limit": limit if (limit := clamps.pop()) > 1e-6 else float("inf"),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": get("context_length"),
        "tie_word_embeddings": False,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


def glm5_next_lora_gguf_base_config(config):
    """Base config for convert_lora_to_gguf.py, which registers the original Glm5NextForConditionalGeneration."""
    config = dict(config)
    mlp_types = list(config.get("mlp_layer_types") or [])
    dense = next((i for i, kind in enumerate(mlp_types) if kind != "dense"), len(mlp_types))
    config.update(
        architectures = ["Glm5NextForConditionalGeneration"],
        model_type = "glm5_next",
        linear_attn_config = {
            "num_heads": config["linear_num_heads"],
            "head_dim": config["linear_head_dim"],
            "short_conv_kernel_size": config["linear_conv_kernel_dim"],
            "gate_lower_bound": config.get("linear_lower_bound"),
        },
        first_k_dense_replace = dense,
        mla_use_nope = True,
        num_nextn_predict_layers = 0,
    )
    return config


def _glm5_next_mtp_tensors(metadata, tensor_names):
    nextn = int(metadata.get("glm5-next.nextn_predict_layers", 0) or 0)
    if not nextn:
        return set()
    first = int(metadata["glm5-next.block_count"]) - nextn
    blocks = tuple(f"blk.{i}." for i in range(first, first + nextn))
    return {name for name in tensor_names if name.startswith(blocks)}


def _muse_glimmer(config):
    """Llama's q / k interleave; `w + 1` on the four layer norms but not on the final one."""
    offset = [
        WeightConverter(
            source_patterns = rf"\.{leaf}\.weight",
            target_patterns = f".{leaf}.weight",
            operations = [SubtractOne()],
        )
        for leaf in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        )
    ]
    names = [
        WeightRenaming(r"\.attn_gate\.", ".self_attn.gate_proj."),
        WeightRenaming(r"\.post_attention_norm\.", ".post_attention_layernorm."),
        WeightRenaming(r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
        WeightRenaming(r"\.post_ffw_norm\.", ".post_feedforward_layernorm."),
    ]
    text = _text(config)
    return (
        DENSE_DECODER_RENAMINGS
        + _NORMS
        + names
        + offset
        + _permuted_qk(text.num_attention_heads, text.num_key_value_heads, text.head_dim)
    )


def _muse_glimmer_config(metadata, tensor_names):
    from .muse_glimmer import muse_glimmer_causal_lm

    prefix = "muse-glimmer"

    def get(name, default = None):
        value = metadata.get(f"{prefix}.{name}", default)
        if value is None:
            raise KeyError(
                f"Unsloth: the GGUF has no `{prefix}.{name}`, which the Muse Glimmer config needs."
            )
        return value

    # Registers the text-only causal LM the config names (also on config-only reads).
    muse_glimmer_causal_lm()
    layers = int(get("block_count"))
    # llama.cpp's own default: every fourth layer is global.
    pattern = metadata.get(f"{prefix}.attention.sliding_window_pattern", 4)
    if isinstance(pattern, int) and not isinstance(pattern, bool):
        sliding = [(i + 1) % pattern != 0 for i in range(layers)]
    else:
        sliding = [bool(v) for v in _per_layer(pattern, layers)][:layers]
    theta = float(get("rope.freq_base"))
    if float(metadata.get(f"{prefix}.rope.freq_base_swa", theta)) != theta:
        raise NotImplementedError("Unsloth: Muse Glimmer GGUF with a separate sliding RoPE base.")
    vocab = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, int):
        vocab = len(vocab) if isinstance(vocab, (list, tuple)) else None
    if vocab is None:
        raise KeyError(
            "Unsloth: the Muse Glimmer GGUF has no vocabulary to size the embeddings from."
        )
    return {
        "model_type": "muse_glimmer_text",
        "architectures": ["MuseGlimmerForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": get("embedding_length"),
        "intermediate_size": get("feed_forward_length"),
        "num_hidden_layers": layers,
        "num_attention_heads": get("attention.head_count"),
        "num_key_value_heads": get("attention.head_count_kv"),
        "head_dim": get("attention.key_length"),
        "layer_types": ["sliding_attention" if s else "full_attention" for s in sliding],
        # llama.cpp rotates the sliding layers only.
        "layer_rope_theta": [theta if s else 0 for s in sliding],
        "sliding_window": get("attention.sliding_window"),
        "max_position_embeddings": get("context_length"),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "final_logit_softcapping": get("final_logit_softcapping"),
        "output_multiplier": get("logit_scale"),
        "rope_parameters": _gguf_rope_parameters(metadata, prefix, theta, "Muse Glimmer"),
        "tie_word_embeddings": bool(tensor_names) and "output.weight" not in tensor_names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


def _muse_glimmer_qk_norms(metadata, tensor_names):
    return {n for n in tensor_names if n.endswith((".attn_q_norm.weight", ".attn_k_norm.weight"))}


def muse_glimmer_finish_gguf_load(model, tensor_paths, metadata):
    """The converter folds `qk_scale_factor` into a constant q norm (the metadata does not name it): read it back."""
    from .gguf_packed import _merged_header, _split_state_dict

    header, owners = _merged_header(tensor_paths[0])
    names = _muse_glimmer_qk_norms(metadata, [i.name for i in header.tensors])
    infos = tuple(i for i in header.tensors if i.name in names)
    if not infos:
        return 0
    scales = {"q": set(), "k": set()}
    for name, value in _split_state_dict(owners, header._replace(tensors = infos)).items():
        value = torch.as_tensor(value[...] if not isinstance(value, torch.Tensor) else value)
        value = value.float().reshape(-1)
        scales["q" if ".attn_q_norm." in name else "k"] |= {float(value.min()), float(value.max())}
    if len(scales["q"]) != 1 or scales["k"] != {1.0}:
        raise NotImplementedError(
            "Unsloth: this Muse Glimmer GGUF has trained q / k norms; transformers' model has one fixed q scale."
        )
    # Float32 in the file: drop its rounding noise (3.8699998... -> 3.87).
    scale = float(f"{scales['q'].pop():.7g}")
    text = (
        model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    )
    text.qk_scale_factor = scale
    for module in model.modules():
        if hasattr(module, "qk_scale_factor"):
            module.qk_scale_factor = scale
    return len(infos)


# `tokenizer.ggml.pre` -> split regex, for names transformers' GGUF tokenizer reader lacks (it then falls back to
# GPT-2's byte-level split). Inkling 2's tokenizer.json splits with the GPT-4o pattern; llama.cpp maps `inkling2` to it.
_GPT4O_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# glm4 / glm5: llama.cpp's CHATGLM4 split is the llama-3 regex (GPT-2's split makes `":\n"` two pre-tokens).
_LLAMA3_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Qwen3.5's tokenizer.json split; llama.cpp maps both `qwen35` and `qwen4` to it, transformers lacks `qwen4`.
_QWEN35_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
    r"|\s+(?!\S)|\s+"
)
_QWEN2_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
    r"|\s+(?!\S)|\s+"
)
_TEKKEN_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
EXTRA_GGUF_PRE_TOKENIZER_SPLITS = {
    "glm4": _LLAMA3_SPLIT,
    "glm5": _LLAMA3_SPLIT,
    "inkling2": _GPT4O_SPLIT,
    "qwen35": _QWEN35_SPLIT,
    "qwen4": _QWEN35_SPLIT,
    "seed-coder": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+"
        r"|\s+(?!\S)|\s+"
    ),
    "stablelm2": _QWEN2_SPLIT,
    # NemoChonk's tekken.json, verbatim.
    "tekken-num3": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p"
        r"{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*"
        r"(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
}
# `tokenizer.ggml.pre` -> Split regexes applied in order, for a pre-tokenizer transformers' one-regex table cannot hold.
# `joyai-llm` (DeepSeek V4 / V4.1) = DeepSeek V3's split, verbatim from DeepSeek V4.1's tokenizer.json (llama.cpp
# LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM uses the same three).
EXTRA_GGUF_PRE_TOKENIZER_SPLIT_SEQUENCES = {
    # Single digits, then GPT-2's split (llama.cpp's SMOLLM pre-type; tokenizer.json is Digits + ByteLevel).
    **dict.fromkeys(
        ("smollm", "starcoder", "codeshell", "exaone", "minerva-7b", "mellum2"),
        (r"\p{N}", r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)"),
    ),
    # DeepSeek Coder's tokenizer.json, verbatim.
    "deepseek-coder": (
        "[\r\n]",
        r"\s?\p{L}+",
        r"\s?\p{P}+",
        "[\u4e00-\u9fa5\u0800-\u4e00\uac00-\ud7ff]+",
        r"\p{N}",
    ),
    "joyai-llm": (
        r"\p{N}{1,3}",
        "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
        "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
    ),
}
EXTRA_GGUF_IGNORE_MERGES = frozenset(
    {
        "glm4",
        "glm5",
        "inkling2",
        "lfm2",
        "llama-bpe",
        "llama-v3",
        "llama3",
        "pixtral",
        "qwen4",
        "tekken",
        "tekken-num3",
    }
)
# `tokenizer.ggml.pre` -> the BOS its tokenizer puts before every text.
EXTRA_GGUF_PREPENDED_BOS = {"tekken-num3": "<s>"}
# Names whose tokenizer.json composes accents first (NFC); newer GGUFs also set `tokenizer.ggml.normalizer.nfc`.
EXTRA_GGUF_NFC = frozenset({"deepseek-r1-qwen", "minimax-m2", "qwen2", "qwen35", "seed-coder"})
GGUF_PRE_TOKENIZER_CORRECTIONS = {
    "falcon3": (
        {"type": "Punctuation", "behavior": "Contiguous"},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        {"type": "Digits", "individual_digits": True},
    ),
    "pixtral": (
        {
            "type": "Split",
            "pattern": {"Regex": _TEKKEN_SPLIT},
            "behavior": "Isolated",
            "invert": False,
        },
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ),
}
GPT2_SPLIT_GGUF_PRE_TOKENIZERS = frozenset(
    {
        "a.x-4.0",
        "exaone4",
        "gigachat",
        "gpt-2",
        "granite-docling",
        "jais",
        "jina-de",
        "jina-es",
        "jina-v1-en",
        "jina-v2-code",
        "jina-v2-de",
        "jina-v2-es",
        "mellum",
        "modern-bert",
        "mpt",
        "olmo",
        "phi-2",
        "roberta-bpe",
        "trillion",
    }
)
_PHI3_STRIPPED = frozenset(
    {"</s>", "<|assistant|>", "<|end|>", "<|system|>", "<|user|>"}
    | {f"<|placeholder{i}|>" for i in range(1, 7)}
    | {"<|tool|>", "<|/tool|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_response|>", "<|tag|>"}
)


def gguf_stripped_specials(architecture, tokens):
    """Specials that swallow the whitespace beside them, which a GGUF cannot say: Phi-4 both sides; Phi-3 right side."""
    tokens = set(tokens)
    if {"<|im_sep|>", "<|dummy_0|>"} <= tokens:
        kept = {
            t
            for t in tokens
            if t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|im_sep|>")
            or t.startswith(("<|dummy_", "<|fim_"))
        }
        return kept, True
    if architecture == "phi3":
        return tokens & _PHI3_STRIPPED, False
    return set(), False


class _InverseSigmoid(ConversionOps):
    """GGUF weights that llama.cpp's converter already passed through a sigmoid -> our logits.
    mode "read": sigmoid(x); "write": 2 sigmoid(x); "keep": diag(1 - max_forget * sigmoid(-x))."""

    def __init__(
        self,
        mode,
        max_forget = None,
    ):
        self.mode, self.max_forget = mode, max_forget

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        (tensor,) = input_dict.values()
        tensor = (tensor[0] if isinstance(tensor, (list, tuple)) else tensor).double()
        if self.mode == "write":
            tensor = tensor / 2
        elif self.mode == "keep":
            tensor = (1 - torch.diagonal(tensor)) / self.max_forget
        tiny = 1e-12
        logit = torch.logit(tensor.clamp(tiny, 1 - tiny))
        return {target_patterns[0]: (-logit if self.mode == "keep" else logit).float()}


def _nemochonk(config):
    from transformers.integrations.gguf.gguf_conversion_mapping import LogNegate

    from .nemochonk.gguf_adapter import updates_first

    text = _text(config)
    heads, updates = text.linear_num_heads, text.linear_num_householder
    # (rows per head and update) of our k, v and beta -> the GGUF's order of whole updates, undone here.
    widths = {"k": text.linear_key_head_dim, "v": text.linear_value_head_dim}

    def ours(width):
        return torch.argsort(updates_first(heads * updates * width, text))

    q_rows = heads * widths["k"]
    k_rows = q_rows * updates
    converters = [
        WeightConverter(
            # matched after the renamings below; full attention layers keep their row order
            source_patterns = rf"layers\.{i}\.self_attn\.{x}_proj\.weight",
            target_patterns = f"layers.{i}.self_attn.{x}_proj.weight",
            operations = [PermuteRows(ours(widths[x]))],
        )
        for x in ("k", "v")
        for i, block in enumerate(text.blocks)
        if block[0] == "M"
    ]
    converters += [
        WeightConverter(
            source_patterns = r"\.ssm_beta\.weight",
            target_patterns = ".self_attn.beta_proj.weight",
            operations = [PermuteRows(ours(1))],
        ),
        WeightConverter(
            source_patterns = r"\.ssm_conv1d\.weight",
            target_patterns = ".self_attn.qkv_conv",
            operations = [
                PermuteRows(
                    torch.cat(
                        [
                            torch.arange(q_rows, device = "cpu"),
                            q_rows + ours(widths["k"]),
                            q_rows + k_rows + ours(widths["v"]),
                        ]
                    )
                )
            ],
        ),
        WeightConverter(
            source_patterns = r"\.ssm_a\.weight",
            target_patterns = ".self_attn.decay_log",
            operations = [LogNegate()],
        ),
    ]
    streams = [
        (r"^hc_head_read\.weight", "model.streams_read.read_logit", "read"),
        (r"\.hc_moe_read\.weight", ".mlp.shortcut_read.read_logit", "read"),
    ]
    for leaf, module in (("hc_attn", "attn_streams"), ("hc_ffn", "mlp_streams")):
        streams += [
            (rf"\.{leaf}_read\.weight", f".{module}.read_logit", "read"),
            (rf"\.{leaf}_write\.weight", f".{module}.write_logit", "write"),
            (rf"\.{leaf}_mix\.weight", f".{module}.retention_logit", "keep"),
        ]
    converters += [
        WeightConverter(
            source_patterns = source,
            target_patterns = target,
            operations = [_InverseSigmoid(mode, text.residual_max_forget)],
        )
        for source, target, mode in streams
    ]
    renamings = [
        WeightRenaming(r"^token_embd\.", "model.embed_tokens."),
        WeightRenaming(r"^output_norm\.", "model.norm."),
        WeightRenaming(r"^output\.", "lm_head."),
        WeightRenaming(r"^blk\.", "model.layers."),
        # Indexer leaves first: `indexer.attn_k` would otherwise match `attn_k`.
        WeightRenaming(r"\.indexer\.attn_k\.", ".self_attn.indexer.index_k_proj."),
        WeightRenaming(r"\.indexer\.attn_q_b\.", ".self_attn.indexer.q_b_proj."),
        WeightRenaming(r"\.indexer\.k_norm\.", ".self_attn.indexer.k_norm."),
        WeightRenaming(r"\.indexer\.q_norm\.", ".self_attn.indexer.q_input_norm."),
        WeightRenaming(r"\.indexer\.proj\.", ".self_attn.indexer.weights_proj."),
        WeightRenaming(r"\.attn_norm\.", ".input_layernorm."),
        WeightRenaming(r"\.ffn_norm\.", ".post_attention_layernorm."),
        WeightRenaming(r"\.attn_(q|k|v)\.", r".self_attn.\1_proj."),
        WeightRenaming(r"\.attn_output\.", ".self_attn.o_proj."),
        WeightRenaming(r"\.attn_gate\.", ".self_attn.output_gate."),
        WeightRenaming(r"\.ssm_alpha\.", ".self_attn.decay_proj."),
        WeightRenaming(r"\.ssm_dt\.bias", ".self_attn.decay_bias"),
        WeightRenaming(r"\.ssm_norm\.", ".self_attn.o_norm."),
        WeightRenaming(r"\.ffn_up_exps\.weight", ".mlp.experts.gate_up_proj"),
        WeightRenaming(r"\.ffn_down_exps\.weight", ".mlp.experts.down_proj"),
        WeightRenaming(r"\.ffn_(up|down)_shexp\.", r".mlp.shared_experts.\1_proj."),
        WeightRenaming(r"\.ffn_latent_(up|down)\.", r".mlp.latent_\1_proj."),
        WeightRenaming(r"\.ffn_routed_norm\.", ".mlp.latent_norm."),
        WeightRenaming(r"\.ffn_pre_exp_norm\.", ".mlp.shortcut_norm."),
        WeightRenaming(r"\.ffn_gate_inp\.", ".mlp.gate."),
        WeightRenaming(r"\.exp_probs_b\.bias", ".mlp.gate.e_score_correction_bias"),
        WeightRenaming(r"\.ffn_(up|down)\.", r".mlp.\1_proj."),
    ]
    return renamings + converters


def _nemochonk_config(metadata, tensor_names):
    prefix = "nemochonk"
    get = lambda name, default = None: _gguf_values(metadata, prefix, name, default)  # noqa: E402,E731
    layers = int(get("block_count")) - int(metadata.get(f"{prefix}.nextn_predict_layers", 0) or 0)
    dense = [int(n) for n in _per_layer(get("feed_forward_length"), layers)[:layers]]
    experts = [int(n) for n in _per_layer(get("expert_feed_forward_length"), layers)[:layers]]
    kv_heads = [int(n) for n in _per_layer(get("attention.head_count_kv"), layers)[:layers]]
    vocab = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, int):
        vocab = len(vocab) if isinstance(vocab, (list, tuple)) else get("vocab_size")
    heads = get("ssm.group_count")
    if int(get("expert_gating_func")) != 2 or not get("expert_weights_norm"):
        raise NotImplementedError(
            "Unsloth: this NemoChonk GGUF does not use normalized sigmoid routing."
        )
    from .nemochonk import register_nemochonk

    register_nemochonk()  # a tokenizer read before any model needs the config class
    return {
        "model_type": "nemochonk",
        "architectures": ["NemoChonkForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": get("embedding_length"),
        "intermediate_size": max(dense) or 1,
        "layer_pattern": "".join(
            ("*" if kv else "M") + ("E" if e else "-" if d else "")
            for kv, e, d in zip(kv_heads, experts, dense)
        ),
        "num_attention_heads": get("attention.head_count"),
        "num_key_value_heads": 1,
        "head_dim": get("attention.key_length"),
        "index_n_heads": get("attention.indexer.head_count"),
        "index_head_dim": get("attention.indexer.key_length"),
        "index_topk": get("attention.indexer.top_k"),
        "indexer_norm_eps": get("attention.layer_norm_epsilon"),
        "linear_num_heads": heads,
        "linear_key_head_dim": get("ssm.state_size"),
        "linear_value_head_dim": get("ssm.inner_size") // heads,
        "linear_conv_kernel": get("ssm.conv_kernel"),
        "linear_num_householder": 3,  # llama.cpp's converter refuses any other count
        "linear_decay_lower_bound": metadata.get(f"{prefix}.ssm.decay_min"),
        "n_routed_experts": get("expert_count"),
        "num_experts_per_tok": get("expert_used_count"),
        "moe_intermediate_size": max(experts),
        "moe_latent_size": get("moe_latent_size"),
        "n_shared_experts": get("expert_shared_count"),
        "routed_scaling_factor": get("expert_weights_scale"),
        "router_bias_space": get("router_bias_space"),
        "num_residual_streams": get("hyper_connection.count"),
        "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
        "max_position_embeddings": get("context_length"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


# gguf `general.architecture` -> builder taking the model config
EXTRA_GGUF_ARCHS = {
    "llama": _llama,
    "mistral": _plain_decoder,
    "qwen2": _plain_decoder,
    "qwen3": _qwen3,
    "qwen2moe": _qwen2moe,
    "qwen3moe": _qwen3moe,
    "gemma2": _gemma,
    "gemma3": _gemma,
    "inkling2": _inkling2,
    "inkling2_loop": _inkling2_loop,
    "deepseek41": _deepseek41,
    "qwen4exp": _qwen4exp,
    "lfm2moe": _lfm2moe,
    "gpt-oss": _gpt_oss,
    "gemma4": _gemma4,
    "glm5-next": _glm5_next,
    "nemochonk": _nemochonk,
    "muse-glimmer": _muse_glimmer,
}

EXTRA_GGUF_CONFIG_ARCHS = {
    "qwen3moe": _qwen3moe_config,
    "inkling2": _inkling2_config,
    "inkling2_loop": _inkling2_loop_config,
    "deepseek41": _deepseek41_config,
    "qwen4exp": _qwen4exp_config,
    "lfm2moe": _lfm2moe_config,
    "gpt-oss": _gpt_oss_config,
    "gemma4": _gemma4_config,
    "glm5-next": _glm5_next_config,
    "nemochonk": _nemochonk_config,
    "muse-glimmer": _muse_glimmer_config,
}

# arch -> `.scale` tensors kept as parameters (not folded into weights): Gemma 4's router scales.
GGUF_ARCH_PARAMETER_SCALES = {
    "gemma4": (r"\.ffn_gate_inp\.scale$", r"\.ffn_down_exps\.scale$"),
}

# arch -> (tensors kept out of load, folded param regexes, finish before weights, after-load hook)
GGUF_ARCH_LOAD_HOOKS = {
    "deepseek41": (
        (DEEPSEEK41_TABLE_TENSOR,),
        (r"\.engram\.k_weight$",),
        deepseek41_finish_gguf_load,
        deepseek41_after_gguf_load,
    ),
    "qwen4exp": (
        (QWEN4EXP_TABLE_TENSOR,),
        (r"\.ple_embedding\.(layer_multipliers|ngram_heads_vocab_sizes|ngram_heads_offsets)$",),
        qwen4exp_finish_gguf_load,
        qwen4exp_after_gguf_load,
    ),
    "gemma4": ((GEMMA4_ROPE_FREQS_TENSOR,), (), gemma4_finish_gguf_load, None),
    "muse-glimmer": ((), (), muse_glimmer_finish_gguf_load, None),
}

GGUF_ARCH_DROPPED_TENSORS = {
    "glm5-next": _glm5_next_mtp_tensors,
    "muse-glimmer": _muse_glimmer_qk_norms,
}
