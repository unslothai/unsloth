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

"""NemoChonk (Mistral format hybrid of gated delta product and sparse attention) configuration."""

import re

from transformers import PretrainedConfig

__all__ = ["NemoChonkConfig", "config_from_params", "pattern_blocks", "sublayer_blocks"]


def pattern_blocks(pattern):
    """'M-M*E' -> ['M-', 'M', '*E']: one mixer (M linear, * full attention) and its optional MLP (- dense, E MoE)."""
    blocks = re.findall(r"[M*][-E]?", pattern)
    if not blocks or "".join(blocks) != pattern:
        raise ValueError(f"Unsloth: invalid NemoChonk layer pattern {pattern!r}.")
    return blocks


def sublayer_blocks(pattern):
    """Block index of every sublayer index the released tensor names use."""
    return [i for i, block in enumerate(pattern_blocks(pattern)) for _ in block]


class NemoChonkConfig(PretrainedConfig):
    model_type = "nemochonk"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size = 262144,
        hidden_size = 3072,
        intermediate_size = 12288,
        layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        num_attention_heads = 16,
        num_key_value_heads = 1,
        head_dim = 256,
        index_n_heads = 4,
        index_head_dim = 128,
        index_topk = 2048,
        indexer_norm_eps = 1e-6,
        linear_num_heads = 24,
        linear_key_head_dim = 128,
        linear_value_head_dim = 64,
        linear_conv_kernel = 4,
        linear_num_householder = 3,
        linear_decay_lower_bound = None,
        n_routed_experts = 512,
        num_experts_per_tok = 10,
        moe_intermediate_size = 4096,
        moe_latent_size = 768,
        n_shared_experts = 1,
        routed_scaling_factor = 3.16,
        router_bias_space = "score",
        num_residual_streams = 3,
        residual_max_forget = 0.1,
        relu_clamp_scale = 16.0,
        rms_norm_eps = 1e-5,
        max_position_embeddings = 1048576,
        initializer_range = 0.02,
        use_cache = True,
        tie_word_embeddings = False,
        bos_token_id = 1,
        eos_token_id = 2,
        pad_token_id = 11,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.layer_pattern = layer_pattern
        self.num_hidden_layers = len(pattern_blocks(layer_pattern))
        kwargs.pop("num_hidden_layers", None)
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.indexer_norm_eps = indexer_norm_eps
        self.linear_num_heads = linear_num_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel = linear_conv_kernel
        self.linear_num_householder = linear_num_householder
        self.linear_decay_lower_bound = linear_decay_lower_bound
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.n_shared_experts = n_shared_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.router_bias_space = router_bias_space
        self.num_residual_streams = num_residual_streams
        self.residual_max_forget = residual_max_forget
        self.relu_clamp_scale = relu_clamp_scale
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        if num_key_value_heads != 1:
            raise ValueError("Unsloth: NemoChonk's sparse attention has one key / value head.")
        if router_bias_space not in ("score", "logit"):
            raise ValueError(f"Unsloth: unknown NemoChonk router_bias_space {router_bias_space!r}.")
        super().__init__(
            tie_word_embeddings = tie_word_embeddings,
            bos_token_id = bos_token_id,
            eos_token_id = eos_token_id,
            pad_token_id = pad_token_id,
            **kwargs,
        )

    @property
    def blocks(self):
        return pattern_blocks(self.layer_pattern)


def config_from_params(params, **overrides):
    """params.json of the released (Mistral format) checkpoint -> NemoChonkConfig. Refuses what the model code does
    not implement instead of training a different network."""
    moe, gdp, dsa = params["moe"], params["gdp"], params["dsa"]
    residual = params["residual"]["wide_residual"]
    decay = gdp.get("decay") or {
        "activation": "softplus",
        "lower_bound": gdp.get("decay_lower_bound"),
    }
    expected = (
        ("layer_naming_convention", params.get("layer_naming_convention"), "megatron"),
        ("ffn_type", params.get("ffn_type"), "squared_relu"),
        ("nope", params.get("nope"), "nope"),
        ("tied_embeddings", bool(params.get("tied_embeddings")), False),
        ("gdp.output_gate", gdp["output_gate"], "mamba2"),
        ("gdp.n_v_heads", gdp["n_v_heads"], gdp["n_qk_heads"]),
        ("gdp.decay.activation", decay["activation"], "softplus"),
        ("dsa.rope_head_dim", dsa.get("rope_head_dim", 0), 0),
        ("dsa.ssmax_scaling", bool(dsa.get("ssmax_scaling")), False),
        ("moe.renorm_strategy", moe["renorm_strategy"], "NORMALIZED_SIGMOID"),
        ("moe.num_expert_groups", moe.get("num_expert_groups", 1), 1),
        ("moe.shortcut_moe_pos1", moe.get("shortcut_moe_pos1"), True),
        ("moe.expert_latent_rms_norm", moe.get("expert_latent_rms_norm"), True),
        ("moe.use_load_balancing_bias", moe.get("use_load_balancing_bias", True), True),
        ("residual.wide_embedding", bool(residual.get("wide_embedding")), False),
    )
    for name, value, required in expected:
        if value != required:
            raise ValueError(
                f"Unsloth: this NemoChonk checkpoint has {name} = {value!r}; only {required!r} is supported."
            )
    pattern = params["hybrid_layer_pattern"]
    if len(pattern) != params["n_layers"]:
        raise ValueError("Unsloth: the NemoChonk layer pattern does not have n_layers entries.")
    values = dict(
        vocab_size = params["vocab_size"],
        hidden_size = params["dim"],
        intermediate_size = params["hidden_dim"],
        layer_pattern = pattern,
        num_attention_heads = params["n_heads"],
        num_key_value_heads = params["n_kv_heads"],
        head_dim = params["head_dim"],
        index_n_heads = dsa["n_heads"],
        index_head_dim = dsa["head_dim"],
        index_topk = dsa["topk"],
        indexer_norm_eps = dsa["norm_eps"],
        linear_num_heads = gdp["n_qk_heads"],
        linear_key_head_dim = gdp["qk_head_dim"],
        linear_value_head_dim = gdp["v_head_dim"],
        linear_conv_kernel = gdp["conv_kernel_size"],
        linear_num_householder = gdp["num_householder"],
        linear_decay_lower_bound = decay["lower_bound"],
        n_routed_experts = moe["num_experts"],
        num_experts_per_tok = moe["num_experts_per_tok"],
        moe_intermediate_size = moe["expert_hidden_dim"],
        moe_latent_size = moe["expert_latent_dim"],
        n_shared_experts = moe["num_shared_experts"],
        routed_scaling_factor = moe["routed_scale"],
        router_bias_space = moe["router_bias_space"],
        num_residual_streams = residual["num_residuals"],
        residual_max_forget = residual["retention"]["max_forget"],
        relu_clamp_scale = params["squared_relu_tanh_clamp_scale"],
        rms_norm_eps = params["norm_eps"],
        max_position_embeddings = params.get("max_position_embeddings") or 1048576,
        architectures = ["NemoChonkForCausalLM"],
        dtype = "bfloat16",
    )
    return NemoChonkConfig(**{**values, **overrides})
