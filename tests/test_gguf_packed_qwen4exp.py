# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os
import re
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "_shared"))

from unsloth.models import gguf_packed as gp  # noqa: E402

gguf = pytest.importorskip("gguf")

_TYPES = {"F32": 0, "BF16": 30, "Q8_0": 8, "Q5_K": 13, "IQ2_XXS": 16, "IQ4_NL": 20}
_VOCAB = 512
_EOS = 1
_HC = 4
_HIDDEN = 256
_TABLE = "per_layer_token_embd.weight"


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    try:
        import transformers.models.qwen4_exp.modeling_qwen4_exp  # noqa: F401
    except Exception:
        pytest.skip("this transformers has no qwen4_exp")
    if gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")
    from unsloth_zoo import frozen_table_store

    if not hasattr(frozen_table_store.FrozenTableStore, "from_gguf"):
        pytest.skip("this unsloth_zoo has no GGUF frozen table reader")


def _config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    return Qwen4ExpTextConfig(
        vocab_size = _VOCAB,
        hidden_size = _HIDDEN,
        num_hidden_layers = 4,
        layer_types = ["linear_attention"] * 3 + ["full_attention"],
        full_attention_interval = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 64,
        linear_num_key_heads = 2,
        linear_num_value_heads = 4,
        linear_key_head_dim = 32,
        linear_value_head_dim = 64,
        linear_conv_kernel_dim = 4,
        num_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 256,
        shared_expert_intermediate_size = 256,
        hc_count = _HC,
        hc_lowrank = 32,
        indexer_n_heads = 2,
        indexer_kv_heads = 1,
        indexer_head_dim = 32,
        indexer_budget = 16,
        indexer_compress_ratio = 4,
        ple_layer_ids = [2],
        ngram_size = 3,
        heads_per_ngram = 8,
        ple_embed_dim = 512,
        ple_conv_kernel_size = 4,
        ngram_vocab_size_base = 97,
        output_gate_type = "sigmoid",
        rms_norm_eps = 1e-6,
        max_position_embeddings = 512,
        rope_parameters = {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
            "partial_rotary_factor": 0.25,
        },
        tie_word_embeddings = False,
        bos_token_id = 0,
        eos_token_id = _EOS,
        pad_token_id = 2,
    )


def _packed(type_name, rows, cols, seed):
    from unsloth_zoo.gguf_kernels.testing import random_packed
    return random_packed(_TYPES[type_name], rows, cols, seed = seed, special = False)


def _dequant(type_name, packed, shape):
    from unsloth_zoo.gguf_kernels import dequantize_reference
    return dequantize_reference(packed.reshape(-1), _TYPES[type_name], shape, torch.float32)


def _q8(t, seed):
    import numpy as np

    blocks = gguf.quants.quantize(t.float().numpy(), gguf.GGMLQuantizationType.Q8_0)
    packed = torch.from_numpy(np.ascontiguousarray(blocks)).view(torch.uint8)
    return packed, _dequant("Q8_0", packed, tuple(t.shape))


def _tiled(n_k, r, d):
    return torch.arange(n_k * r * d).view(n_k, r, d).transpose(0, 1).reshape(-1)


def _build():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    config = _config()
    torch.manual_seed(0)
    model = Qwen4ExpForCausalLM(config).float()
    g = torch.Generator().manual_seed(1)
    state = {}
    for name, value in model.state_dict().items():
        if not value.is_floating_point():
            state[name] = value.clone()
            continue
        if name.endswith("A_log"):
            new = torch.empty(value.shape).uniform_(1, 8, generator = g).log()
        elif "norm" in name or "conv1d" in name or "dt_bias" in name:
            new = torch.randn(value.shape, generator = g) * 0.2
        elif "embed" in name:
            new = torch.randn(value.shape, generator = g)
        else:
            new = torch.randn(value.shape, generator = g) / value.shape[-1] ** 0.5
        state[name] = new
    n_k, r = (
        config.linear_num_key_heads,
        config.linear_num_value_heads // config.linear_num_key_heads,
    )
    dv, key_rows = (
        config.linear_value_head_dim,
        2 * config.linear_key_head_dim * config.linear_num_key_heads,
    )
    per_value, per_head = _tiled(n_k, r, dv), _tiled(n_k, r, 1)
    qkv_rows = torch.cat([torch.arange(key_rows), key_rows + per_value])
    out = {}
    seed = [10]

    def put(
        gguf_name,
        hf_name,
        value,
        kind = "F32",
    ):
        seed[0] += 1
        if kind == "F32":
            out[gguf_name] = ("F32", value.float().contiguous())
            return value.float()
        if kind == "BF16":
            out[gguf_name] = ("BF16", value.to(torch.bfloat16).contiguous())
            return value.to(torch.bfloat16).float()
        if kind == "Q8_0":
            packed, dense = _q8(value, seed[0])
        else:
            packed = _packed(kind, value.numel() // value.shape[-1], value.shape[-1], seed[0])
            dense = _dequant(kind, packed, (value.numel() // value.shape[-1], value.shape[-1]))
            packed = packed.view(*value.shape[:-1], -1)
        out[gguf_name] = (kind, packed.contiguous())
        return dense.view(value.shape)

    def linear(
        gguf_name,
        hf_name,
        kind,
        rows = None,
        cols = None,
    ):
        w = state[hf_name]
        w = w if rows is None else w[rows]
        w = w if cols is None else w[:, cols]
        got = put(gguf_name, hf_name, w, kind)
        back = torch.empty_like(got)
        if rows is not None:
            back[rows] = got
        elif cols is not None:
            back[:, cols] = got
        else:
            back = got
        state[hf_name] = back

    def norm(gguf_name, hf_name):  # zero-centred, stored as w + 1
        state[hf_name] = put(gguf_name, hf_name, state[hf_name] + 1) - 1

    linear("token_embd.weight", "model.embed_tokens.weight", "Q8_0")
    for i, kind in enumerate(config.layer_types):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        for gl, hl in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            norm(b + f"{gl}_norm.weight", p + f"{hl}.hc_norm.weight")
            linear(b + f"{gl}_down.weight", p + f"{hl}.input_mix_weight_down.weight", "Q8_0")
            linear(b + f"{gl}_up.weight", p + f"{hl}.input_mix_weight_up.weight", "Q8_0")
            linear(b + f"{gl}_inject.weight", p + f"{hl}.block_inject_weight.weight", "BF16")
        if kind == "linear_attention":
            la = p + "linear_attn."
            linear(b + "attn_qkv.weight", la + "in_proj_qkv.weight", "Q5_K", rows = qkv_rows)
            linear(b + "attn_gate.weight", la + "in_proj_z.weight", "Q8_0", rows = per_value)
            linear(b + "ssm_beta.weight", la + "in_proj_b.weight", "BF16", rows = per_head)
            linear(b + "ssm_alpha.weight", la + "in_proj_a.weight", "BF16", rows = per_head)
            conv = state[la + "conv1d.weight"].squeeze(1)[qkv_rows]
            got = put(b + "ssm_conv1d.weight", None, conv)
            state[la + "conv1d.weight"] = (
                torch.empty_like(got).index_copy_(0, qkv_rows, got).unsqueeze(1)
            )
            a = -state[la + "A_log"].exp()[per_head]
            got = put(b + "ssm_a", None, a)
            state[la + "A_log"] = torch.empty_like(got).index_copy_(0, per_head, (-got).log())
            dt = put(b + "ssm_dt.bias", None, state[la + "dt_bias"][per_head])
            state[la + "dt_bias"] = torch.empty_like(dt).index_copy_(0, per_head, dt)
            state[la + "norm.weight"] = put(b + "ssm_norm.weight", None, state[la + "norm.weight"])
            linear(b + "ssm_out.weight", la + "out_proj.weight", "Q8_0", cols = per_value)
        else:
            sa = p + "self_attn."
            for leaf, hf in (
                ("attn_q", "q_proj"),
                ("attn_k", "k_proj"),
                ("attn_v", "v_proj"),
                ("attn_output", "o_proj"),
            ):
                linear(b + f"{leaf}.weight", sa + f"{hf}.weight", "Q8_0")
            norm(b + "attn_q_norm.weight", sa + "q_norm.weight")
            norm(b + "attn_k_norm.weight", sa + "k_norm.weight")
            norm(b + "indexer.q_norm.weight", sa + "indexer.q_layernorm.weight")
            norm(b + "indexer.k_norm.weight", sa + "indexer.k_layernorm.weight")
            qk = state[sa + "indexer.index_qk_proj.weight"]
            n_q = config.indexer_n_heads * config.indexer_head_dim
            q = put(b + "indexer.q_proj.weight", None, qk[:n_q], "BF16")
            k = put(b + "indexer.k_proj.weight", None, qk[n_q:], "BF16")
            state[sa + "indexer.index_qk_proj.weight"] = torch.cat([q, k])
        if i + 1 in config.ple_layer_ids:
            ple = p + "ple."
            got = put(
                b + "ple_conv1d.weight", None, state[ple + "conv1d.weight"].squeeze(1), "BF16"
            )
            state[ple + "conv1d.weight"] = got.unsqueeze(1)
            linear(b + "ple_key.weight", ple + "key_proj.weight", "BF16")
            linear(b + "ple_value.weight", ple + "value_proj.weight", "BF16")
            for leaf in ("key", "query", "conv"):
                norm(b + f"ple_norm_{leaf}.weight", ple + f"norm_{leaf}.weight")
        mlp = p + "mlp."
        state[mlp + "gate.weight"] = put(
            b + "ffn_gate_inp.weight", None, state[mlp + "gate.weight"]
        )
        shared_gate = put(
            b + "ffn_gate_inp_shexp.weight", None, state[mlp + "shared_expert_gate.weight"][0]
        )
        state[mlp + "shared_expert_gate.weight"] = shared_gate[None]
        for leaf in ("gate", "up", "down"):
            linear(
                b + f"ffn_{leaf}_shexp.weight", mlp + f"shared_expert.{leaf}_proj.weight", "Q8_0"
            )
        # Layer 0: gate and up experts of different types (the published UD-IQ1_S has one such layer).
        gate_kind, up_kind = ("IQ2_XXS", "Q8_0") if i == 0 else ("IQ2_XXS", "IQ2_XXS")
        gate_up = state[mlp + "experts.gate_up_proj"]
        half = gate_up.shape[1] // 2
        gate = put(b + "ffn_gate_exps.weight", None, gate_up[:, :half].contiguous(), gate_kind)
        up = put(b + "ffn_up_exps.weight", None, gate_up[:, half:].contiguous(), up_kind)
        state[mlp + "experts.gate_up_proj"] = torch.cat([gate, up], dim = 1)
        state[mlp + "experts.down_proj"] = put(
            b + "ffn_down_exps.weight",
            None,
            state[mlp + "experts.down_proj"],
            "Q8_0" if i == 3 else "IQ2_XXS",
        )
    norm("output_hc_norm.weight", "model.hyper_connection_mixer.hc_norm.weight")
    linear(
        "output_hc_down.weight", "model.hyper_connection_mixer.input_mix_weight_down.weight", "Q8_0"
    )
    linear("output_hc_up.weight", "model.hyper_connection_mixer.input_mix_weight_up.weight", "Q8_0")
    linear("output.weight", "lm_head.weight", "Q8_0")
    table_name = next(n for n in state if n.endswith("ngram_embedding.weight"))
    rows = state[table_name].shape[0]
    packed = _packed("IQ4_NL", rows, state[table_name].shape[1], 99)
    out[_TABLE] = ("IQ4_NL", packed)
    state[table_name] = _dequant("IQ4_NL", packed, tuple(state[table_name].shape))
    return config, model, state, out


def _metadata(config, model):
    ngram = next(m for m in model.modules() if hasattr(m, "ngram_heads_offsets"))
    a = "qwen4exp"
    T = gguf.GGUFValueType
    return {
        "general.architecture": ("str", a),
        f"{a}.block_count": ("u32", config.num_hidden_layers),
        f"{a}.context_length": ("u32", config.max_position_embeddings),
        f"{a}.embedding_length": ("u32", config.hidden_size),
        f"{a}.attention.head_count": ("u32", config.num_attention_heads),
        f"{a}.attention.head_count_kv": ("u32", config.num_key_value_heads),
        f"{a}.rope.dimension_sections": ("ai32", [3, 3, 2, 0]),
        f"{a}.rope.freq_base": ("f32", 10000.0),
        f"{a}.attention.layer_norm_rms_epsilon": ("f32", 1e-6),
        f"{a}.expert_count": ("u32", config.num_experts),
        f"{a}.expert_used_count": ("u32", config.num_experts_per_tok),
        f"{a}.attention.key_length": ("u32", config.head_dim),
        f"{a}.attention.value_length": ("u32", config.head_dim),
        f"{a}.expert_feed_forward_length": ("u32", config.moe_intermediate_size),
        f"{a}.expert_shared_feed_forward_length": ("u32", config.shared_expert_intermediate_size),
        f"{a}.ssm.conv_kernel": ("u32", config.linear_conv_kernel_dim),
        f"{a}.ssm.state_size": ("u32", config.linear_key_head_dim),
        f"{a}.ssm.group_count": ("u32", config.linear_num_key_heads),
        f"{a}.ssm.time_step_rank": ("u32", config.linear_num_value_heads),
        f"{a}.ssm.inner_size": (
            "u32",
            config.linear_num_value_heads * config.linear_value_head_dim,
        ),
        f"{a}.full_attention_interval": ("u32", 4),
        f"{a}.rope.dimension_count": ("u32", 16),
        f"{a}.hyper_connection.count": ("u32", config.hc_count),
        f"{a}.hyper_connection.low_rank": ("u32", config.hc_lowrank),
        f"{a}.attention.indexer.head_count": ("u32", config.indexer_n_heads),
        f"{a}.attention.indexer.key_length": ("u32", config.indexer_head_dim),
        f"{a}.attention.indexer.top_k": ("u32", config.indexer_budget),
        f"{a}.attention.compress_ratios": ("ai32", [0, 0, 0, 4]),
        f"{a}.ple.layers": ("ai32", [1]),
        f"{a}.ple.ngram_size": ("u32", 3),
        f"{a}.ple.heads_per_ngram": ("u32", 8),
        f"{a}.ple.conv_kernel": ("u32", 4),
        f"{a}.ple.eos_token_id": ("u32", _EOS),
        f"{a}.embedding_length_per_layer_input": ("u32", config.ple_embed_dim // 16),
        f"{a}.ple.layer_multipliers": ("au64", ngram.layer_multipliers.tolist()),
        f"{a}.ple.head_offsets": ("au64", list(ngram.head_offsets)),
        f"{a}.ple.head_vocab_sizes": ("au64", list(ngram.head_vocab_sizes)),
        "tokenizer.ggml.model": ("str", "gpt2"),
        "tokenizer.ggml.tokens": ("astr", [f"<t{i}>" for i in range(_VOCAB)]),
        "tokenizer.ggml.bos_token_id": ("u32", 0),
        "tokenizer.ggml.eos_token_id": ("u32", _EOS),
        "tokenizer.ggml.padding_token_id": ("u32", 2),
    }, T


def _write_one(path, kv, tensors, shard, count, total):
    T = gguf.GGUFValueType
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    for key, (kind, value) in kv.items():
        if key == "general.architecture":
            continue
        if kind == "u32":
            w.add_uint32(key, int(value))
        elif kind == "f32":
            w.add_float32(key, float(value))
        elif kind == "str":
            w.add_string(key, value)
        elif kind == "astr":
            w.add_array(key, list(value))
        else:
            sub = {"ai32": T.INT32, "au64": T.UINT64}[kind]
            w.add_key_value(key, list(value), T.ARRAY, sub)
    if shard:
        # gguf-split writes general.* into the first shard only.
        w.kv_data[0].pop("general.architecture", None)
    w.add_uint16("split.no", shard)
    w.add_uint16("split.count", count)
    w.add_int32("split.tensors.count", total)
    for name, (kind, data) in tensors.items():
        if kind in ("F32", "BF16"):
            raw = data.view(torch.uint8) if kind == "BF16" else data
            w.add_tensor(name, raw.numpy(), raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
        else:
            w.add_tensor(name, data.numpy(), raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _as_bf16(kind, data):
    if kind == "BF16":
        return data
    if kind == "F32":
        return data.to(torch.bfloat16)
    block_elements, block_bytes = {"Q8_0": (32, 34), "Q5_K": (256, 176)}[kind]
    rows, cols = data.shape[0], data.shape[-1] // block_bytes * block_elements
    return _dequant(kind, data, (rows, cols)).to(torch.bfloat16)


def _fuse(tensors, config):
    fused = dict(tensors)
    for i, kind in enumerate(config.layer_types):
        b = f"blk.{i}."
        pairs = [
            ("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"),
            ("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"),
        ]
        if kind == "linear_attention":
            pairs += [
                ("attn_qkv_gate", "attn_qkv", "attn_gate"),
                ("ssm_beta_alpha", "ssm_beta", "ssm_alpha"),
            ]
        for merged, first, second in pairs:
            (k1, d1), (k2, d2) = fused.pop(b + first + ".weight"), fused.pop(b + second + ".weight")
            if k1 != k2:
                k1, d1, k2, d2 = "BF16", _as_bf16(k1, d1), "BF16", _as_bf16(k2, d2)
            fused[b + merged + ".weight"] = (k1, torch.cat([d1, d2]))
    return fused


def _write_split(
    tmp_path,
    kv,
    tensors,
    stem = "tiny",
):
    tensors = dict(tensors)
    table = {_TABLE: tensors.pop(_TABLE)}
    shards = [{}, tensors, table]
    paths = [str(tmp_path / f"{stem}-0000{i + 1}-of-00003.gguf") for i in range(3)]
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
            # As FastLanguageModel does: else a 2nd packed load gets a ggml-attn kernel the QSA indexer can't read.
            attn_implementation = "sdpa",
        )
    return model.eval()


def _reference(config, state):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    model = Qwen4ExpForCausalLM(config).float()
    missing, unexpected = model.load_state_dict(state, strict = False)
    assert not missing and not unexpected, (missing, unexpected)
    return model.eval()


def _mlp(layer, x):
    out = layer.mlp(x)
    return out[0] if isinstance(out, tuple) else out


def _dense_experts(model):
    """Swap packed expert stacks for float32 dense copies, for an exact check (the packed MoE path runs in bf16)."""
    for module in model.modules():
        for name in ("gate_up_proj", "down_proj"):
            param = module._parameters.get(name) if hasattr(module, "_parameters") else None
            if getattr(param, "packed_format", None) == "gguf":
                module._parameters[name] = torch.nn.Parameter(
                    param.dequantize(dtype = torch.float32), requires_grad = False
                )
    return model


def _ids():
    # Longer than the QSA budget (16), so the indexer selects.
    ids = torch.randint(3, _VOCAB, (2, 24), generator = torch.Generator().manual_seed(1))
    ids[0, 9] = _EOS
    return ids


@pytest.fixture(scope = "module")
def fixture(tmp_path_factory):
    _skip_unless_supported()
    import unsloth  # noqa: F401  (Unsloth's Qwen4Exp patches, for both arms)

    tmp = tmp_path_factory.mktemp("qwen4exp_gguf")
    config, model, state, tensors = _build()
    kv, _ = _metadata(config, model)
    paths = _write_split(tmp, kv, tensors)
    return tmp, paths, config, model, state, tensors, kv


def test_real_ud_iq1_s_names_all_map():
    _skip_unless_supported()
    import copy

    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_ARCHS, EXTRA_GGUF_CONFIG_ARCHS

    a = "qwen4exp"
    metadata = {f"{a}.{k}": v for k, v in _REAL_METADATA.items()}
    metadata["tokenizer.ggml.tokens"] = 248320
    metadata["tokenizer.ggml.eos_token_id"] = 248046
    config_dict = EXTRA_GGUF_CONFIG_ARCHS[a](metadata, ())
    assert config_dict["layer_types"][:4] == ["linear_attention"] * 3 + ["full_attention"]
    assert config_dict["linear_value_head_dim"] == 128 and config_dict["ple_embed_dim"] == 2560
    assert config_dict["ple_layer_ids"] == [2] and config_dict["eos_token_id"] == [248044, 248046]
    config_dict.pop("model_type")
    config = Qwen4ExpTextConfig(**config_dict)
    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(config)
    params = dict(model.named_parameters())
    names = list(_REAL_GLOBAL)
    for i, kind in enumerate(config.layer_types):
        leaves = _REAL_COMMON + (_REAL_LINEAR if kind == "linear_attention" else _REAL_QSA)
        leaves = leaves + (_REAL_PLE if i == 1 else [])
        names += [f"blk.{i}.{leaf}" for leaf in leaves]
    assert len(names) == 1223
    mapping = copy.deepcopy(EXTRA_GGUF_ARCHS[a](config))
    renamings = [e for e in mapping if isinstance(e, WeightRenaming)]
    converters = [e for e in mapping if isinstance(e, WeightConverter)]
    fed = {}
    for name in names:
        target = rename_source_key(name, renamings, converters)[0]
        assert target in params, (name, target)
        fed.setdefault(target, []).append(name)
    # Only the n-gram table may be unfed: it stays in the file, and a frozen table store reads its rows.
    unfed = [n for n in params if n not in fed]
    assert set(unfed) <= {"model.layers.1.ple.ple_embedding.ngram_embedding.weight"}, unfed[:5]


def test_config_from_the_gguf_metadata(fixture):
    tmp, paths, config, model, state, tensors, kv = fixture
    from transformers import AutoConfig

    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(
            os.path.dirname(paths[0]), gguf_file = os.path.basename(paths[0])
        )
    assert type(got).__name__ == "Qwen4ExpTextConfig"
    for key in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "layer_types",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "hc_count",
        "hc_lowrank",
        "indexer_n_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "ple_layer_ids",
        "ngram_size",
        "heads_per_ngram",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "output_gate_type",
        "eos_token_id",
        "tie_word_embeddings",
    ):
        assert getattr(got, key) == getattr(config, key), key
    for key in ("mrope_section", "partial_rotary_factor", "rope_theta"):
        assert got.rope_parameters[key] == config.rope_parameters[key], key


def test_packed_load_matches_the_dense_reference(fixture):
    tmp, paths, config, model, state, tensors, kv = fixture
    packed = _gguf_load(paths)
    census = packed._unsloth_gguf_packed_census
    assert census["packed_experts"] == 2 * 4
    # Layer 0 quantizes its gate and up experts differently: one stack, both halves packed.
    halves = packed.model.layers[0].mlp.experts.gate_up_proj
    assert gp._type_halves(halves.ggml_type) == (_TYPES["IQ2_XXS"], _TYPES["Q8_0"])
    assert (
        census["types"]["IQ2_XXS + Q8_0"] == 1
        and halves.nbytes < halves._original_shape.numel() * 2
    )
    assert packed.model.layers[1].mlp.experts.gate_up_proj.packed_format == "gguf"
    assert type(packed.model.layers[0].linear_attn.in_proj_qkv).__name__ == "UnslothGGUFLinear"
    assert type(packed.model.layers[0].linear_attn.out_proj).__name__ == "UnslothGGUFLinear"
    ngram = next(m for m in packed.modules() if hasattr(m, "ngram_heads_offsets"))
    table_name = next(n for n in state if n.endswith("ngram_embedding.weight"))
    store = ngram.ngram_embedding.frozen_table_store
    assert store.planes["weight"].st_dtype == "GGUF_IQ4_NL"
    rows = torch.tensor([0, 5, state[table_name].shape[0] - 1])
    assert torch.equal(store.gather(rows), state[table_name][rows])
    reference = _reference(config, state)
    want_ngram = next(m for m in reference.modules() if hasattr(m, "ngram_heads_offsets"))
    for buffer in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        assert torch.equal(getattr(ngram, buffer), getattr(want_ngram, buffer)), buffer
    got = {}
    for name, module in packed.named_modules():
        if getattr(type(module), "_unsloth_gguf_packed_linear", False):
            got[name + ".weight"] = module.dequantize_weight(torch.float32)
    for name, value in packed.state_dict().items():
        if name not in got:
            got[name] = (
                value.dequantize(dtype = torch.float32)
                if getattr(value, "packed_format", None) == "gguf"
                else value
            )
    for name, want in state.items():
        if name == table_name:
            continue
        assert torch.equal(got[name].to(want.dtype), want), name
    ids = _ids()
    with torch.no_grad():
        want = reference(input_ids = ids).logits
        # Compare per layer: over the whole model, 16-bit expert rounding can reroute a token.
        torch.manual_seed(0)
        x = torch.randn(2, 16, config.get_text_config().hidden_size)
        for i, layer in enumerate(packed.model.layers):
            rounded, full = _mlp(layer, x), _mlp(_dense_experts(layer), x)
            assert (rounded - full).norm() < 0.02 * full.norm(), i
        exact = packed(input_ids = ids).logits
    torch.testing.assert_close(exact, want, rtol = 1e-5, atol = 1e-5)


def test_the_table_of_a_gguf_names_the_rows_of_a_later_batch(fixture, monkeypatch):
    from unsloth_zoo import frozen_table_store as fts

    if not hasattr(fts, "frozen_table_read_ahead"):
        pytest.skip(reason = "this unsloth_zoo reads no rows ahead")
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    model = _gguf_load(fixture[1])
    ((_, table),) = fts.iter_frozen_table_modules(model)
    assert fts.frozen_table_read_ahead(model) is not None
    seen, gather = [], table.frozen_table_store.gather
    monkeypatch.setattr(
        table.frozen_table_store,
        "gather",
        lambda ids, **kw: seen.append(ids.clone()) or gather(ids, **kw),
    )
    with torch.no_grad():
        model(input_ids = _ids())
    assert torch.equal(table._unsloth_ids_of_tokens(_ids()), seen[0])


def test_mixed_halves_stay_packed_beside_an_unpacked_stack(fixture, tmp_path):
    tmp, paths, config, model, state, tensors, kv = fixture
    # Layer 1's float gate unpacks that layer, so the loader's shared Dequantize op also sees layer 0's halves.
    gate = "blk.1.ffn_gate_exps.weight"
    kind, blocks = tensors[gate]
    dense = state["model.layers.1.mlp.experts.gate_up_proj"]
    E, N, K = dense.shape
    floats = _dequant(kind, blocks, (E, N // 2, K)).to(torch.bfloat16)
    loaded = _gguf_load(_write_split(tmp_path, kv, {**tensors, gate: ("BF16", floats)}))
    halves, unpacked = (loaded.model.layers[i].mlp.experts.gate_up_proj for i in (0, 1))
    assert gp._type_halves(halves.ggml_type) == (_TYPES["IQ2_XXS"], _TYPES["Q8_0"])
    assert torch.equal(
        halves.dequantize(dtype = torch.float32), state["model.layers.0.mlp.experts.gate_up_proj"]
    )
    want = torch.cat([floats.float(), dense[:, N // 2 :]], dim = 1)
    assert not hasattr(unpacked, "ggml_type") and torch.equal(unpacked.float(), want)


def test_layer_bytes_count_the_padding_of_mixed_halves(fixture):
    tmp, paths, config, model, state, tensors, kv = fixture
    gate, up = (tensors[f"blk.0.ffn_{leaf}_exps.weight"][1].numel() for leaf in ("gate", "up"))
    without = gp.gguf_layer_bytes(paths[0])
    sized = gp.gguf_layer_bytes(paths[0], config)
    assert gate < up and sized[0] - without[0] == up - gate


def test_fused_converter_layout_loads_the_same(fixture, tmp_path):
    tmp, paths, config, model, state, tensors, kv = fixture
    fused = _fuse(tensors, config)
    assert "blk.0.hc_attn_down_inject.weight" in fused and "blk.0.attn_qkv_gate.weight" in fused
    fused_paths = _write_split(tmp_path, kv, fused, stem = "fused")
    a, b = _dense_experts(_gguf_load(paths)), _dense_experts(_gguf_load(fused_paths))
    ids = _ids()
    with torch.no_grad():
        want, got = a(input_ids = ids).logits, b(input_ids = ids).logits
    # Halves of different types were merged as BF16, so the weights differ by BF16 rounding only.
    torch.testing.assert_close(got, want, rtol = 0, atol = 0.05 * float(want.abs().max()))
    # The LoRA GGUF export targets the fused names, so the load records each fused tensor's halves.
    assert "fused" not in a._unsloth_gguf_base
    recorded = b._unsloth_gguf_base["fused"]
    for i, kind in enumerate(config.layer_types):
        assert recorded[f"blk.{i}.hc_attn_down_inject.weight"] == [
            config.hc_lowrank,
            config.hc_count,
        ]
        if kind == "linear_attention":
            value = config.linear_num_value_heads * config.linear_value_head_dim
            qkv = 2 * config.linear_num_key_heads * config.linear_key_head_dim + value
            assert recorded[f"blk.{i}.attn_qkv_gate.weight"] == [qkv, value]
            assert recorded[f"blk.{i}.ssm_beta_alpha.weight"] == [config.linear_num_value_heads] * 2
        else:
            assert f"blk.{i}.attn_qkv_gate.weight" not in recorded


def test_fused_tensor_scale_is_applied_to_both_halves(fixture, tmp_path):
    tmp, paths, config, model, state, tensors, kv = fixture
    fused = _fuse(tensors, config)
    layer = config.layer_types.index("linear_attention")
    scaled = dict(fused)
    scaled[f"blk.{layer}.ssm_beta_alpha.scale"] = ("F32", torch.tensor([0.5]))
    want = _gguf_load(_write_split(tmp_path, kv, fused, stem = "plain")).state_dict()
    got = _gguf_load(_write_split(tmp_path, kv, scaled, stem = "scaled")).state_dict()
    changed = sorted(name for name in want if not torch.equal(got[name], want[name]))
    assert len(changed) == 2 and all(
        f"layers.{layer}.linear_attn." in name for name in changed
    ), changed
    for name in changed:
        torch.testing.assert_close(got[name].float(), 0.5 * want[name].float(), rtol = 0, atol = 0)


def test_lora_trains_and_adapter_reloads(fixture):
    tmp, paths, config, model, state, tensors, kv = fixture
    import peft

    torch.manual_seed(3)
    lora = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "o_proj", "in_proj_qkv", "out_proj", "down_proj"],
        init_lora_weights = False,
    )
    packed = peft.get_peft_model(_gguf_load(paths), lora).train()
    trainable = {n: p for n, p in packed.named_parameters() if p.requires_grad}
    assert any("linear_attn.in_proj_qkv" in n for n in trainable) and any(
        "shared_expert" in n for n in trainable
    )
    optimizer = torch.optim.SGD(trainable.values(), lr = 0.005)
    ids = _ids()
    losses = []
    for step in range(3):
        loss = packed(input_ids = ids, labels = ids).loss
        loss.backward()
        if step == 0:
            for name, param in trainable.items():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                if ".indexer." not in name:
                    assert param.grad.abs().sum() > 0, name
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        losses.append(float(loss))
    assert losses[-1] < losses[0], losses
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


def test_ngram_head_mismatch_is_refused(fixture):
    tmp, paths, config, model, state, tensors, kv = fixture
    from transformers.integrations.gguf.reader import read_gguf_metadata

    from unsloth.models.gguf_packed_archs import qwen4exp_finish_gguf_load

    metadata = dict(read_gguf_metadata(paths[0])[0])
    sizes = list(metadata["qwen4exp.ple.head_vocab_sizes"])
    metadata["qwen4exp.ple.head_vocab_sizes"] = sizes[1:] + sizes[:1]
    with pytest.raises(ValueError, match = "n-gram heads"):
        qwen4exp_finish_gguf_load(model, paths, metadata)


# The published UD-IQ1_S (unsloth/Qwen3.8-Flash-Next-GGUF): its qwen4exp.* metadata and tensor names.
_REAL_METADATA = {
    "block_count": 48,
    "context_length": 262144,
    "embedding_length": 2560,
    "attention.head_count": 24,
    "attention.head_count_kv": 2,
    "rope.dimension_sections": [11, 11, 10, 0],
    "rope.freq_base": 10000000.0,
    "attention.layer_norm_rms_epsilon": 1e-6,
    "expert_count": 512,
    "expert_used_count": 10,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "expert_feed_forward_length": 640,
    "expert_shared_feed_forward_length": 640,
    "ssm.conv_kernel": 4,
    "ssm.state_size": 128,
    "ssm.group_count": 16,
    "ssm.time_step_rank": 48,
    "ssm.inner_size": 6144,
    "full_attention_interval": 4,
    "rope.dimension_count": 64,
    "hyper_connection.count": 4,
    "hyper_connection.low_rank": 320,
    "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048,
    "attention.compress_ratios": [0, 0, 0, 4] * 12,
    "ple.layers": [1],
    "ple.ngram_size": 3,
    "ple.heads_per_ngram": 8,
    "ple.conv_kernel": 4,
    "ple.eos_token_id": 248044,
    "embedding_length_per_layer_input": 160,
    "ple.layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
    "ple.head_offsets": [
        0,
        20000003,
        40000026,
        60000059,
        80000106,
        100000165,
        120000228,
        140000297,
        160000374,
        180000455,
        200000548,
        220000655,
        240000802,
        260000955,
        280001114,
        300001275,
    ],
    "ple.head_vocab_sizes": [
        20000003,
        20000023,
        20000033,
        20000047,
        20000059,
        20000063,
        20000069,
        20000077,
        20000081,
        20000093,
        20000107,
        20000147,
        20000153,
        20000159,
        20000161,
        20000171,
    ],
    "ple.image_token_id": 248056,
}
_REAL_GLOBAL = [
    "output.weight",
    "output_hc_down.weight",
    "output_hc_norm.weight",
    "output_hc_up.weight",
    "token_embd.weight",
]
_REAL_COMMON = [
    "ffn_down_exps.weight",
    "ffn_down_shexp.weight",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_exps.weight",
    "ffn_up_shexp.weight",
    "hc_attn_down.weight",
    "hc_attn_inject.weight",
    "hc_attn_norm.weight",
    "hc_attn_up.weight",
    "hc_ffn_down.weight",
    "hc_ffn_inject.weight",
    "hc_ffn_norm.weight",
    "hc_ffn_up.weight",
]
_REAL_LINEAR = [
    "attn_gate.weight",
    "attn_qkv.weight",
    "ssm_a",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
]
_REAL_QSA = [
    "attn_k.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_v.weight",
    "indexer.k_norm.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.q_proj.weight",
]
_REAL_PLE = [
    "ple_conv1d.weight",
    "ple_key.weight",
    "ple_norm_conv.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_value.weight",
]


def test_config_full_attention_interval_is_optional_like_llama_cpp():
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS

    a = "qwen4exp"
    metadata = {f"{a}.{k}": v for k, v in _REAL_METADATA.items()}
    metadata["tokenizer.ggml.tokens"] = 248320
    metadata["tokenizer.ggml.eos_token_id"] = 248046
    want = EXTRA_GGUF_CONFIG_ARCHS[a](metadata, ())
    del metadata[f"{a}.full_attention_interval"]
    assert EXTRA_GGUF_CONFIG_ARCHS[a](metadata, ()) == want


_DENSE_PROBE = r"""
import json, os, sys
folder, gguf_file = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])
import torch
import unsloth
from unsloth import FastLanguageModel
from unsloth.models import gguf_packed as gp
from test_gguf_packed_qwen4exp import _ids

model, tokenizer = FastLanguageModel.from_pretrained(folder, gguf_file = gguf_file, max_seq_length = 64)
packed = gp.is_gguf_packed_model(model)
model = FastLanguageModel.get_peft_model(
    model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "o_proj", "in_proj_qkv", "out_proj", "down_proj"]
)
optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.05)
ids, losses = _ids(), []
model.train()
for _ in range(3):
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none = True)
    losses.append(float(loss))
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "file": unsloth.__file__, "packed": packed,
                             "losses": losses}))
"""


def test_dense_request_loads_packed_and_trains(fixture, tmp_path):
    """Runs on CPU in a subprocess, since the suite spoofs CUDA in-process."""
    import json
    import subprocess
    from pathlib import Path

    tmp, paths, config, model, state, tensors, kv = fixture
    kv = dict(kv)
    # A BPE vocabulary the GGUF tokenizer reader accepts: the loader builds the tokenizer too.
    tokens = list(kv["tokenizer.ggml.tokens"][1])
    tokens[3:6] = ["a", "b", "ab"]
    kv["tokenizer.ggml.tokens"] = ("astr", tokens)
    kv["tokenizer.ggml.merges"] = ("astr", ["a b"])
    paths = _write_split(tmp_path, kv, tensors)
    root = Path(__file__).resolve().parents[1]
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "UNSLOTH_FORCE_CPU": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _DENSE_PROBE,
            str(tmp_path),
            os.path.basename(paths[0]),
            os.path.dirname(os.path.abspath(__file__)),
        ],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(root),
        timeout = 900,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    assert probe is not None, out.stdout[-1500:] + out.stderr[-3000:]
    if probe["device_type"] != "cpu":
        pytest.skip(
            f"CPU-backend probe; this host selects {probe['device_type']} (GPU path: AMD CI run)"
        )
    assert Path(probe["file"]).resolve().is_relative_to(root), probe["file"]
    assert "loading it with gguf_packed = True" in out.stdout
    assert probe["packed"]
    losses = probe["losses"]
    assert all(torch.isfinite(torch.tensor(losses))) and losses[-1] < losses[0], losses


def test_tokenizer_reads_without_the_packed_load(fixture, tmp_path):
    """Studio reads the tokenizer before the model, outside the packed scope (main: "qwen4exp is not supported yet")."""
    from transformers import AutoTokenizer

    from unsloth._gguf_load import _drop_tokens_outside_the_gguf, load_gguf_tokenizer_if_missing
    from unsloth.models import gguf_packed as gp

    tmp, paths, config, model, state, tensors, kv = fixture
    kv = dict(kv)
    tokens = list(kv["tokenizer.ggml.tokens"][1])
    tokens[3:6] = ["a", "b", "ab"]
    kv["tokenizer.ggml.tokens"] = ("astr", tokens)
    kv["tokenizer.ggml.merges"] = ("astr", ["a b"])
    paths = _write_split(tmp_path, kv, tensors)
    name = os.path.basename(paths[0])
    tokenizer = load_gguf_tokenizer_if_missing(str(tmp_path), name, local_files_only = True)
    with gp._extra_gguf_config_archs():
        packed = AutoTokenizer.from_pretrained(str(tmp_path), gguf_file = name, local_files_only = True)
    packed = _drop_tokens_outside_the_gguf(packed)
    assert tokenizer.get_vocab() == packed.get_vocab()
    assert tokenizer("ab a b")["input_ids"] == packed("ab a b")["input_ids"]
    # No scope leak.
    with pytest.raises(ValueError, match = "qwen4exp"):
        AutoTokenizer.from_pretrained(str(tmp_path), gguf_file = name, local_files_only = True)


@pytest.mark.parametrize("pre", ["qwen4", "qwen35"])
def test_tokenizer_splits_like_qwen35(fixture, tmp_path, pre):
    """transformers' GPT-2 fallback for an unknown `qwen4` pre-tokenizer cut `\\n\\n` in two."""
    from unsloth._gguf_load import load_gguf_tokenizer_if_missing

    tmp, paths, config, model, state, tensors, kv = fixture
    kv = dict(kv)
    tokens = list(kv["tokenizer.ggml.tokens"][1])
    tokens[3:7] = ["a", "\u010a", "\u010a\u010a", "!"]
    kv["tokenizer.ggml.tokens"] = ("astr", tokens)
    kv["tokenizer.ggml.merges"] = ("astr", ["\u010a \u010a"])
    kv["tokenizer.ggml.pre"] = ("str", pre)
    paths = _write_split(tmp_path, kv, tensors)
    tokenizer = load_gguf_tokenizer_if_missing(
        str(tmp_path), os.path.basename(paths[0]), local_files_only = True
    )
    ids = tokenizer("a!\n\na", add_special_tokens = False)["input_ids"]
    assert tokenizer.convert_ids_to_tokens(ids) == ["a", "!", "\u010a\u010a", "a"]


_RELOAD_PROBE = r"""
import json, os, sys
folder, gguf_file, tests, out = sys.argv[1:5]
sys.path.insert(0, tests)
import torch
import unsloth
from unsloth import FastLanguageModel
from test_gguf_packed_qwen4exp import _ids

# sdpa: a second GGUF load in one process otherwise picks transformers' hub attention kernel (mask None).
model, tokenizer = FastLanguageModel.from_pretrained(
    folder, gguf_file = gguf_file, gguf_packed = True, max_seq_length = 64, attn_implementation = "sdpa"
)
model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "o_proj", "out_proj"])
with torch.no_grad():
    for name, param in model.named_parameters():
        if "lora_B" in name:
            param.normal_(0, 0.05)
ids = _ids()
model.eval()
with torch.no_grad():
    want = model(input_ids = ids).logits
model.save_pretrained(out)
config = json.load(open(os.path.join(out, "unsloth_gguf.json")))
del model
reloaded, _ = FastLanguageModel.from_pretrained(out, max_seq_length = 64, attn_implementation = "sdpa")
reloaded.eval()
with torch.no_grad():
    got = reloaded(input_ids = ids).logits
# Re-saving the reloaded adapter (resumed training) keeps the record.
reloaded.save_pretrained(out + "_resaved")
resaved = json.load(open(os.path.join(out + "_resaved", "unsloth_gguf.json")))
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "file": unsloth.__file__,
    "record": [config.get("gguf_file"), config.get("gguf_packed")],
    "resaved": [resaved.get("gguf_file"), resaved.get("gguf_packed")],
    # The CPU backend's adapter reload grows the vocabulary by one row (as with an explicit gguf_file): compare the
    # GGUF's own vocabulary.
    "peft": hasattr(reloaded, "peft_config"), "max_abs_diff": float((got[..., :want.shape[-1]] - want).abs().max())}))
"""


_FRESH_RESAVE_PROBE = r"""
import json, os, sys
import unsloth
from unsloth import FastLanguageModel
adapter, out = sys.argv[1:3]
model, _ = FastLanguageModel.from_pretrained(adapter, max_seq_length = 64, attn_implementation = "sdpa")
model.save_pretrained(out)
print("RESAVED " + open(os.path.join(out, "unsloth_gguf.json")).read().replace(chr(10), ""))
"""


def test_adapter_reloads_from_its_folder_alone(fixture, tmp_path):
    import json
    import subprocess
    from pathlib import Path

    tmp, paths, config, model, state, tensors, kv = fixture
    kv = dict(kv)
    tokens = list(kv["tokenizer.ggml.tokens"][1])
    tokens[3:6] = ["a", "b", "ab"]
    kv["tokenizer.ggml.tokens"] = ("astr", tokens)
    kv["tokenizer.ggml.merges"] = ("astr", ["a b"])
    (tmp_path / "base").mkdir()
    paths = _write_split(tmp_path / "base", kv, tensors)
    root = Path(__file__).resolve().parents[1]
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "UNSLOTH_FORCE_CPU": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _RELOAD_PROBE,
            str(tmp_path / "base"),
            os.path.basename(paths[0]),
            os.path.dirname(os.path.abspath(__file__)),
            str(tmp_path / "adapter"),
        ],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(root),
        timeout = 900,
    )
    probe = next(
        (json.loads(l[6:]) for l in out.stdout.splitlines() if l.startswith("PROBE ")), None
    )
    assert probe is not None, out.stdout[-1500:] + out.stderr[-3000:]
    if probe["device_type"] != "cpu":
        pytest.skip(
            f"CPU-backend probe; this host selects {probe['device_type']} (GPU path: AMD CI run)"
        )
    assert Path(probe["file"]).resolve().is_relative_to(root), probe["file"]
    assert probe["record"] == [os.path.basename(paths[0]), True]
    assert probe["resaved"] == probe["record"]
    assert "was trained on the GGUF" in out.stdout
    assert probe["peft"]
    assert probe["max_abs_diff"] == 0.0, probe
    # A fresh process reloading the adapter keeps it too (GPU loaders bind save_pretrained during the load).
    fresh = subprocess.run(
        [
            sys.executable,
            "-c",
            _FRESH_RESAVE_PROBE,
            str(tmp_path / "adapter"),
            str(tmp_path / "fresh"),
        ],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(root),
        timeout = 900,
    )
    line = next((l for l in fresh.stdout.splitlines() if l.startswith("RESAVED ")), None)
    assert line is not None, fresh.stdout[-1500:] + fresh.stderr[-3000:]
    resaved = json.loads(line[8:])
    assert [resaved["gguf_file"], resaved["gguf_packed"]] == probe["record"]


@pytest.mark.parametrize("wide", [False, True])
def test_lora_merges_into_a_copy_of_the_gguf(fixture, tmp_path, monkeypatch, wide):
    """Only adapted tensors change, `ssm_out` included (its columns are permuted); `wide` keeps them in 16 bit."""
    tmp, paths, config, model, state, tensors, kv = fixture
    import peft

    from unsloth.models import gguf_requant as rq
    from unsloth.models import gguf_stream_merge as sm
    from unsloth.models import lora_rounding

    monkeypatch.setattr(sm, "_WIDE_TARGETS_SHARE", 1e9 if wide else 0)
    torch.manual_seed(3)
    lora = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "out_proj",
            "down_proj",
        ],
        init_lora_weights = False,
    )
    paths = _write_split(tmp_path, {**kv, "general.file_type": ("u32", 24)}, tensors, "iq1_s")
    packed = _gguf_load(paths)
    trained = peft.get_peft_model(packed, lora).eval()
    permuted = [
        name
        for name, layer in sm._lora_layers(trained)
        if layer.get_base_layer().input_permutation is not None
    ]
    assert permuted and all(name.endswith("linear_attn.out_proj") for name in permuted)
    plan, reason = sm.plan_stream_merge(trained, None, "iq1_s")
    assert plan is not None, reason
    out = tmp_path / "merged" / "merged.gguf"
    out.parent.mkdir()
    sm.write_stream_merged_gguf(plan, out)
    merged = dict(_gguf_load([str(out)]).named_modules())
    names = {name: info["name"] for info, name, *_ in plan["targets"]}
    for name, layer in sm._lora_layers(trained):
        base = layer.get_base_layer()
        delta = sm._lora_delta(layer, list(layer.active_adapters), "cpu")
        want = base.dequantize_weight(torch.float32) + delta
        if wide:
            got = merged[name].weight
            assert torch.equal(got.float(), want.half().float().to(got.dtype).float()), name
            continue
        columns = base.input_permutation
        if columns is not None:
            want, delta = want[:, columns], delta[:, columns]
        assert merged[name].ggml_type == base.ggml_type
        blocks = lora_rounding.merge_gguf_rows(
            base.weight_packed, base.ggml_type, delta, names[name]
        )
        if lora_rounding.nearest_keeps_gguf(base.weight_packed, base.ggml_type, delta):
            blocks = rq.quantize_rows(want, base.ggml_type)
        assert torch.equal(merged[name].weight_packed, blocks), name
        assert not torch.equal(merged[name].weight_packed, base.weight_packed), name


def _same_type_halves(tensors):
    """Published Qwen4 files keep both halves of `attn_qkv_gate` in one block type; the fixture mixes two."""
    tensors = dict(tensors)
    for name, (kind, data) in list(tensors.items()):
        if name.endswith("attn_gate.weight"):
            rows, cols = data.shape[0], data.shape[-1] // 34 * 32
            tensors[name] = ("Q5_K", _packed("Q5_K", rows, cols, seed = 11).reshape(rows, -1))
    return tensors


@pytest.mark.parametrize("wide, one_file", [(False, False), (True, False), (False, True)])
def test_a_fused_source_merges_like_a_split_one(fixture, tmp_path, monkeypatch, wide, one_file):
    """`attn_qkv_gate` holds in_proj_qkv and in_proj_z: the export writes it once, without a 16-bit copy of the model."""
    tmp, paths, config, model, state, tensors, kv = fixture
    import peft

    from unsloth.models import gguf_stream_merge as sm

    monkeypatch.setattr(sm, "_WIDE_TARGETS_SHARE", 1e9 if wide else 0)
    kv = {**kv, "general.file_type": ("u32", 24)}
    tensors = _same_type_halves(tensors)
    merged, adapted = {}, None
    for stem, source in (("split", tensors), ("fused", _fuse(tensors, config))):
        assert ("blk.0.attn_qkv_gate.weight" in source) == (stem == "fused")
        torch.manual_seed(3)
        lora = peft.LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj", "v_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
            init_lora_weights = False,
        )
        if one_file:
            paths = [str(tmp_path / f"{stem}.gguf")]
            _write_one(paths[0], kv, source, 0, 1, len(source))
        else:
            paths = _write_split(tmp_path, kv, source, stem)
        trained = peft.get_peft_model(_gguf_load(paths), lora).eval()
        layers = [name for name, _ in sm._lora_layers(trained)]
        assert adapted in (None, layers) and any(name.endswith("in_proj_z") for name in layers)
        adapted = layers
        plan, reason = sm.plan_stream_merge(trained, None, "iq1_s")
        assert plan is not None, reason
        assert bool(plan["layout"].get("shards")) == (not one_file)
        halves = [
            info for info, *_ in plan["targets"] if info["name"].endswith("attn_qkv_gate.weight")
        ]
        assert bool(halves) == (stem == "fused")
        assert len(plan["targets"]) == len(layers) - len(halves)
        out = tmp_path / f"{stem}_out" / "merged.gguf"
        out.parent.mkdir()
        sm.write_stream_merged_gguf(plan, out)
        merged[stem] = _gguf_load([str(out)]).state_dict()
    # Other fused pairs of the fixture mix block types, so only the adapted layers are stored alike.
    prefixes = tuple(name.removeprefix("base_model.model.") + "." for name in adapted)
    split, fused = (
        {k: v for k, v in merged[stem].items() if k.startswith(prefixes)}
        for stem in ("split", "fused")
    )
    assert split.keys() == fused.keys() and len(split) >= len(adapted)
    for name, want in split.items():
        assert torch.equal(fused[name], want), name


def test_one_adapted_half_of_a_fused_tensor_is_named(fixture, tmp_path):
    tmp, paths, config, model, state, tensors, kv = fixture
    import peft

    from unsloth.models import gguf_stream_merge as sm

    kv = {**kv, "general.file_type": ("u32", 24)}
    source = _fuse(_same_type_halves(tensors), config)
    packed = _gguf_load(_write_split(tmp_path, kv, source, "fused"))
    trained = peft.get_peft_model(packed, peft.LoraConfig(r = 4, target_modules = ["in_proj_qkv"]))
    plan, reason = sm.plan_stream_merge(trained, None, "iq1_s")
    assert plan is None and "attn_qkv_gate" in reason
