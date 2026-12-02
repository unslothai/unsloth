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

"""gguf_packed loads LFM2 MoE (`lfm2moe`, e.g. unsloth/LFM2.5-24B-A2B-GGUF): config from the metadata, the tensor
map, and the published UD-IQ2_XXS type mix (IQ2_XXS short-conv projections, IQ2_XXS / IQ2_S experts, Q5_K
attention, F32 router, selection bias and conv kernels, tied embeddings)."""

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
    "IQ4_XS": 23,
    "IQ2_S": 22,
}
_VOCAB = 512
_LAYER_TYPES = ["conv", "full_attention", "conv", "conv"]


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    try:
        import transformers.models.lfm2_moe.modeling_lfm2_moe  # noqa: F401
    except Exception:
        pytest.skip("this transformers has no lfm2_moe")
    if gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")


def _config():
    from transformers import Lfm2MoeConfig
    return Lfm2MoeConfig(
        vocab_size = _VOCAB,
        hidden_size = 256,
        intermediate_size = 256,
        moe_intermediate_size = 256,
        num_hidden_layers = len(_LAYER_TYPES),
        num_dense_layers = 1,
        layer_types = _LAYER_TYPES,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_experts = 4,
        num_experts_per_tok = 2,
        conv_L_cache = 3,
        norm_eps = 1e-5,
        max_position_embeddings = 512,
        rope_parameters = {"rope_type": "default", "rope_theta": 1000000.0},
        tie_word_embeddings = True,
        bos_token_id = 0,
        eos_token_id = 1,
        pad_token_id = 2,
    )


def _build():
    """A tiny Lfm2MoeForCausalLM, its llama.cpp tensors (conversion/lfm2.py `LFM2MoeModel`) and the state dict the
    GGUF holds after quantization."""
    from transformers import Lfm2MoeForCausalLM
    from unsloth_zoo.gguf_kernels import dequantize_reference
    from unsloth_zoo.gguf_kernels.testing import random_packed

    config = _config()
    torch.manual_seed(0)
    model = Lfm2MoeForCausalLM(config).float()
    g = torch.Generator().manual_seed(1)
    state = {}
    for name, value in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        if "norm" in name:
            new = 1 + torch.randn(value.shape, generator = g) * 0.2
        elif name.endswith("expert_bias"):
            new = torch.randn(value.shape, generator = g) * 0.1
        elif "embed" in name:
            new = torch.randn(value.shape, generator = g)
        elif value.dim() >= 2:
            new = torch.randn(value.shape, generator = g) / value.shape[-1] ** 0.5
        else:
            new = torch.randn(value.shape, generator = g) * 0.2
        state[name] = new
    tensors = {}
    seed = [10]

    def put(
        gguf_name,
        value,
        kind = "F32",
    ):
        seed[0] += 1
        if kind == "F32":
            tensors[gguf_name] = ("F32", value.float().contiguous())
            return value.float()
        rows, cols = value.numel() // value.shape[-1], value.shape[-1]
        packed = random_packed(_TYPES[kind], rows, cols, seed = seed[0], special = False)
        dense = dequantize_reference(packed.reshape(-1), _TYPES[kind], (rows, cols), torch.float32)
        tensors[gguf_name] = (kind, packed.view(*value.shape[:-1], -1).contiguous())
        return dense.view(value.shape)

    def linear(gguf_name, hf_name, kind):
        state[hf_name] = put(gguf_name, state[hf_name], kind)

    linear("token_embd.weight", "model.embed_tokens.weight", "Q8_0")
    linear("token_embd_norm.weight", "model.embedding_norm.weight", "F32")
    for i, kind in enumerate(config.layer_types):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        linear(b + "attn_norm.weight", p + "operator_norm.weight", "F32")
        linear(b + "ffn_norm.weight", p + "ffn_norm.weight", "F32")
        if kind == "conv":
            conv = put(b + "shortconv.conv.weight", state[p + "conv.conv.weight"].squeeze(1))
            state[p + "conv.conv.weight"] = conv.unsqueeze(1)
            linear(b + "shortconv.in_proj.weight", p + "conv.in_proj.weight", "IQ2_XXS")
            linear(b + "shortconv.out_proj.weight", p + "conv.out_proj.weight", "IQ2_XXS")
        else:
            sa = p + "self_attn."
            for leaf, hf in (
                ("attn_q", "q_proj"),
                ("attn_k", "k_proj"),
                ("attn_v", "v_proj"),
                ("attn_output", "out_proj"),
            ):
                linear(b + f"{leaf}.weight", sa + f"{hf}.weight", "Q5_K")
            linear(b + "attn_q_norm.weight", sa + "q_layernorm.weight", "F32")
            linear(b + "attn_k_norm.weight", sa + "k_layernorm.weight", "F32")
        ff = p + "feed_forward."
        if i < config.num_dense_layers:
            linear(b + "ffn_gate.weight", ff + "w1.weight", "Q5_K")
            linear(b + "ffn_up.weight", ff + "w3.weight", "Q5_K")
            linear(b + "ffn_down.weight", ff + "w2.weight", "Q6_K")
            continue
        linear(b + "ffn_gate_inp.weight", ff + "gate.weight", "F32")
        state[ff + "expert_bias"] = put(b + "exp_probs_b.bias", state[ff + "expert_bias"])
        # The last layer has IQ2_S gate / up and IQ4_XS down experts, as UD-IQ2_XXS blk.7 / blk.8.
        up_kind, down_kind = ("IQ2_S", "IQ4_XS") if i == 3 else ("IQ2_XXS", "IQ3_XXS")
        gate_up = state[ff + "experts.gate_up_proj"]
        half = gate_up.shape[1] // 2
        gate = put(b + "ffn_gate_exps.weight", gate_up[:, :half].contiguous(), up_kind)
        up = put(b + "ffn_up_exps.weight", gate_up[:, half:].contiguous(), up_kind)
        state[ff + "experts.gate_up_proj"] = torch.cat([gate, up], dim = 1)
        state[ff + "experts.down_proj"] = put(
            b + "ffn_down_exps.weight", state[ff + "experts.down_proj"], down_kind
        )
    return config, state, tensors


def _write(
    path,
    config,
    tensors,
    split = None,
    vocab_key = True,
):
    """`split = (shard index, shard count, total tensors)` writes one gguf-split shard: general.* and the model
    keys go into the first shard only."""
    a = "lfm2moe"
    w = gguf.GGUFWriter(str(path), a)
    if split is not None:
        shard, count, total = split
        if shard:
            w.kv_data[0].pop("general.architecture", None)
        w.add_uint16("split.no", shard)
        w.add_uint16("split.count", count)
        w.add_int32("split.tensors.count", total)
        if shard:
            for name, (kind, data) in tensors.items():
                w.add_tensor(name, data.numpy(), raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            return str(path)
    w.add_uint32(f"{a}.block_count", config.num_hidden_layers)
    w.add_uint32(f"{a}.context_length", config.max_position_embeddings)
    w.add_uint32(f"{a}.embedding_length", config.hidden_size)
    w.add_uint32(f"{a}.feed_forward_length", config.intermediate_size)
    w.add_uint32(f"{a}.attention.head_count", config.num_attention_heads)
    kv_heads = [config.num_key_value_heads if t == "full_attention" else 0 for t in _LAYER_TYPES]
    w.add_key_value(
        f"{a}.attention.head_count_kv",
        kv_heads,
        gguf.GGUFValueType.ARRAY,
        gguf.GGUFValueType.UINT32,
    )
    w.add_float32(f"{a}.rope.freq_base", 1000000.0)
    w.add_float32(f"{a}.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_uint32(f"{a}.expert_count", config.num_experts)
    w.add_uint32(f"{a}.expert_used_count", config.num_experts_per_tok)
    w.add_uint32(f"{a}.expert_feed_forward_length", config.moe_intermediate_size)
    w.add_uint32(f"{a}.leading_dense_block_count", config.num_dense_layers)
    w.add_uint32(f"{a}.expert_gating_func", 2)
    if vocab_key:
        w.add_uint32(f"{a}.vocab_size", _VOCAB)
    w.add_uint32(f"{a}.shortconv.l_cache", config.conv_L_cache)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", [f"<t{i}>" for i in range(_VOCAB)])
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    w.add_uint32("tokenizer.ggml.padding_token_id", 2)
    for name, (kind, data) in tensors.items():
        w.add_tensor(name, data.numpy(), raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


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
    return torch.randint(3, _VOCAB, (2, 24), generator = torch.Generator().manual_seed(1))


@pytest.fixture(scope = "module")
def fixture(tmp_path_factory):
    _skip_unless_supported()
    import unsloth  # noqa: F401  (the same patches for both arms)

    tmp = tmp_path_factory.mktemp("lfm2moe_gguf")
    config, state, tensors = _build()
    path = _write(tmp / "tiny-lfm2moe.gguf", config, tensors)
    return tmp, path, config, state


def test_real_ud_iq2_xxs_names_all_map():
    """Every tensor of the published LFM2.5-24B-A2B UD-IQ2_XXS feeds a parameter, and every parameter is fed."""
    _skip_unless_supported()
    import copy

    from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_ARCHS, EXTRA_GGUF_CONFIG_ARCHS

    a = "lfm2moe"
    metadata = {f"{a}.{k}": v for k, v in _REAL_METADATA.items()}
    metadata["tokenizer.ggml.tokens"] = 128000
    metadata["tokenizer.ggml.bos_token_id"] = 124894
    metadata["tokenizer.ggml.eos_token_id"] = 124900
    names = ["token_embd.weight", "token_embd_norm.weight"]
    for i, heads in enumerate(_REAL_METADATA["attention.head_count_kv"]):
        leaves = ["attn_norm.weight", "ffn_norm.weight"]
        leaves += _REAL_ATTENTION if heads else _REAL_CONV
        leaves += _REAL_DENSE if i < 2 else _REAL_MOE
        names += [f"blk.{i}.{leaf}" for leaf in leaves]
    assert len(names) == 428
    config_dict = EXTRA_GGUF_CONFIG_ARCHS[a](metadata, tuple(names))
    assert config_dict["layer_types"][:4] == ["conv", "conv", "full_attention", "conv"]
    assert config_dict["layer_types"].count("full_attention") == 10
    assert config_dict["num_dense_layers"] == 2 and config_dict["num_key_value_heads"] == 8
    assert config_dict["moe_intermediate_size"] == 1536 and config_dict["num_experts"] == 64
    assert config_dict["tie_word_embeddings"] and config_dict["use_expert_bias"]
    assert config_dict["norm_topk_prob"] and config_dict["routed_scaling_factor"] == 1.0
    config_dict.pop("model_type")
    config = Lfm2MoeConfig(**config_dict)
    with torch.device("meta"):
        model = Lfm2MoeForCausalLM(config)
    params = dict(model.named_parameters())
    params.update(dict(model.named_buffers()))
    mapping = copy.deepcopy(EXTRA_GGUF_ARCHS[a](config))
    renamings = [e for e in mapping if isinstance(e, WeightRenaming)]
    converters = [e for e in mapping if isinstance(e, WeightConverter)]
    fed = {}
    for name in names:
        target = rename_source_key(name, renamings, converters)[0]
        assert target in params, (name, target)
        fed.setdefault(target, []).append(name)
    assert len(fed["model.layers.2.feed_forward.experts.gate_up_proj"]) == 2
    persistent = set(model.state_dict())
    unfed = [n for n in params if n not in fed and n in persistent and n != "lm_head.weight"]
    assert not unfed, unfed[:5]


def test_config_from_the_gguf_metadata(fixture):
    tmp, path, config, state = fixture
    from transformers import AutoConfig

    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(os.path.dirname(path), gguf_file = os.path.basename(path))
    assert type(got).__name__ == "Lfm2MoeConfig"
    for key in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "moe_intermediate_size",
        "num_hidden_layers",
        "num_dense_layers",
        "layer_types",
        "num_attention_heads",
        "num_key_value_heads",
        "num_experts",
        "num_experts_per_tok",
        "conv_L_cache",
        "conv_bias",
        "use_expert_bias",
        "norm_topk_prob",
        "routed_scaling_factor",
        "tie_word_embeddings",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
    ):
        assert getattr(got, key) == getattr(config, key), key
    assert got.rope_parameters["rope_theta"] == config.rope_parameters["rope_theta"]


def test_packed_load_matches_the_dense_reference(fixture):
    tmp, path, config, state = fixture
    from transformers import Lfm2MoeForCausalLM

    packed = _gguf_load(path)
    census = packed._unsloth_gguf_packed_census
    assert census["packed_experts"] == 3 * 2
    assert type(packed.model.layers[0].conv.in_proj).__name__ == "UnslothGGUFLinear"
    assert type(packed.model.layers[1].self_attn.out_proj).__name__ == "UnslothGGUFLinear"
    assert type(packed.model.layers[0].feed_forward.w2).__name__ == "UnslothGGUFLinear"
    assert packed.model.layers[3].feed_forward.experts.gate_up_proj.packed_format == "gguf"
    assert packed.lm_head.weight.data_ptr() == packed.model.embed_tokens.weight.data_ptr()
    got = {}
    for name, module in packed.named_modules():
        if type(module).__name__ == "UnslothGGUFLinear":
            got[name + ".weight"] = module.dequantize_weight(torch.float32)
    for name, value in packed.state_dict().items():
        if name not in got:
            got[name] = (
                value.dequantize(dtype = torch.float32)
                if getattr(value, "packed_format", None) == "gguf"
                else value
            )
    for name, want in state.items():
        assert torch.equal(got[name].to(want.dtype), want), name
    # The selection bias is a buffer: a dropped exp_probs_b would leave it at its zero init, unreported.
    for i in range(config.num_dense_layers, config.num_hidden_layers):
        bias = packed.model.layers[i].feed_forward.expert_bias
        want = state[f"model.layers.{i}.feed_forward.expert_bias"]
        assert want.abs().min() > 0 and torch.equal(bias.float(), want), i
    reference = Lfm2MoeForCausalLM(config).float()
    missing, unexpected = reference.load_state_dict(state, strict = False)
    assert set(missing) <= {"lm_head.weight"} and not unexpected, (missing, unexpected)
    reference.tie_weights()
    reference.eval()
    ids = _ids()
    with torch.no_grad():
        want = reference(input_ids = ids).logits
        bf16_experts = packed(input_ids = ids).logits
        exact = _dense_experts(packed)(input_ids = ids).logits
    torch.testing.assert_close(exact, want, rtol = 1e-5, atol = 1e-5)
    assert (bf16_experts - want).abs().max() < 0.05 * want.abs().max()


def test_lora_trains_and_adapter_reloads(fixture):
    tmp, path, config, state = fixture
    import peft

    torch.manual_seed(3)
    lora = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
        init_lora_weights = False,
    )
    packed = peft.get_peft_model(_dense_experts(_gguf_load(path)), lora).train()
    trainable = {n: p for n, p in packed.named_parameters() if p.requires_grad}
    for part in (".conv.in_proj.", ".conv.out_proj.", ".self_attn.out_proj.", ".feed_forward.w2."):
        assert any(part in n for n in trainable), part
    optimizer = torch.optim.SGD(trainable.values(), lr = 0.05)
    ids = _ids()
    losses = []
    for step in range(3):
        loss = packed(input_ids = ids, labels = ids).loss
        loss.backward()
        if step == 0:
            for name, param in trainable.items():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                assert param.grad.abs().sum() > 0, name
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        losses.append(float(loss))
    assert losses[-1] < losses[0], losses
    packed.eval()
    with torch.no_grad():
        want = packed(input_ids = ids).logits
    packed.save_pretrained(tmp / "adapter")
    reloaded = peft.PeftModel.from_pretrained(
        _dense_experts(_gguf_load(path)), tmp / "adapter", torch_device = "cpu"
    ).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, want, rtol = 0, atol = 0)


def _untied_head(tensors):
    """A distinct Q8_0 output head, and its dequantized values."""
    from unsloth_zoo.gguf_kernels import dequantize_reference
    from unsloth_zoo.gguf_kernels.testing import random_packed

    packed = random_packed(_TYPES["Q8_0"], _VOCAB, 256, seed = 77, special = False)
    head = dequantize_reference(packed.reshape(-1), _TYPES["Q8_0"], (_VOCAB, 256), torch.float32)
    return head, {**tensors, "output.weight": ("Q8_0", packed.view(_VOCAB, -1).contiguous())}


def test_split_gguf_with_metadata_only_first_shard_keeps_untied_head(tmp_path):
    """llama.cpp ties the head only when `output.weight` is absent from the whole model. A split file whose first
    shard holds metadata only must not read as tied: tie_weights() would overwrite the real head."""
    _skip_unless_supported()
    import unsloth  # noqa: F401

    config, state, tensors = _build()
    head, tensors = _untied_head(tensors)
    paths = [str(tmp_path / f"tiny-lfm2moe-0000{i + 1}-of-00002.gguf") for i in range(2)]
    _write(paths[0], config, {}, split = (0, 2, len(tensors)))
    _write(paths[1], config, tensors, split = (1, 2, len(tensors)))
    (tmp_path / "single").mkdir()
    single = _write(tmp_path / "single" / "tiny-lfm2moe.gguf", config, tensors)
    for path in (single, paths[0]):
        packed = _gguf_load(path)
        assert not packed.config.tie_word_embeddings, path
        assert packed.lm_head.weight.data_ptr() != packed.model.embed_tokens.weight.data_ptr(), path
        assert torch.equal(packed.lm_head.weight.float(), head), path


def test_vocab_size_from_an_int_token_count():
    """transformers' metadata reader leaves `tokenizer.ggml.tokens` as its length; without lfm2moe.vocab_size the
    config is sized from that count."""
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS

    metadata = {f"lfm2moe.{k}": v for k, v in _REAL_METADATA.items() if k != "vocab_size"}
    metadata["tokenizer.ggml.tokens"] = 128000
    assert EXTRA_GGUF_CONFIG_ARCHS["lfm2moe"](metadata, ())["vocab_size"] == 128000
    metadata["tokenizer.ggml.tokens"] = [f"<t{i}>" for i in range(7)]
    assert EXTRA_GGUF_CONFIG_ARCHS["lfm2moe"](metadata, ())["vocab_size"] == 7


def test_autoconfig_without_vocab_size_key(tmp_path):
    _skip_unless_supported()
    from transformers import AutoConfig

    config, state, tensors = _build()
    path = _write(tmp_path / "tiny-lfm2moe.gguf", config, tensors, vocab_key = False)
    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(str(tmp_path), gguf_file = os.path.basename(path))
    assert got.vocab_size == _VOCAB


def test_non_sigmoid_routing_is_refused():
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_CONFIG_ARCHS

    metadata = {f"lfm2moe.{k}": v for k, v in _REAL_METADATA.items()}
    metadata["lfm2moe.expert_gating_func"] = 1
    with pytest.raises(NotImplementedError, match = "sigmoid"):
        EXTRA_GGUF_CONFIG_ARCHS["lfm2moe"](metadata, ())


# The published UD-IQ2_XXS (unsloth/LFM2.5-24B-A2B-GGUF): its lfm2moe.* metadata and per-layer tensor names.
_REAL_METADATA = {
    "block_count": 40,
    "context_length": 131072,
    "embedding_length": 2048,
    "feed_forward_length": 11776,
    "attention.head_count": 32,
    "attention.head_count_kv": [8 if i % 4 == 2 else 0 for i in range(40)],
    "rope.freq_base": 10000000.0,
    "attention.layer_norm_rms_epsilon": 1e-5,
    "expert_count": 64,
    "expert_used_count": 4,
    "expert_feed_forward_length": 1536,
    "leading_dense_block_count": 2,
    "expert_gating_func": 2,
    "vocab_size": 128000,
    "shortconv.l_cache": 3,
}
_REAL_ATTENTION = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
]
_REAL_CONV = ["shortconv.conv.weight", "shortconv.in_proj.weight", "shortconv.out_proj.weight"]
_REAL_DENSE = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]
_REAL_MOE = [
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
]
