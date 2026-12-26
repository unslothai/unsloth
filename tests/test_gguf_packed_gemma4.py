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

import os

import pytest
import torch

from unsloth.models import gguf_packed as gp

gguf = pytest.importorskip("gguf")

_TYPES = {"F32": 0, "BF16": 30, "Q8_0": 8, "Q5_1": 7, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14}
_VOCAB = 512
_HIDDEN = 256
_HEAD_DIM, _GLOBAL_HEAD_DIM = 64, 128
# kind -> (sliding, global) kv heads.
_KV_HEADS = {"moe": (2, 1), "e2b": (1, 1)}


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    try:
        import transformers.models.gemma4.modeling_gemma4  # noqa: F401
    except Exception:
        pytest.skip("this transformers has no gemma4")
    if gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")


def _config(kind):
    from transformers import Gemma4TextConfig

    common = dict(
        vocab_size = _VOCAB,
        hidden_size = _HIDDEN,
        num_attention_heads = 4,
        head_dim = _HEAD_DIM,
        global_head_dim = _GLOBAL_HEAD_DIM,
        rms_norm_eps = 1e-6,
        max_position_embeddings = 512,
        sliding_window = 8,
        final_logit_softcapping = 30.0,
        hidden_activation = "gelu_pytorch_tanh",
        tie_word_embeddings = True,
        bos_token_id = 2,
        eos_token_id = 1,
        pad_token_id = 0,
        rope_parameters = {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    if kind == "moe":  # 26B-A4B
        return Gemma4TextConfig(
            **common,
            num_hidden_layers = 4,
            layer_types = ["sliding_attention"] * 3 + ["full_attention"],
            num_key_value_heads = 2,
            num_global_key_value_heads = 1,
            attention_k_eq_v = True,
            intermediate_size = 256,
            enable_moe_block = True,
            num_experts = 4,
            top_k_experts = 2,
            moe_intermediate_size = 256,
            hidden_size_per_layer_input = 0,
        )
    # E2B / E4B
    return Gemma4TextConfig(
        **common,
        num_hidden_layers = 4,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        num_key_value_heads = 1,
        attention_k_eq_v = False,
        intermediate_size = 256,
        hidden_size_per_layer_input = 64,
        vocab_size_per_layer_input = _VOCAB,
        num_kv_shared_layers = 2,
        use_double_wide_mlp = True,
    )


def _random_state(model):
    g = torch.Generator().manual_seed(1)
    state = {}
    for name, value in model.state_dict().items():
        if not value.is_floating_point():
            state[name] = value.clone()
        elif name.endswith("layer_scalar"):
            state[name] = torch.empty(value.shape).uniform_(0.5, 1.5, generator = g)
        elif name.endswith("per_expert_scale"):
            state[name] = torch.empty(value.shape).uniform_(0.5, 2.0, generator = g)
        elif name.endswith(("q_norm.weight", "k_norm.weight")):
            # Gemma 4 attention is unscaled: small q / k norm weights keep the logits tame.
            state[name] = 0.3 + torch.randn(value.shape, generator = g) * 0.05
        elif "norm" in name or name.endswith("router.scale"):
            state[name] = 1 + torch.randn(value.shape, generator = g) * 0.2
        elif "embed" in name:
            state[name] = torch.randn(value.shape, generator = g)
        else:
            state[name] = torch.randn(value.shape, generator = g) / value.shape[-1] ** 0.5
    return state


def _build(kind):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
    from unsloth_zoo.gguf_kernels import dequantize_reference
    from unsloth_zoo.gguf_kernels.testing import random_packed

    config = _config(kind)
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(config).float()
    state = _random_state(model)
    out = {}
    seed = [10]

    def put(
        gguf_name,
        hf_name,
        kind_name = "F32",
        value = None,
    ):
        value = state[hf_name] if value is None else value
        seed[0] += 1
        if kind_name == "F32":
            out[gguf_name] = ("F32", value.float().contiguous())
            got = value.float()
        elif kind_name == "BF16":
            out[gguf_name] = ("BF16", value.to(torch.bfloat16).contiguous())
            got = value.to(torch.bfloat16).float()
        else:
            rows, cols = value.numel() // value.shape[-1], value.shape[-1]
            if kind_name == "Q8_0":
                import numpy as np
                blocks = gguf.quants.quantize(
                    value.float().reshape(rows, cols).numpy(), gguf.GGMLQuantizationType.Q8_0
                )
                packed = torch.from_numpy(np.ascontiguousarray(blocks)).view(torch.uint8)
            else:
                packed = random_packed(_TYPES[kind_name], rows, cols, seed = seed[0], special = False)
            got = dequantize_reference(
                packed.reshape(-1), _TYPES[kind_name], (rows, cols), torch.float32
            )
            out[gguf_name] = (kind_name, packed.view(*value.shape[:-1], -1).contiguous())
            got = got.view(value.shape)
        if hf_name is not None:
            state[hf_name] = got
        return got

    put("token_embd.weight", "model.embed_tokens.weight", "Q8_0")
    put("output_norm.weight", "model.norm.weight")
    head_dim = 128
    rotated = int(head_dim * 0.25 / 2)
    out["rope_freqs.weight"] = (
        "F32",
        torch.tensor([1.0] * rotated + [1e30] * (head_dim // 2 - rotated), dtype = torch.float32),
    )
    first_shared = config.num_hidden_layers - config.num_kv_shared_layers
    for i, layer_type in enumerate(config.layer_types):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        last = i == config.num_hidden_layers - 1
        put(b + "attn_norm.weight", p + "input_layernorm.weight")
        put(b + "post_attention_norm.weight", p + "post_attention_layernorm.weight")
        put(b + "ffn_norm.weight", p + "pre_feedforward_layernorm.weight")
        put(b + "post_ffw_norm.weight", p + "post_feedforward_layernorm.weight")
        put(b + "layer_output_scale.weight", p + "layer_scalar")
        put(b + "attn_q.weight", p + "self_attn.q_proj.weight", "Q8_0")
        put(b + "attn_q_norm.weight", p + "self_attn.q_norm.weight")
        put(b + "attn_output.weight", p + "self_attn.o_proj.weight", "Q4_K")
        if i < first_shared:
            put(b + "attn_k.weight", p + "self_attn.k_proj.weight", "Q8_0")
            put(b + "attn_k_norm.weight", p + "self_attn.k_norm.weight")
            if p + "self_attn.v_proj.weight" in state:
                put(b + "attn_v.weight", p + "self_attn.v_proj.weight", "Q8_0")
        else:
            # Kv-shared layers in E2B / E4B keep k / v tensors in the file but have no transformers modules.
            head_dim = _GLOBAL_HEAD_DIM if layer_type == "full_attention" else _HEAD_DIM
            width = head_dim * _KV_HEADS[kind][layer_type == "full_attention"]
            for leaf, shape, kind_name in (
                ("attn_k.weight", (width, _HIDDEN), "Q8_0"),
                ("attn_v.weight", (width, _HIDDEN), "Q8_0"),
                ("attn_k_norm.weight", (head_dim,), "F32"),
            ):
                put(b + leaf, None, kind_name, torch.randn(shape) / 16)
        mlp_kind = "Q6_K" if last else "Q4_K"
        for leaf in ("gate", "up", "down"):
            put(b + f"ffn_{leaf}.weight", p + f"mlp.{leaf}_proj.weight", mlp_kind)
        if config.enable_moe_block:
            put(b + "ffn_gate_inp.weight", p + "router.proj.weight")
            put(b + "ffn_gate_inp.scale", p + "router.scale")
            put(b + "ffn_down_exps.scale", p + "router.per_expert_scale")
            put(b + "pre_ffw_norm_2.weight", p + "pre_feedforward_layernorm_2.weight")
            put(b + "post_ffw_norm_1.weight", p + "post_feedforward_layernorm_1.weight")
            put(b + "post_ffw_norm_2.weight", p + "post_feedforward_layernorm_2.weight")
            put(
                b + "ffn_gate_up_exps.weight",
                p + "experts.gate_up_proj",
                "Q5_K" if last else "Q4_K",
            )
            put(b + "ffn_down_exps.weight", p + "experts.down_proj", "Q8_0" if last else "Q5_1")
        if config.hidden_size_per_layer_input:
            put(b + "inp_gate.weight", p + "per_layer_input_gate.weight")
            put(b + "proj.weight", p + "per_layer_projection.weight")
            put(b + "post_norm.weight", p + "post_per_layer_input_norm.weight")
    if config.hidden_size_per_layer_input:
        put("per_layer_token_embd.weight", "model.embed_tokens_per_layer.weight", "Q5_K")
        put("per_layer_model_proj.weight", "model.per_layer_model_projection.weight", "BF16")
        put("per_layer_proj_norm.weight", "model.per_layer_projection_norm.weight")
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return config, state, out


def _metadata(config, kind):
    a = "gemma4"
    T = gguf.GGUFValueType
    layers = config.num_hidden_layers
    sliding = [t == "sliding_attention" for t in config.layer_types]
    first_shared = layers - config.num_kv_shared_layers
    kv = [_KV_HEADS[kind][not s] for s in sliding]
    ff = [
        config.intermediate_size * (2 if config.use_double_wide_mlp and i >= first_shared else 1)
        for i in range(layers)
    ]
    kv_meta = {
        "general.architecture": ("str", a),
        f"{a}.block_count": ("u32", layers),
        f"{a}.context_length": ("u32", config.max_position_embeddings),
        f"{a}.embedding_length": ("u32", config.hidden_size),
        f"{a}.feed_forward_length": ("ai32", ff) if len(set(ff)) > 1 else ("u32", ff[0]),
        f"{a}.attention.head_count": ("u32", config.num_attention_heads),
        f"{a}.attention.head_count_kv": ("ai32", kv) if len(set(kv)) > 1 else ("u32", kv[0]),
        f"{a}.rope.freq_base": ("f32", 1000000.0),
        f"{a}.rope.freq_base_swa": ("f32", 10000.0),
        f"{a}.attention.layer_norm_rms_epsilon": ("f32", config.rms_norm_eps),
        f"{a}.attention.key_length": ("u32", 128),
        f"{a}.attention.value_length": ("u32", 128),
        f"{a}.final_logit_softcapping": ("f32", config.final_logit_softcapping),
        f"{a}.attention.sliding_window": ("u32", config.sliding_window),
        f"{a}.attention.shared_kv_layers": ("u32", config.num_kv_shared_layers),
        f"{a}.embedding_length_per_layer_input": ("u32", config.hidden_size_per_layer_input),
        f"{a}.attention.sliding_window_pattern": ("abool", sliding),
        f"{a}.attention.key_length_swa": ("u32", _HEAD_DIM),
        f"{a}.attention.value_length_swa": ("u32", _HEAD_DIM),
        f"{a}.rope.dimension_count": ("u32", 128),
        f"{a}.rope.dimension_count_swa": ("u32", _HEAD_DIM),
        "tokenizer.ggml.model": ("str", "gpt2"),
        "tokenizer.ggml.tokens": ("astr", [f"<t{i}>" for i in range(_VOCAB)]),
        "tokenizer.ggml.bos_token_id": ("u32", config.bos_token_id),
        "tokenizer.ggml.eos_token_id": ("u32", config.eos_token_id),
        "tokenizer.ggml.padding_token_id": ("u32", config.pad_token_id),
    }
    if config.enable_moe_block:
        kv_meta |= {
            f"{a}.expert_count": ("u32", config.num_experts),
            f"{a}.expert_used_count": ("u32", config.top_k_experts),
            f"{a}.expert_feed_forward_length": ("u32", config.moe_intermediate_size),
        }
    return kv_meta


def _write(path, kv, tensors):
    T = gguf.GGUFValueType
    w = gguf.GGUFWriter(str(path), "gemma4")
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
            sub = {"ai32": T.INT32, "abool": T.BOOL, "af32": T.FLOAT32}[kind]
            w.add_key_value(key, list(value), T.ARRAY, sub)
    for name, (kind, data) in tensors.items():
        raw = data.view(torch.uint8) if kind == "BF16" else data
        w.add_tensor(name, raw.numpy(), raw_dtype = gguf.GGMLQuantizationType(_TYPES[kind]))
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


def _reference(config, state):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    model = Gemma4ForCausalLM(config).float()
    missing, unexpected = model.load_state_dict(state, strict = False)
    assert not missing and not unexpected, (missing, unexpected)
    return model.eval()


def _dense_experts(model):
    swapped = 0
    for module in model.modules():
        for name in ("gate_up_proj", "down_proj"):
            param = module._parameters.get(name) if hasattr(module, "_parameters") else None
            if getattr(param, "packed_format", None) == "gguf":
                module._parameters[name] = torch.nn.Parameter(
                    param.dequantize(dtype = torch.float32), requires_grad = False
                )
                swapped += 1
    return swapped


def _dense_state(model):
    got = {}
    for name, module in model.named_modules():
        if getattr(type(module), "_unsloth_gguf_packed_linear", False):
            got[name + ".weight"] = module.dequantize_weight(torch.float32)
    for name, value in model.state_dict().items():
        if name not in got:
            got[name] = (
                value.dequantize(dtype = torch.float32)
                if getattr(value, "packed_format", None) == "gguf"
                else value
            )
    return got


def _ids():
    # Longer than the sliding window (8), so the sliding layers mask.
    return torch.randint(3, _VOCAB, (2, 24), generator = torch.Generator().manual_seed(1))


@pytest.fixture(scope = "module")
def moe(tmp_path_factory):
    _skip_unless_supported()
    import unsloth  # noqa: F401

    tmp = tmp_path_factory.mktemp("gemma4_moe_gguf")
    config, state, tensors = _build("moe")
    path = _write(tmp / "tiny-26B-A4B-UD-Q4_K_XL.gguf", _metadata(config, "moe"), tensors)
    return tmp, path, config, state


def test_config_from_the_gguf_metadata(moe):
    tmp, path, config, state = moe
    from transformers import AutoConfig

    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(os.path.dirname(path), gguf_file = os.path.basename(path))
    assert type(got).__name__ == "Gemma4TextConfig"
    for key in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "layer_types",
        "num_attention_heads",
        "attention_k_eq_v",
        "num_kv_shared_layers",
        "use_double_wide_mlp",
        "sliding_window",
        "final_logit_softcapping",
        "hidden_activation",
        "enable_moe_block",
        "num_experts",
        "top_k_experts",
        "moe_intermediate_size",
        "hidden_size_per_layer_input",
        "tie_word_embeddings",
        "eos_token_id",
        "rope_parameters",
    ):
        assert getattr(got, key) == getattr(config, key), key
    for i in range(config.num_hidden_layers):
        assert got.per_layer_config[i].head_dim == config.per_layer_config[i].head_dim, i
        assert (
            got.per_layer_config[i].num_key_value_heads
            == config.per_layer_config[i].num_key_value_heads
        ), i
    full = config.layer_types.index("full_attention")
    assert got.per_layer_config[full].head_dim == _GLOBAL_HEAD_DIM
    assert got.per_layer_config[full].num_key_value_heads == 1


def test_packed_load_matches_the_dense_reference(moe):
    tmp, path, config, state = moe
    packed = _gguf_load(path)
    census = packed._unsloth_gguf_packed_census
    assert census["packed_experts"] == 2 * config.num_hidden_layers
    assert census["types"]["Q5_1"] == 3 and census["types"]["Q5_K"] == 1
    assert type(packed.model.layers[0].self_attn.q_proj).__name__ == "UnslothGGUFLinear"
    assert packed.model.layers[0].experts.gate_up_proj.packed_format == "gguf"
    assert packed.model.layers[3].self_attn.v_proj is None
    assert packed.lm_head.weight is packed.model.embed_tokens.weight
    assert type(packed.model.embed_tokens).__name__ == "Gemma4TextScaledWordEmbedding"
    got = _dense_state(packed)
    for name, want in state.items():
        if not want.is_floating_point():
            continue
        assert torch.equal(got[name].to(want.dtype), want), name
    reference = _reference(config, state)
    ids = _ids()
    with torch.no_grad():
        want = reference(input_ids = ids).logits
        bf16_experts = packed(input_ids = ids).logits
        assert _dense_experts(packed) == 2 * config.num_hidden_layers
        exact = packed(input_ids = ids).logits
    torch.testing.assert_close(exact, want, rtol = 1e-5, atol = 1e-5)
    assert torch.isfinite(bf16_experts).all()


def test_ple_and_kv_shared_layout_loads(tmp_path):
    _skip_unless_supported()
    import unsloth  # noqa: F401

    config, state, tensors = _build("e2b")
    assert "blk.3.attn_k.weight" in tensors
    path = _write(tmp_path / "tiny-E2B-UD-Q4_K_XL.gguf", _metadata(config, "e2b"), tensors)
    packed = _gguf_load(path)
    assert packed.config.num_kv_shared_layers == 2 and packed.config.use_double_wide_mlp
    assert packed.model.layers[3].mlp.gate_proj.out_features == 512
    got = _dense_state(packed)
    for name, want in state.items():
        if want.is_floating_point():
            assert torch.equal(got[name].to(want.dtype), want), name
    reference = _reference(config, state)
    ids = _ids()
    with torch.no_grad():
        torch.testing.assert_close(
            packed(input_ids = ids).logits, reference(input_ids = ids).logits, rtol = 1e-5, atol = 1e-5
        )


def test_lora_trains_and_adapter_reloads(moe):
    tmp, path, config, state = moe
    import peft

    torch.manual_seed(3)
    lora = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        init_lora_weights = False,
    )
    packed = peft.get_peft_model(_gguf_load(path), lora).train()
    trainable = {n: p for n, p in packed.named_parameters() if p.requires_grad}
    assert any("self_attn.q_proj" in n for n in trainable)
    assert any("mlp.down_proj" in n for n in trainable)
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
        _gguf_load(path), tmp / "adapter", torch_device = "cpu"
    ).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, want, rtol = 0, atol = 0)


def test_rope_factor_table_mismatch_is_refused(moe):
    tmp, path, config, state = moe
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    from unsloth.models.gguf_packed_archs import gemma4_finish_gguf_load

    other = _config("moe")
    other.rope_parameters["full_attention"]["partial_rotary_factor"] = 0.5
    with torch.device("meta"):
        model = Gemma4ForCausalLM(other)
    # Needs the packed load: it registers every ggml type the file holds (Q5_1 experts).
    with gp.gguf_packed_load():
        assert gemma4_finish_gguf_load(_reference(config, state), [path], {}) == 1
        with pytest.raises(NotImplementedError, match = "rope pairs"):
            gemma4_finish_gguf_load(model, [path], {})


@pytest.mark.parametrize("kind", ["e2b", "moe"])
def test_split_first_shard_without_global_layers_keeps_k_eq_v(kind):
    _skip_unless_supported()
    from unsloth.models.gguf_packed_archs import _gemma4_config

    config = _config(kind)
    metadata = {k: v for k, (_, v) in _metadata(config, kind).items()}
    full = config.layer_types.index("full_attention")
    shard = ["token_embd.weight"] + [
        f"blk.{i}.attn_{p}.weight" for i in range(full) for p in ("q", "k", "v")
    ]
    assert _gemma4_config(metadata, shard)["attention_k_eq_v"] == config.attention_k_eq_v
    assert _gemma4_config(metadata, [])["attention_k_eq_v"] == config.attention_k_eq_v


# Header reads of the published unsloth/gemma-4-*-GGUF UD-Q4_K_XL files.
_REAL = {
    "26B-A4B": dict(
        meta = {
            "block_count": 30,
            "context_length": 262144,
            "embedding_length": 2816,
            "feed_forward_length": 2112,
            "attention.head_count": 16,
            "attention.head_count_kv": ([8] * 5 + [2]) * 5,
            "rope.freq_base": 1000000.0,
            "rope.freq_base_swa": 10000.0,
            "attention.layer_norm_rms_epsilon": 1e-6,
            "expert_count": 128,
            "expert_used_count": 8,
            "attention.key_length": 512,
            "attention.value_length": 512,
            "final_logit_softcapping": 30.0,
            "attention.sliding_window": 1024,
            "attention.shared_kv_layers": 0,
            "embedding_length_per_layer_input": 0,
            "attention.sliding_window_pattern": ([True] * 5 + [False]) * 5,
            "attention.key_length_swa": 256,
            "attention.value_length_swa": 256,
            "expert_feed_forward_length": 704,
            "rope.dimension_count": 512,
            "rope.dimension_count_swa": 256,
        },
        glob = ["output_norm.weight", "rope_freqs.weight", "token_embd.weight"],
        leaves = [
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "ffn_down.weight",
            "ffn_down_exps.scale",
            "ffn_down_exps.weight",
            "ffn_gate.weight",
            "ffn_gate_inp.scale",
            "ffn_gate_inp.weight",
            "ffn_gate_up_exps.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
            "layer_output_scale.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
            "post_ffw_norm_1.weight",
            "post_ffw_norm_2.weight",
            "pre_ffw_norm_2.weight",
        ],
        count = 658,
    ),
    "31B": dict(
        meta = {
            "block_count": 60,
            "context_length": 262144,
            "embedding_length": 5376,
            "feed_forward_length": 21504,
            "attention.head_count": 32,
            "attention.head_count_kv": ([16] * 5 + [4]) * 10,
            "rope.freq_base": 1000000.0,
            "rope.freq_base_swa": 10000.0,
            "attention.layer_norm_rms_epsilon": 1e-6,
            "attention.key_length": 512,
            "attention.value_length": 512,
            "final_logit_softcapping": 30.0,
            "attention.sliding_window": 1024,
            "attention.shared_kv_layers": 0,
            "embedding_length_per_layer_input": 0,
            "attention.sliding_window_pattern": ([True] * 5 + [False]) * 10,
            "attention.key_length_swa": 256,
            "attention.value_length_swa": 256,
            "rope.dimension_count": 512,
            "rope.dimension_count_swa": 256,
        },
        glob = ["output_norm.weight", "rope_freqs.weight", "token_embd.weight"],
        leaves = [
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
            "layer_output_scale.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
        ],
        count = 833,
    ),
    "E2B": dict(
        meta = {
            "block_count": 35,
            "context_length": 131072,
            "embedding_length": 1536,
            "feed_forward_length": [6144] * 15 + [12288] * 20,
            "attention.head_count": 8,
            "attention.head_count_kv": 1,
            "rope.freq_base": 1000000.0,
            "rope.freq_base_swa": 10000.0,
            "attention.layer_norm_rms_epsilon": 1e-6,
            "attention.key_length": 512,
            "attention.value_length": 512,
            "final_logit_softcapping": 30.0,
            "attention.sliding_window": 512,
            "attention.shared_kv_layers": 20,
            "embedding_length_per_layer_input": 256,
            "attention.sliding_window_pattern": ([True] * 4 + [False]) * 7,
            "attention.key_length_swa": 256,
            "attention.value_length_swa": 256,
            "rope.dimension_count": 512,
            "rope.dimension_count_swa": 256,
        },
        glob = [
            "output_norm.weight",
            "per_layer_model_proj.weight",
            "per_layer_proj_norm.weight",
            "per_layer_token_embd.weight",
            "rope_freqs.weight",
            "token_embd.weight",
        ],
        leaves = [
            "attn_k.weight",
            "attn_k_norm.weight",
            "attn_norm.weight",
            "attn_output.weight",
            "attn_q.weight",
            "attn_q_norm.weight",
            "attn_v.weight",
            "ffn_down.weight",
            "ffn_gate.weight",
            "ffn_norm.weight",
            "ffn_up.weight",
            "inp_gate.weight",
            "layer_output_scale.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
            "post_norm.weight",
            "proj.weight",
        ],
        count = 601,
    ),
}


@pytest.mark.parametrize("name", sorted(_REAL))
def test_real_file_names_all_map(name):
    _skip_unless_supported()
    import copy

    from transformers import Gemma4TextConfig
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_ARCHS, EXTRA_GGUF_CONFIG_ARCHS

    real = _REAL[name]
    layers = real["meta"]["block_count"]
    sliding = real["meta"]["attention.sliding_window_pattern"]
    first_shared = layers - real["meta"]["attention.shared_kv_layers"]
    names = list(real["glob"])
    for i in range(layers):
        leaves = list(real["leaves"])
        if "attn_v.weight" not in leaves and sliding[i]:
            leaves.append("attn_v.weight")  # k == v files: global layers have no attn_v
        names += [f"blk.{i}.{leaf}" for leaf in leaves]
    assert len(names) == real["count"]
    metadata = {f"gemma4.{k}": v for k, v in real["meta"].items()}
    metadata |= {
        "tokenizer.ggml.tokens": 262144,
        "tokenizer.ggml.bos_token_id": 2,
        "tokenizer.ggml.eos_token_id": 106,
        "tokenizer.ggml.padding_token_id": 0,
    }
    config_dict = EXTRA_GGUF_CONFIG_ARCHS["gemma4"](metadata, tuple(names))
    assert config_dict["attention_k_eq_v"] == (name != "E2B")
    assert config_dict["enable_moe_block"] == (name == "26B-A4B")
    assert config_dict["use_double_wide_mlp"] == (name == "E2B")
    config_dict.pop("model_type")
    config = Gemma4TextConfig(**config_dict)
    with torch.device("meta"):
        model = Gemma4ForCausalLM(config)
    params = dict(model.named_parameters())
    params |= {k: v for k, v in model.state_dict().items() if k.endswith("layer_scalar")}
    mapping = copy.deepcopy(EXTRA_GGUF_ARCHS["gemma4"](config))
    renamings = [e for e in mapping if isinstance(e, WeightRenaming)]
    converters = [e for e in mapping if isinstance(e, WeightConverter)]
    fed, unplaced = {}, []
    for gguf_name in names:
        target = rename_source_key(gguf_name, renamings, converters)[0]
        if target in params:
            fed.setdefault(target, []).append(gguf_name)
        else:
            unplaced.append(gguf_name)
    leftovers = {
        f"blk.{i}.{leaf}"
        for i in range(first_shared, layers)
        for leaf in ("attn_k.weight", "attn_v.weight", "attn_k_norm.weight")
    }
    assert set(unplaced) <= {"rope_freqs.weight"} | leftovers, unplaced[:5]
    assert not [n for n in params if n not in fed], [n for n in params if n not in fed][:5]
    assert all(len(v) == 1 for v in fed.values())


def test_tokenizer_reads_without_the_packed_load(tmp_path):
    """Studio reads the tokenizer before the model, outside the packed scope. transformers' own GGUF reader maps
    E2B's per-layer feed forward widths to a list, which Gemma4TextConfig refuses (main: intermediate_size
    expected int, got list)."""
    _skip_unless_supported()
    from transformers import AutoTokenizer

    from unsloth._gguf_load import _drop_tokens_outside_the_gguf, load_gguf_tokenizer_if_missing

    config, state, tensors = _build("e2b")
    # A Gemma tokenizer reads per-token scores, as llama.cpp's Gemma 4 conversion writes them.
    kv = _metadata(config, "e2b") | {"tokenizer.ggml.scores": ("af32", [0.0] * _VOCAB)}
    path = _write(tmp_path / "tiny-E2B-UD-IQ2_M.gguf", kv, tensors)
    name = os.path.basename(path)
    tokenizer = load_gguf_tokenizer_if_missing(str(tmp_path), name, local_files_only = True)
    with gp._extra_gguf_config_archs():
        packed = AutoTokenizer.from_pretrained(str(tmp_path), gguf_file = name, local_files_only = True)
    packed = _drop_tokens_outside_the_gguf(packed)
    assert tokenizer.get_vocab() == packed.get_vocab()


def test_tokenizer_retry_fetches_no_other_shards(tmp_path, monkeypatch):
    """The tokenizer sits in a split GGUF's first shard: the packed scope retry must not download the rest."""
    _skip_unless_supported()
    import huggingface_hub

    from unsloth._gguf_load import load_gguf_tokenizer_if_missing

    config, state, tensors = _build("e2b")
    kv = _metadata(config, "e2b") | {"tokenizer.ggml.scores": ("af32", [0.0] * _VOCAB)}
    snapshot = tmp_path / "models--owner--repo" / "snapshots" / "abc"
    snapshot.mkdir(parents = True)
    name = os.path.basename(_write(snapshot / "tiny-E2B-00001-of-00002.gguf", kv, tensors))
    # Online, so only the scan guard stops a fetch.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    hub_options = gp._HUB_OPTIONS.set((False, None))
    fetched = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: fetched.append(a))
    try:
        tokenizer = load_gguf_tokenizer_if_missing(str(snapshot), name)
        assert tokenizer is not None and len(tokenizer.get_vocab()) > 1
        # Another thread's plain read while a load holds the shared reader patch: no model load, no shard scan.
        import sys

        read = lambda: sys.modules["transformers.integrations.gguf"].read_gguf_metadata(
            str(snapshot / name)
        )
        with gp._extra_gguf_config_archs():
            read()
        assert fetched == []
        # Control: a model load does fetch the missing shard.
        with gp.gguf_packed_load(), gp._extra_gguf_config_archs():
            read()
        assert [a[1] for a in fetched] == ["tiny-E2B-00002-of-00002.gguf"]
    finally:
        gp._HUB_OPTIONS.reset(hub_options)
