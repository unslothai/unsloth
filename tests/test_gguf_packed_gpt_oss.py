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

import pytest
import torch

from unsloth.models import gguf_packed as gp

gguf = pytest.importorskip("gguf")

_VOCAB = 512
_E, _H, _I = 4, 256, 512
_A = "gpt-oss"


def _skip_unless_supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    try:
        import transformers.models.gpt_oss.modeling_gpt_oss  # noqa: F401
    except Exception:
        pytest.skip("this transformers has no gpt_oss")
    if gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")


def _config():
    from transformers import GptOssConfig
    return GptOssConfig(
        vocab_size = _VOCAB,
        hidden_size = _H,
        intermediate_size = _I,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 64,
        num_local_experts = _E,
        num_experts_per_tok = 2,
        experts_per_token = 2,
        sliding_window = 8,
        layer_types = ["sliding_attention", "full_attention"],
        max_position_embeddings = 4096,
        rms_norm_eps = 1e-5,
        rope_parameters = {
            "rope_type": "yarn",
            "rope_theta": 150000.0,
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "truncate": False,
        },
        attention_bias = True,
        swiglu_alpha = 1.702,
        swiglu_limit = 7.0,
        tie_word_embeddings = False,
        bos_token_id = 0,
        eos_token_id = 1,
        pad_token_id = 2,
    )


def _state():
    from transformers import GptOssForCausalLM

    torch.manual_seed(0)
    model = GptOssForCausalLM(_config()).float()
    g = torch.Generator().manual_seed(1)
    state = {}
    for name, value in model.state_dict().items():
        if name.endswith("norm.weight"):
            new = 1 + torch.randn(value.shape, generator = g) * 0.2
        elif name.endswith("sinks") or "embed" in name:
            new = torch.randn(value.shape, generator = g)
        elif "bias" in name:
            new = torch.randn(value.shape, generator = g) * 0.2
        elif ".experts." in name:  # (E, in, out)
            new = torch.randn(value.shape, generator = g) / value.shape[1] ** 0.5
        else:
            new = torch.randn(value.shape, generator = g) / value.shape[-1] ** 0.5
        state[name] = new
    return state


def _mxfp4(rows):
    import numpy as np

    kind = gguf.GGMLQuantizationType.MXFP4
    blocks = gguf.quants.quantize(rows.float().numpy(), kind)
    dense = torch.from_numpy(np.ascontiguousarray(gguf.quants.dequantize(blocks, kind)))
    return ("MXFP4", torch.from_numpy(np.ascontiguousarray(blocks))), dense.view(rows.shape)


def _tensors(state, mxfp4):
    """llama.cpp's gpt-oss tensors for `state`, and the HF state they decode to (experts round-trip MXFP4)."""
    state = dict(state)
    out = {
        "token_embd.weight": ("F32", state["model.embed_tokens.weight"]),
        "output.weight": ("F32", state["lm_head.weight"]),
        "output_norm.weight": ("F32", state["model.norm.weight"]),
    }
    for i in range(2):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        for leaf, hf in (
            ("attn_q", "q_proj"),
            ("attn_k", "k_proj"),
            ("attn_v", "v_proj"),
            ("attn_output", "o_proj"),
        ):
            out[f"{b}{leaf}.weight"] = ("F32", state[f"{p}self_attn.{hf}.weight"])
            out[f"{b}{leaf}.bias"] = ("F32", state[f"{p}self_attn.{hf}.bias"])
        out[f"{b}attn_sinks.weight"] = ("F32", state[f"{p}self_attn.sinks"])
        out[f"{b}attn_norm.weight"] = ("F32", state[f"{p}input_layernorm.weight"])
        out[f"{b}post_attention_norm.weight"] = (
            "F32",
            state[f"{p}post_attention_layernorm.weight"],
        )
        out[f"{b}ffn_gate_inp.weight"] = ("F32", state[f"{p}mlp.router.weight"])
        out[f"{b}ffn_gate_inp.bias"] = ("F32", state[f"{p}mlp.router.bias"])
        gate_up = state[f"{p}mlp.experts.gate_up_proj"].transpose(1, 2)
        down = state[f"{p}mlp.experts.down_proj"].transpose(1, 2).contiguous()
        gate, up = gate_up[:, ::2].contiguous(), gate_up[:, 1::2].contiguous()
        if mxfp4:
            (out[f"{b}ffn_gate_exps.weight"], gate), (out[f"{b}ffn_up_exps.weight"], up) = (
                _mxfp4(gate),
                _mxfp4(up),
            )
            out[f"{b}ffn_down_exps.weight"], down = _mxfp4(down)
            state[f"{p}mlp.experts.gate_up_proj"] = (
                torch.stack((gate, up), dim = 2).reshape(_E, 2 * _I, _H).transpose(1, 2)
            )
            state[f"{p}mlp.experts.down_proj"] = down.transpose(1, 2)
        else:
            out[f"{b}ffn_gate_exps.weight"] = ("F32", gate)
            out[f"{b}ffn_up_exps.weight"] = ("F32", up)
            out[f"{b}ffn_down_exps.weight"] = ("F32", down)
        bias = state[f"{p}mlp.experts.gate_up_proj_bias"]
        out[f"{b}ffn_gate_exps.bias"] = ("F32", bias[:, ::2].contiguous())
        out[f"{b}ffn_up_exps.bias"] = ("F32", bias[:, 1::2].contiguous())
        out[f"{b}ffn_down_exps.bias"] = ("F32", state[f"{p}mlp.experts.down_proj_bias"])
    return out, state


def _write(path, tensors):
    w = gguf.GGUFWriter(str(path), _A)
    for key, value in (
        ("block_count", 2),
        ("context_length", 4096),
        ("embedding_length", _H),
        ("feed_forward_length", _I),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("expert_count", _E),
        ("expert_used_count", 2),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("attention.sliding_window", 8),
        ("expert_feed_forward_length", _I),
        ("rope.scaling.original_context_length", 4096),
    ):
        w.add_uint32(f"{_A}.{key}", value)
    w.add_float32(f"{_A}.rope.freq_base", 150000.0)
    w.add_float32(f"{_A}.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_string(f"{_A}.rope.scaling.type", "yarn")
    w.add_float32(f"{_A}.rope.scaling.factor", 32.0)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", [f"<t{i}>" for i in range(_VOCAB)])
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    w.add_uint32("tokenizer.ggml.padding_token_id", 2)
    for name, (kind, data) in tensors.items():
        w.add_tensor(name, data.numpy(), raw_dtype = getattr(gguf.GGMLQuantizationType, kind))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _gguf_load(path):
    from transformers import AutoModelForCausalLM
    with gp.gguf_packed_load():
        model = AutoModelForCausalLM.from_pretrained(
            os.path.dirname(path),
            gguf_file = os.path.basename(path),
            dtype = torch.float32,
            quantization_config = gp.gguf_packed_quantization_config(),
            attn_implementation = "eager",
        )
    return model.eval()


def _reference(state):
    from transformers import GptOssForCausalLM

    model = GptOssForCausalLM(_config()).float()
    missing, unexpected = model.load_state_dict(state, strict = False)
    assert not missing and not unexpected, (missing, unexpected)
    return model.eval()


def _dense_experts(model):
    for module in model.modules():
        for name in ("gate_up_proj", "down_proj"):
            param = module._parameters.get(name)
            if getattr(param, "packed_format", None) == "gguf":
                module._parameters[name] = torch.nn.Parameter(
                    param.dequantize(dtype = torch.float32), requires_grad = False
                )
    return model


def _ids():
    # Longer than the sliding window, so the sliding layer masks.
    return torch.randint(3, _VOCAB, (2, 24), generator = torch.Generator().manual_seed(2))


@pytest.fixture(scope = "module")
def fixture(tmp_path_factory):
    _skip_unless_supported()
    import unsloth  # noqa: F401  (Unsloth's gpt-oss patches, for both arms)

    tmp = tmp_path_factory.mktemp("gpt_oss_gguf")
    state = _state()
    files = {}
    for kind in ("F32", "MXFP4"):
        tensors, decoded = _tensors(state, mxfp4 = kind == "MXFP4")
        path = tmp / f"tiny-{kind}.gguf"
        _write(path, tensors)
        files[kind] = (path, decoded)
    return files


def test_real_gpt_oss_20b_names_all_map():
    _skip_unless_supported()
    from transformers import GptOssConfig, GptOssForCausalLM
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    from unsloth.models.gguf_packed_archs import EXTRA_GGUF_ARCHS, EXTRA_GGUF_CONFIG_ARCHS

    metadata = {f"{_A}.{k}": v for k, v in _REAL_METADATA.items()}
    metadata.update({"tokenizer.ggml.tokens": 201088, "tokenizer.ggml.eos_token_id": 200002})
    config_dict = EXTRA_GGUF_CONFIG_ARCHS[_A](metadata, ())
    assert config_dict["layer_types"][:2] == ["sliding_attention", "full_attention"]
    assert config_dict["sliding_window"] == 128 and config_dict["intermediate_size"] == 2880
    assert config_dict["rope_parameters"]["rope_type"] == "yarn"
    assert config_dict["rope_parameters"]["original_max_position_embeddings"] == 4096
    config_dict.pop("model_type")
    config = GptOssConfig(**config_dict)
    with torch.device("meta"):
        model = GptOssForCausalLM(config)
    params = dict(model.named_parameters())
    names = list(_REAL_GLOBAL) + [f"blk.{i}.{leaf}" for i in range(24) for leaf in _REAL_BLOCK]
    assert len(names) == 459
    mapping = copy.deepcopy(EXTRA_GGUF_ARCHS[_A](config))
    renamings = [e for e in mapping if isinstance(e, WeightRenaming)]
    converters = [e for e in mapping if isinstance(e, WeightConverter)]
    fed = set()
    for name in names:
        target = rename_source_key(name, renamings, converters)[0]
        assert target in params, (name, target)
        fed.add(target)
    assert fed == set(params)


@pytest.mark.parametrize(
    "pattern, want",
    [
        (None, ["sliding_attention", "full_attention"] * 2),
        (2, ["sliding_attention", "full_attention"] * 2),
        ([False, True, False, True], ["full_attention", "sliding_attention"] * 2),
        (4, ["sliding_attention"] * 3 + ["full_attention"]),
        (1, ["full_attention"] * 4),
        (0, ["sliding_attention"] * 4),
    ],
)
def test_sliding_window_pattern_read_like_llama_cpp(pattern, want):
    """An explicit `sliding_window_pattern` (flag array or period) decides the layer types; absent means period 2."""
    from unsloth.models.gguf_packed_archs import _gpt_oss_config

    metadata = {f"{_A}.{k}": v for k, v in _REAL_METADATA.items()}
    metadata.update({f"{_A}.block_count": 4, "tokenizer.ggml.tokens": 201088})
    metadata.pop(f"{_A}.attention.sliding_window_pattern", None)
    if pattern is not None:
        metadata[f"{_A}.attention.sliding_window_pattern"] = pattern
    assert _gpt_oss_config(metadata, ())["layer_types"] == want


def test_a_short_sliding_window_pattern_is_refused():
    from unsloth.models.gguf_packed_archs import _gpt_oss_config

    metadata = {f"{_A}.{k}": v for k, v in _REAL_METADATA.items()}
    metadata.update({f"{_A}.block_count": 4, "tokenizer.ggml.tokens": 201088})
    metadata[f"{_A}.attention.sliding_window_pattern"] = [True, False]
    with pytest.raises(ValueError, match = "sliding_window_pattern"):
        _gpt_oss_config(metadata, ())


def test_config_from_the_gguf_metadata(fixture):
    from transformers import AutoConfig

    path, _ = fixture["F32"]
    with gp._extra_gguf_config_archs():
        got = AutoConfig.from_pretrained(os.path.dirname(path), gguf_file = os.path.basename(path))
    want = _config()
    assert type(got).__name__ == "GptOssConfig"
    for key in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_local_experts",
        "num_experts_per_tok",
        "sliding_window",
        "layer_types",
        "swiglu_limit",
        "swiglu_alpha",
        "attention_bias",
        "tie_word_embeddings",
    ):
        assert getattr(got, key) == getattr(want, key), key
    for key, value in want.rope_parameters.items():
        assert got.rope_parameters[key] == pytest.approx(value), key


def test_dense_file_matches_the_reference(fixture):
    path, state = fixture["F32"]
    model = _gguf_load(path)
    params = dict(model.named_parameters())
    assert set(params) == set(state)
    for name, value in state.items():
        torch.testing.assert_close(params[name].float(), value, rtol = 0, atol = 0, msg = name)
    ids = _ids()
    with torch.no_grad():
        torch.testing.assert_close(
            model(input_ids = ids).logits, _reference(state)(input_ids = ids).logits, rtol = 0, atol = 1e-5
        )


def test_mxfp4_experts_stay_packed_and_transposed(fixture):
    path, state = fixture["MXFP4"]
    model = _gguf_load(path)
    census = model._unsloth_gguf_packed_census
    assert census["packed_experts"] == 4 and census["types"] == {"MXFP4": 4}, census
    experts = model.model.layers[0].mlp.experts
    gate_up, down = experts.gate_up_proj, experts.down_proj
    for param, logical, rows in ((gate_up, (_E, _H, 2 * _I), 2 * _I), (down, (_E, _I, _H), _H)):
        assert param.packed_format == "gguf" and param.packed_transposed
        assert tuple(param._original_shape) == logical and param.data.shape[:2] == (_E, rows)
    torch.testing.assert_close(
        gate_up.dequantize(dtype = torch.float32),
        state["model.layers.0.mlp.experts.gate_up_proj"],
        rtol = 0,
        atol = 0,
    )
    torch.testing.assert_close(
        down.dequantize(dtype = torch.float32),
        state["model.layers.0.mlp.experts.down_proj"],
        rtol = 0,
        atol = 0,
    )
    ids = _ids()
    reference = _reference(state)
    with torch.no_grad():
        want = reference(input_ids = ids).logits
        packed = model(input_ids = ids).logits
        # bf16 packed MoE gets an argmax check; the float32-decoded stacks match within 1e-5.
        assert torch.isfinite(packed).all()
        assert (packed.argmax(-1) == want.argmax(-1)).float().mean() > 0.9
        torch.testing.assert_close(
            _dense_experts(model)(input_ids = ids).logits, want, rtol = 0, atol = 1e-5
        )


def test_lora_trains_on_the_packed_file(fixture):
    import peft

    path, _ = fixture["MXFP4"]
    torch.manual_seed(3)
    lora = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
        init_lora_weights = False,
    )
    model = peft.get_peft_model(_gguf_load(path), lora).train()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.SGD(trainable.values(), lr = 0.05)
    ids = _ids()
    losses = []
    for step in range(3):
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        if step == 0:
            for name, param in trainable.items():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                assert param.grad.abs().sum() > 0, name
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        losses.append(float(loss))
    assert losses[-1] < losses[0], losses


_REAL_METADATA = {
    "block_count": 24,
    "context_length": 131072,
    "embedding_length": 2880,
    "feed_forward_length": 2880,
    "attention.head_count": 64,
    "attention.head_count_kv": 8,
    "rope.freq_base": 150000.0,
    "attention.layer_norm_rms_epsilon": 1e-5,
    "expert_count": 32,
    "expert_used_count": 4,
    "attention.key_length": 64,
    "attention.value_length": 64,
    "attention.sliding_window": 128,
    "expert_feed_forward_length": 2880,
    "rope.scaling.type": "yarn",
    "rope.scaling.factor": 32.0,
    "rope.scaling.original_context_length": 4096,
}
_REAL_GLOBAL = ("output.weight", "output_norm.weight", "token_embd.weight")
_REAL_BLOCK = (
    "attn_k.bias",
    "attn_k.weight",
    "attn_norm.weight",
    "attn_output.bias",
    "attn_output.weight",
    "attn_q.bias",
    "attn_q.weight",
    "attn_sinks.weight",
    "attn_v.bias",
    "attn_v.weight",
    "ffn_down_exps.bias",
    "ffn_down_exps.weight",
    "ffn_gate_exps.bias",
    "ffn_gate_exps.weight",
    "ffn_gate_inp.bias",
    "ffn_gate_inp.weight",
    "ffn_up_exps.bias",
    "ffn_up_exps.weight",
    "post_attention_norm.weight",
)
