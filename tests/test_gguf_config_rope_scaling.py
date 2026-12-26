# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""transformers builds the config of a Gemma or Phi GGUF without the RoPE scaling the file states, so a model trained
from the GGUF saw other positions than the released one (Gemma 3 4B / 12B / 27B: 8 times too fast in the global
layers). Each file here is read as our loaders read it, and the model must score like one built from the released
model's own config.json."""

import numpy as np
import pytest
import torch

pytest.importorskip("gguf")
from unsloth.models import gguf_packed as gp

VOCAB, FFN, LAYERS = 64, 64, 2


def _write(
    path,
    arch,
    width,
    heads,
    kv,
    head_dim,
    norms,
    tied,
    extra,
    tensors = (),
):
    import gguf

    w = gguf.GGUFWriter(str(path), arch)
    w.add_string("general.name", "tiny")
    for key, value in {
        "context_length": 131072,
        "embedding_length": width,
        "block_count": LAYERS,
        "feed_forward_length": FFN,
        "attention.head_count": heads,
        "attention.head_count_kv": kv,
        **{k: v for k, v in extra.items() if isinstance(v, int)},
    }.items():
        w.add_uint32(f"{arch}.{key}", value)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    for key, value in extra.items():
        if isinstance(value, float):
            w.add_float32(f"{arch}.{key}", value)
        elif isinstance(value, str):
            w.add_string(f"{arch}.{key}", value)
    w.add_string("tokenizer.ggml.model", "llama")
    w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(VOCAB)])
    w.add_uint32("tokenizer.ggml.padding_token_id", 0)
    rng = np.random.default_rng(0)

    def tensor(
        name,
        *shape,
        mean = 0.0,
    ):
        w.add_tensor(name, (mean + 0.3 * rng.standard_normal(shape)).astype(np.float32))

    tensor("token_embd.weight", VOCAB, width)
    tensor("output_norm.weight", width, mean = 1.0)
    if not tied:
        tensor("output.weight", VOCAB, width)
    for name, values in tensors:
        w.add_tensor(name, np.asarray(values, dtype = np.float32))
    q, k = heads * head_dim, kv * head_dim
    fused = {"attn_qkv": (q + 2 * k, width), "ffn_up": (2 * FFN, width)}
    split = {"attn_q": (q, width), "attn_k": (k, width), "attn_v": (k, width)}
    split |= {"ffn_gate": (FFN, width), "ffn_up": (FFN, width)}
    for i in range(LAYERS):
        for leaf, shape in (fused if arch == "phi3" else split).items():
            tensor(f"blk.{i}.{leaf}.weight", *shape)
        tensor(f"blk.{i}.attn_output.weight", width, q)
        tensor(f"blk.{i}.ffn_down.weight", width, FFN)
        for leaf in norms:
            tensor(
                f"blk.{i}.{leaf}.weight",
                head_dim if leaf in ("attn_q_norm", "attn_k_norm") else width,
                mean = 1.0,
            )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _load(path):
    """As the loaders do: config and weights inside the metadata scope."""
    from transformers import AutoModelForCausalLM
    with gp._gguf_metadata_memo():
        return AutoModelForCausalLM.from_pretrained(
            path, gguf_file = "tiny.gguf", dtype = torch.float32, attn_implementation = "eager"
        ).eval()


def _scores_like(model, config):
    """Logits of `model`, and of the same weights under the released config."""
    from transformers import AutoModelForCausalLM

    config._attn_implementation = "eager"
    released = AutoModelForCausalLM.from_config(config, dtype = torch.float32).eval()
    released.load_state_dict(model.state_dict())
    ids = torch.arange(1, 49).remainder(VOCAB)[None]
    with torch.no_grad():
        return model(input_ids = ids).logits, released(input_ids = ids).logits


GEMMA_NORMS = ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm")
GEMMA_NORMS += ("post_ffw_norm",)


@pytest.mark.parametrize("scaled", [True, False])
def test_gemma3_keeps_the_scaling_of_its_global_layers(tmp_path, scaled):
    from transformers import Gemma3TextConfig

    file = {"attention.key_length": 256, "attention.value_length": 256}
    file |= {"attention.sliding_window": 16, "rope.freq_base": 1000000.0}
    if scaled:
        file |= {"rope.scaling.type": "linear", "rope.scaling.factor": 8.0}
    _write(tmp_path / "tiny.gguf", "gemma3", 32, 2, 1, 256, GEMMA_NORMS, True, file)
    model = _load(tmp_path)
    released = Gemma3TextConfig(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = FFN,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 256,
        query_pre_attn_scalar = 256,
        sliding_window = 16,
        rms_norm_eps = 1e-6,
        max_position_embeddings = 131072,
        rope_theta = 1000000.0,
        rope_scaling = {"rope_type": "linear", "factor": 8.0} if scaled else None,
        layer_types = ["sliding_attention", "full_attention"],
    )
    # Two layers have no global one in Gemma 3's pattern of six: give the loaded model the same pattern.
    from transformers import AutoConfig

    with gp._gguf_metadata_memo():
        config = AutoConfig.from_pretrained(tmp_path, gguf_file = "tiny.gguf")
    config.layer_types = released.layer_types
    config._attn_implementation = "eager"
    from transformers import AutoModelForCausalLM

    ours = AutoModelForCausalLM.from_config(config, dtype = torch.float32).eval()
    ours.load_state_dict(model.state_dict())
    got, want = _scores_like(ours, released)
    torch.testing.assert_close(got, want)


def test_phi_keeps_its_partial_longrope(tmp_path):
    from transformers import Phi3Config

    short, long = [1.0, 1.1, 1.3, 1.6, 2.0, 2.5], [1.0, 1.4, 3.0, 9.0, 20.0, 40.0]
    file = {"rope.dimension_count": 12, "rope.scaling.original_context_length": 32}
    file |= {"rope.freq_base": 10000.0}
    ropes = [("rope_factors_short.weight", short), ("rope_factors_long.weight", long)]
    norms = ("attn_norm", "ffn_norm")
    _write(tmp_path / "tiny.gguf", "phi3", 32, 2, 1, 16, norms, True, file, ropes)
    released = Phi3Config(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = FFN,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        rms_norm_eps = 1e-6,
        max_position_embeddings = 131072,
        original_max_position_embeddings = 32,
        partial_rotary_factor = 0.75,
        rope_theta = 10000.0,
        rope_scaling = {"type": "longrope", "short_factor": short, "long_factor": long},
        tie_word_embeddings = True,
        pad_token_id = 0,
        bos_token_id = None,
        eos_token_id = None,
    )
    got, want = _scores_like(_load(tmp_path), released)
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)


@pytest.mark.parametrize(
    "arch, layers, width, heads, head_dim, scale",
    [
        ("gemma3", 62, 5376, 32, 128, 168),  # Gemma 3 27B
        ("gemma3", 34, 2560, 8, 256, 256),  # Gemma 3 4B
        ("gemma2", 46, 4608, 32, 128, 144),  # Gemma 2 27B
        ("gemma2", 42, 3584, 16, 256, 256),  # Gemma 2 9B
    ],
)
def test_gemma_attention_scale(arch, layers, width, heads, head_dim, scale):
    from unsloth.models.gguf_fast_metadata import complete_gguf_config
    notes = {
        "general.architecture": arch,
        f"{arch}.block_count": layers,
        f"{arch}.embedding_length": width,
        f"{arch}.attention.head_count": heads,
        f"{arch}.attention.key_length": head_dim,
    }
    assert complete_gguf_config({}, notes)["query_pre_attn_scalar"] == scale


def test_llama_yarn_and_linear_scaling():
    from unsloth.models.gguf_fast_metadata import complete_gguf_config

    notes = {"general.architecture": "llama", "llama.rope.scaling.type": "linear"}
    notes["llama.rope.scaling.factor"] = 4.0
    assert complete_gguf_config({}, notes) == {
        "rope_scaling": {"rope_type": "linear", "factor": 4.0}
    }
    notes |= {"llama.rope.scaling.type": "yarn", "llama.rope.scaling.original_context_length": 8192}
    want = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192}
    assert complete_gguf_config({}, notes) == {"rope_scaling": want}
    # What transformers already read (gpt-oss) stays.
    assert complete_gguf_config({"rope_scaling": 1}, notes) == {"rope_scaling": 1}
    notes |= {"llama.rope.scaling.yarn_beta_fast": 16.0, "llama.rope.scaling.yarn_beta_slow": 2.0}
    want |= {"beta_fast": 16.0, "beta_slow": 2.0}
    assert complete_gguf_config({}, notes) == {"rope_scaling": want}
    del notes["llama.rope.scaling.original_context_length"]
    notes["llama.context_length"] = 32768
    want["original_max_position_embeddings"] = 32768
    assert complete_gguf_config({}, notes) == {"rope_scaling": want}


def test_scaling_without_a_type_is_linear():
    from unsloth.models.gguf_fast_metadata import complete_gguf_config

    want = {"rope_scaling": {"rope_type": "linear", "factor": 4.0}}
    for key in ("rope.scale_linear", "rope.scaling.factor"):
        notes = {"general.architecture": "llama", f"llama.{key}": 4.0}
        assert complete_gguf_config({}, notes) == want
        assert complete_gguf_config({}, notes | {"llama.rope.scaling.type": "none"}) == {}
    assert complete_gguf_config({}, {"general.architecture": "llama"}) == {}
