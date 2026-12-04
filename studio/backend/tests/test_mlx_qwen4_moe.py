# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import importlib
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

from core.inference import mlx_qwen4_moe as Q  # noqa: E402

LAYERS = 4


def _has(module):
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False


needs_lm = pytest.mark.skipif(
    not _has("mlx_lm.models.qwen4_exp"), reason = "installed mlx-lm has no qwen4_exp"
)
needs_vlm = pytest.mark.skipif(
    not _has("mlx_vlm.models.qwen4_exp"), reason = "installed mlx-vlm has no qwen4_exp"
)


def _text_config(**over):
    t = dict(
        model_type = "qwen4_moe_text",
        hidden_size = 64,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        vocab_size = 512,
        rms_norm_eps = 1e-6,
        max_position_embeddings = 4096,
        rope_parameters = {
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "rope_type": "default",
            "mrope_section": [1, 1, 2],
            "mrope_interleaved": True,
        },
        eos_token_id = 1,
        num_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 32,
        shared_expert_intermediate_size = 32,
        linear_num_key_heads = 2,
        linear_num_value_heads = 2,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4,
        hc_count = 2,
        hc_lowrank = 8,
        indexer_n_heads = 2,
        indexer_kv_heads = 1,
        indexer_head_dim = 16,
        indexer_budget = 8,
        indexer_compress_ratio = 4,
        ngram_size = 3,
        heads_per_ngram = 2,
        ngram_vocab_size_base = 101,
        ple_embed_dim = 64,
        ple_layer_ids = [2],
        tie_word_embeddings = False,
        layer_types = ["linear_attention"] * 3 + ["indexed_attention"],
    )
    t.update(over)
    return t


def _config(**over):
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": _text_config(**over),
    }


def _build(config):
    import mlx_lm.utils as U

    model_class, args_class = U._get_classes(config = config)
    model = model_class(args_class.from_dict(config))
    mx.eval(model.parameters())
    return model


def _logits(model, ids):
    return np.array(model(mx.array(ids)).astype(mx.float32)).astype(np.float64)


def _log_softmax(x):
    m = x.max(-1, keepdims = True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims = True))


def _kl(ref, out):
    lr, lo = _log_softmax(ref), _log_softmax(out)
    return float((np.exp(lr) * (lr - lo)).sum(-1).mean())


@pytest.fixture(scope = "module", autouse = True)
def _patched():
    Q.patch_qwen4_moe()


@needs_lm
def test_registered_idempotent_and_visible_to_the_support_check():
    first = Q.patch_qwen4_moe()
    assert Q.patch_qwen4_moe() == first and first["mlx_lm"] is True
    assert find_spec("mlx_lm.models.qwen4_moe") is not None
    from core.inference.mlx_model_support import unsupported_model_type

    assert unsupported_model_type(_config()) is None
    assert (
        unsupported_model_type(dict(_text_config(), architectures = ["Qwen4MoeForCausalLM"])) is None
    )


@needs_lm
def test_same_logits_as_qwen4_exp_full_and_cached():
    from mlx_lm.models import qwen4_exp

    cfg = _config(layer_types = ["linear_attention"] * 3 + ["full_attention"])
    moe = _build(cfg)
    exp = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(dict(cfg, model_type = "qwen4_exp")))
    exp.update(moe.parameters())
    ids = np.random.default_rng(0).integers(2, 512, (2, 24))
    a = _logits(moe, ids)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a, _logits(exp, ids))
    cache = moe.make_cache()
    outs = [moe(mx.array(ids[:, :16]), cache = cache)]
    outs += [moe(mx.array(ids[:, i : i + 1]), cache = cache) for i in range(16, ids.shape[1])]
    c = np.array(mx.concatenate(outs, axis = 1).astype(mx.float32))
    np.testing.assert_allclose(c, a, rtol = 1e-4, atol = 1e-4)


@needs_lm
def test_indexed_attention_is_the_attention_layer():
    a = _build(_config(layer_types = ["linear_attention"] * 3 + ["full_attention"]))
    b = _build(_config())
    assert [l.layer_type for l in b.layers] == [l.layer_type for l in a.layers]
    b.update(a.parameters())
    ids = np.random.default_rng(1).integers(2, 512, (1, 20))
    np.testing.assert_array_equal(_logits(a, ids), _logits(b, ids))


@needs_lm
def test_unsupported_configs_are_refused():
    with pytest.raises(ValueError, match = "layer types"):
        _build(_config(layer_types = ["linear_attention"] * 3 + ["sliding_attention"]))
    with pytest.raises(ValueError, match = "num_experts"):
        _build(_config(num_experts = 0))
    with pytest.raises(ValueError, match = "norm_topk_prob"):
        _build(_config(norm_topk_prob = False))


def test_omitted_indexer_keys_take_the_transformers_defaults():
    t = _text_config()
    for k in (
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    ):
        t.pop(k)
    out = Q._normalize_text_config(t)
    assert [
        out[k]
        for k in (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
    ] == [4, 1, 256, 2048, 4]


@needs_lm
def test_flat_causal_lm_checkpoint_folds_like_the_nested_one():
    nested = _build(_config())
    flat = _build(dict(_text_config(), architectures = ["Qwen4MoeForCausalLM"]))
    assert type(flat) is type(nested)
    raw = {}
    for k, v in tree_flatten(nested.parameters()):
        if ".switch_mlp." not in k:
            raw["model.language_model." + k[len("model.") :] if k.startswith("model.") else k] = v
    for i, layer in enumerate(nested.model.layers):
        sm, p = layer.mlp.switch_mlp, f"model.language_model.layers.{i}.mlp.experts."
        raw[p + "gate_up_proj"] = mx.concatenate([sm.gate_proj.weight, sm.up_proj.weight], axis = 1)
        raw[p + "down_proj"] = sm.down_proj.weight
    flat_raw = {
        (
            "model." + k[len("model.language_model.") :]
            if k.startswith("model.language_model.")
            else k
        ): v
        for k, v in raw.items()
    }
    w_nested, w_flat = nested.sanitize(dict(raw)), flat.sanitize(dict(flat_raw))
    assert set(w_nested) == set(w_flat)
    for k in w_nested:
        np.testing.assert_array_equal(np.array(w_nested[k]), np.array(w_flat[k]), err_msg = k)
    hc = "model.layers.0.attn_hyper_connection.hc_norm.weight"
    np.testing.assert_allclose(
        np.array(w_flat[hc]),
        1.0 + np.array(raw["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"]),
    )


@needs_lm
def test_tokenizer_from_tokenizer_compat(tmp_path):
    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps({}))
    assert Q._compat_tokenizer_path(tmp_path) == tmp_path / "tokenizer-compat"
    assert Q._compat_tokenizer_path(str(tmp_path)) == str(tmp_path / "tokenizer-compat")
    (tmp_path / "tokenizer.json").write_text(json.dumps({}))
    assert Q._compat_tokenizer_path(tmp_path) == tmp_path
    import mlx_lm.tokenizer_utils as T
    import mlx_lm.utils as U

    assert getattr(T.load, "_unsloth_qwen4_compat", False)
    assert getattr(U._load_tokenizer, "_unsloth_qwen4_compat", False)


@needs_vlm
def test_mlx_vlm_builds_the_vision_tower():
    import mlx_vlm.utils as V
    from mlx_vlm.models.qwen3_vl.vision import VisionModel

    assert Q.patch_qwen4_moe()["mlx_vlm"] is True
    if _has("mlx_vlm.models.qwen4_moe"):
        pytest.skip("installed mlx-vlm ships qwen4_moe, so no alias is installed")
    cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    assert V.MODEL_REMAPPING["qwen4_moe"] == "qwen4_exp"
    for model_type in ("qwen4_moe_vision", "qwen4_moe"):
        vc = cfg_mod.VisionConfig.from_dict(
            {
                "model_type": model_type,
                "depth": 1,
                "hidden_size": 32,
                "num_heads": 2,
                "intermediate_size": 64,
                "out_hidden_size": 64,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 64,
                "deepstack_visual_indexes": [],
            }
        )
        assert vc.model_type == "qwen4_exp_vision"
        VisionModel(vc)


@needs_vlm
def test_mlx_vlm_text_config_reads_what_transformers_writes():
    if _has("mlx_vlm.models.qwen4_moe"):
        pytest.skip("installed mlx-vlm ships qwen4_moe, so no alias is installed")
    cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    t = _text_config(output_gate_type = None, hidden_act = "silu")
    tc = cfg_mod.TextConfig.from_dict(t)
    ref = cfg_mod.TextConfig.from_dict(
        _text_config(
            layer_types = ["linear_attention"] * 3 + ["full_attention"],
            output_gate_type = "silu",
        )
    )
    assert tc.layer_types == ref.layer_types and tc.output_gate_type == "silu"
    with pytest.raises(ValueError):
        cfg_mod.TextConfig.from_dict(dict(t, model_type = "qwen4_exp_text"))


def _tiny_tokenizer_json(path: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "H": 3, "i": 4, "Hi": 5}
    tok = Tokenizer(models.BPE(vocab = vocab, merges = [("H", "i")]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    tok.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    tok.save(str(path))


@needs_vlm
def test_mlx_vlm_processor_from_tokenizer_compat_without_remote_code(tmp_path):
    from transformers import AutoProcessor

    Q.patch_qwen4_moe()
    (tmp_path / "config.json").write_text(json.dumps(_config()))
    remote = {"auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}}
    (tmp_path / "processor_config.json").write_text(
        json.dumps(dict(remote, processor_class = "Qwen4VLProcessor"))
    )
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            dict(
                remote,
                patch_size = 16,
                temporal_patch_size = 2,
                merge_size = 2,
                image_mean = [0.5] * 3,
                image_std = [0.5] * 3,
                image_processor_type = "Qwen2VLImageProcessorFast",
            )
        )
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
            }
        )
    )
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    _tiny_tokenizer_json(compat / "tokenizer.json")
    (compat / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "eos_token": "<|im_end|>"})
    )
    (compat / "chat_template.jinja").write_text(
        "{% for m in messages %}<|im_start|>{{ m['content'] }}<|im_end|>{% endfor %}"
    )
    processor = AutoProcessor.from_pretrained(str(tmp_path), trust_remote_code = False)
    assert type(processor).__name__ == "Qwen4MoeProcessor"
    assert processor.tokenizer.encode("Hi", add_special_tokens = False) == [5]
    assert processor.chat_template.startswith("{% for m in messages %}")
    assert processor.image_processor.patch_size == 16


def _hf_tiny(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
        pytest.skip("this transformers has no qwen4_moe")
    text = _text_config()
    for k in ("model_type", "max_position_embeddings"):
        text.pop(k)
    cfg = transformers.Qwen4MoeConfig(
        text_config = text,
        vision_config = {
            "depth": 1,
            "hidden_size": 32,
            "num_heads": 2,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
        },
    )
    torch.manual_seed(0)
    model = transformers.Qwen4MoeForConditionalGeneration(cfg).float().eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "visual" in name or name.endswith(("A_log", "dt_bias")):
                continue
            p.copy_(
                (0.1 if p.dim() == 1 else (0.6 if name == "lm_head.weight" else 0.06))
                * torch.randn(p.shape, generator = g)
            )
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    copy.deepcopy(model).to(torch.bfloat16).save_pretrained(tmp_path, safe_serialization = True)
    return model, torch


@needs_lm
def test_logits_match_transformers(tmp_path):
    import mlx_lm.utils as U

    hf, torch = _hf_tiny(tmp_path)
    ids = np.random.default_rng(2).integers(2, 512, (2, 40))
    with torch.no_grad():
        ref = hf(input_ids = torch.from_numpy(ids)).logits.double().numpy()
        ref_bf16 = hf.to(torch.bfloat16)(input_ids = torch.from_numpy(ids)).logits.double().numpy()
    model, _ = U.load_model(tmp_path)
    model.set_dtype(mx.float32)
    out = _logits(model, ids)
    bf16_noise = _kl(ref, ref_bf16)
    assert _kl(ref, out) <= max(bf16_noise, 1e-6), (_kl(ref, out), bf16_noise)
    assert (out.argmax(-1) == ref.argmax(-1)).mean() >= 0.9
    weights = {
        k: (v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in mx.load(str(tmp_path / "model.safetensors")).items()
    }
    exact = _build(json.loads((tmp_path / "config.json").read_text()))
    exact.load_weights(list(exact.sanitize(weights).items()))
    exact.set_dtype(mx.float32)
    np.testing.assert_allclose(_logits(exact, ids), ref, rtol = 0, atol = 1e-4)


@needs_lm
def test_quantized_pack_round_trip(tmp_path):
    import mlx_lm.utils as U

    src, dst = tmp_path / "hf", tmp_path / "mlx"
    src.mkdir()
    hf, torch = _hf_tiny(src)
    ids = np.random.default_rng(3).integers(2, 512, (2, 40))
    with torch.no_grad():
        ref = hf(input_ids = torch.from_numpy(ids)).logits.double().numpy()
    model, config = U.load_model(src)

    def predicate(path, module):
        if path.endswith("mlp.gate"):
            return False
        bits = 4 if (".switch_mlp." in path or ".ngram_embedding." in path) else 8
        return {"group_size": 32, "bits": bits, "mode": "affine"}

    model, config = U.quantize_model(model, config, 32, 4, quant_predicate = predicate)
    U.save_model(dst, model)
    U.save_config(config, config_path = dst / "config.json")
    saved = json.loads((dst / "config.json").read_text())
    assert saved["model_type"] == "qwen4_moe"
    assert saved["quantization"]["model.layers.0.mlp.switch_mlp.gate_proj"]["bits"] == 4
    assert "model.layers.0.mlp.gate" not in saved["quantization"]
    reloaded, _ = U.load_model(dst)
    out = _logits(reloaded, ids)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, _logits(model, ids))
    assert _kl(ref, out) < 0.1 and (out.argmax(-1) == ref.argmax(-1)).mean() >= 0.8, _kl(ref, out)


@needs_vlm
def test_mlx_vlm_logits_match_transformers(tmp_path):
    from mlx_vlm.utils import load_model

    hf, torch = _hf_tiny(tmp_path)
    ids = np.random.default_rng(4).integers(2, 512, (1, 40))
    with torch.no_grad():
        ref = hf(input_ids = torch.from_numpy(ids)).logits.double().numpy()
    model = load_model(tmp_path)
    model.set_dtype(mx.float32)
    out = model.language_model(mx.array(ids))
    out = np.array(getattr(out, "logits", out).astype(mx.float32)).astype(np.float64)
    assert np.isfinite(out).all()
    assert _kl(ref, out) < 1e-3 and (out.argmax(-1) == ref.argmax(-1)).mean() >= 0.9, _kl(ref, out)


_VISION = {
    "depth": 1,
    "hidden_size": 32,
    "num_heads": 2,
    "intermediate_size": 64,
    "out_hidden_size": 64,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "num_position_embeddings": 64,
    "deepstack_visual_indexes": [],
}


def _vlm_config(quantization = None):
    cfg = _config(split_ngram_parts = 3, make_ngram_vocab_size_divisible_by = 64, ple_embed_dim = 128)
    cfg["text_config"]["layer_types"] = ["linear_attention"] * 3 + ["full_attention"]
    cfg["vision_config"] = dict(_VISION, model_type = "qwen4_moe_vision")
    if quantization is not None:
        cfg["quantization"] = cfg["quantization_config"] = quantization
    return cfg


def _vlm_reference(quantize):
    """A random mlx-vlm qwen4_exp model, nonzero norms; ``(model, quantization in mlx-lm names)``."""
    import mlx.nn as nn
    import mlx_vlm.utils as V

    cfg = _vlm_config()
    model_class, _ = V.get_model_and_args(config = copy.deepcopy(cfg))
    mc = model_class.ModelConfig.from_dict(copy.deepcopy(cfg))
    mc = V.update_module_configs(
        mc, model_class, copy.deepcopy(cfg), ["text", "vision", "perceiver", "projector", "audio"]
    )
    model = model_class.Model(mc)
    rng = np.random.default_rng(5)
    model.language_model.update(
        tree_unflatten(
            [
                (k, mx.array(0.1 * rng.standard_normal(v.shape), dtype = v.dtype))
                for k, v in tree_flatten(model.language_model.parameters())
                if k.endswith("norm.weight") or k.endswith("layernorm.weight")
            ]
        )
    )
    quantization = None
    if quantize:
        quantization = {"group_size": 32, "bits": 4, "mode": "affine"}

        def predicate(path, module):
            if not path.startswith("language_model.") or path.endswith("mlp.gate"):
                return False
            if not hasattr(module, "to_quantized") or module.weight.shape[-1] % 32:
                return False
            spec = {"group_size": 32, "bits": 4, "mode": "affine"}
            if path.endswith(("input_mix_weight_down", "block_inject_weight")):
                spec = {"group_size": 32, "bits": 8, "mode": "affine"}
            if ".ngram_embedding." not in path and not path.endswith("block_inject_weight"):
                quantization[path[len("language_model.") :]] = spec
            return spec

        nn.quantize(model, class_predicate = predicate)
        i = _ple_layer(model)
        heads = model.language_model.model.layers[i].ple.ple_embedding.ngram_heads_vocab_sizes
        for h in range(heads.shape[0]):
            quantization[f"model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}"] = {
                "group_size": 32,
                "bits": 4,
                "mode": "affine",
            }
    mx.eval(model.parameters())
    if quantize:
        shard = model.language_model.model.layers[
            _ple_layer(model)
        ].ple.ple_embedding.ngram_embedding.shards[0]
        assert getattr(shard, "bits", None) == 4
    return model, quantization


def _as_mlx_lm_checkpoint(model):
    """``model``'s language weights as mlx-lm's qwen4_exp saves them."""
    w = {
        k[len("language_model.") :]: v
        for k, v in tree_flatten(model.parameters())
        if k.startswith("language_model.")
    }
    for k in [k for k in w if k.endswith(Q._MLX_LM_FOLDED_NORMS)]:
        w[k] = 1.0 + w[k]
    for k in [k for k in w if k.endswith(".block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        for part in Q._QUANT_PARTS:
            if f"{p}block_inject_weight.{part}" in w:
                w[f"{p}input_mix_weight_down.{part}"] = mx.concatenate(
                    [
                        w[f"{p}input_mix_weight_down.{part}"],
                        w.pop(f"{p}block_inject_weight.{part}"),
                    ],
                    axis = -2,
                )
    i = _ple_layer(model)
    table = model.language_model.model.layers[i].ple.ple_embedding
    sizes = [int(s) for s in np.array(table.ngram_heads_vocab_sizes)]
    base = f"model.layers.{i}.ple.ple_embedding."
    for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        w.pop(base + name)
    for part in Q._QUANT_PARTS:
        keys = sorted(
            (
                k
                for k in w
                if k.startswith(base + "ngram_embedding.shards.") and k.endswith("." + part)
            ),
            key = lambda k: int(k.split(".")[-2]),
        )
        if not keys:
            continue
        joined = mx.concatenate([w.pop(k) for k in keys])
        start = 0
        for h, size in enumerate(sizes):
            w[f"{base}ngram_embedding.{h}.{part}"] = joined[start : start + size]
            start += size
    return w


def _ple_layer(model):
    layers = model.language_model.model.layers
    return next(i for i, layer in enumerate(layers) if "ple" in layer)


def _vlm_text_logits(model, ids):
    out = model.language_model(mx.array(ids))
    return np.array(getattr(out, "logits", out).astype(mx.float32)).astype(np.float64)


@needs_vlm
@pytest.mark.parametrize("quantize", [False, True])
def test_mlx_vlm_loads_a_checkpoint_saved_by_mlx_lm(tmp_path, quantize):
    from mlx_vlm.utils import load_model

    if _has("mlx_vlm.models.qwen4_moe"):
        pytest.skip("installed mlx-vlm ships qwen4_moe, so no alias is installed")
    Q.patch_qwen4_moe()
    ref, quantization = _vlm_reference(quantize)
    weights = _as_mlx_lm_checkpoint(ref)
    assert Q._is_mlx_lm_checkpoint(weights)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    cfg = _vlm_config(quantization)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    model = load_model(tmp_path)
    ids = np.random.default_rng(6).integers(2, 512, (1, 24))
    np.testing.assert_array_equal(_vlm_text_logits(model, ids), _vlm_text_logits(ref, ids))
    if quantize:
        inject = model.language_model.model.layers[0].attn_hyper_connection.block_inject_weight
        assert getattr(inject, "bits", None) == 8


@needs_vlm
def test_mlx_vlm_names_pass_through_unchanged():
    from mlx_vlm.models.qwen4_exp import qwen4_exp as vlm_qwen4

    Q.patch_qwen4_moe()
    ref, _ = _vlm_reference(False)
    native = {k: v for k, v in tree_flatten(ref.parameters()) if k.startswith("language_model.")}
    assert not Q._is_mlx_lm_checkpoint(native)
    assert getattr(vlm_qwen4.Model, "_unsloth_mlx_lm_layout", False)
    out = ref.sanitize(dict(native))
    assert set(out) == set(native)
    assert not getattr(ref, "_unsloth_from_mlx_lm", False)
    assert (
        list(
            ref.quantization_path_aliases(
                "language_model.model.layers.0.attn_hyper_connection.block_inject_weight"
            )
        )
        == []
    )


@needs_vlm
def test_offload_pricing_takes_the_route_the_load_takes():
    from core.inference import mlx_memory as mm
    Q.patch_qwen4_moe()
    with mm._on_route(False):
        assert mm._builds_on_mlx_vlm(_config()) is (not _has("mlx_lm.models.qwen4_exp"))
        assert not mm._builds_on_mlx_vlm({"model_type": "llama"})
