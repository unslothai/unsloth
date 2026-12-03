# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 MoE registered onto mlx-lm / mlx-vlm qwen4_exp: a tiny random model against transformers, on real MLX."""

from __future__ import annotations

import copy
import importlib
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
try:
    importlib.import_module("mlx_lm.models.qwen4_exp")
except ImportError:
    pytest.skip("this mlx-lm has no qwen4_exp", allow_module_level = True)

from mlx.utils import tree_flatten  # noqa: E402

from core.inference import mlx_qwen4_moe as Q  # noqa: E402

LAYERS = 4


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


def test_registered_idempotent_and_visible_to_the_support_check():
    first = Q.patch_qwen4_moe()
    assert Q.patch_qwen4_moe() == first and first["mlx_lm"] is True
    assert find_spec("mlx_lm.models.qwen4_moe") is not None
    from core.inference.mlx_model_support import unsupported_model_type

    assert unsupported_model_type(_config()) is None
    assert (
        unsupported_model_type(dict(_text_config(), architectures = ["Qwen4MoeForCausalLM"])) is None
    )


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
    cache = moe.make_cache()  # prefill past the indexer budget, then one token at a time
    outs = [moe(mx.array(ids[:, :16]), cache = cache)]
    outs += [moe(mx.array(ids[:, i : i + 1]), cache = cache) for i in range(16, ids.shape[1])]
    c = np.array(mx.concatenate(outs, axis = 1).astype(mx.float32))
    np.testing.assert_allclose(c, a, rtol = 1e-4, atol = 1e-4)


def test_indexed_attention_is_the_attention_layer():
    a = _build(_config(layer_types = ["linear_attention"] * 3 + ["full_attention"]))
    b = _build(_config())
    assert [l.layer_type for l in b.layers] == [l.layer_type for l in a.layers]
    b.update(a.parameters())
    ids = np.random.default_rng(1).integers(2, 512, (1, 20))
    np.testing.assert_array_equal(_logits(a, ids), _logits(b, ids))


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


def test_mlx_vlm_builds_the_vision_tower():
    pytest.importorskip("mlx_vlm")
    try:
        cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    except ImportError:
        pytest.skip("this mlx-vlm has no qwen4_exp")
    import mlx_vlm.utils as V
    from mlx_vlm.models.qwen3_vl.vision import VisionModel

    assert Q.patch_qwen4_moe()["mlx_vlm"] is True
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


# ---------------------------------------------------------------- against transformers' qwen4_moe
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
            # zero-centred (1 + w) norms must not be all zero, or the fold goes untested
            p.copy_(
                (0.1 if p.dim() == 1 else (0.6 if name == "lm_head.weight" else 0.06))
                * torch.randn(p.shape, generator = g)
            )
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())  # the checkpoint is bf16
    # a bf16 checkpoint like the released ones; the fp32 model stays the reference
    copy.deepcopy(model).to(torch.bfloat16).save_pretrained(tmp_path, safe_serialization = True)
    return model, torch


def test_logits_match_transformers(tmp_path):
    import mlx_lm.utils as U

    hf, torch = _hf_tiny(tmp_path)
    ids = np.random.default_rng(2).integers(2, 512, (2, 40))  # past indexer_budget: QSA selects
    with torch.no_grad():
        ref = hf(input_ids = torch.from_numpy(ids)).logits.double().numpy()
        ref_bf16 = hf.to(torch.bfloat16)(input_ids = torch.from_numpy(ids)).logits.double().numpy()
    model, _ = U.load_model(tmp_path)
    model.set_dtype(mx.float32)
    out = _logits(model, ids)
    # mlx-lm folds the (1 + w) norms into bf16 weights: inside bf16 noise, far from exact fp32
    bf16_noise = _kl(ref, ref_bf16)
    assert _kl(ref, out) <= max(bf16_noise, 1e-6), (_kl(ref, out), bf16_noise)
    assert (out.argmax(-1) == ref.argmax(-1)).mean() >= 0.9
    # with the norms kept in fp32 the graph is the same one, to fp32 rounding
    weights = {
        k: (v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in mx.load(str(tmp_path / "model.safetensors")).items()
    }
    exact = _build(json.loads((tmp_path / "config.json").read_text()))
    exact.load_weights(list(exact.sanitize(weights).items()))
    exact.set_dtype(mx.float32)
    np.testing.assert_allclose(_logits(exact, ids), ref, rtol = 0, atol = 1e-4)


def test_quantized_pack_round_trip(tmp_path):
    """Experts 4-bit, everything else 8-bit (router kept): save, reload through the alias, stay close to the reference."""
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
