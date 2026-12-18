# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import importlib
import json
import shutil
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_flatten  # noqa: E402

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
        output_gate_type = "silu",
        split_ngram_parts = 128,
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
    # These pin the compat layer over mlx-vlm's own qwen4_exp; test_mlx_qwen4_fused.py covers the vendored one.
    env = pytest.MonkeyPatch()
    env.setenv(Q.FUSED_ENV, "0")
    Q.patch_qwen4_moe()
    yield
    env.undo()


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
    # An MTP head kept in its HF layout neither makes a converted checkpoint look raw nor hides a raw one.
    for checkpoint in (flat_raw, w_flat):
        w = flat.sanitize(dict(checkpoint, **_mtp_head()))
        assert set(w) == set(w_flat)
        for k in w:
            np.testing.assert_array_equal(np.array(w[k]), np.array(w_flat[k]), err_msg = k)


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


def test_tokenizer_compat_when_root_tokenizer_needs_remote_code(tmp_path):
    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps({}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({}))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
            }
        )
    )
    assert Q._compat_tokenizer_path(tmp_path) == tmp_path / "tokenizer-compat"
    assert Q._compat_tokenizer_path(str(tmp_path)) == str(tmp_path / "tokenizer-compat")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend"})
    )
    assert Q._compat_tokenizer_path(tmp_path) == tmp_path


@needs_vlm
def test_mlx_vlm_builds_the_vision_tower():
    import mlx_vlm.utils as V
    from mlx_vlm.models.qwen3_vl.vision import VisionModel

    assert Q.patch_qwen4_moe()["mlx_vlm"] is True
    if _has("mlx_vlm.models.qwen4_moe"):
        pytest.skip("installed mlx-vlm ships qwen4_moe, so no alias is installed")
    cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    assert V.MODEL_REMAPPING["qwen4_moe"] == "qwen4_exp"
    for model_type in ("qwen4_moe_vision", "qwen4_moe", "Qwen4_Moe_Vision"):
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


def _mtp_head():
    return {
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": mx.ones((2, 2)),
        "mtp.layers.0.mlp.experts.gate_up_proj": mx.ones((2, 4, 2)),
        "mtp.layers.0.self_attn.q_norm.weight": mx.ones((2,)),
    }


def test_mlx_lm_layout_keeps_the_vision_tower_and_mtp_keys():
    import mlx.nn as nn

    class _Stub:
        language_model = nn.Module()
        vision_tower = nn.Module()

    weights = {
        "model.layers.0.mlp.gate.weight": mx.zeros((2, 2)),
        "model.layers.0.self_attn.q_norm.weight": mx.ones((2,)),
        "lm_head.weight": mx.zeros((2, 2)),
        "vision_tower.blocks.0.attn.qkv.weight": mx.ones((6, 2)),
        "vision_tower.blocks.0.norm1.weight": mx.ones((2,)),
        "model.visual.merger.norm.weight": mx.ones((2,)),
        "model.vision_tower.patch_embed.proj.weight": mx.ones((2, 2)),
        **_mtp_head(),
    }
    assert Q._is_mlx_lm_layout(weights)
    inject = "model.layers.0.attn_hyper_connection.block_inject_weight.weight"
    assert not Q._is_mlx_lm_layout({**weights, inject: mx.ones((2, 2))})
    out = Q._from_mlx_lm_layout(_Stub(), weights)
    assert set(out) == {
        "language_model.model.layers.0.mlp.gate.weight",
        "language_model.model.layers.0.self_attn.q_norm.weight",
        "language_model.lm_head.weight",
        "vision_tower.blocks.0.attn.qkv.weight",
        "vision_tower.blocks.0.norm1.weight",
        "model.visual.merger.norm.weight",
        "vision_tower.patch_embed.proj.weight",
        *_mtp_head(),
    }
    # Folded text norms unfold (1 -> 0); vision and MTP norms pass through.
    np.testing.assert_array_equal(
        np.array(out["language_model.model.layers.0.self_attn.q_norm.weight"]), 0
    )
    text_only = Q._from_mlx_lm_layout(type("_Text", (), {"language_model": nn.Module()})(), weights)
    assert not any("vision" in k or "visual" in k for k in text_only) and set(_mtp_head()) <= set(
        text_only
    )
    np.testing.assert_array_equal(np.array(out["vision_tower.blocks.0.norm1.weight"]), 1)
    np.testing.assert_array_equal(np.array(out["mtp.layers.0.self_attn.q_norm.weight"]), 1)
    assert (
        out["vision_tower.blocks.0.attn.qkv.weight"]
        is weights["vision_tower.blocks.0.attn.qkv.weight"]
    )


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
    _check_processor_from_tokenizer_compat(tmp_path)


@needs_vlm
def test_mlx_vlm_processor_skips_a_remote_code_root_tokenizer_json(tmp_path):
    # Otherwise mlx-vlm swallows the remote-code failure and returns the bare video processor.
    _check_processor_from_tokenizer_compat(tmp_path, root_tokenizer_json = True)


def _check_processor_from_tokenizer_compat(tmp_path, root_tokenizer_json = False):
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
    if root_tokenizer_json:
        _tiny_tokenizer_json(tmp_path / "tokenizer.json")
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


def _hf_tiny(tmp_path: Path, **over):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
        pytest.skip("this transformers has no qwen4_moe")
    text = _text_config(**over)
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

    # mlx-vlm's Metal gated-delta kernel keeps Dk / 32 state floats per thread: a 16-wide key head
    # declares a zero-length array, which Metal refuses to compile (real Qwen4 heads are 128 wide).
    hf, torch = _hf_tiny(tmp_path, linear_key_head_dim = 32, linear_value_head_dim = 32)
    ids = np.random.default_rng(4).integers(2, 512, (1, 40))
    with torch.no_grad():
        ref = hf(input_ids = torch.from_numpy(ids)).logits.double().numpy()
    model = load_model(tmp_path)
    model.set_dtype(mx.float32)
    out = model.language_model(mx.array(ids))
    out = np.array(getattr(out, "logits", out).astype(mx.float32)).astype(np.float64)
    assert np.isfinite(out).all()
    assert _kl(ref, out) < 1e-3 and (out.argmax(-1) == ref.argmax(-1)).mean() >= 0.9, _kl(ref, out)


def _save_tiny_mlx_vlm(
    path: Path,
    mix_down_apart = None,
    **over,
):
    import mlx.nn as nn
    import mlx_vlm.utils as V

    vision = {
        "depth": 1,
        "hidden_size": 32,
        "num_heads": 2,
        "intermediate_size": 64,
        "out_hidden_size": 64,
        "num_position_embeddings": 64,
        "patch_size": 16,
    }
    config = dict(
        _config(ple_embed_dim = 128, linear_key_head_dim = 32, linear_value_head_dim = 32, **over),
        vision_config = vision,
    )
    model_class, _ = V.get_model_and_args(config = copy.deepcopy(config))
    cfg = dict(copy.deepcopy(config), audio_config = {})
    model = model_class.Model(
        V.update_module_configs(
            model_class.ModelConfig.from_dict(cfg),
            model_class,
            cfg,
            ["text", "vision", "perceiver", "projector", "audio"],
        )
    )
    rng = np.random.default_rng(5)
    # Multiples of 2**-7 in [-0.25, 0.25]: `1 + w` is exact in bfloat16, as mlx-lm stores it.
    norms = [
        (k, mx.array(rng.integers(-32, 33, v.shape) / 128, dtype = v.dtype))
        for k, v in tree_flatten(model.language_model.parameters())
        if k.endswith(".weight") and v.ndim == 1
    ]
    model.language_model.load_weights(norms, strict = False)
    quantization = {"group_size": 32, "bits": 4, "mode": "affine"}
    eight = {"group_size": 32, "bits": 8, "mode": "affine"}

    def predicate(p, m):
        if not p.startswith("language_model.") or p.endswith("mlp.gate"):
            return False
        if not hasattr(m, "to_quantized") or m.weight.shape[-1] % 32:
            return False
        if mix_down_apart and p.endswith("block_inject_weight"):
            return True
        if mix_down_apart and p.endswith("input_mix_weight_down"):
            quantization[p] = mix_down_apart
            return mix_down_apart
        if p.endswith(("input_mix_weight_down", "block_inject_weight")) or ".ngram_embedding." in p:
            quantization[p] = eight
            return eight
        return True

    nn.quantize(model, group_size = 32, bits = 4, class_predicate = predicate)
    V.save_weights(path, model)
    V.save_config(dict(config, quantization = quantization), path / "config.json")
    return quantization


def _as_mlx_lm_layout(src: Path, dst: Path):
    """What mlx-lm's qwen4_exp conversion writes for the mlx-vlm checkpoint `src`."""
    folded = (
        "q_layernorm.weight",
        "k_layernorm.weight",
        "q_norm.weight",
        "k_norm.weight",
        "hc_norm.weight",
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
    )
    weights = mx.load(str(src / "model.safetensors"))
    config = json.loads((src / "config.json").read_text())
    out = {}
    for k, v in weights.items():
        if k.startswith("language_model.") and not k.endswith(
            ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        ):
            k = k[len("language_model.") :]
            out[k] = (1.0 + v).astype(mx.bfloat16) if k.endswith(folded) else v
    quantization = {
        k[len("language_model.") :] if isinstance(v, dict) else k: v
        for k, v in config["quantization"].items()
        if ".block_inject_weight" not in k and ".ngram_embedding." not in k
    }
    for k in [k for k in out if ".block_inject_weight." in k]:
        down = k.replace("block_inject_weight", "input_mix_weight_down")
        out[down] = mx.concatenate([out[down], out.pop(k)])
    # mlx-lm drops the padding rows and keeps one table per n-gram head.
    for k in [k for k in out if k.endswith("ngram_embedding.shards.0.weight")]:
        p = k[: -len("shards.0.weight")]
        sizes = weights[f"language_model.{p[: -len('ngram_embedding.')]}ngram_heads_vocab_sizes"]
        starts = np.cumsum([0] + sizes.tolist())
        n = sum(q.startswith(p + "shards.") and q.endswith(".weight") for q in out)
        for part in ("weight", "scales", "biases"):
            table = mx.concatenate([out.pop(f"{p}shards.{i}.{part}") for i in range(n)])
            for h in range(len(starts) - 1):
                out[f"{p}{h}.{part}"] = table[int(starts[h]) : int(starts[h + 1])]
        for h in range(len(starts) - 1):
            quantization[f"{p}{h}"] = config["quantization"][f"language_model.{p}shards.0"]
    config.pop("vision_config")
    dst.mkdir()
    mx.save_safetensors(str(dst / "model.safetensors"), out)
    (dst / "config.json").write_text(json.dumps(dict(config, quantization = quantization)))


@needs_vlm
def test_mlx_vlm_loads_the_mlx_lm_checkpoint_layout(tmp_path, monkeypatch):
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.utils import load_model, save_weights

    quantization = _save_tiny_mlx_vlm(tmp_path / "vlm")
    assert any(k.endswith("block_inject_weight") for k in quantization)
    assert any(".ngram_embedding.shards." in k for k in quantization)
    _as_mlx_lm_layout(tmp_path / "vlm", tmp_path / "lm")
    ids = mx.array(np.random.default_rng(6).integers(2, 512, (2, 24)))

    def logits(model):
        out = model.language_model(ids)
        return np.array(getattr(out, "logits", out).astype(mx.float32))

    # Without n-gram tables only the merged block inject needs its source's quantization.
    assert any(
        k.endswith("block_inject_weight")
        for k in _save_tiny_mlx_vlm(tmp_path / "vlm_no_ple", ple_layer_ids = [])
    )
    _as_mlx_lm_layout(tmp_path / "vlm_no_ple", tmp_path / "lm_no_ple")
    # The model's own aliases (none in this mlx-vlm) stay ahead of the mlx-lm ones.
    monkeypatch.setattr(
        qwen4_exp.Model, "quantization_path_aliases", lambda self, p: ("own." + p,), raising = False
    )
    no_ple = load_model(tmp_path / "lm_no_ple")
    no_ple_ref = logits(load_model(tmp_path / "vlm_no_ple"))
    np.testing.assert_array_equal(logits(no_ple), no_ple_ref)
    inject = "language_model.model.layers.0.attn_hyper_connection.block_inject_weight"
    assert no_ple.quantization_path_aliases(inject) == (
        "own." + inject,
        "model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down",
    )
    save_weights(tmp_path / "saved_no_ple", no_ple)
    shutil.copy(tmp_path / "lm_no_ple" / "config.json", tmp_path / "saved_no_ple")
    np.testing.assert_array_equal(logits(load_model(tmp_path / "saved_no_ple")), no_ple_ref)
    # A native checkpoint that quantizes the block inject (default 4-bit affine) apart from its mix down keeps its
    # own format, even with mlx-lm-style unprefixed quantization keys (mlx-vlm accepts both); mxfp4 packs to the
    # same widths as the 4-bit affine block inject.
    for name, apart in (
        ("8bit", {"group_size": 32, "bits": 8, "mode": "affine"}),
        ("mxfp4", {"group_size": 32, "bits": 4, "mode": "mxfp4"}),
    ):
        native = tmp_path / f"vlm_apart_{name}"
        _save_tiny_mlx_vlm(native, mix_down_apart = apart, ple_layer_ids = [])
        config = json.loads((native / "config.json").read_text())
        config["quantization"] = {
            k.removeprefix("language_model."): v for k, v in config["quantization"].items()
        }
        (native / "config.json").write_text(json.dumps(config))
        # Loading at all is the check: aliasing to the mix down would reject the block inject's tensors.
        assert np.isfinite(logits(load_model(native))).all()
    ref = logits(load_model(tmp_path / "vlm"))
    assert np.isfinite(ref).all()
    converted = load_model(tmp_path / "lm")
    np.testing.assert_array_equal(logits(converted), ref)
    for name, src in (("bf16", "vlm"), ("bf16", "lm"), ("mixed_case", "lm")):
        shutil.copytree(tmp_path / src, tmp_path / f"{src}_{name}")
        weights = mx.load(str(tmp_path / f"{src}_{name}" / "model.safetensors"))
        config = json.loads((tmp_path / f"{src}_{name}" / "config.json").read_text())
        if name == "mixed_case":
            config["model_type"], config["text_config"]["model_type"] = (
                "Qwen4_Moe",
                "Qwen4_Moe_Text",
            )
        else:
            for key in [k for k in weights if ".ngram_embedding." in k and k.endswith(".scales")]:
                p = key[: -len(".scales")]
                spec = config["quantization"].pop(p)
                weights[f"{p}.weight"] = mx.dequantize(
                    weights[f"{p}.weight"],
                    weights.pop(key),
                    weights.pop(f"{p}.biases"),
                    group_size = spec["group_size"],
                    bits = spec["bits"],
                ).astype(mx.bfloat16)
        mx.save_safetensors(str(tmp_path / f"{src}_{name}" / "model.safetensors"), weights)
        (tmp_path / f"{src}_{name}" / "config.json").write_text(json.dumps(config))
    lm_bf16 = load_model(tmp_path / "lm_bf16")
    np.testing.assert_array_equal(logits(lm_bf16), logits(load_model(tmp_path / "vlm_bf16")))
    lm_bf16.sanitize(dict(tree_flatten(lm_bf16.parameters())))
    assert getattr(lm_bf16.config, "model_path", "unset") is not None
    np.testing.assert_array_equal(logits(load_model(tmp_path / "lm_mixed_case")), ref)
    # The base model's MTP head grafted unchanged as an extra shard.
    shutil.copytree(tmp_path / "lm", tmp_path / "lm_mtp")
    mx.save_safetensors(str(tmp_path / "lm_mtp" / "model-mtp.safetensors"), _mtp_head())
    np.testing.assert_array_equal(logits(load_model(tmp_path / "lm_mtp")), ref)
    # Replaying sanitize on the loaded model (as unsloth-zoo's exports do) leaves it intact.
    converted.sanitize(dict(tree_flatten(converted.parameters())))
    np.testing.assert_array_equal(logits(converted), ref)
    zoo_utils = (
        importlib.import_module("unsloth_zoo.mlx.utils") if _has("unsloth_zoo.mlx.utils") else None
    )
    if hasattr(zoo_utils, "_mlx_measure_norm_offsets"):
        lm = {
            k: v
            for f in sorted((tmp_path / "lm").glob("*.safetensors"))
            for k, v in mx.load(str(f)).items()
        }
        replay = lambda probe: zoo_utils._mlx_sanitize_probe(converted, probe)
        assert zoo_utils._mlx_measure_norm_offsets(replay, lm) == {}
    # A merged save writes the converted model's own tree with the checkpoint's config.
    save_weights(tmp_path / "saved", converted)
    shutil.copy(tmp_path / "lm" / "config.json", tmp_path / "saved")
    np.testing.assert_array_equal(logits(load_model(tmp_path / "saved")), ref)


@needs_vlm
def test_native_mlx_vlm_qwen4_moe_still_converts_the_mlx_lm_layout(monkeypatch):
    import sys
    import types

    from mlx_vlm.models import qwen4_exp

    if not _has("mlx_vlm.models.qwen4_moe"):
        native = types.ModuleType("mlx_vlm.models.qwen4_moe")
        native.Model = type(
            "Model", (qwen4_exp.Model,), {"sanitize": qwen4_exp.Model.sanitize.__wrapped__}
        )
        monkeypatch.setitem(sys.modules, "mlx_vlm.models.qwen4_moe", native)
    model_cls = importlib.import_module("mlx_vlm.models.qwen4_moe").Model
    text_cls = getattr(
        _has("mlx_vlm.models.qwen4_moe_text")
        and importlib.import_module("mlx_vlm.models.qwen4_moe_text"),
        "Model",
        None,
    )
    if text_cls is not None:
        unwrapped = getattr(text_cls.sanitize, "__wrapped__", text_cls.sanitize)
        monkeypatch.setattr(text_cls, "sanitize", unwrapped)
    assert Q._patch_mlx_vlm()
    assert getattr(model_cls.sanitize, "_unsloth_qwen4_moe", False)
    assert text_cls is None or getattr(text_cls.sanitize, "_unsloth_qwen4_moe", False)


@needs_vlm
def test_offload_pricing_takes_the_route_the_load_takes():
    from core.inference import mlx_memory as mm
    with mm._on_route(False):
        assert mm._builds_on_mlx_vlm(_config()) is (not _has("mlx_lm.models.qwen4_exp"))
        assert not mm._builds_on_mlx_vlm({"model_type": "llama"})
