# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 MoE as an alias of qwen4_exp (already in mlx-lm and mlx-vlm), with config, checkpoint and tokenizer shims."""

from __future__ import annotations

import importlib
import importlib.machinery
import json
import os
import re
import sys
import types
from dataclasses import dataclass
from functools import wraps

__all__ = ["patch_qwen4_moe", "QWEN4_MOE_MODEL_TYPES"]

QWEN4_MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
_ATTENTION_LAYER_TYPES = ("full_attention", "indexed_attention")
_LAYER_TYPES = ("linear_attention",) + _ATTENTION_LAYER_TYPES
_TOKENIZER_COMPAT_DIR = "tokenizer-compat"
# transformers Qwen4MoeTextConfig defaults for keys mlx-lm qwen4_exp requires.
_TEXT_DEFAULTS = {
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 256,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [],
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "hc_count": 4,
}
_VISION_TYPES = ("qwen4_moe", "qwen4_moe_vision")
_LM_MODULE = "mlx_lm.models.qwen4_moe"
_EXPERT_RE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def _normalize_text_config(text_config: dict) -> dict:
    text_config = dict(text_config)
    for key, value in _TEXT_DEFAULTS.items():
        text_config.setdefault(key, value)
    text_config.setdefault("ple_embed_dim", text_config.get("hidden_size"))
    if int(text_config.get("num_experts") or 0) <= 0:
        raise ValueError("Unsloth: Qwen4 MoE needs num_experts > 0")
    if text_config.get("norm_topk_prob", True) is False:
        # qwen4_exp renormalizes the top-k router weights.
        raise ValueError("Unsloth: Qwen4 MoE with norm_topk_prob=False is not supported on MLX")
    layer_types = text_config.get("layer_types")
    if layer_types:
        unknown = sorted(set(layer_types) - set(_LAYER_TYPES))
        if unknown:
            raise ValueError(f"Unsloth: Qwen4 MoE layer types {unknown} are not supported on MLX")
        text_config["layer_types"] = [
            "full_attention" if t in _ATTENTION_LAYER_TYPES else t for t in layer_types
        ]
    return text_config


def _is_raw_flat_hf_checkpoint(weights) -> bool:
    has_flat = any(k.startswith("model.layers.") for k in weights)
    has_nested = any(k.startswith(("model.language_model.", "language_model.")) for k in weights)
    hf_only = any(
        ".mlp.experts." in k or ".ngram_embedding.shard_" in k or ".block_inject_weight." in k
        for k in weights
    )
    return has_flat and not has_nested and hf_only


def _stack_experts(weights):
    groups: dict = {}
    for key in weights:
        m = _EXPERT_RE.match(key)
        if m:
            groups.setdefault(m.group(1), {}).setdefault(m.group(3), {})[int(m.group(2))] = key
    if not groups:
        return weights
    import mlx.core as mx

    weights = dict(weights)
    for base, projs in groups.items():
        if set(projs) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"Unsloth: incomplete expert tensors under {base}")
        n = len(projs["down_proj"])
        stack = {p: mx.stack([weights.pop(projs[p][e]) for e in range(n)]) for p in projs}
        weights[base + ".gate_up_proj"] = mx.concatenate(
            [stack["gate_proj"], stack["up_proj"]], axis = 1
        )
        weights[base + ".down_proj"] = stack["down_proj"]
    return weights


def _wrap_load_config(fn):
    if getattr(fn, "_unsloth_qwen4_moe", False):
        return fn

    @wraps(fn)
    def load_config(model_path, *args, **kwargs):
        config = fn(model_path, *args, **kwargs)
        if (
            isinstance(config, dict)
            and config.get("model_type") == "qwen4_moe_text"
            and "text_config" not in config
        ):
            # mlx-lm overwrites eos_token_id from generation_config.json; the n-gram embedding wants the model's.
            try:
                with open(
                    os.path.join(os.fspath(model_path), "config.json"), encoding = "utf-8"
                ) as f:
                    raw = json.load(f)
            except Exception:  # noqa: BLE001
                raw = None
            if isinstance(raw, dict) and "eos_token_id" in raw:
                config = dict(config, text_config = dict(config, eos_token_id = raw["eos_token_id"]))
        return config

    load_config._unsloth_qwen4_moe = True
    return load_config


def _build_mlx_lm_module() -> types.ModuleType:
    from mlx_lm.models import qwen4_exp

    @dataclass
    class ModelArgs(qwen4_exp.ModelArgs):
        @classmethod
        def from_dict(cls, params):
            params = dict(params)
            text_config = params.get("text_config")
            if text_config is None:
                text_config = {k: v for k, v in params.items() if k != "text_config"}
            params["text_config"] = _normalize_text_config(text_config)
            return super().from_dict(params)

    class Model(qwen4_exp.Model):
        def sanitize(self, weights):
            weights = _stack_experts(weights)
            if _is_raw_flat_hf_checkpoint(weights):
                weights = {
                    (
                        "model.language_model." + k[len("model.") :]
                        if k.startswith("model.")
                        else k
                    ): v
                    for k, v in weights.items()
                }
            return super().sanitize(weights)

    ModelArgs.__module__ = Model.__module__ = _LM_MODULE
    module = types.ModuleType(
        _LM_MODULE, "Qwen4 MoE on mlx_lm.models.qwen4_exp (installed by Unsloth)."
    )
    # find_spec() on a sys.modules entry reads __spec__; support checks use it.
    module.__spec__ = importlib.machinery.ModuleSpec(_LM_MODULE, None)
    module.Model, module.ModelArgs = Model, ModelArgs
    module._unsloth_qwen4_moe = True
    return module


def _compat_tokenizer_path(model_path):
    try:
        path = os.fspath(model_path)
    except TypeError:
        return model_path
    compat = os.path.join(path, _TOKENIZER_COMPAT_DIR)
    if (
        os.path.isdir(path)
        and not os.path.exists(os.path.join(path, "tokenizer.json"))
        and os.path.exists(os.path.join(compat, "tokenizer.json"))
    ):
        return compat if isinstance(model_path, str) else type(model_path)(compat)
    return model_path


def _wrap_tokenizer_loader(fn):
    if getattr(fn, "_unsloth_qwen4_compat", False):
        return fn

    @wraps(fn)
    def load(model_path, *args, **kwargs):
        return fn(_compat_tokenizer_path(model_path), *args, **kwargs)

    load._unsloth_qwen4_compat = True
    return load


def _patch_mlx_lm() -> bool:
    try:
        import mlx_lm.models
        import mlx_lm.tokenizer_utils as tok_utils
        import mlx_lm.utils as lm_utils

        importlib.import_module("mlx_lm.models.qwen4_exp")
    except Exception:  # noqa: BLE001
        return False
    existing = sys.modules.get(_LM_MODULE)
    if existing is None:
        try:
            importlib.import_module("mlx_lm.models.qwen4_moe")
            return True
        except ImportError:
            existing = _build_mlx_lm_module()
            sys.modules[_LM_MODULE] = existing
            mlx_lm.models.qwen4_moe = existing
    elif not getattr(existing, "_unsloth_qwen4_moe", False):
        return True
    remap = getattr(lm_utils, "MODEL_REMAPPING", None)
    if isinstance(remap, dict):
        remap.setdefault("qwen4_moe_text", "qwen4_moe")
    if hasattr(lm_utils, "load_config"):
        lm_utils.load_config = _wrap_load_config(lm_utils.load_config)
    if hasattr(tok_utils, "load"):
        tok_utils.load = _wrap_tokenizer_loader(tok_utils.load)
    if hasattr(lm_utils, "_load_tokenizer"):
        lm_utils._load_tokenizer = _wrap_tokenizer_loader(lm_utils._load_tokenizer)
    return True


def _build_vlm_processor_class():
    from mlx_vlm.models.qwen3_vl import processing_qwen3_vl as P

    class Qwen4MoeProcessor(P.Qwen3VLProcessor):
        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
            compat = _compat_tokenizer_path(pretrained_model_name_or_path)
            if compat is pretrained_model_name_or_path:
                return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
            # The root tokenizer_config / processor_config name tiktoken remote code; tokenizer-compat is a plain one.
            from transformers import AutoTokenizer

            kwargs.pop("use_fast", None)
            kwargs["trust_remote_code"] = False
            tokenizer = AutoTokenizer.from_pretrained(compat, **kwargs)
            path = pretrained_model_name_or_path
            return cls(
                image_processor = P.Qwen3VLImageProcessor(
                    **P._qwen_vl_image_kwargs(path, default_patch_size = 16)
                ),
                tokenizer = tokenizer,
                video_processor = P.Qwen3VLVideoProcessor(
                    **P._qwen_vl_video_kwargs(path, default_patch_size = 16)
                ),
                chat_template = getattr(tokenizer, "chat_template", None),
            )

    Qwen4MoeProcessor._unsloth_qwen4_moe = True
    return Qwen4MoeProcessor


_VLM_PROCESSOR_PATCHED: set = set()


def _patch_vlm_processor() -> None:
    import transformers

    # Once per AutoProcessor class: later patches (upstream qwen4_moe) chain back to ours on failure.
    if id(transformers.AutoProcessor) in _VLM_PROCESSOR_PATCHED:
        return
    from mlx_vlm.models.base import install_auto_processor_patch

    install_auto_processor_patch(list(QWEN4_MOE_MODEL_TYPES), _build_vlm_processor_class())
    _VLM_PROCESSOR_PATCHED.add(id(transformers.AutoProcessor))


def _patch_vlm_text_config(cfg_mod) -> None:
    TextConfig = getattr(cfg_mod, "TextConfig", None)
    if TextConfig is None or getattr(TextConfig, "_unsloth_qwen4_moe", False):
        return
    original = TextConfig.__post_init__

    @wraps(original)
    def __post_init__(self, *args, **kwargs):
        # mlx-vlm <= 0.8.1 qwen4_exp rejects what transformers writes for qwen4_moe: indexed_attention, gate None.
        if getattr(self, "model_type", None) in QWEN4_MOE_MODEL_TYPES:
            if self.layer_types:
                self.layer_types = [
                    "full_attention" if t == "indexed_attention" else t for t in self.layer_types
                ]
            if getattr(self, "output_gate_type", "") is None:
                self.output_gate_type = getattr(self, "hidden_act", None) or "silu"
        return original(self, *args, **kwargs)

    TextConfig.__post_init__ = __post_init__
    TextConfig._unsloth_qwen4_moe = True


def _patch_mlx_vlm() -> bool:
    try:
        import mlx_vlm.utils as vlm_utils
        cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    except Exception:  # noqa: BLE001
        return False
    try:
        _patch_vlm_processor()
    except Exception:  # noqa: BLE001 -- the stock processor load still runs
        pass
    try:
        importlib.import_module("mlx_vlm.models.qwen4_moe")
        return True
    except ImportError:
        pass
    remap = getattr(vlm_utils, "MODEL_REMAPPING", None)
    if not isinstance(remap, dict):
        return False
    remap.setdefault("qwen4_moe", "qwen4_exp")
    _patch_vlm_text_config(cfg_mod)
    VisionConfig = getattr(cfg_mod, "VisionConfig", None)
    if VisionConfig is not None and not getattr(VisionConfig, "_unsloth_qwen4_moe", False):
        original = VisionConfig.__post_init__

        @wraps(original)
        def __post_init__(self, *args, **kwargs):
            # The Qwen3-VL tower allowlists qwen4_exp_vision; the qwen4_moe tower is the same ViT.
            if getattr(self, "model_type", None) in _VISION_TYPES:
                self.model_type = "qwen4_exp_vision"
            return original(self, *args, **kwargs)

        VisionConfig.__post_init__ = __post_init__
        VisionConfig._unsloth_qwen4_moe = True
    return True


def patch_qwen4_moe() -> dict:
    """Register Qwen4 MoE in mlx-lm and mlx-vlm; returns ``{package: registered}``. Safe to call again."""
    return {"mlx_lm": _patch_mlx_lm(), "mlx_vlm": _patch_mlx_vlm()}
