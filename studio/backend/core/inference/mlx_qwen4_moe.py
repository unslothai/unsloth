# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 MoE (``model_type`` qwen4_moe) on the ``qwen4_exp`` model mlx-lm and mlx-vlm already implement.

transformers' qwen4_moe classes subclass qwen4_exp unchanged (same config keys and tensor names), and llama.cpp
maps Qwen4Moe* onto its qwen4exp graph, so the MLX port is a registration, not a new model:

* mlx-lm: a ``mlx_lm.models.qwen4_moe`` module subclassing qwen4_exp. It also reads a flat ``qwen4_moe_text``
  config (Qwen4MoeForCausalLM), maps the ``indexed_attention`` layer type transformers writes to the attention
  layer qwen4_exp builds, fills Qwen4MoeTextConfig's defaults for omitted keys, renames a flat HF checkpoint
  so its ``1 + w`` norms fold like the nested one, and stacks the per-expert tensors transformers saves.
  A flat config keeps its own ``eos_token_id`` for the n-gram embedding (generation_config.json only changes
  when generation stops), as transformers does.
* mlx-lm tokenizer: the HF ``tokenizer.json`` ships in ``tokenizer-compat/`` (the root holds a tiktoken
  tokenizer that needs remote code); load it from there when the root has none. ``ignore_merges`` is read from
  tokenizer.json by the tokenizers library itself.
* mlx-vlm: qwen4_moe -> qwen4_exp, and a ``qwen4_moe_vision`` vision config reads as the Qwen3-VL tower's
  ``qwen4_exp_vision``.

Idempotent; a package that is missing, has no qwen4_exp, or already ships qwen4_moe is left alone.
"""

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
    """A copy of ``text_config`` in the form mlx-lm qwen4_exp builds."""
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
    """HF tensor names of Qwen4MoeForCausalLM: ``model.layers.*`` with no ``language_model`` level."""
    has_flat = any(k.startswith("model.layers.") for k in weights)
    has_nested = any(k.startswith(("model.language_model.", "language_model.")) for k in weights)
    hf_only = any(
        ".mlp.experts." in k or ".ngram_embedding.shard_" in k or ".block_inject_weight." in k
        for k in weights
    )
    return has_flat and not has_nested and hf_only


def _stack_experts(weights):
    """transformers saves experts one by one; qwen4_exp reads the fused ``gate_up_proj`` / ``down_proj`` stacks."""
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
            except Exception:  # noqa: BLE001 -- keep mlx-lm's config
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
    except Exception:  # noqa: BLE001 -- no mlx-lm or no qwen4_exp: nothing to register onto
        return False
    existing = sys.modules.get(_LM_MODULE)
    if existing is None:
        try:
            importlib.import_module(_LM_MODULE)
            return True  # upstream ships it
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


def _patch_mlx_vlm() -> bool:
    try:
        import mlx_vlm.utils as vlm_utils
        cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    except Exception:  # noqa: BLE001 -- no mlx-vlm or no qwen4_exp
        return False
    try:
        importlib.import_module("mlx_vlm.models.qwen4_moe")
        return True  # upstream ships it
    except ImportError:
        pass
    remap = getattr(vlm_utils, "MODEL_REMAPPING", None)
    if not isinstance(remap, dict):
        return False
    remap.setdefault("qwen4_moe", "qwen4_exp")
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
    """Register Qwen4 MoE in mlx-lm and mlx-vlm; returns ``{package: registered}``.

    Every step checks its own marker, so calling this again is cheap and also repairs a module that was
    replaced (a reload, or a test double) since the last call."""
    return {"mlx_lm": _patch_mlx_lm(), "mlx_vlm": _patch_mlx_vlm()}
