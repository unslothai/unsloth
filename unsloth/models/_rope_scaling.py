# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Loaded by file on the CPU route, so no torch or GPU-stack imports here."""

__all__ = [
    "load_rope_overrides",
]


def _get_rope_theta(config, default = 10000.0):
    try:
        return config.rope_theta
    except (AttributeError, KeyError):
        pass
    rp = getattr(config, "rope_parameters", None)
    if isinstance(rp, dict):
        return rp.get("rope_theta", default)
    return default


def _rope_scaling_as_dict(rope_scaling):
    if isinstance(rope_scaling, dict):
        return rope_scaling
    for converter in ("to_dict", "dict"):
        fn = getattr(rope_scaling, converter, None)
        if callable(fn):
            try:
                d = fn()
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
    try:
        return {k: v for k, v in vars(rope_scaling).items() if not k.startswith("_")}
    except TypeError:
        return {}


def _user_rope_scaling(config, rope_scaling):
    """On transformers v5 assigning rope_scaling replaces all of rope_parameters, so rope_theta is carried."""
    scaling = dict(_rope_scaling_as_dict(rope_scaling))
    if "rope_type" not in scaling and "type" in scaling:
        scaling["rope_type"] = scaling["type"]
    # Pin YaRN's pretraining window to the checkpoint's, before max_position_embeddings is widened.
    if scaling.get("rope_type") == "yarn" and "original_max_position_embeddings" not in scaling:
        existing = _rope_scaling_as_dict(
            getattr(config, "rope_scaling", None) or getattr(config, "rope_parameters", None) or {}
        )
        scaling["original_max_position_embeddings"] = (
            existing.get("original_max_position_embeddings") or config.max_position_embeddings
        )
    if isinstance(getattr(config, "rope_parameters", None), dict) and "rope_theta" not in scaling:
        scaling["rope_theta"] = _get_rope_theta(config)
    return scaling


def _extended_rope_scaling(
    config,
    factor,
    native_type = None,
):
    """None keeps native llama3; `native_type` is the scaling a GGUF checkpoint keeps outside its config."""
    existing = _rope_scaling_as_dict(
        getattr(config, "rope_scaling", None) or getattr(config, "rope_parameters", None) or {}
    )
    existing_type = existing.get("rope_type") or existing.get("type")
    if native_type is not None and existing_type in (None, "default"):
        existing_type = native_type
    if existing_type == "llama3":
        return None, existing_type
    if existing_type == "linear":
        native = float(existing.get("factor") or 1.0)
        window = config.max_position_embeddings
        trained = max(window, getattr(config, "max_sequence_length", None) or 0)
        # LongLoRA / lmsys keep the unscaled window; deepseek-coder's is already scaled.
        if window / native < 2048:
            trained = max(trained, window * native)
        factor = max(native, native * factor * window / trained)
    return {
        "type": "linear",
        "factor": factor,
        "rope_theta": _get_rope_theta(config),
    }, existing_type


def _uses_rope(config):
    """transformers 4 has rope_theta, 5 has rope_parameters; GPT-2 / OPT / Bloom have neither."""
    if isinstance(getattr(config, "rope_parameters", None), dict):
        return True
    try:
        return getattr(config, "rope_theta", None) is not None
    except Exception:
        return False


# FastLlamaModel's types; linear scaling would break the RoPE of the rest (longrope, mrope, per-layer-type).
_EXTENDED_ROPE_MODEL_TYPES = frozenset(("llama", "mistral", "gemma", "gemma2", "qwen2", "qwen3"))


def _fold_rope_parameters(rope_scaling, kwargs):
    rope_parameters = kwargs.pop("rope_parameters", None)
    if rope_parameters is None:
        return rope_scaling
    if rope_scaling is not None and dict(rope_scaling) != dict(rope_parameters):
        raise ValueError(
            "Unsloth: `rope_scaling` and `rope_parameters` were both given and differ; pass one."
        )
    return rope_parameters


# Keys that describe the rotary layout, not the scaling: a caller's override keeps them.
_ROPE_LAYOUT_KEYS = ("rope_theta", "partial_rotary_factor", "mrope_section", "mrope_interleaved")


def _caller_rope_parameters(target, rope_scaling):
    """Returns (dict, per_layer_type); a flat override on a per-layer-type model goes to full attention."""
    scaling = dict(_rope_scaling_as_dict(rope_scaling))
    nested = bool(scaling) and all(isinstance(v, dict) for v in scaling.values())
    current = getattr(target, "rope_parameters", None)
    per_layer_type = (
        isinstance(current, dict)
        and current
        and "rope_type" not in current
        and all(isinstance(v, dict) for v in current.values())
    )
    if per_layer_type:
        if not nested and "full_attention" in current:
            scaling = {"full_attention": scaling}
        elif not nested or not set(scaling) <= set(current):
            raise ValueError(
                "Unsloth: this model keeps one RoPE setting per layer type "
                f"({sorted(current)}); pass rope_scaling as a dict keyed by those layer types."
            )
        # Map legacy "type": this branch bypasses transformers' normalisation; Gemma 3 reads "rope_type".
        scaling = {
            k: (
                {"rope_type": v["type"], **v}
                if isinstance(v, dict) and "rope_type" not in v and "type" in v
                else v
            )
            for k, v in scaling.items()
        }
        # Gemma 3's rotary init indexes rope_parameters[layer_type]["rope_theta"]: keep each base.
        return {
            k: (
                {**{key: v[key] for key in _ROPE_LAYOUT_KEYS if key in v}, **scaling[k]}
                if k in scaling
                else dict(v)
            )
            for k, v in current.items()
        }, True
    if nested:
        raise ValueError(
            "Unsloth: rope_scaling keyed by layer type was given, but this model has one RoPE "
            "setting for every layer; pass a single dict such as {'rope_type': 'yarn', 'factor': 4.0}."
        )
    existing = _rope_scaling_as_dict(
        getattr(target, "rope_parameters", None) or getattr(target, "rope_scaling", None) or {}
    )
    layout = {key: existing[key] for key in _ROPE_LAYOUT_KEYS if key in existing}
    return {**layout, **_user_rope_scaling(target, scaling)}, False


def load_rope_overrides(
    config,
    rope_scaling,
    max_seq_length,
    native_type = None,
):
    """transformers v5 reads rope_type, which a bare "type" does not set."""
    overrides = {}
    if rope_scaling is not None:
        overrides["rope_scaling"] = _caller_rope_parameters(config, rope_scaling)[0]
    native = getattr(config, "max_position_embeddings", None)
    if (
        getattr(config, "model_type", None) not in _EXTENDED_ROPE_MODEL_TYPES
        or not _uses_rope(config)
        or not isinstance(native, int)
        or isinstance(native, bool)
        or native <= 0
        or not isinstance(max_seq_length, int)
        or max_seq_length <= native
    ):
        return overrides
    if rope_scaling is None:
        scaling, _ = _extended_rope_scaling(config, max_seq_length / native, native_type)
        if scaling is not None:
            overrides["rope_scaling"] = _user_rope_scaling(config, scaling)
    overrides["max_position_embeddings"] = max_seq_length
    return overrides
