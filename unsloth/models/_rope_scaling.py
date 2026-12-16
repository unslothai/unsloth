# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""RoPE scaling decisions shared by the GPU loaders and the CPU route (loaded by file there, so no torch or
GPU-stack imports here)."""

__all__ = [
    "load_rope_overrides",
]


def _get_rope_theta(config, default = 10000.0):
    """Get rope_theta from config, handling both transformers 4.x and 5.x."""
    try:
        return config.rope_theta
    except (AttributeError, KeyError):
        pass
    rp = getattr(config, "rope_parameters", None)
    if isinstance(rp, dict):
        return rp.get("rope_theta", default)
    return default


def _rope_scaling_as_dict(rope_scaling):
    """Normalize config.rope_scaling (dict or config object) to a dict; {} on failure."""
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
    """The caller's rope_scaling as a dict. On transformers v5 it carries the config's rope_theta:
    assigning rope_scaling there replaces all of rope_parameters, base included."""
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
    """RoPE scaling to extend a model past its native window. Keeps native llama3 as-is
    (linear extension is far worse for long context); everything else gets linear. Returns
    (scaling_or_None, type): None keeps llama3. The linear dict carries rope_theta so
    transformers v5 (which stores it under rope_parameters) keeps the real base, not 10000.
    Only llama3 is preserved because patch_llama_rope_scaling can only rebuild linear/llama3/
    longrope and its longrope branch needs a top-level original_max_position_embeddings.
    `native_type`: the scaling the checkpoint keeps outside its config (a Llama 3 GGUF's rope_freqs.weight, which
    transformers drops, so its config says default); it stands in for an unscaled config's type."""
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
    """RoPE configs carry rope_theta (transformers 4) or rope_parameters (5); GPT-2 / OPT / Bloom have neither."""
    if isinstance(getattr(config, "rope_parameters", None), dict):
        return True
    try:
        return getattr(config, "rope_theta", None) is not None
    except Exception:
        return False


# FastLanguageModel sends these to FastLlamaModel, the only GPU loader that extends RoPE past the window; the
# rest (FastModel) keep it, and linear scaling would break their own RoPE (longrope, mrope, per-layer-type).
_EXTENDED_ROPE_MODEL_TYPES = frozenset(("llama", "mistral", "gemma", "gemma2", "qwen2", "qwen3"))


def _fold_rope_parameters(rope_scaling, kwargs):
    """transformers v5 and TRL's model_init_kwargs spell the RoPE override `rope_parameters`.
    Read it as `rope_scaling`, else FastLanguageModel ignores it (and its auto linear scaling
    replaces a YaRN request) and FastModel passes it to the model constructor, which fails."""
    rope_parameters = kwargs.pop("rope_parameters", None)
    if rope_parameters is None:
        return rope_scaling
    if rope_scaling is not None and dict(rope_scaling) != dict(rope_parameters):
        raise ValueError(
            "Unsloth: `rope_scaling` and `rope_parameters` were both given and differ; pass one."
        )
    return rope_parameters


# Keys that describe the model's rotary layout, not the scaling: a caller's override keeps them.
_ROPE_LAYOUT_KEYS = ("rope_theta", "partial_rotary_factor", "mrope_section", "mrope_interleaved")


def _caller_rope_parameters(target, rope_scaling):
    """The caller's rope_scaling as the full RoPE config for `target` (the text config): (dict, per_layer_type).
    Keeps the checkpoint's layout keys (base, partial rotary factor, mrope sections) unless the caller sets
    them. transformers v5 keys rope_parameters by layer type on mixed-attention models (Gemma 3): there the
    result is keyed by layer type, a flat override going to full attention as transformers' Gemma 3 does."""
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
    """from_pretrained overrides the GPU loader gives a RoPE model for (rope_scaling, max_seq_length).

    A caller's rope_scaling goes through _user_rope_scaling (rope_type from a legacy "type", the config's
    rope_theta on transformers 5, YaRN's pretraining window). Without one, a max_seq_length past the
    checkpoint's window gets _extended_rope_scaling's linear factor (native llama3 is kept), and
    max_position_embeddings widens to max_seq_length, for the FastLlamaModel family only. The caller's dict
    keeps the checkpoint's rotary layout and per-layer-type keying (_caller_rope_parameters, as FastModel
    does). The automatic dict is normalized too: transformers'
    own rotary classes read rope_parameters["rope_type"], which a bare "type" does not set on v5.
    `native_type`: as in _extended_rope_scaling (a Llama 3 GGUF's scaling, kept and only widened)."""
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
