# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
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


def _extended_rope_scaling(config, factor):
    """RoPE scaling to extend a model past its native window. Keeps native llama3 as-is
    (linear extension is far worse for long context); everything else gets linear. Returns
    (scaling_or_None, type): None keeps llama3. The linear dict carries rope_theta so
    transformers v5 (which stores it under rope_parameters) keeps the real base, not 10000.
    Only llama3 is preserved because patch_llama_rope_scaling can only rebuild linear/llama3/
    longrope and its longrope branch needs a top-level original_max_position_embeddings."""
    existing = _rope_scaling_as_dict(
        getattr(config, "rope_scaling", None) or getattr(config, "rope_parameters", None) or {}
    )
    existing_type = existing.get("rope_type") or existing.get("type")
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


def _per_layer_type_rope(config):
    """transformers 5 keys rope_parameters by layer type for Gemma 3 style models; a flat rope_scaling would drop that."""
    rp = getattr(config, "rope_parameters", None)
    return isinstance(rp, dict) and any(isinstance(v, dict) for v in rp.values())


def load_rope_overrides(config, rope_scaling, max_seq_length):
    """from_pretrained overrides the GPU loader gives a RoPE model for (rope_scaling, max_seq_length).

    A caller's rope_scaling goes through _user_rope_scaling (rope_type from a legacy "type", the config's
    rope_theta on transformers 5, YaRN's pretraining window). Without one, a max_seq_length past the
    checkpoint's window gets _extended_rope_scaling's linear factor (native llama3 is kept), and
    max_position_embeddings widens to max_seq_length, for the FastLlamaModel family only. Per-layer-type
    configs keep the caller's rope_scaling unchanged. The automatic dict is normalized too: transformers'
    own rotary classes read rope_parameters["rope_type"], which a bare "type" does not set on v5."""
    overrides = {}
    if rope_scaling is not None and not _per_layer_type_rope(config):
        overrides["rope_scaling"] = _user_rope_scaling(config, rope_scaling)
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
        scaling, _ = _extended_rope_scaling(config, max_seq_length / native)
        if scaling is not None:
            overrides["rope_scaling"] = _user_rope_scaling(config, scaling)
    overrides["max_position_embeddings"] = max_seq_length
    return overrides
