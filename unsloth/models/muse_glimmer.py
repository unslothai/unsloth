# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Text-only Muse Glimmer: transformers ships only the image + text class, so GGUFs (text only) and
`text_only = True` loads had no class to build."""

__all__ = ["muse_glimmer_causal_lm", "muse_glimmer_full_config"]

_CAUSAL_LM = None


def muse_glimmer_causal_lm():
    """`MuseGlimmerForCausalLM`, registered with AutoModelForCausalLM; raises ImportError without muse_glimmer."""
    global _CAUSAL_LM
    if _CAUSAL_LM is not None:
        return _CAUSAL_LM
    from transformers import AutoModelForCausalLM
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    MuseGlimmerForCausalLM = getattr(mg, "MuseGlimmerForCausalLM", None)
    if MuseGlimmerForCausalLM is None:
        from ._muse_glimmer_causal_lm import MuseGlimmerForCausalLM

        # The compiler walks the modeling module's namespace: from there this class gets the fused loss as well.
        if not hasattr(mg, "CausalLMOutputWithPast"):
            mg.CausalLMOutputWithPast = CausalLMOutputWithPast
        mg.MuseGlimmerForCausalLM = MuseGlimmerForCausalLM
    AutoModelForCausalLM.register(mg.MuseGlimmerTextConfig, MuseGlimmerForCausalLM, exist_ok = True)
    mapping = AutoModelForCausalLM._model_mapping
    if mg.MuseGlimmerTextConfig not in mapping:
        # Some transformers 5.x register() skips native configs; none maps a causal LM to this one.
        mapping._extra_content[mg.MuseGlimmerTextConfig] = MuseGlimmerForCausalLM
    _CAUSAL_LM = MuseGlimmerForCausalLM
    return MuseGlimmerForCausalLM


def muse_glimmer_full_config(config):
    """The text config in the published layout, for llama.cpp's converter (it registers only that class)."""
    text = {
        k: v for k, v in dict(config).items() if k not in ("architectures", "quantization_config")
    }
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": text,
        **{k: config[k] for k in ("dtype", "torch_dtype", "transformers_version") if k in config},
    }
