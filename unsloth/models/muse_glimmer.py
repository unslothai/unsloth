# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Text-only Muse Glimmer: transformers ships only the image + text class, so GGUFs (text only) and
`text_only = True` loads had no class to build."""

import torch
from torch import nn

__all__ = ["muse_glimmer_causal_lm", "muse_glimmer_full_config"]

_CAUSAL_LM = None


def muse_glimmer_causal_lm():
    """`MuseGlimmerForCausalLM`, registered with AutoModelForCausalLM; raises ImportError without muse_glimmer."""
    global _CAUSAL_LM
    if _CAUSAL_LM is not None:
        return _CAUSAL_LM
    from transformers import AutoModelForCausalLM, GenerationMixin
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    MuseGlimmerForCausalLM = getattr(mg, "MuseGlimmerForCausalLM", None)
    if MuseGlimmerForCausalLM is None:

        class MuseGlimmerForCausalLM(mg.MuseGlimmerPreTrainedModel, GenerationMixin):
            config_class = mg.MuseGlimmerTextConfig
            _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
            _tp_plan = {"lm_head": "colwise_gather_output"}
            _keys_to_ignore_on_load_unexpected = [
                r"^model\.vision_tower\.",
                r"^model\.vision_adapter\.",
                r"^model\.vision_projection\.",
            ]
            accepts_loss_kwargs = False
            input_modalities = ("text",)

            def __init__(self, config):
                super().__init__(config)
                self.model = mg.MuseGlimmerTextModel(config)
                self.vocab_size = config.vocab_size
                self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias = False)
                self.post_init()

            # Same head / scale / softcap / loss lines as transformers' MuseGlimmerForConditionalGeneration: the
            # zoo's fused loss rewrite matches them. Its copy runs in transformers' module, whose names it may use.
            def forward(
                self,
                input_ids = None,
                attention_mask = None,
                position_ids = None,
                inputs_embeds = None,
                labels = None,
                use_cache = None,
                logits_to_keep = 0,
                **kwargs,
            ):
                outputs = self.model(
                    input_ids = input_ids,
                    attention_mask = attention_mask,
                    position_ids = position_ids,
                    inputs_embeds = inputs_embeds,
                    use_cache = use_cache,
                    **kwargs,
                )

                hidden_states = outputs.last_hidden_state
                if not isinstance(logits_to_keep, int):
                    hidden_states = hidden_states[:, logits_to_keep, :]
                elif logits_to_keep:
                    hidden_states = hidden_states[:, -logits_to_keep:, :]
                logits = self.lm_head(hidden_states)
                logits = logits * self.config.output_multiplier
                logits = logits / self.config.final_logit_softcapping
                logits = torch.tanh(logits)
                logits = logits * self.config.final_logit_softcapping

                loss = None
                if labels is not None:
                    loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

                # transformers 5.27 renamed the output's `past_key_values` to `cache`.
                cache = (
                    "cache"
                    if "cache" in CausalLMOutputWithPast.__dataclass_fields__
                    else "past_key_values"
                )
                return CausalLMOutputWithPast(
                    loss = loss,
                    logits = logits,
                    hidden_states = outputs.hidden_states,
                    attentions = outputs.attentions,
                    **{cache: getattr(outputs, cache, None)},
                )

        # The compiler walks the modeling module's namespace: from there this class gets the fused loss as well.
        MuseGlimmerForCausalLM.__qualname__ = "MuseGlimmerForCausalLM"
        MuseGlimmerForCausalLM.__module__ = mg.__name__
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
