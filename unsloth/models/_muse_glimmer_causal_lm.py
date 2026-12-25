# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""The text-only Muse Glimmer class. Import it through `muse_glimmer.muse_glimmer_causal_lm()`: transformers must have
muse_glimmer. The zoo's compiler copies this class into a file of its own to give it the fused loss (no full logits),
so it stays at the top level and uses only names transformers' muse_glimmer module has too."""

import torch
from torch import nn
from transformers import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerPreTrainedModel,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
)


class MuseGlimmerForCausalLM(MuseGlimmerPreTrainedModel, GenerationMixin):
    config_class = MuseGlimmerTextConfig
    # Where the compiler puts its copy of this class (loader._sync_registered_auto_classes looks there).
    _unsloth_modeling_module = "transformers.models.muse_glimmer.modeling_muse_glimmer"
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
        self.model = MuseGlimmerTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias = False)
        self.post_init()

    # Same head / scale / softcap / loss lines as transformers' MuseGlimmerForConditionalGeneration: the zoo's fused
    # loss rewrite matches them.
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
            "cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__ else "past_key_values"
        )
        return CausalLMOutputWithPast(
            loss = loss,
            logits = logits,
            hidden_states = outputs.hidden_states,
            attentions = outputs.attentions,
            **{cache: getattr(outputs, cache, None)},
        )
