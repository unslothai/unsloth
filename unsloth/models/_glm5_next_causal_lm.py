# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Text-only GLM-5.3-Flash. unsloth_zoo's compiler copies this class: keep it top level, using only names in HF's module."""

from torch import nn
from transformers import GenerationMixin
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextPreTrainedModel,
    Glm5NextTextConfig,
    Glm5NextTextModel,
)


class Glm5NextForCausalLM(Glm5NextPreTrainedModel, GenerationMixin):
    config_class = Glm5NextTextConfig
    # Where the compiler puts its copy of this class; loader._sync_registered_auto_classes looks there.
    _unsloth_modeling_module = "transformers.models.glm5_next.modeling_glm5_next"
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _keys_to_ignore_on_load_unexpected = [r"^model\.visual\.", r"\.shared_head\."]

    def __init__(self, config):
        super().__init__(config)
        self.model = Glm5NextTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias = False)
        self.post_init()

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
        if isinstance(logits_to_keep, int):
            hidden_states = (
                hidden_states[:, -logits_to_keep:, :] if logits_to_keep else hidden_states
            )
        else:
            hidden_states = hidden_states[:, logits_to_keep, :]
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)
        cache_field = (
            "cache"
            if "cache" in getattr(MoeCausalLMOutputWithPast, "__dataclass_fields__", {})
            else "past_key_values"
        )
        return MoeCausalLMOutputWithPast(
            loss = loss,
            logits = logits,
            hidden_states = outputs.hidden_states,
            attentions = outputs.attentions,
            **{cache_field: getattr(outputs, cache_field, None)},
        )
