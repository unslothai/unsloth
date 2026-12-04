# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""RL / preference scorers that read ``lm_head.weight`` directly must not engage on a head padded past
``unpadded_vocab_size``.

Inkling (and Inkling 2 on transformers 5.23) keeps ``vocab_size`` head rows but slices its logits to
``unpadded_vocab_size`` in forward. A hidden-states scorer over the whole head normalizes over the padding rows
too, so its log-probs are not the model's (the released checkpoints hold zero or unit-norm padding rows).
"""

from __future__ import annotations

import types

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.models import rl as rl_module
from unsloth.models import dpo as dpo_module
from unsloth.models import rl_replacements
from unsloth.models.rl_replacements import _unsloth_gkd_dense_head, _unsloth_grpo_head_hooked

V, UNPADDED, HIDDEN = 40, 32, 16


class _Config(types.SimpleNamespace):
    def get_text_config(self):
        return self


class _PaddedLM(torch.nn.Module):
    """A causal LM head as Inkling's: ``vocab_size`` head rows, logits sliced to ``unpadded_vocab_size``."""

    def __init__(
        self,
        unpadded = UNPADDED,
        nested = False,
    ):
        super().__init__()
        text = _Config(vocab_size = V, unpadded_vocab_size = unpadded, model_type = "inkling_text")
        self.config = _Config(text_config = text, model_type = "inkling_mm_model") if nested else text
        g = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Embedding(V, HIDDEN)
        self.lm_head = torch.nn.Linear(HIDDEN, V, bias = False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn(V, HIDDEN, generator = g))
            self.lm_head.weight[UNPADDED:] = 0  # Inkling-Small's padding rows are zero

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids):
        hidden = self.embed(input_ids)
        logits = self.lm_head(hidden)
        unpadded = self.config.get_text_config().unpadded_vocab_size
        if unpadded is not None:
            logits = logits[..., :unpadded]
        return types.SimpleNamespace(logits = logits, hidden_states = (hidden,))


def test_padded_head_changes_the_log_probs():
    """The mismatch the guards avoid: zero padding rows still add exp(0) per row to the softmax normalizer."""
    model = _PaddedLM().double()
    ids = torch.arange(8).unsqueeze(0)
    out = model(ids)
    want = torch.log_softmax(out.logits, -1)
    got = torch.log_softmax(out.hidden_states[-1] @ model.lm_head.weight.t(), -1)[..., :UNPADDED]
    assert (got - want).abs().max() > 1e-3


@pytest.mark.parametrize("nested", [False, True])
def test_padded_head_is_detected(nested):
    _unsloth_head_vocab_padded = rl_replacements._unsloth_head_vocab_padded
    model = _PaddedLM(nested = nested)
    assert _unsloth_head_vocab_padded(model, model.lm_head.weight)
    for unpadded in (None, V, 0):
        plain = _PaddedLM(unpadded = unpadded, nested = nested)
        assert not _unsloth_head_vocab_padded(plain, plain.lm_head.weight)


def test_grpo_scores_real_logits_for_a_padded_head():
    assert _unsloth_grpo_head_hooked(_PaddedLM())
    assert not _unsloth_grpo_head_hooked(_PaddedLM(unpadded = None))


def test_dense_head_scorers_decline_a_padded_head():
    # GKD, RLOO / on-policy / server distillation (fused_head) and the DPO chunked pass read this gate.
    assert _unsloth_gkd_dense_head(_PaddedLM()) is None
    plain = _PaddedLM(unpadded = None)
    assert _unsloth_gkd_dense_head(plain) is plain.lm_head


def test_dpo_head_declines_a_padded_head():
    trainer = types.SimpleNamespace(accelerator = types.SimpleNamespace(unwrap_model = lambda m: m))
    assert dpo_module._output_head(trainer, _PaddedLM()) == (None, None)
    plain = _PaddedLM(unpadded = None)
    unwrapped, (weight, _) = dpo_module._output_head(trainer, plain)
    assert weight is plain.lm_head.weight


def test_hidden_states_wrapper_rejects_a_padded_head():
    """GRPO's hidden-states fallback wrapper verifies the head once per model: a padded head cannot reproduce the
    forward's logits, so the model is marked unsafe and scored from its real logits (None let it through)."""
    model = _PaddedLM()
    out = model(torch.arange(8).unsqueeze(0))
    assert (
        rl_module._grpo_hidden_states_reproduce_logits(model, out.hidden_states[-1], out.logits)
        is False
    )
    plain = _PaddedLM(unpadded = None)
    out = plain(torch.arange(8).unsqueeze(0))
    if rl_module.detect_logit_transforms is not None:
        assert (
            rl_module._grpo_hidden_states_reproduce_logits(plain, out.hidden_states[-1], out.logits)
            is True
        )


def test_transformers_inkling_head_is_detected():
    transformers = pytest.importorskip("transformers")
    InklingForCausalLM = getattr(transformers, "InklingForCausalLM", None)
    if InklingForCausalLM is None:
        pytest.skip(f"transformers {transformers.__version__} has no Inkling")
    config = transformers.AutoConfig.for_model(
        "inkling_text",
        vocab_size = V,
        unpadded_vocab_size = UNPADDED,
        hidden_size = HIDDEN,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
        intermediate_size = 32,
    )
    try:
        model = InklingForCausalLM(config)
    except Exception as error:  # a tiny config this version cannot build
        pytest.skip(f"tiny Inkling not constructible: {error}")
    assert model.get_output_embeddings().weight.shape[0] == V
    assert _unsloth_grpo_head_hooked(model)
    assert _unsloth_gkd_dense_head(model) is None


def test_transformers_inkling2_head_matches_its_logits():
    """Inkling 2 keeps the padded head on transformers 5.23 and unpads it from 5.24: the guard follows the head."""
    transformers = pytest.importorskip("transformers")
    Inkling2ForCausalLM = getattr(transformers, "Inkling2ForCausalLM", None)
    if Inkling2ForCausalLM is None:
        pytest.skip(f"transformers {transformers.__version__} has no Inkling 2")
    config = transformers.AutoConfig.for_model(
        "inkling2_text",
        vocab_size = V,
        unpadded_vocab_size = UNPADDED,
        hidden_size = HIDDEN,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
        swa_num_attention_heads = 2,
        swa_num_key_value_heads = 1,
        swa_head_dim = 8,
        moe_intermediate_size = 16,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
    )
    try:
        model = Inkling2ForCausalLM(config)
    except Exception as error:  # a tiny config this version cannot build
        pytest.skip(f"tiny Inkling 2 not constructible: {error}")
    padded = model.get_output_embeddings().weight.shape[0] > UNPADDED
    assert _unsloth_grpo_head_hooked(model) is padded
    assert (_unsloth_gkd_dense_head(model) is None) is padded


def test_generated_trainers_carry_the_padded_head_helper():
    """Generated trainers see only the sources in RL_PRE_ITEMS: each one that calls the helper must define it."""
    for trainer, items in rl_replacements.RL_PRE_ITEMS.items():
        source = "\n".join(item for item in items if isinstance(item, str))
        if "_unsloth_head_vocab_padded(" in source:
            assert "def _unsloth_head_vocab_padded(" in source, trainer
