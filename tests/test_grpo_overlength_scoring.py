# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO / RLOO without vLLM score prompt + completion rows that can be longer than max_seq_length.

LlamaModel_fast_forward cut those rows to max_seq_length, while the losses keep the last
logits_to_keep positions: completion tokens were scored at the wrong positions (a wrong gradient
at beta = 0, an index assert at beta > 0, a mask-shape crash in RLOO). The scoring forwards must
keep every token, and a forward outside them must still cut (SFT is unchanged).
"""

import pytest
import torch
import trl
import unsloth  # noqa: F401

from unsloth.models import llama as llama_module

MAX_SEQ_LENGTH = 4
ROW_LENGTH = MAX_SEQ_LENGTH + 2


class _Captured(Exception):
    pass


class _Scored(BaseException):
    """Raised from inside a scoring method; BaseException so no broad handler in it can swallow it."""


class _CaptureHidden(torch.nn.Module):
    def __init__(self, store):
        super().__init__()
        self.store = store

    def extend_rope_embedding(self, hidden_states, *args, **kwargs):
        self.store["hidden"] = hidden_states
        raise _Captured


def _model():
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
    )
    model = LlamaModel(config).train()
    # The label-free branch GRPO / RLOO scoring takes (LoRA keeps the embedding table frozen).
    model.embed_tokens.weight.requires_grad_(False)
    model.max_seq_length = MAX_SEQ_LENGTH
    model._has_no_labels = True
    return model


def _scored_length(model):
    """Number of positions the fast forward keeps for a row longer than max_seq_length."""
    store = {}
    model.rotary_emb = _CaptureHidden(store)
    with pytest.raises(_Captured):
        llama_module.LlamaModel_fast_forward(
            model,
            input_ids = torch.randint(1, 64, (2, ROW_LENGTH)),
            attention_mask = torch.ones(2, ROW_LENGTH, dtype = torch.long),
            use_cache = False,
        )
    return store["hidden"].shape[1]


@pytest.mark.parametrize(
    "trainer_name, method_name",
    [
        ("GRPOTrainer", "compute_loss"),
        ("GRPOTrainer", "_get_per_token_logps_and_entropies"),
        ("RLOOTrainer", "_get_per_token_logps_and_entropies"),
    ],
)
def test_scoring_forward_keeps_rows_longer_than_max_seq_length(trainer_name, method_name):
    model = _model()
    seen = []

    def score_and_stop(*args):
        # The first input or trainer attribute the scoring method reads: score a row there.
        seen.append(_scored_length(model))
        raise _Scored

    class _Probe(getattr(trl, trainer_name)):
        __getattr__ = score_and_stop

    class _Inputs(dict):
        __getitem__ = score_and_stop

    trainer = _Probe.__new__(_Probe)
    trainer.model = model
    trainer.ref_model = None

    with pytest.raises(_Scored):
        if method_name == "compute_loss":
            trainer.compute_loss(model, _Inputs())
        else:
            trainer._get_per_token_logps_and_entropies(model, None, None, 1)

    assert seen == [ROW_LENGTH]
    assert _scored_length(model) == MAX_SEQ_LENGTH
