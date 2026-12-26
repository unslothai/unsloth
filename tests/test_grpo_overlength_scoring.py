# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO / RLOO without vLLM score prompt + completion rows that can be longer than max_seq_length.

LlamaModel_fast_forward cut those rows to max_seq_length, while the losses keep the last
logits_to_keep positions: completion tokens were scored at the wrong positions (a wrong gradient
at beta = 0, an index assert at beta > 0, a mask-shape crash in RLOO). The scoring forwards must
keep every token, and a forward outside them must still cut (SFT is unchanged).
"""

from types import SimpleNamespace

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
        ("OnlineDPOTrainer", "_forward"),
    ],
)
def test_scoring_forward_keeps_rows_longer_than_max_seq_length(trainer_name, method_name):
    model = _model()
    seen = []

    def score_and_stop(*args):
        # The first input or trainer attribute the scoring method reads: score a row there.
        seen.append(_scored_length(model))
        raise _Scored

    if trainer_name == "OnlineDPOTrainer":
        from trl.experimental.online_dpo import OnlineDPOTrainer as trainer_class
    else:
        trainer_class = getattr(trl, trainer_name)

    class _Probe(trainer_class):
        __getattr__ = score_and_stop

    class _Inputs(dict):
        __getitem__ = score_and_stop

    trainer = _Probe.__new__(_Probe)
    trainer.model = model
    trainer.ref_model = None

    with pytest.raises(_Scored):
        if method_name == "compute_loss":
            trainer.compute_loss(model, _Inputs())
        elif method_name == "_forward":
            ids = torch.ones(2, 1, dtype = torch.long)
            trainer._forward(model, ids, ids, ids, ids)
        else:
            trainer._get_per_token_logps_and_entropies(model, None, None, 1)

    assert seen == [ROW_LENGTH]
    assert _scored_length(model) == MAX_SEQ_LENGTH


class _CaptureLayer(torch.nn.Module):
    def __init__(self, seen, n_layers):
        super().__init__()
        self.seen = seen
        self.n_layers = n_layers
        # Skips the shared rotary build: these layers never read position embeddings.
        self.self_attn = SimpleNamespace(rotary_emb = None)

    def forward(
        self,
        hidden_states,
        causal_mask = None,
        **kwargs,
    ):
        self.seen.append(causal_mask)
        if len(self.seen) == self.n_layers:
            raise _Captured
        return (hidden_states,)


def _applied_mask(mask, length):
    # What kernels/flex_attention.py _compiled_slow_attention_softcapping adds to the scores.
    if mask.dim() == 2:
        return mask[:length, :length]
    return mask[..., :length, :length]


def test_gemma2_masks_cover_rows_longer_than_max_seq_length():
    from transformers import Gemma2Config, Gemma2Model
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter

    from unsloth.utils.packing import allow_overlength

    window = 3
    config = Gemma2Config(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 8,
        sliding_window = window,
    )
    model = Gemma2Model(config).train()
    del model.rotary_emb
    seen = []
    model.layers = torch.nn.ModuleList([_CaptureLayer(seen, 2), _CaptureLayer(seen, 2)])
    model.max_seq_length = MAX_SEQ_LENGTH
    # Equal-length rows: no padding, the case that shares the static masks.
    attention_mask = torch.ones(2, ROW_LENGTH, dtype = torch.long)
    with allow_overlength(model), pytest.raises(_Captured):
        llama_module.LlamaModel_fast_forward(
            model,
            input_ids = torch.randint(1, 64, (2, ROW_LENGTH)),
            attention_mask = attention_mask,
            use_cache = False,
        )

    references = [
        llama_module.Gemma2AttentionMaskConverter(is_causal = True, sliding_window = window),
        AttentionMaskConverter(is_causal = True),
    ]
    for mask, converter in zip(seen, references):
        expected = converter.to_4d(attention_mask, ROW_LENGTH, torch.float32, ROW_LENGTH)
        applied = _applied_mask(mask, ROW_LENGTH)
        assert applied.shape[-2:] == (ROW_LENGTH, ROW_LENGTH)
        assert torch.equal(applied.expand_as(expected), expected)
