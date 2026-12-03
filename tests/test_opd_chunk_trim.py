# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import unsloth.models._on_policy_distillation as opd

PROMPT_LENS = (6, 3, 5, 4, 6, 2)
COMPLETION_LENS = (12, 2, 3, 11, 1, 4)


def _model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size = 211,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        tie_word_embeddings = False,
    )
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).eval()
    original = model.forward

    def forward(*args, **kwargs):
        model.widths.append(int(kwargs["input_ids"].shape[1]))
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return original(*args, **kwargs)
        kwargs["output_hidden_states"] = True
        out = original(*args, **kwargs)
        keep = kwargs.get("logits_to_keep", 0)
        h = out.hidden_states[-1]
        out.logits = h[:, -keep:] if keep else h
        return out

    model.widths = []
    model.forward = forward
    return model


def _batch():
    B, P, C = len(PROMPT_LENS), max(PROMPT_LENS), max(COMPLETION_LENS)
    g = torch.Generator().manual_seed(1)
    prompt_ids = torch.randint(11, 211, (B, P), generator = g)
    completion_ids = torch.randint(11, 211, (B, C), generator = g)
    prompt_mask = torch.zeros(B, P, dtype = torch.long)
    completion_mask = torch.zeros(B, C, dtype = torch.long)
    for b in range(B):
        prompt_mask[b, P - PROMPT_LENS[b] :] = 1
        completion_mask[b, : COMPLETION_LENS[b]] = 1
    return prompt_ids * prompt_mask, prompt_mask, completion_ids * completion_mask, completion_mask


def _oracle(model, prompt_ids, prompt_mask, completion_ids, completion_mask):
    out = torch.zeros(completion_ids.shape, dtype = torch.float64)
    for b in range(completion_ids.shape[0]):
        p = prompt_ids[b][prompt_mask[b].bool()]
        c = completion_ids[b][completion_mask[b].bool()]
        with torch.no_grad():
            h = model.model(torch.cat([p, c]).unsqueeze(0)).last_hidden_state[0].double()
        lp = torch.log_softmax(h @ model.lm_head.weight.double().T, -1)
        lp = lp[p.numel() - 1 : p.numel() - 1 + c.numel()]
        out[b, : c.numel()] = lp.gather(1, c.unsqueeze(1)).squeeze(1)
    return out


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for key in ("UNSLOTH_RETURN_HIDDEN_STATES", "UNSLOTH_OPD_FUSED_SCORING"):
        monkeypatch.delenv(key, raising = False)


@pytest.mark.parametrize("fused", ("1", "0"))
@pytest.mark.parametrize("rows_per_chunk", (1, 2, 4))
def test_each_chunk_runs_only_to_its_longest_row(monkeypatch, fused, rows_per_chunk):
    monkeypatch.setenv("UNSLOTH_OPD_FUSED_SCORING", fused)
    model = _model()
    batch = _batch()
    got = opd.score_completion_logps(model, *batch, rows_per_chunk = rows_per_chunk)
    lengths = [p + c for p, c in zip(PROMPT_LENS, COMPLETION_LENS)]
    want_widths = [
        max(lengths[s : s + rows_per_chunk]) for s in range(0, len(lengths), rows_per_chunk)
    ]
    # Every chunk stops at its own longest row, not at the batch's padded width.
    assert model.widths == want_widths
    torch.testing.assert_close(got.double(), _oracle(model, *batch), rtol = 1e-5, atol = 1e-5)
    assert torch.all(got[~batch[3].bool()] == 0)
