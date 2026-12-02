# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""OPD scoring on the hidden-state route: the terminal gap ``logsumexp_t z_t - z_target`` from the terminal ids'
logits only, with no full-vocabulary pass for the student's gap and no per-id passes for the teacher."""

import os

import pytest
import torch

pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
from transformers import Qwen3Config, Qwen3ForCausalLM

import unsloth.models._on_policy_distillation as opd

TERMINAL = (9, 10)


def _model(attn = "sdpa"):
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
    config._attn_implementation = attn
    model = Qwen3ForCausalLM(config).eval()
    original = model.forward

    def forward(*args, **kwargs):
        # What Unsloth's forward does under UNSLOTH_RETURN_HIDDEN_STATES=1: the final hidden states as ``.logits``.
        model.forwards += 1
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return original(*args, **kwargs)
        kwargs["output_hidden_states"] = True
        out = original(*args, **kwargs)
        keep = kwargs.get("logits_to_keep", 0)
        h = out.hidden_states[-1]
        out.logits = h[:, -keep:] if keep else h
        return out

    model.forwards = 0
    model.forward = forward
    return model


def _batch(
    B = 8,
    P = 5,
    C = 7,
):
    g = torch.Generator().manual_seed(1)
    prompt_ids = torch.randint(11, 211, (B, P), generator = g)
    prompt_mask = torch.ones(B, P, dtype = torch.long)
    for b in range(B):
        prompt_mask[b, : b % 3] = 0  # left padding
    completion_ids = torch.randint(11, 211, (B, C), generator = g)
    completion_mask = torch.ones(B, C, dtype = torch.long)
    for b in range(B):
        stop = C - 1 - (b % 3)
        completion_ids[b, stop] = TERMINAL[b % 2]
        completion_mask[b, stop + 1 :] = 0
    completion_ids[1, 1] = 9  # a terminal id mid-row
    return prompt_ids, prompt_mask, completion_ids, completion_mask


def _oracle(
    model, prompt_ids, prompt_mask, completion_ids, completion_mask, temperature, terminal, gap
):
    out = torch.zeros(completion_ids.shape, dtype = torch.float64)
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"
    try:
        for b in range(completion_ids.shape[0]):
            p = prompt_ids[b][prompt_mask[b].bool()]
            c = completion_ids[b][completion_mask[b].bool()]
            with torch.no_grad():
                h = model.model(torch.cat([p, c]).unsqueeze(0)).last_hidden_state[0].double()
            logits = h @ model.lm_head.weight.double().T
            lp = torch.log_softmax(
                logits[p.numel() - 1 : p.numel() - 1 + c.numel()] / temperature, -1
            )
            for j, t in enumerate(c.tolist()):
                merged = torch.logsumexp(lp[j, list(TERMINAL)], 0)
                if terminal and t in TERMINAL:
                    out[b, j] = merged - lp[j, t] if gap else merged
                else:
                    out[b, j] = 0.0 if gap and terminal else lp[j, t]
    finally:
        os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
    return out


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for key in (
        "UNSLOTH_OPD_DECODER_ROWS",
        "UNSLOTH_OPD_TERMINAL_GATHER",
        "UNSLOTH_RETURN_HIDDEN_STATES",
    ):
        monkeypatch.delenv(key, raising = False)


def _rows_seen(monkeypatch):
    seen = []
    real = opd._hidden_state_logps

    def counting(route, hidden, targets, mask, temperature):
        seen.append(int(targets.numel()))
        return real(route, hidden, targets, mask, temperature)

    monkeypatch.setattr(opd, "_hidden_state_logps", counting)
    return seen


@pytest.mark.parametrize("temperature", (1.0, 0.7))
@pytest.mark.parametrize("gap", (False, True))
def test_terminal_set_on_hidden_route_matches_fp64_oracle(monkeypatch, temperature, gap):
    model = _model()
    batch = _batch()
    seen = _rows_seen(monkeypatch)
    before = opd.SCORING_ROUTES["hidden_states"]
    got = opd.score_completion_logps(
        model,
        *batch,
        temperature = temperature,
        terminal_ids = torch.tensor(TERMINAL),
        terminal_gap = gap,
    )
    assert opd.SCORING_ROUTES["hidden_states"] > before
    want = _oracle(model, *batch, temperature, terminal = True, gap = gap)
    torch.testing.assert_close(got.double(), want, rtol = 1e-4, atol = 1e-4)
    if gap:
        # The student's gap needs no full-vocabulary pass at all.
        assert seen == []
        stops = torch.isin(batch[2], torch.tensor(TERMINAL)) & batch[3].bool()
        assert torch.all(got[~stops] == 0) and torch.all(got[stops] > 0)
    else:
        # One full-vocabulary pass per chunk, none per terminal id.
        assert len(seen) == model.forwards


def test_terminal_gap_kill_switch_matches(monkeypatch):
    model = _model()
    batch = _batch()
    ids = torch.tensor(TERMINAL)
    for gap in (False, True):
        new = opd.score_completion_logps(model, *batch, terminal_ids = ids, terminal_gap = gap)
        monkeypatch.setenv("UNSLOTH_OPD_TERMINAL_GATHER", "0")
        old = opd.score_completion_logps(model, *batch, terminal_ids = ids, terminal_gap = gap)
        monkeypatch.delenv("UNSLOTH_OPD_TERMINAL_GATHER")
        torch.testing.assert_close(new, old, rtol = 2e-5, atol = 2e-5)


@pytest.mark.parametrize(
    "multiply,divide,softcap,temperature", [(0, 0, 0, 1.0), (0.5, 0, 30.0, 0.7), (0, 4.0, 5.0, 1.3)]
)
def test_terminal_gap_transforms_match_fp64(multiply, divide, softcap, temperature):
    g = torch.Generator().manual_seed(2)
    head = torch.nn.Linear(16, 50, bias = True)
    with torch.no_grad():
        head.weight.copy_(torch.randn(50, 16, generator = g) * 3)
        head.bias.copy_(torch.randn(50, generator = g))
    hidden = torch.randn(6, 16, generator = g)
    ids = torch.tensor([3, 7, 11])
    targets = ids[torch.tensor([0, 1, 2, 2, 0, 1])]
    got = opd._terminal_gap(
        (head, (multiply, divide, softcap), None), hidden, targets, ids, temperature
    )
    z = hidden.double() @ head.weight.double().T + head.bias.double()
    scale = (multiply or 1.0) / (divide or 1.0)
    z = z * scale
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    lp = torch.log_softmax(z / temperature, -1)
    want = torch.logsumexp(lp[:, ids], -1) - lp.gather(1, targets.unsqueeze(1)).squeeze(1)
    torch.testing.assert_close(got.double(), want, rtol = 1e-5, atol = 1e-5)
