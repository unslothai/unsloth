# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""On-policy distillation teacher scoring from hidden states (score_completion_logps): the head runs through the zoo
kernel, so the [rows, columns, vocab] logits are never formed. CPU, against float64 oracles."""

import os
import types

import pytest
import torch

pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
opd = pytest.importorskip("unsloth.models._on_policy_distillation")


class HiddenToggleLM(torch.nn.Module):
    """Honours UNSLOTH_RETURN_HIDDEN_STATES and logits_to_keep like Unsloth's fast forwards; ignores the 2D mask.
    ``scale`` / ``softcap`` are applied to the logits as the model's own forward does (Cohere / Gemma style)."""

    def __init__(
        self,
        vocab = 13,
        hidden = 6,
        seed = 0,
        scale = None,
        softcap = None,
        honour = True,
        dtype = torch.float64,
    ):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias = False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(vocab, hidden, generator = g))
            self.lm_head.weight.copy_(torch.randn(vocab, hidden, generator = g) * 2)
        self.to(dtype)
        cfg = dict(vocab_size = vocab, hidden_size = hidden, model_type = "llama")
        if scale is not None:
            cfg.update(logit_scale = scale, model_type = "cohere")
        if softcap is not None:
            cfg.update(final_logit_softcapping = softcap, model_type = "gemma2")
        self.config = types.SimpleNamespace(**cfg)
        self.scale, self.softcap, self.honour = scale, softcap, honour
        self.logit_calls = 0
        self.hidden_calls = 0

    def get_output_embeddings(self):
        return self.lm_head

    def hidden(self, input_ids):
        return self.embed(input_ids).cumsum(dim = 1) / torch.arange(1, input_ids.shape[1] + 1).view(
            1, -1, 1
        )

    def logits_from(self, h):
        z = self.lm_head(h)
        if self.scale is not None:
            z = z * self.scale
        if self.softcap is not None:
            z = self.softcap * torch.tanh(z / self.softcap)
        return z

    def forward(
        self,
        input_ids,
        attention_mask = None,
        use_cache = None,
        logits_to_keep = 0,
    ):
        h = self.hidden(input_ids)
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        if self.honour and os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
            self.hidden_calls += 1
            return types.SimpleNamespace(logits = h)
        self.logit_calls += 1
        return types.SimpleNamespace(logits = self.logits_from(h))


def _batch(seed = 0, vocab = 13):
    g = torch.Generator().manual_seed(seed)
    prompt_ids = torch.randint(1, vocab, (3, 5), generator = g)
    prompt_mask = torch.ones(3, 5, dtype = torch.long)
    prompt_mask[0, :3] = 0
    prompt_mask[1, :1] = 0
    prompt_ids = prompt_ids * prompt_mask
    completion_ids = torch.randint(1, vocab, (3, 4), generator = g)
    completion_mask = torch.ones(3, 4, dtype = torch.long)
    completion_mask[0, 2:] = 0
    completion_mask[2, 3:] = 0
    completion_ids = completion_ids * completion_mask
    return prompt_ids, prompt_mask, completion_ids, completion_mask


def _oracle(
    model,
    prompt_ids,
    prompt_mask,
    completion_ids,
    completion_mask,
    temperature = 1.0,
    terminal = None,
    gap = False,
):
    """Row by row, no padding, float64 logits with the model's own transforms."""
    out = torch.zeros(completion_ids.shape, dtype = torch.float64)
    for b in range(completion_ids.shape[0]):
        p = prompt_ids[b][prompt_mask[b].bool()]
        c = completion_ids[b][completion_mask[b].bool()]
        ids = torch.cat([p, c]).unsqueeze(0)
        with torch.no_grad():
            h = model.hidden(ids)[0].double()
            z = h @ model.lm_head.weight.double().T
            if model.scale is not None:
                z = z * model.scale
            if model.softcap is not None:
                z = model.softcap * torch.tanh(z / model.softcap)
        z = z[p.numel() - 1 : p.numel() - 1 + c.numel()] / temperature
        lp = torch.log_softmax(z, -1)
        tok = lp.gather(-1, c.unsqueeze(-1)).squeeze(-1)
        if terminal is not None:
            merged = torch.logsumexp(lp[:, terminal], -1)
            is_t = torch.isin(c, terminal)
            tok = (
                torch.where(is_t, merged - tok, torch.zeros_like(tok))
                if gap
                else torch.where(is_t, merged, tok)
            )
        out[b, : c.numel()] = tok
    return out


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES", raising = False)
    monkeypatch.delenv("UNSLOTH_OPD_FUSED_SCORING", raising = False)


def _routes():
    return dict(getattr(opd, "SCORING_ROUTES", {"hidden_states": 0, "logits": 0}))


@pytest.mark.parametrize("temperature", (1.0, 0.7))
@pytest.mark.parametrize("rows_per_chunk", (None, 1, 2))
@pytest.mark.parametrize("transform", ({}, {"scale": 0.0625}, {"softcap": 3.0}))
def test_hidden_state_route_matches_float64_oracle_without_logits(
    temperature, rows_per_chunk, transform
):
    model = HiddenToggleLM(**transform)
    batch = _batch()
    before = _routes()
    got = opd.score_completion_logps(
        model, *batch, temperature = temperature, rows_per_chunk = rows_per_chunk
    )
    want = _oracle(model, *batch, temperature = temperature)
    torch.testing.assert_close(got.double(), want, rtol = 1e-5, atol = 1e-5)
    assert torch.all(got[batch[3] == 0] == 0)
    # Engagement: every chunk went through the hidden-state route and the model never produced logits.
    assert model.logit_calls == 0 and model.hidden_calls > 0
    assert _routes()["hidden_states"] - before["hidden_states"] == model.hidden_calls
    assert os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES") is None


@pytest.mark.parametrize("gap", (False, True))
def test_hidden_state_route_terminal_set(gap):
    model = HiddenToggleLM(softcap = 4.0)
    batch = _batch(seed = 1)
    completion_ids = batch[2]
    terminal = torch.tensor([int(completion_ids[1, 1]), 5])
    got = opd.score_completion_logps(model, *batch, terminal_ids = terminal, terminal_gap = gap)
    want = _oracle(model, *batch, terminal = terminal, gap = gap)
    torch.testing.assert_close(got.double(), want, rtol = 1e-5, atol = 1e-5)
    assert model.logit_calls == 0


def test_kill_switch_and_ignored_flag_score_real_logits(monkeypatch):
    batch = _batch()
    want = _oracle(HiddenToggleLM(), *batch)
    # A forward that ignores the flag returns real logits: they are scored as before.
    ignoring = HiddenToggleLM(honour = False)
    before = _routes()
    torch.testing.assert_close(
        opd.score_completion_logps(ignoring, *batch).double(), want, rtol = 1e-6, atol = 1e-6
    )
    assert _routes()["logits"] > before["logits"] and ignoring.logit_calls > 0
    # UNSLOTH_OPD_FUSED_SCORING=0: the forward is asked for real logits, the previous behaviour.
    monkeypatch.setenv("UNSLOTH_OPD_FUSED_SCORING", "0")
    seen = []
    model = HiddenToggleLM()
    forward = model.forward

    def probe(*args, **kwargs):
        seen.append(os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES"))
        return forward(*args, **kwargs)

    model.forward = probe
    torch.testing.assert_close(
        opd.score_completion_logps(model, *batch).double(), want, rtol = 1e-6, atol = 1e-6
    )
    assert set(seen) == {"0"} and model.hidden_calls == 0


def test_hooked_head_keeps_real_logits():
    # A hooked head (its forward may rewrite the logits) is never read directly.
    model = HiddenToggleLM()
    model.lm_head.register_forward_hook(lambda m, i, o: o)
    batch = _batch()
    torch.testing.assert_close(
        opd.score_completion_logps(model, *batch).double(),
        _oracle(model, *batch),
        rtol = 1e-6,
        atol = 1e-6,
    )
    assert model.hidden_calls == 0 and model.logit_calls > 0


def test_bf16_hidden_route_error_not_above_logits_route(monkeypatch):
    # Numerics only: against float64, the kernel's float32 head is no worse than bf16 logits + float32 log_softmax.
    model = HiddenToggleLM(vocab = 257, hidden = 32, seed = 3, dtype = torch.bfloat16)
    g = torch.Generator().manual_seed(4)
    prompt_ids = torch.randint(1, 257, (4, 9), generator = g)
    prompt_mask = torch.ones_like(prompt_ids)
    completion_ids = torch.randint(1, 257, (4, 7), generator = g)
    completion_mask = torch.ones_like(completion_ids)
    batch = (prompt_ids, prompt_mask, completion_ids, completion_mask)
    want = _oracle(model, *batch)
    fused = opd.score_completion_logps(model, *batch).double()
    assert model.logit_calls == 0
    monkeypatch.setenv("UNSLOTH_OPD_FUSED_SCORING", "0")
    logits = opd.score_completion_logps(model, *batch).double()
    err_fused, err_logits = (fused - want).abs().max().item(), (logits - want).abs().max().item()
    assert err_fused <= err_logits + 1e-6, (err_fused, err_logits)


def test_natively_sharded_model_keeps_real_logits(monkeypatch):
    # Tensor / pipeline / FSDP2 / expert parallel sharding: the head is not a whole dense projection on this rank.
    monkeypatch.setattr(opd, "_native_parallel_modes", lambda model: ["tensor parallel"])
    model = HiddenToggleLM()
    batch = _batch()
    torch.testing.assert_close(
        opd.score_completion_logps(model, *batch).double(),
        _oracle(model, *batch),
        rtol = 1e-6,
        atol = 1e-6,
    )
    assert model.hidden_calls == 0 and model.logit_calls > 0
