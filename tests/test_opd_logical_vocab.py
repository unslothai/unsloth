# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""On-policy distillation with an output head padded past ``unpadded_vocab_size`` (Inkling): scores normalize over
the logical vocabulary whether the forward trims the padding columns or returns them."""

import collections
import types

import pytest
import torch

import unsloth.models._on_policy_distillation as opd

PHYSICAL, LOGICAL = 24, 19


class PaddedHeadLM(torch.nn.Module):
    def __init__(
        self,
        physical = PHYSICAL,
        logical = LOGICAL,
        trim = True,
        seed = 0,
    ):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(physical, 8)
        self.lm_head = torch.nn.Linear(8, physical, bias = False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(physical, 8, generator = g))
            self.lm_head.weight.copy_(torch.randn(physical, 8, generator = g))
            self.lm_head.weight[logical:] *= 20  # padding rows that would dominate the softmax
        self.config = types.SimpleNamespace(vocab_size = physical, unpadded_vocab_size = logical)
        self.trim, self.logical = trim, logical

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids,
        attention_mask = None,
        use_cache = None,
        logits_to_keep = 0,
    ):
        h = self.embed(input_ids).double().cumsum(dim = 1) / torch.arange(
            1, input_ids.shape[1] + 1
        ).view(1, -1, 1)
        h = h[:, -logits_to_keep:] if logits_to_keep else h
        logits = self.lm_head(h.to(self.lm_head.weight.dtype))
        return types.SimpleNamespace(logits = logits[..., : self.logical] if self.trim else logits)


def _batch():
    g = torch.Generator().manual_seed(1)
    prompt_ids = torch.randint(1, LOGICAL, (3, 5), generator = g)
    prompt_mask = torch.ones(3, 5, dtype = torch.long)
    prompt_mask[0, :3] = 0
    completion_ids = torch.randint(1, LOGICAL, (3, 4), generator = g)
    completion_mask = torch.ones(3, 4, dtype = torch.long)
    completion_mask[2, 3:] = 0
    return prompt_ids * prompt_mask, prompt_mask, completion_ids * completion_mask, completion_mask


def _oracle(
    model,
    prompt_ids,
    prompt_mask,
    completion_ids,
    completion_mask,
    terminal = None,
):
    """Row by row, no padding, float64, over the logical vocabulary only."""
    out = torch.zeros(completion_ids.shape, dtype = torch.float64)
    for b in range(completion_ids.shape[0]):
        p = prompt_ids[b][prompt_mask[b].bool()]
        c = completion_ids[b][completion_mask[b].bool()]
        h = model.embed(torch.cat([p, c])).double().cumsum(0)
        h = h / torch.arange(1, h.shape[0] + 1).view(-1, 1)
        logits = h @ model.lm_head.weight.double()[:LOGICAL].T
        lp = torch.log_softmax(logits[p.numel() - 1 : p.numel() - 1 + c.numel()], -1)
        tok = lp.gather(1, c[:, None])[:, 0]
        if terminal is not None:
            tok = torch.where(torch.isin(c, terminal), torch.logsumexp(lp[:, terminal], -1), tok)
        out[b, : c.numel()] = tok
    return out


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for key in ("UNSLOTH_RETURN_HIDDEN_STATES", "UNSLOTH_OPD_FUSED_SCORING"):
        monkeypatch.delenv(key, raising = False)


@pytest.mark.parametrize("trim", (True, False))
@pytest.mark.parametrize("terminal", (False, True))
def test_padded_head_scores_over_the_logical_vocab(trim, terminal):
    model = PaddedHeadLM(trim = trim)
    batch = _batch()
    ids = torch.tensor([int(batch[2][0, 1]), 3]) if terminal else None
    got = opd.score_completion_logps(model, *batch, terminal_ids = ids)
    want = _oracle(model, *batch, terminal = ids)
    torch.testing.assert_close(got.double(), want, atol = 1e-5, rtol = 0)


def test_padded_head_refuses_an_unexpected_width():
    model = PaddedHeadLM()
    model.logical = 15  # neither the logical nor the physical width
    with pytest.raises(RuntimeError, match = "logits over 19 tokens"):
        opd.score_completion_logps(model, *_batch())


def _trainer(student, **args):
    return types.SimpleNamespace(
        args = types.SimpleNamespace(unsloth_distillation_coef = 1.0, **args),
        model = student,
        accelerator = types.SimpleNamespace(num_processes = 1, unwrap_model = lambda m: m),
        _metrics = {"train": collections.defaultdict(list)},
    )


def test_setup_compares_logical_vocab(monkeypatch):
    monkeypatch.setattr(opd, "_require_zoo", lambda flag, option: None)
    # Same logical vocabulary, different padding: accepted (the tokenizer identity check still runs).
    seen = []
    monkeypatch.setattr(opd, "check_teacher_tokenizer", lambda *a: seen.append(a))
    teacher = PaddedHeadLM(physical = 32)
    trainer = _trainer(PaddedHeadLM())
    assert opd.grpo_setup_distillation(trainer, teacher) == 1.0
    assert trainer._unsloth_distillation_teacher is teacher and len(seen) == 1
    # Same physical width, different logical vocabulary: refused.
    with pytest.raises(ValueError, match = "vocab_size 19 but the teacher has 17"):
        opd.grpo_setup_distillation(_trainer(PaddedHeadLM()), PaddedHeadLM(logical = 17))


def test_terminal_token_in_the_padding_is_refused(monkeypatch):
    monkeypatch.setattr(opd, "_require_zoo", lambda flag, option: None)
    trainer = _trainer(PaddedHeadLM(), unsloth_distillation_terminal_tokens = [LOGICAL])
    with pytest.raises(ValueError, match = "not a token id of this model"):
        opd._resolve_terminal_ids(trainer, [LOGICAL, 2])
    assert opd._resolve_terminal_ids(trainer, [LOGICAL - 1, 2]).tolist() == [LOGICAL - 1, 2]


def test_inkling_forward_trims_and_scores():
    inkling = pytest.importorskip("transformers.models.inkling.modeling_inkling")
    from transformers.models.inkling.configuration_inkling import InklingTextConfig

    torch.manual_seed(0)
    config = InklingTextConfig(
        vocab_size = 40, unpadded_vocab_size = 33, hidden_size = 32, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, swa_num_attention_heads = 4,
        swa_num_key_value_heads = 2, swa_head_dim = 8, intermediate_size = 64, moe_intermediate_size = 16,
        n_routed_experts = 4, num_experts_per_tok = 2, n_shared_experts = 1, mlp_layer_types = ["dense", "dense"],
        rel_extent = 32, sliding_window_size = 16, pad_token_id = 0,
    )  # fmt: skip
    model = inkling.InklingForCausalLM(config).eval().double()
    prompt_ids, prompt_mask, completion_ids, completion_mask = _batch()
    got = opd.score_completion_logps(
        model, prompt_ids, prompt_mask, completion_ids, completion_mask
    )
    want = torch.zeros(completion_ids.shape, dtype = torch.float64)
    for b in range(3):
        p = prompt_ids[b][prompt_mask[b].bool()]
        c = completion_ids[b][completion_mask[b].bool()]
        with torch.no_grad():
            logits = model(torch.cat([p, c])[None]).logits[0]
        assert logits.shape[-1] == 33
        lp = torch.log_softmax(logits[p.numel() - 1 : p.numel() - 1 + c.numel()], -1)
        want[b, : c.numel()] = lp.gather(1, c[:, None])[:, 0]
    torch.testing.assert_close(got.double(), want, atol = 1e-5, rtol = 0)
