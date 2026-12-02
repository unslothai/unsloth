# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""GRPO on-policy distillation: tool output tokens (tool_mask == 0) stay in the teacher's context but are not
scored by its head, since their advantage is masked to 0 anyway. Advantages on every other token are unchanged."""

import os
import types

import pytest
import torch

pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
from transformers import Qwen3Config, Qwen3ForCausalLM

import unsloth.models._on_policy_distillation as opd


def _teacher():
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
        # Unsloth's forward under UNSLOTH_RETURN_HIDDEN_STATES=1: final hidden states as ``.logits``.
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return original(*args, **kwargs)
        kwargs["output_hidden_states"] = True
        out = original(*args, **kwargs)
        keep = kwargs.get("logits_to_keep", 0)
        h = out.hidden_states[-1]
        out.logits = h[:, -keep:] if keep else h
        return out

    model.forward = forward
    return model


def _output():
    g = torch.Generator().manual_seed(1)
    B, P, C = 4, 5, 9
    prompt_ids = torch.randint(0, 211, (B, P), generator = g)
    prompt_mask = torch.ones(B, P, dtype = torch.long)
    prompt_mask[1, :2] = 0
    completion_ids = torch.randint(0, 211, (B, C), generator = g)
    completion_mask = torch.ones(B, C, dtype = torch.long)
    completion_mask[2, 7:] = 0
    tool_mask = torch.ones(B, C, dtype = torch.long)
    tool_mask[0, 3:6] = 0  # a tool result in the middle of row 0
    tool_mask[2, 2:4] = 0
    return dict(
        prompt_ids = prompt_ids,
        prompt_mask = prompt_mask,
        completion_ids = completion_ids,
        completion_mask = completion_mask,
        tool_mask = tool_mask,
        sampling_per_token_logps = -torch.rand(B, C, generator = g),
        advantages = torch.zeros(B),
    )


def _trainer(teacher):
    student = torch.nn.Linear(1, 1)
    return types.SimpleNamespace(
        _unsloth_distillation_coef = 0.5,
        _unsloth_distillation_teacher = teacher,
        accelerator = types.SimpleNamespace(unwrap_model = lambda m: m, num_processes = 1),
        model = student,
        args = types.SimpleNamespace(temperature = 1.0),
        _metrics = {},
    )


def _run(monkeypatch, teacher, output):
    route = opd._hidden_state_route(teacher)
    assert route is not None, "the fused hidden-state route must be taken"
    head, transforms, kernel = route
    scored = []

    def counting(
        *args,
        mask = None,
        **kwargs,
    ):
        scored.append(int(mask.sum()))
        return kernel(*args, mask = mask, **kwargs)

    monkeypatch.setattr(opd, "_hidden_state_route", lambda model: (head, transforms, counting))
    out = opd.grpo_add_distillation_advantages(_trainer(teacher), output)
    return out["unsloth_distillation_advantages"], sum(scored)


def test_tool_tokens_skip_the_teacher_head(monkeypatch):
    teacher = _teacher()
    output = _output()
    tool_mask = output["tool_mask"]
    with_tools, rows_with_tools = _run(monkeypatch, teacher, dict(output))
    plain = dict(output)
    plain.pop("tool_mask")
    without, rows_without = _run(monkeypatch, teacher, plain)

    mask = output["completion_mask"] * tool_mask
    # Same advantages wherever one is kept: the tool tokens are still in every later token's context.
    torch.testing.assert_close(with_tools, without * mask, rtol = 0, atol = 0)
    assert bool((with_tools[mask == 0] == 0).all())
    assert bool((without[(output["completion_mask"] == 1) & (tool_mask == 0)] != 0).any())
    # The teacher's head scores only the kept tokens.
    assert rows_without == int(output["completion_mask"].sum())
    assert rows_with_tools == int(mask.sum())
    assert rows_with_tools < rows_without


def test_score_mask_keeps_context(monkeypatch):
    teacher = _teacher()
    o = _output()
    args = (o["prompt_ids"], o["prompt_mask"], o["completion_ids"], o["completion_mask"])
    full = opd.score_completion_logps(teacher, *args)
    mask = o["completion_mask"] * o["tool_mask"]
    part = opd.score_completion_logps(teacher, *args, score_mask = mask)
    torch.testing.assert_close(part, full * mask, rtol = 0, atol = 0)
