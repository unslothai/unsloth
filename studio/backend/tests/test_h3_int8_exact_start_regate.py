# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video Auto INT8 attention: a 2-step exact start (was 4), one rule on every card.

Regated against an fp32-attention reference with the bf16 kernel-swap floor as the margin on L4, A100-40 and
RTX PRO 6000: 2 exact steps stay within the floor of the 4-step start on every card, 1 step and INT8 on every step
do not. The gate is driven directly; the runtime routing runs on a tiny real H3 transformer on CPU, where the INT8
entry point is a spy (the CUDA kernel cannot run there)."""

from __future__ import annotations

import copy

import pytest
import torch

from core.inference import diffusion_int8_attention as I8
from core.inference import video_minimax_h3_attn as A

EXACT_STEPS = 2

CARDS = [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1), None]


@pytest.fixture(autouse = True)
def _no_env(monkeypatch):
    monkeypatch.delenv(A.H3_INT8_EXACT_STEPS_ENV, raising = False)
    monkeypatch.delenv(I8.INT8_ATTENTION_ENV, raising = False)


def _gate(**kw):
    base = dict(
        mode = "auto",
        attention_backend = None,
        auto_attention = True,
        speed_on = True,
        hosted_int8 = True,
        comfy_checkpoint = False,
        adapters = False,
        capability = (8, 9),
    )
    base.update(kw)
    return A.h3_int8_load_gate(**base)


def test_the_default_exact_start_is_two_steps():
    assert A.H3_INT8_EXACT_START_STEPS == EXACT_STEPS
    assert A.h3_int8_exact_steps() == EXACT_STEPS


@pytest.mark.parametrize("capability", CARDS)
def test_every_card_gets_the_same_exact_start(capability):
    gate = _gate(capability = capability)
    assert gate.auto and not gate.forced and gate.reason is None, gate
    assert gate.exact_steps == EXACT_STEPS, gate


def test_no_per_arch_exact_start_table():
    # one step count for every card: the module carries no arch-keyed step table and no Auto deny-list
    assert not A.H3_INT8_AUTO_OFF_ARCHS
    tables = [
        name
        for name, value in vars(A).items()
        if "EXACT" in name
        and isinstance(value, (dict, frozenset, set, tuple, list))
        and any(
            isinstance(k, tuple) for k in (value if not isinstance(value, dict) else value.keys())
        )
    ]
    assert tables == [], tables


@pytest.mark.parametrize("raw, want", [("4", 4), ("0", 0), ("1", 1), ("x", EXACT_STEPS)])
def test_the_env_override_still_moves_the_count(monkeypatch, raw, want):
    monkeypatch.setenv(A.H3_INT8_EXACT_STEPS_ENV, raw)
    assert _gate(capability = (8, 6)).exact_steps == want


def test_explicit_on_still_runs_int8_on_every_step():
    gate = _gate(mode = I8.resolve_policy("on").mode)
    assert (gate.forced, gate.auto, gate.exact_steps) == (True, False, 0), gate


# ── runtime: the default count on a tiny H3 transformer ──

h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    model = h3.MiniMaxH3Transformer3DModel(
        num_attention_heads = 2,
        attention_head_dim = 32,
        hidden_size = 64,
        num_layers = 2,
        num_refiner_layers = 1,
        ffn_dim = 128,
        in_channels = 4,
        audio_in_channels = 4,
        patch_size = (1, 2, 2),
        text_dim = 32,
        freq_dim = 32,
        time_embed_hidden_dim = 64,
        time_embed_dim = 32,
        rope_freq_dim = 4,
    )
    return model.eval()


def _inputs() -> dict:
    g = torch.Generator().manual_seed(1)
    n_text, n_video, n_audio = 5, 8, 3
    seq = n_text + n_video + n_audio
    text_idx = torch.arange(0, n_text)
    video_idx = torch.arange(n_text, n_text + n_video)
    audio_idx = torch.arange(n_text + n_video, seq)
    tags = torch.zeros(seq, dtype = torch.long)
    tags[text_idx] = 1
    tags[audio_idx] = 2
    return dict(
        hidden_states = torch.randn(1, n_video, 16, generator = g),
        audio_hidden_states = torch.randn(1, n_audio, 4, generator = g),
        encoder_hidden_states = torch.randn(1, n_text, 32, generator = g),
        timestep = torch.tensor([0.7, 0.2]),
        timestep_indices = torch.randint(0, 2, (seq,), generator = g),
        token_tags = tags,
        position_ids = torch.randint(0, 6, (seq, 3), generator = g),
        video_indices = video_idx,
        audio_indices = audio_idx,
        text_indices = text_idx,
        return_dict = False,
    )


def _run(model):
    with torch.no_grad():
        return model(**_inputs())


def _equal(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b))


class _Scheduler:
    _step_index = None


class _Pipe:
    def __init__(self):
        self.scheduler = _Scheduler()


def test_a_default_load_runs_two_exact_steps_then_int8(monkeypatch):
    model = _tiny_model()
    model.set_attention_backend("_native_math")
    assert A.install_strided_attention(model) == 3
    off = copy.deepcopy(model)
    for m in A._h3_attention_modules(model):
        m.processor._unsloth_int8 = True
        m.processor._unsloth_int8_min_tokens = 0
    calls = []
    native = I8.int8_attention_impl

    def spy(
        q,
        k,
        v,
        mode = 0,
        fallback = None,
    ):
        calls.append(tuple(q.shape))
        return native(q, k, v) * 1.01

    monkeypatch.setattr(I8, "int8_attention_impl", spy)
    pipe = _Pipe()
    # the step count the H3 load passes: the gate's, under Auto on any card
    steps = _gate(capability = (8, 6)).exact_steps
    assert A.install_int8_exact_start(model, pipe, steps) == 3
    ref = _run(off)
    # step index None before the first scheduler step, then the count of steps taken
    for index, int8 in ((None, False), (1, False), (2, True), (3, True), (19, True)):
        pipe.scheduler._step_index = index
        calls.clear()
        out = _run(model)
        assert bool(calls) is int8, index
        assert _equal(out, ref) is (not int8), index
    A.remove_int8_exact_start(model)


def test_the_status_reason_names_two_steps(monkeypatch):
    monkeypatch.setattr(
        I8,
        "resolved_entry",
        lambda policy, pipe: (None, "on", "unsloth_int8 (cuda) on 52 attention modules"),
    )
    monkeypatch.setattr(A, "install_int8_exact_start", lambda t, p, steps, logger = None: 52)
    modules, reason = A.finish_h3_int8_auto(
        object(),
        object(),
        _gate().exact_steps,
        modules = 52,
        policy = None,
        status_pipe = None,
    )
    assert modules == 52
    assert reason.endswith("the first 2 denoise steps on 16-bit attention"), reason
