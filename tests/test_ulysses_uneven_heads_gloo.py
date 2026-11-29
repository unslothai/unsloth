# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses with heads that do not split over cp (Phi-4's 40 / 10 at cp 4, any model at cp 3): zero heads are
appended so the all-to-all stays even, and the result matches one process. CPU gloo ranks."""

import importlib

import pytest
import torch
import torch.distributed as dist

from tests import test_ulysses as base

U = base.U


def _attention_worker(rank, world, cases):
    for n_heads, n_kv, raw_len, lengths, pads in cases:
        before = U.PADDED_HEAD_CALLS[0]
        base._attention_worker(rank, world, n_heads, n_kv, raw_len, lengths, torch.float64)
        engaged = U.PADDED_HEAD_CALLS[0] - before
        assert engaged == (1 if pads else 0), (n_heads, n_kv, world, engaged)


def _spawn(fn, world, *args):
    import torch.multiprocessing as mp

    # Fork: the ranks need no fresh interpreter (the module under test imports torch only).
    base._spawn(
        fn, world, *args, start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    )


_CASES = {
    # (heads, kv heads, unpadded length, packed document lengths, pads)
    4: [
        (40, 10, 4 * 4 + 3, None, True),  # Phi-4: 10 groups padded to 12
        (40, 10, 6 * 4 + 1, [5, 9, 11], True),  # Phi-4, packed documents
        (14, 2, 4 * 4 + 1, None, True),  # Qwen2.5-0.5B: 7 heads per kv head padded to 8
        (32, 8, 4 * 4 + 3, None, False),  # even: the old path, nothing padded
    ],
    3: [
        (16, 4, 3 * 4 + 2, None, True),  # 4 kv heads padded to 6
        (32, 8, 3 * 4 + 1, [4, 6, 3], True),  # 8 kv heads padded to 9, packed
        (6, 3, 3 * 4, None, False),  # even
    ],
}


@pytest.mark.parametrize("world", [4, 3])
def test_padded_heads_match_one_process(world):
    _spawn(_attention_worker, world, _CASES[world])


def test_padded_head_plan():
    plan = U.ulysses_padded_head_plan
    # Even shapes keep today's plan, unpadded.
    assert plan(32, 8, 4) == (U.ulysses_head_plan(32, 8, 4), 8, 4)
    assert plan(8, 1, 8) == (U.ulysses_head_plan(8, 1, 8), 1, 8)
    # (heads, kv, cp) -> (padded heads, padded kv heads, padded group size)
    for shape, want in {
        (40, 10, 4): (48, 12, 4),  # Phi-4
        (40, 10, 8): (64, 16, 4),
        (14, 2, 4): (16, 2, 8),  # Qwen2.5-0.5B
        (28, 4, 8): (32, 4, 8),  # Qwen2.5-7B
        (4, 1, 8): (8, 1, 8),  # gemma-3-1b
        (32, 8, 3): (36, 9, 4),
        (32, 8, 6): (48, 12, 4),
    }.items():
        p = plan(*shape)
        assert (p.n_heads, p.n_kv_heads, p.n_groups) == want, shape
        assert p.plan.local_heads * shape[2] == p.n_heads
    with pytest.raises(ValueError, match = "multiple of key/value"):
        plan(8, 3, 2)
    # The direct callers (hybrid, Inkling, DeepSeek Ulysses) still get today's refusal.
    with pytest.raises(ValueError, match = "divide one another"):
        U.ulysses_head_plan(40, 10, 4)


# Unsloth's own fast attention forward (Mistral's, the same Ulysses call as Llama's) at Phi-4's head shape.
SEQ = 12
HIDDEN = 32


def _phi4_like_attention():
    from transformers import MistralConfig

    fast = importlib.import_module("tests.test_cp_unsloth_attention_gloo")
    modeling = importlib.import_module("transformers.models.mistral.modeling_mistral")
    forward = importlib.import_module("unsloth.models.mistral").MistralAttention_fast_forward
    config = MistralConfig(
        hidden_size = HIDDEN,
        intermediate_size = 64,
        head_dim = 4,
        num_attention_heads = 40,
        num_key_value_heads = 10,
        num_hidden_layers = 1,
        vocab_size = 96,
        attention_dropout = 0.0,
        sliding_window = None,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    attn = modeling.MistralAttention(config, 0).float().train()
    attn.__class__ = fast._fast_class(modeling.MistralAttention, forward)
    attn.rotary_emb = fast._Rotary(4, 10000.0)
    return fast, attn


def _fast_worker(rank, world, packed):
    fast, attn = _phi4_like_attention()
    fast._install_family_kernels("mistral")
    from unsloth import context_parallel as cp

    generic = fast.generic
    model = fast._wrap(attn)
    cp._check_cp_model(model, world, "ulysses")
    bsz = 1 if packed else 2
    x = torch.randn(bsz, SEQ, HIDDEN, generator = torch.Generator().manual_seed(1))
    weight = torch.randn(bsz, SEQ, HIDDEN, generator = torch.Generator().manual_seed(2))
    lengths = [5, 4, 3] if packed else None
    pieces, start = [], 0
    for n in lengths or [SEQ]:
        pieces.append((start, start + n))
        start += n
    full = torch.zeros(bsz, SEQ, HIDDEN)
    x_ref = x.clone().requires_grad_(True)
    for a, b in pieces:
        out, _, _ = attn(
            hidden_states = x_ref[:, a:b], position_ids = torch.arange(b - a).expand(bsz, -1)
        )
        full[:, a:b] = out.detach()
        (out * weight[:, a:b]).sum().backward()
    reference = {n: p.grad.clone() for n, p in attn.named_parameters()}
    x_grad = x_ref.grad.clone()
    attn.zero_grad(set_to_none = True)

    manager = generic._manager(world, rank)
    manager.attach_attention_hooks(model)
    inputs = {"input_ids": torch.zeros(bsz, SEQ, dtype = torch.long)}
    positions = torch.arange(SEQ).expand(bsz, -1)
    if packed:
        inputs["packed_seq_lengths"] = torch.tensor(lengths, dtype = torch.int32)
        positions = cp._document_positions(lengths, SEQ, x.device)
    inputs["position_ids"] = positions.clone()
    local = SEQ // world
    sl = slice(rank * local, (rank + 1) * local)
    x_cp = x[:, sl].clone().requires_grad_(True)
    ulysses = importlib.import_module("unsloth.utils.ulysses")
    before = ulysses.PADDED_HEAD_CALLS[0]
    with manager.apply(inputs):
        kwargs = {"packed_seq_lengths": inputs["packed_seq_lengths"]} if packed else {}
        out, _, _ = attn(hidden_states = x_cp, position_ids = inputs["position_ids"], **kwargs)
        (out * weight[:, sl]).sum().backward()
    assert ulysses.PADDED_HEAD_CALLS[0] - before == 1
    torch.testing.assert_close(out.detach(), full[:, sl], rtol = 1e-5, atol = 1e-6)
    gathered = [torch.zeros_like(x_cp.grad) for _ in range(world)]
    dist.all_gather(gathered, x_cp.grad)
    torch.testing.assert_close(torch.cat(gathered, dim = 1), x_grad, rtol = 1e-4, atol = 1e-6)
    for name, param in attn.named_parameters():
        grad = param.grad.clone()
        dist.all_reduce(grad)
        torch.testing.assert_close(grad, reference[name], rtol = 1e-4, atol = 1e-6, msg = name)


@pytest.mark.parametrize("world, packed", [(4, False), (4, True), (3, False)])
def test_unsloth_fast_attention_phi4_heads_match_one_process(world, packed):
    pytest.importorskip("transformers.models.mistral")
    fast = importlib.import_module("tests.test_cp_unsloth_attention_gloo")
    fast.generic._spawn(_fast_worker, world, packed)


def test_check_and_auto_accept_padded_heads_for_unsloth_attention(monkeypatch):
    pytest.importorskip("transformers.models.mistral")
    from unsloth import context_parallel as cp

    fast, attn = _phi4_like_attention()
    model = fast._wrap(attn)
    cp._check_cp_model(model, 4, "ulysses")  # refused before: 10 kv heads and cp 4
    assert cp.resolve_cp_backend("auto", 4, model, rl = True) == "ulysses"
    # auto keeps ring (no padding FLOPs), whatever this rank's GPU: ranks on mixed GPUs pick the same backend.
    monkeypatch.setattr(cp.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cp.torch.cuda, "get_device_capability", lambda *a: (7, 5))
    assert cp.resolve_cp_backend("auto", 4, model) == "ring"
    monkeypatch.setattr(cp.torch.cuda, "get_device_capability", lambda *a: (9, 0))
    assert cp.resolve_cp_backend("auto", 4, model) == "ring"
    # Hugging Face's own attention forward (the generic Ulysses path) still needs heads that split.
    from transformers.models.mistral.modeling_mistral import MistralAttention

    generic_model = fast._wrap(MistralAttention(attn.config, 0))
    assert not cp._pads_ulysses_heads(generic_model)
    assert cp.resolve_cp_backend("auto", 4, generic_model) == "ring"
