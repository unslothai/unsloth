# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A packed (padding-free) row padded to pad_to_multiple_of has no attention_mask, so its filler tail must not
enter the MoE load-balancing loss: the loss and router gradients equal an unpacked batch's over the same
documents. Without a tail nothing changes."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.context_parallel import _forward_globals
from unsloth.models import moe_router_aux

transformers = pytest.importorskip("transformers")
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

_LENS = (5, 9, 7)
_TAIL = 11
_E, _K = 8, 2


def _install(model):
    install = getattr(moe_router_aux, "install_packed_router_aux_mask", None)
    return False if install is None else install(model)


def _model(seed = 1):
    config = Qwen3MoeConfig(
        vocab_size = 97,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = _E,
        num_experts_per_tok = _K,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        output_router_logits = True,
        router_aux_loss_coef = 0.01,
        max_position_embeddings = 128,
        pad_token_id = 0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(seed)
    return Qwen3MoeForCausalLM(config).eval()


@pytest.fixture
def restore_globals():
    scope = _forward_globals(_model())
    saved = scope["load_balancing_loss_func"]
    yield
    scope["load_balancing_loss_func"] = saved
    state = getattr(moe_router_aux, "_PACKED_ROWS", None)
    if state is not None:
        state.value = None


def _packed(tail):
    g = torch.Generator().manual_seed(0)
    ids = torch.cat([torch.randint(1, 97, (n,), generator = g) for n in _LENS])
    pos = torch.cat([torch.arange(n) for n in _LENS])
    if tail:
        ids = torch.cat([ids, torch.zeros(tail, dtype = torch.long)])
        pos = torch.cat([pos, torch.zeros(tail, dtype = torch.long)])
    return dict(
        input_ids = ids[None],
        position_ids = pos[None],
        packed_seq_lengths = torch.tensor(_LENS, dtype = torch.int32),
    )


def _gate_grads(model):
    return [p.grad.clone() for n, p in model.named_parameters() if n.endswith("mlp.gate.weight")]


def _run(model, batch):
    model.zero_grad()
    out = model(**batch, output_router_logits = True)
    out.aux_loss.backward()
    return out, _gate_grads(model)


def _reference(model, batch):
    """Unpacked semantics: the same router logits, real rows only, through transformers' own loss."""
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    real = sum(_LENS)
    model.zero_grad()
    out = model(**batch, output_router_logits = True)
    rows = tuple(r[:real] for r in out.router_logits)
    fn = modeling_qwen3_moe.load_balancing_loss_func
    fn = getattr(fn, "_unsloth_packed_mask_original", fn)
    aux = fn(rows, _E, _K, None)
    aux.backward()
    return aux, _gate_grads(model)


def test_packed_tail_aux_and_router_grads_match_unpacked(restore_globals):
    model = _model()
    _install(model)  # main has no installer: the comparison below shows the tail leaking in
    batch = _packed(_TAIL)
    out, grads = _run(model, batch)
    ref, ref_grads = _reference(model, batch)
    assert torch.allclose(out.aux_loss, ref, rtol = 1e-6, atol = 1e-7), (
        out.aux_loss.item(),
        ref.item(),
    )
    for a, b in zip(grads, ref_grads):
        assert torch.allclose(a, b, rtol = 1e-5, atol = 1e-8)


def test_padded_unpacked_batch_equals_packed_tail(restore_globals):
    """Same documents as a right-padded batch with an attention mask (eager attention: same router inputs
    only when every row sees its own document, so compare the loss over the packed row's router logits)."""
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    model = _model()
    _install(model)
    batch = _packed(_TAIL)
    out = model(**batch, output_router_logits = True)
    real = sum(_LENS)
    width = max(_LENS)
    padded, mask = [], torch.zeros(len(_LENS), width, dtype = torch.long)
    for i, n in enumerate(_LENS):
        mask[i, :n] = 1
    for r in out.router_logits:
        rows = torch.zeros(len(_LENS) * width, _E)
        start = 0
        for i, n in enumerate(_LENS):
            rows[i * width : i * width + n] = r[start : start + n]
            start += n
        padded.append(rows)
    fn = modeling_qwen3_moe.load_balancing_loss_func
    fn = getattr(fn, "_unsloth_packed_mask_original", fn)
    unpacked = fn(tuple(padded), _E, _K, mask)
    assert torch.allclose(out.aux_loss, unpacked, rtol = 1e-6, atol = 1e-7)
    assert real < out.router_logits[0].shape[0]


def test_no_tail_is_bitwise_unchanged(restore_globals):
    batch = _packed(0)
    before, before_grads = _run(_model(), batch)
    model = _model()
    assert _install(model)
    after, after_grads = _run(model, batch)
    assert torch.equal(before.aux_loss, after.aux_loss)
    for a, b in zip(before_grads, after_grads):
        assert torch.equal(a, b)


def test_unpacked_forward_is_bitwise_unchanged(restore_globals):
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(1, 97, (2, 9), generator = g)
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    before, before_grads = _run(_model(), dict(input_ids = ids, attention_mask = mask))
    model = _model()
    assert _install(model)
    after, after_grads = _run(model, dict(input_ids = ids, attention_mask = mask))
    assert torch.equal(before.aux_loss, after.aux_loss)
    for a, b in zip(before_grads, after_grads):
        assert torch.equal(a, b)


def test_kill_switch_keeps_previous_behavior(restore_globals, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_AUX_PACKED_MASK", "0")
    model = _model()
    assert not _install(model)
    batch = _packed(_TAIL)
    out, _ = _run(model, batch)
    ref, _ = _reference(model, batch)
    assert not torch.allclose(out.aux_loss, ref, rtol = 1e-4, atol = 1e-5)


def test_composes_with_statistics_wrapper():
    """transformers < 5.16 installs the statistics form first; the tail mask reaches it."""
    if not hasattr(moe_router_aux, "_packed_mask_load_balancing_loss"):
        pytest.fail("install_packed_router_aux_mask is missing")
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    base = modeling_qwen3_moe.load_balancing_loss_func
    base = getattr(base, "_unsloth_packed_mask_original", base)
    fn = moe_router_aux._packed_mask_load_balancing_loss(
        moe_router_aux._statistics_load_balancing_loss(base)
    )
    g = torch.Generator().manual_seed(4)
    real, total = 21, 32
    logits = tuple(torch.randn(total, _E, generator = g).requires_grad_(True) for _ in range(3))
    moe_router_aux._PACKED_ROWS.value = (real, total)
    got = fn(logits, _E, _K, None)
    assert moe_router_aux._PACKED_ROWS.value is None  # consumed once
    want = base(tuple(t[:real] for t in logits), _E, _K, None)
    assert torch.allclose(got, want, rtol = 1e-6, atol = 1e-7)
    got_grads = torch.autograd.grad(got, logits)
    want_grads = torch.autograd.grad(want, logits)
    for a, b in zip(got_grads, want_grads):
        assert torch.allclose(a, b, rtol = 1e-5, atol = 1e-8)
        assert a[real:].abs().max() == 0
