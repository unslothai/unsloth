# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The statistics form of the MoE load-balancing loss equals transformers' own form (value and router gradients, with
and without a padding mask), never allocates a [layers * tokens, top_k, E] tensor, and is never compiled."""

import importlib

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import unsloth  # noqa: F401
from unsloth.context_parallel import _forward_globals
from unsloth.models import moe_router_aux, pp_native
from unsloth.models.moe_router_aux import (
    _statistics_load_balancing_loss,
    install_statistics_load_balancing_loss,
)

_FAMILIES = (
    "mixtral",
    "qwen2_moe",
    "qwen3_moe",
    "olmoe",
    "phimoe",
    "granitemoe",
    "granitemoeshared",
    "granitemoehybrid",
    "jamba",
    "jetmoe",
    "dbrx",
    "gpt_oss",
    "qwen3_next",
    "qwen3_vl_moe",
    "flex_olmo",
    "minimax",
    "ernie4_5_moe",
)


def _reference(family):
    try:
        module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    except Exception:
        return None
    return getattr(module, "load_balancing_loss_func", None)


def _families():
    return [family for family in _FAMILIES if _reference(family) is not None]


def _logits(
    layers,
    rows,
    experts,
    dtype,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    return [
        (torch.randn(rows, experts, generator = g) * 2).to(dtype).requires_grad_(True)
        for _ in range(layers)
    ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("layers_at_once", [1, 2, 99])
def test_statistics_form_matches_each_family(monkeypatch, dtype, masked, layers_at_once):
    families = _families()
    E, k, B, S, L = 16, 4, 3, 7, 5
    monkeypatch.setattr(pp_native, "_ROUTER_CHUNK", layers_at_once * B * S * E)
    mask = None
    if masked:
        mask = torch.ones(B, S, dtype = torch.long)
        mask[0, :3] = 0  # left padding
        mask[2, 5:] = 0  # right padding
    tol = dict(rtol = 1e-5, atol = 1e-6) if dtype == torch.float32 else dict(rtol = 2e-2, atol = 2e-3)
    checked = []
    for family in families:
        original = _reference(family)
        ours = _statistics_load_balancing_loss(original)
        a, b = _logits(L, B * S, E, dtype), _logits(L, B * S, E, dtype)
        try:
            expected = original(tuple(a), E, k, mask)
        except Exception:
            continue
        got = ours(tuple(b), E, k, mask)
        if not torch.allclose(torch.as_tensor(expected).float(), got.float(), **tol):
            # A variant formula (other normalisation) is left to transformers by the install guard.
            assert not moe_router_aux._statistics_match(original, E, k), family
            continue
        expected.backward()
        got.backward()
        for x, y in zip(a, b):
            torch.testing.assert_close(y.grad.float(), x.grad.float(), **tol)
        checked.append(family)
    assert {"mixtral", "qwen3_moe", "qwen2_moe", "olmoe"} <= set(checked), checked


def test_float16_padded_loss_is_not_zero():
    """layers x real tokens past 65504: the float16 statistics form still equals the float32 loss."""
    original = _reference("qwen3_moe")
    E, k, L, B, S = 16, 2, 17, 1, 4096
    ours = _statistics_load_balancing_loss(original)
    logits = _logits(L, B * S, E, torch.float32)
    mask = torch.ones(B, S, dtype = torch.long)
    mask[0, :64] = 0
    full = ours(tuple(x.detach() for x in logits), E, k, mask)
    half = ours(tuple(x.detach().half() for x in logits), E, k, mask)
    assert full > 0.5
    torch.testing.assert_close(half.float(), full, rtol = 2e-3, atol = 0)


class _Largest(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.largest = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor):
                self.largest = max(self.largest, t.untyped_storage().nbytes())
        return out


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("layers_at_once", [1, 5, 99])
def test_statistics_form_allocates_no_one_hot(monkeypatch, masked, layers_at_once):
    """The bfloat16 probabilities of the layers handled at once, or one layer's float32 ones, are the largest tensor."""
    E, k, rows, L = 64, 8, 256, 12
    monkeypatch.setattr(pp_native, "_ROUTER_CHUNK", layers_at_once * rows * E)
    mask = torch.ones(2, rows // 2, dtype = torch.long) if masked else None
    logits = tuple(_logits(L, rows, E, torch.bfloat16))
    with _Largest() as probe:
        _statistics_load_balancing_loss(lambda *a: None)(logits, E, k, mask).backward()
    assert probe.largest <= rows * E * max(4, 2 * min(layers_at_once, L)), probe.largest


def test_bfloat16_router_gradients_of_a_balanced_model_are_right():
    """A balanced router gives every expert nearly the same share: its gradient is a small difference of large numbers."""
    E, k, rows, L = 256, 8, 8192, 1
    logits = [x.detach() for x in _logits(L, rows, E, torch.bfloat16)]
    loss = _statistics_load_balancing_loss(lambda *a: None)
    grads = []
    for dtype in (torch.float32, torch.bfloat16):
        leaves = [x.to(dtype).requires_grad_(True) for x in logits]
        loss(tuple(leaves), E, k, None).backward()
        grads.append(torch.stack([x.grad.float() for x in leaves]))
    assert (grads[1] - grads[0]).norm() / grads[
        0
    ].norm() < 0.03  # 0.022; 0.041 without the mean taken out


@pytest.mark.parametrize("autocast", [False, True])
def test_only_the_router_logits_wait_for_the_backward(autocast):
    """They are the layers' own outputs. Autocast would keep float32 probabilities: 320 MB for 40 layers of 8,192 tokens."""
    E, rows = 16, 64
    logits = _logits(4, rows, E, torch.bfloat16)
    kept = []
    with (
        torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t),
        torch.autocast("cpu", dtype = torch.bfloat16, enabled = autocast),
    ):
        loss = _statistics_load_balancing_loss(lambda *a: None)(tuple(logits), E, 4, None)
    assert {t.data_ptr() for t in kept if t.numel() >= rows * E} == {t.data_ptr() for t in logits}
    loss.backward()
    assert all(x.grad is not None and x.grad.dtype == x.dtype for x in logits)


@pytest.mark.parametrize("masked", [False, True])
def test_statistics_stay_float32_under_autocast(masked):
    """Training runs the loss under bfloat16 autocast, which would round the sums over all tokens."""
    E, k, rows = 8, 2, 512
    logits = [x.detach() for x in _logits(3, rows, E, torch.bfloat16)]
    mask = torch.ones(1, rows, dtype = torch.long) if masked else None
    with torch.autocast("cpu", dtype = torch.bfloat16):
        stats = pp_native._router_statistics(tuple(logits), E, k, mask)
    probs = sum(x.softmax(-1).float().sum(0) for x in logits)
    torch.testing.assert_close(stats[E : 2 * E], probs, rtol = 1e-5, atol = 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_experts_are_counted_as_float32_probabilities_rank_them(dtype):
    """Main's float32 softmax under autocast. A flat router's probabilities tie in bfloat16; its logits do not."""
    E, k, rows, L = 64, 8, 512, 6
    logits = [(x.detach() * 0.2).to(dtype) for x in _logits(L, rows, E, torch.float32)]
    expected = sum(
        torch.bincount(x.float().softmax(-1).topk(k).indices.reshape(-1), minlength = E)
        for x in logits
    )
    counts = pp_native._router_statistics(tuple(logits), E, k)[:E]
    assert torch.equal(counts, expected.float())


@pytest.mark.parametrize("masked", [False, True])
def test_a_chain_of_layers_runs_in_the_fewest_operations(monkeypatch, masked):
    """40 layers at 8 per run are 5 top-k and 5 softmax calls, not 40."""
    E, k, rows, L = 16, 4, 32, 40
    monkeypatch.setattr(pp_native, "_ROUTER_CHUNK", 8 * rows * E)
    calls = []

    class Count(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            calls.append(func.overloadpacket.__name__)
            return func(*args, **(kwargs or {}))

    mask = torch.ones(2, rows // 2, dtype = torch.long) if masked else None
    with Count():
        pp_native._router_statistics(tuple(_logits(L, rows, E, torch.bfloat16)), E, k, mask)
    assert (calls.count("topk"), calls.count("_softmax")) == (5, 5)


def test_compiled_loss_is_replaced_without_compiling(monkeypatch):
    """Zoo's generated module holds the function wrapped in torch.compile: neither the check at load nor training runs
    the wrapper."""
    import functools

    model = _tiny_qwen3_moe()
    scope = _forward_globals(model)
    plain = scope["load_balancing_loss_func"]

    @functools.wraps(plain)
    def compiled(*args, **kwargs):
        raise AssertionError("compiled")

    monkeypatch.setitem(scope, "load_balancing_loss_func", compiled)
    assert install_statistics_load_balancing_loss(model)
    aux, grads = _aux_and_router_grads(model, None)
    assert torch.isfinite(aux) and grads


def _tiny_qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        moe_intermediate_size = 16,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = 8,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        output_router_logits = True,
        router_aux_loss_coef = 0.5,
    )
    torch.manual_seed(0)
    return Qwen3MoeForCausalLM(config).float()


def _aux_and_router_grads(model, mask):
    model.zero_grad(set_to_none = True)
    ids = torch.randint(0, 64, (2, 6), generator = torch.Generator().manual_seed(1))
    out = model(input_ids = ids, attention_mask = mask, labels = ids, output_router_logits = True)
    out.loss.backward()
    grads = {
        n: p.grad.clone() for n, p in model.named_parameters() if n.endswith("mlp.gate.weight")
    }
    return out.aux_loss.detach(), grads


@pytest.mark.parametrize("masked", [False, True])
def test_installed_into_the_causal_lm_forward(monkeypatch, masked):
    model = _tiny_qwen3_moe()
    # The CausalLM forward's own globals (Unsloth's fused forward runs in a copy of the modeling module's).
    scope = _forward_globals(model)
    original = scope["load_balancing_loss_func"]
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]) if masked else None
    expected, expected_grads = _aux_and_router_grads(model, mask)
    monkeypatch.setitem(scope, "load_balancing_loss_func", original)  # restored after the test
    assert install_statistics_load_balancing_loss(model)
    assert scope["load_balancing_loss_func"]._unsloth_statistics_original is original
    assert install_statistics_load_balancing_loss(model)  # idempotent
    assert scope["load_balancing_loss_func"]._unsloth_statistics_original is original
    got, grads = _aux_and_router_grads(model, mask)
    torch.testing.assert_close(got, expected, rtol = 1e-5, atol = 1e-6)
    assert grads.keys() == expected_grads.keys() and grads
    for name in grads:
        torch.testing.assert_close(grads[name], expected_grads[name], rtol = 1e-4, atol = 1e-7)


def test_off_switch(monkeypatch):
    model = _tiny_qwen3_moe()
    scope = _forward_globals(model)
    original = scope["load_balancing_loss_func"]
    monkeypatch.setitem(scope, "load_balancing_loss_func", original)
    monkeypatch.setenv("UNSLOTH_MOE_AUX_STATISTICS", "0")
    assert not install_statistics_load_balancing_loss(model)
    assert scope["load_balancing_loss_func"] is original
