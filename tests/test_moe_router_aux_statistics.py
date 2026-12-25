# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The statistics form of the MoE load-balancing loss equals transformers' own form (value and router gradients, with
and without a padding mask), never allocates a [layers * tokens, top_k, E] tensor, keeps nothing for the backward but the
router logits, and is never compiled."""

import importlib

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import unsloth  # noqa: F401
from unsloth.context_parallel import _forward_globals
from unsloth.models import moe_router_aux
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
    monkeypatch.setattr(moe_router_aux, "_CHUNK_ELEMENTS", layers_at_once * B * S * E)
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
                self.largest = max(self.largest, t.numel() * t.element_size())
        return out


@pytest.mark.parametrize("masked", [False, True])
def test_statistics_form_allocates_per_layer_only(masked):
    original = _reference("qwen3_moe")
    if original is None or "one_hot" not in original.__code__.co_names:
        pytest.skip(reason = "transformers >= 5.16 already forms the loss from per-layer statistics")
    E, k, rows, L = 64, 8, 256, 12
    mask = torch.ones(2, rows // 2, dtype = torch.long) if masked else None
    sizes = []
    for fn in (original, _statistics_load_balancing_loss(original)):
        logits = tuple(_logits(L, rows, E, torch.bfloat16))
        with _Largest() as probe:
            fn(logits, E, k, mask).backward()
        sizes.append(probe.largest)
    one_hot = L * rows * k * E * 8
    assert sizes[0] >= one_hot, sizes
    # The float32 [layers, rows, E] probabilities is the largest tensor the statistics form makes.
    assert sizes[1] <= L * rows * E * 4, sizes


def test_layers_at_once_are_bounded(monkeypatch):
    E, rows, L = 64, 256, 12
    monkeypatch.setattr(moe_router_aux, "_CHUNK_ELEMENTS", 3 * rows * E)
    with _Largest() as probe:
        _statistics_load_balancing_loss(lambda *a: None)(
            tuple(_logits(L, rows, E, torch.bfloat16)), E, 8, None
        ).backward()
    assert probe.largest <= 3 * rows * E * 4


def test_keeps_only_the_router_logits():
    E, L = 16, 4
    logits = _logits(L, 32, E, torch.bfloat16)
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
        _statistics_load_balancing_loss(lambda *a: None)(tuple(logits), E, 4, None)
    big = {t.data_ptr() for t in kept if t.numel() >= 32 * E}
    assert big == {t.data_ptr() for t in logits}


def test_layers_on_several_devices_or_shapes_still_match():
    """Layers of different dtypes cannot be stacked: summed one by one, same loss."""
    E, k = 16, 4
    logits = [x.detach() for x in _logits(4, 21, E, torch.float32)]
    fn = _statistics_load_balancing_loss(lambda *a: None)
    mixed = tuple(x.double() if i == 2 else x for i, x in enumerate(logits))
    torch.testing.assert_close(fn(mixed, E, k), fn(tuple(logits), E, k), rtol = 1e-5, atol = 0)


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
