# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Attention on a GTX 10: float32 inside, float16 outside, and torch's own function on every other card."""

import inspect
import types

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from core import _gtx10_attention as G  # noqa: E402

STOCK = F.scaled_dot_product_attention


@pytest.fixture(autouse = True)
def own_function(monkeypatch):
    monkeypatch.setattr(F, "scaled_dot_product_attention", STOCK)
    G._slow_half.cache_clear()
    yield
    G._slow_half.cache_clear()


def _cards(
    monkeypatch,
    *capabilities,
    hip = None,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = 0: capabilities[index])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = 0: f"Card {index}")
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)


@pytest.mark.parametrize(
    "capability, hip, taken",
    [
        ((6, 1), None, True),  # GTX 1050 to 1080 Ti
        ((5, 2), None, False),  # GTX 900
        ((6, 0), None, False),  # P100: quick in float16
        ((7, 0), None, False),
        ((7, 5), None, False),  # GTX 16, RTX 20
        ((8, 6), None, False),
        ((12, 0), None, False),
        ((6, 1), "6.4", False),  # not an NVIDIA build
    ],
)
def test_only_a_gtx10_gets_another_attention_function(monkeypatch, capability, hip, taken):
    _cards(monkeypatch, capability, hip = hip)
    assert G.attend_in_float32_on_gtx10() is taken
    # Not even a wrapper elsewhere: nothing is asked per call.
    assert (F.scaled_dot_product_attention is STOCK) is not taken


def test_the_card_of_the_load_decides_and_a_second_load_wraps_nothing(monkeypatch):
    _cards(monkeypatch, (8, 6), (6, 1))
    assert G.attend_in_float32_on_gtx10(0) is False
    assert F.scaled_dot_product_attention is STOCK
    assert G.attend_in_float32_on_gtx10(1) is True
    once = F.scaled_dot_product_attention
    assert G.attend_in_float32_on_gtx10(1) is True
    assert F.scaled_dot_product_attention is once and once.__wrapped__ is STOCK


def _tensor(
    device = "cuda",
    dtype = torch.float16,
    index = 0,
    grad = False,
):
    return types.SimpleNamespace(
        device = types.SimpleNamespace(type = device, index = index),
        dtype = dtype,
        is_nested = False,
        requires_grad = grad,
    )


def test_only_float16_calls_on_that_card_are_changed(monkeypatch):
    _cards(monkeypatch, (6, 1), (8, 6))
    ask = lambda **kw: G._in_half(*(_tensor(**kw) for _ in range(3)))  # noqa: E731
    assert ask() is True
    assert ask(index = 1) is False
    assert ask(dtype = torch.float32) is False
    assert ask(dtype = torch.bfloat16) is False
    assert ask(device = "cpu") is False
    with torch.enable_grad():
        assert ask(grad = True) is False  # training keeps torch's own
    with torch.no_grad():
        assert ask(grad = True) is True
    assert G._in_half(_tensor(), _tensor(), _tensor(dtype = torch.float32)) is False


def test_autocast_to_float16_counts_as_float16(monkeypatch):
    _cards(monkeypatch, (6, 1))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda kind: True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda kind: torch.float16)
    assert G._in_half(*(_tensor(dtype = torch.float32) for _ in range(3))) is True
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda kind: torch.bfloat16)
    assert G._in_half(*(_tensor() for _ in range(3))) is False


def _qkv(
    batch = 2,
    heads = 6,
    n = 20,
    s = 28,
    dim = 16,
):
    torch.manual_seed(0)
    return (
        torch.randn(batch, heads, n, dim, dtype = torch.float16),
        torch.randn(batch, heads, s, dim, dtype = torch.float16),
        torch.randn(batch, heads, s, dim, dtype = torch.float16),
    )


def _masks():
    lower = torch.randn(2, 6, 20, 28) > -0.5
    lower[..., 0] = True
    return {
        "none": None,
        "bool_all": lower[0, 0],
        "bool_keys": lower[:, :1, :1],
        "bool_heads": lower,
        "half_heads": torch.zeros(2, 6, 20, 28, dtype = torch.float16).masked_fill(~lower, -65504.0),
    }


@pytest.mark.parametrize("at_once", [1, 4, 6])
@pytest.mark.parametrize("mask", ["none", "bool_all", "bool_keys", "bool_heads", "half_heads"])
def test_a_few_heads_at_a_time_give_the_float32_result(monkeypatch, at_once, mask):
    q, k, v = _qkv()
    mask = _masks()[mask]
    one = 4 * (q[:, 0].numel() + k[:, 0].numel() + 2 * v[:, 0].numel())
    monkeypatch.setattr(G, "SLICE_BYTES", one * at_once)
    monkeypatch.setattr(G, "_in_half", lambda *qkv: True)
    seen = []

    def stock(q, k, v, *rest, **kwargs):
        seen.append((q.shape[1], q.dtype, k.dtype, v.dtype))
        return STOCK(q, k, v, *rest, **kwargs)

    got = G.wrap(stock)(q, k, v, attn_mask = mask, dropout_p = 0.0, is_causal = False)
    wide = mask.float() if mask is not None and mask.is_floating_point() else mask
    want = STOCK(q.float(), k.float(), v.float(), wide)
    assert got.dtype == torch.float16 and got.shape == want.shape
    assert torch.allclose(got.float(), want, atol = 2e-3)
    assert [n for n, *_ in seen] == {1: [1] * 6, 4: [4, 2], 6: [6]}[at_once]
    assert {kind for _, *kinds in seen for kind in kinds} == {torch.float32}


def test_other_shapes_and_arguments_pass_unchanged(monkeypatch):
    monkeypatch.setattr(G, "_in_half", lambda *qkv: True)
    monkeypatch.setattr(G, "SLICE_BYTES", 1)
    call = G.wrap(STOCK)
    q, k, v = _qkv(s = 20)
    causal = STOCK(q.float(), k.float(), v.float(), is_causal = True, scale = 0.5)
    assert torch.allclose(call(q, k, v, None, 0.0, True, scale = 0.5).float(), causal, atol = 2e-3)
    flat = STOCK(q[0].float(), k[0].float(), v[0].float())
    assert torch.allclose(call(q[0], k[0], v[0]).float(), flat, atol = 2e-3)
    grouped = STOCK(q.float(), k[:, :2].float(), v[:, :2].float(), enable_gqa = True)
    got = call(q, k[:, :2], v[:, :2], enable_gqa = True)
    assert torch.allclose(got.float(), grouped, atol = 2e-3)


def test_a_call_on_another_card_reaches_torch_untouched(monkeypatch):
    monkeypatch.setattr(G, "_in_half", lambda *qkv: False)
    q, k, v = _qkv()
    seen = []
    G.wrap(lambda *a, **kw: seen.append((a, kw)))(q, k, v, dropout_p = 0.0)
    ((a, kw),) = seen
    assert a[0] is q and a[1] is k and a[2] is v and len(a) == 3
    assert kw == {"attn_mask": None, "dropout_p": 0.0, "is_causal": False}


@pytest.mark.parametrize("half", [False, True])
def test_chunked_vae_attention_still_sees_the_call(monkeypatch, half):
    from core.inference import diffusion_vae_attn_chunked as chunked

    monkeypatch.setattr(chunked, "fused_sdpa_available", lambda *qkv: False)
    monkeypatch.setattr(G, "_in_half", lambda *qkv: half)
    monkeypatch.setattr(F, "scaled_dot_product_attention", G.wrap(STOCK))
    q, k, v = _qkv(heads = 1)
    with chunked.chunked_attention_mode(budget = 1) as mode:
        got = F.scaled_dot_product_attention(q, k, v, attn_mask = None, dropout_p = 0.0)
    assert mode.chunked == 1
    assert torch.allclose(got.float(), STOCK(q.float(), k.float(), v.float()), atol = 2e-3)


def test_out_of_memory_in_a_slice_reaches_the_caller(monkeypatch):
    monkeypatch.setattr(G, "_in_half", lambda *qkv: True)
    monkeypatch.setattr(G, "SLICE_BYTES", 1)

    def full(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.OutOfMemoryError):
        G.wrap(full)(*_qkv())


def test_a_compiled_model_on_a_newer_card_sees_only_torch(monkeypatch):
    def asked(*qkv):
        raise AssertionError("asked inside a compiled model")

    monkeypatch.setattr(G, "_in_half", asked)
    call = G.wrap(STOCK)
    q, k, v = (t.float() for t in _qkv())
    got = torch.compile(lambda a, b, c: call(a, b, c), backend = "eager", fullgraph = True)(q, k, v)
    assert torch.equal(got, STOCK(q, k, v))


def test_a_load_without_pytorch_does_not_import_it(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)
    assert G.attend_in_float32_on_gtx10(0) is False


@pytest.mark.parametrize("name", ["diffusion", "video"])
def test_a_load_asks_for_its_own_card(name):
    import importlib

    source = inspect.getsource(importlib.import_module(f"core.inference.{name}"))
    asked = 'attend_in_float32_on_gtx10(kwargs.get("gpu_ordinal"), logger)'
    assert source.count(asked) == 1
    assert source.index("ensure_triton_builds(\n") < source.index(asked)
