# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types
import weakref

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from unsloth import _gtx10_attention as G  # noqa: E402

STOCK = getattr(F.scaled_dot_product_attention, "__wrapped__", F.scaled_dot_product_attention)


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
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = 0: capabilities[index])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = 0: f"Card {index}")
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)


@pytest.fixture
def on_a_gtx10(monkeypatch):
    monkeypatch.setattr(G, "_plain_cuda", lambda tensors: True)
    monkeypatch.setattr(G, "_slow_half", lambda index: True)
    G._slow_half.cache_clear = lambda: None


@pytest.mark.parametrize(
    "capability", [(5, 2), (6, 0), (7, 0), (7, 5), (8, 0), (8, 9), (9, 0), (10, 0), (12, 0)]
)
def test_every_other_card_keeps_the_stock_functions(monkeypatch, capability):
    _cards(monkeypatch, capability)
    assert G.attend_in_float32_on_gtx10() is False
    assert F.scaled_dot_product_attention is STOCK
    assert G.xformers_for_these_cards(STOCK) is STOCK
    query = types.SimpleNamespace(
        dtype = torch.float16, is_cuda = True, device = types.SimpleNamespace(index = 0)
    )
    assert G.runs_in_half(query) is False


def test_a_gtx10_gets_both_wrappers_once(monkeypatch):
    _cards(monkeypatch, (8, 6), (6, 1))
    assert G.attend_in_float32_on_gtx10() is True
    once = F.scaled_dot_product_attention
    assert once.__wrapped__ is STOCK
    assert G.attend_in_float32_on_gtx10() is True and F.scaled_dot_product_attention is once
    assert G.xformers_for_these_cards(STOCK).__wrapped__ is STOCK
    assert G.xformers_for_these_cards(None) is None


def _tensor(
    device = "cuda",
    dtype = torch.float16,
    index = 0,
):
    tensor = torch.empty(0, dtype = dtype, device = "meta")
    return types.SimpleNamespace(
        device = types.SimpleNamespace(type = device, index = index), dtype = tensor.dtype, is_nested = False
    )


def test_only_float16_calls_on_that_card_are_changed(monkeypatch):
    _cards(monkeypatch, (6, 1), (8, 6))
    monkeypatch.setattr(
        G, "_plain_cuda", lambda tensors: all(t.device.type == "cuda" for t in tensors)
    )
    ask = lambda **kw: G._in_half(*(_tensor(**kw) for _ in range(3)))  # noqa: E731
    assert ask() is True
    assert ask(index = 1) is False
    assert ask(dtype = torch.float32) is False
    assert ask(dtype = torch.bfloat16) is False
    assert ask(device = "cpu") is False
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda kind: True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda kind: torch.float16)
    assert ask(dtype = torch.float32) is True
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda kind: torch.bfloat16)
    assert ask() is False


def _qkv(
    batch = 2,
    heads = 6,
    n = 20,
    s = 28,
    dim = 16,
    grad = False,
):
    torch.manual_seed(0)
    return tuple(
        torch.randn(batch, heads, length, dim, dtype = torch.float16).requires_grad_(grad)
        for length in (n, s, s)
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


def _slices(
    monkeypatch,
    tensors,
    at_once,
    dim = 1,
):
    one = G._one_head(*tensors, dim)
    monkeypatch.setattr(G, "SLICE_BYTES", one * at_once)
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", one * at_once)


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("at_once", [1, 4, 6])
@pytest.mark.parametrize("mask", ["none", "bool_all", "bool_keys", "bool_heads", "half_heads"])
def test_result_and_gradients_are_those_of_float32(monkeypatch, on_a_gtx10, at_once, mask, grad):
    qkv, mask = _qkv(grad = grad), _masks()[mask]
    _slices(monkeypatch, qkv, at_once)
    seen = []

    def stock(q, k, v, *rest, **kwargs):
        seen.append((q.shape[1], {q.dtype, k.dtype, v.dtype}))
        return STOCK(q, k, v, *rest, **kwargs)

    got = G.wrap(stock)(*qkv, attn_mask = mask, dropout_p = 0.0, is_causal = False)
    heads = {1: [1] * 6, 4: [4, 2], 6: [6]}[at_once]
    assert [n for n, _ in seen] == heads
    wide = mask.float() if mask is not None and mask.is_floating_point() else mask
    ref = [t.detach().float().requires_grad_(grad) for t in qkv]
    want = STOCK(*ref, wide)
    assert got.dtype == torch.float16 and got.shape == want.shape
    assert torch.allclose(got.float(), want, atol = 2e-3)
    if grad:
        weight = torch.randn_like(want)
        (want * weight).sum().backward()
        (got.float() * weight).sum().backward()
        for a, b in zip(qkv, ref):
            assert a.grad.dtype == torch.float16
            assert torch.allclose(a.grad.float(), b.grad, atol = 5e-3, rtol = 5e-3)
        assert len(seen) == 2 * len(heads)
    assert all(kinds == {torch.float32} for _, kinds in seen)


def test_the_backward_takes_more_heads_at_a_time(monkeypatch, on_a_gtx10):
    qkv = _qkv(grad = True)
    _slices(monkeypatch, qkv, 1)
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", 4 * G.SLICE_BYTES)
    seen = []
    call = G.wrap(lambda q, *rest, **kwargs: seen.append(q.shape[1]) or STOCK(q, *rest, **kwargs))
    call(*qkv).float().sum().backward()
    assert seen == [1] * 6 + [4, 2]


def test_a_full_card_stops_a_forward_as_before(monkeypatch, on_a_gtx10):
    def full(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.OutOfMemoryError):
        G.wrap(full)(*_qkv())


FULL = [
    torch.OutOfMemoryError("CUDA out of memory"),
    RuntimeError("CUDA error: out of memory"),
    RuntimeError("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED"),
]


def test_another_error_in_backward_is_not_tried_again(monkeypatch, on_a_gtx10):
    qkv, seen = _qkv(grad = True), []
    _slices(monkeypatch, qkv, 2)
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", 1 << 40)

    def stock(q, k, v, **kwargs):
        seen.append(q.shape[1])
        if q.shape[1] > 2:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return STOCK(q, k, v, **kwargs)

    with pytest.raises(RuntimeError, match = "illegal memory access"):
        G.wrap(stock)(*qkv).float().sum().backward()
    assert seen == [2, 2, 2, 6]


@pytest.mark.parametrize("error", FULL, ids = ["torch", "driver", "cublas"])
def test_a_full_card_gets_the_small_slices_in_backward(monkeypatch, on_a_gtx10, error):
    qkv, ref = _qkv(grad = True), _qkv(grad = True)
    _slices(monkeypatch, qkv, 2)
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", 1 << 40)
    seen = []

    def stock(q, k, v, **kwargs):
        seen.append(q.shape[1])
        if q.shape[1] > 2:
            raise error
        return STOCK(q, k, v, **kwargs)

    G.wrap(stock)(*qkv).float().square().sum().backward()
    assert seen == [2, 2, 2, 6, 2, 2, 2]
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", G.SLICE_BYTES)
    G.wrap(STOCK)(*ref).float().square().sum().backward()
    assert all(torch.equal(a.grad, b.grad) for a, b in zip(qkv, ref))


def test_a_card_too_full_for_the_small_slices_says_so(monkeypatch, on_a_gtx10):
    qkv, calls = _qkv(grad = True), []
    _slices(monkeypatch, qkv, 2)
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", 1 << 40)

    def stock(q, k, v, **kwargs):
        calls.append(q.shape[1])
        if len(calls) > 3:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return STOCK(q, k, v, **kwargs)

    out = G.wrap(stock)(*qkv).float().sum()
    with pytest.raises(torch.OutOfMemoryError):
        out.backward()
    assert calls == [2, 2, 2, 6, 2]


def test_backward_keeps_no_float32_copy(monkeypatch, on_a_gtx10):
    qkv = _qkv(grad = True)
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
        G.wrap(STOCK)(*qkv)
    assert [t.dtype for t in kept] == [torch.float16] * 3
    assert sorted(t.data_ptr() for t in kept) == sorted(t.data_ptr() for t in qkv)


def test_a_float16_mask_is_kept_as_it_came(monkeypatch, on_a_gtx10):
    qkv, mask = _qkv(grad = True), torch.zeros(20, 28, dtype = torch.float16)
    out = G.wrap(STOCK)(*qkv, attn_mask = mask)
    saved = out.grad_fn.saved_tensors
    assert (
        len(saved) == 4 and saved[3].data_ptr() == mask.data_ptr() and saved[3].dtype == mask.dtype
    )


@pytest.mark.parametrize("dtype", [torch.bool, torch.float16, torch.float32])
def test_a_mask_changed_before_the_backward_is_not_followed(monkeypatch, on_a_gtx10, dtype):
    qkv = _qkv(grad = True)
    mask = torch.ones(20, 28, dtype = torch.bool).tril()
    if dtype != torch.bool:
        mask = torch.zeros(20, 28, dtype = dtype).masked_fill(~mask, -100.0)
    out = G.wrap(STOCK)(*qkv, attn_mask = mask)
    mask.fill_(1)
    with pytest.raises(RuntimeError, match = "modified by an inplace operation"):
        out.float().sum().backward()


def test_a_mask_made_in_inference_mode_still_trains(on_a_gtx10):
    qkv, ref = _qkv(grad = True), _qkv(grad = True)
    with torch.inference_mode():
        mask = torch.ones(20, 28, dtype = torch.bool).tril()
    for function, tensors in ((G.wrap(STOCK), qkv), (STOCK, ref)):
        function(*tensors, attn_mask = mask).float().sum().backward()
    for a, b in zip(qkv, ref):
        assert torch.allclose(a.grad.float(), b.grad.float(), atol = 4e-2)


def test_a_cross_attention_stays_within_the_slice(monkeypatch, on_a_gtx10):
    q, k, v = (
        torch.empty(1, 24, n, 128, dtype = torch.float16, device = "meta") for n in (32768, 128, 128)
    )
    out = torch.empty(1, 24, 32768, 128, dtype = torch.float16, device = "meta")
    for part in G._parts(24, G._one_head(q, k, v, 1), G.SLICE_BYTES):
        assert sum(4 * t[:, part].numel() for t in (q, k, v, out)) <= G.SLICE_BYTES


def test_torch_jit_script_reads_attention_after_the_change(monkeypatch):
    if getattr(getattr(torch.jit, "script", None), "__module__", "") != "torch.jit._script":
        pytest.skip("this torch has no torch.jit.script")

    class Model(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return F.scaled_dot_product_attention(x, x, x)

    _cards(monkeypatch, (6, 1))
    assert G.attend_in_float32_on_gtx10()
    x = torch.randn(1, 2, 8, 16)
    assert torch.equal(torch.jit.script(Model())(x), STOCK(x, x, x))


@pytest.mark.parametrize(
    "trained", [(True, False, False), (False, False, True), (True, True, False)]
)
def test_only_the_trained_inputs_get_a_gradient(monkeypatch, on_a_gtx10, trained):
    qkv = [t.requires_grad_(want) for t, want in zip(_qkv(), trained)]
    G.wrap(STOCK)(*qkv).float().sum().backward()
    assert tuple(t.grad is not None for t in qkv) == trained


@pytest.mark.parametrize("reentrant", [True, False])
def test_under_gradient_checkpointing(monkeypatch, on_a_gtx10, reentrant):
    from torch.utils.checkpoint import checkpoint

    call = G.wrap(STOCK)
    plain, again = _qkv(grad = True), _qkv(grad = True)
    call(*plain, None, 0.0, False).float().square().sum().backward()
    checkpoint(
        lambda *t: call(*t), *again, use_reentrant = reentrant
    ).float().square().sum().backward()
    for a, b in zip(plain, again):
        assert torch.equal(a.grad, b.grad)


def test_dropout_in_training_is_not_drawn_twice(monkeypatch, on_a_gtx10):
    calls = []
    qkv = _qkv(grad = True)
    out = G.wrap(lambda *a, **kw: calls.append(a[0].dtype) or STOCK(*a, **kw))(*qkv, dropout_p = 0.3)
    out.float().sum().backward()
    assert calls == [torch.float32] and qkv[0].grad is not None


def test_other_shapes_and_arguments(monkeypatch, on_a_gtx10):
    monkeypatch.setattr(G, "SLICE_BYTES", 1)
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", 1)
    call = G.wrap(STOCK)
    for grad in (False, True):
        q, k, v = _qkv(s = 20, grad = grad)
        causal = STOCK(q.float(), k.float(), v.float(), is_causal = True, scale = 0.5)
        assert torch.allclose(call(q, k, v, None, 0.0, True, scale = 0.5).float(), causal, atol = 2e-3)
        flat = STOCK(q[0].float(), k[0].float(), v[0].float())
        assert torch.allclose(call(q[0], k[0], v[0]).float(), flat, atol = 2e-3)
        grouped = STOCK(q.float(), k[:, :2].float(), v[:, :2].float(), enable_gqa = True)
        assert torch.allclose(
            call(q, k[:, :2], v[:, :2], enable_gqa = True).float(), grouped, atol = 2e-3
        )


class LowerTriangularMask:
    pass


def _stand_in_xformers(
    query,
    key,
    value,
    attn_bias = None,
    p = 0.0,
    op = None,
    *,
    scale = None,
):
    assert query.dtype == torch.float32
    if query.dim() == 5:
        groups = query.shape[3]
        flat = [
            t.expand(*t.shape[:3], groups, t.shape[4]).flatten(2, 3) for t in (query, key, value)
        ]
        return _stand_in_xformers(*flat, attn_bias, p, scale = scale).unflatten(2, (-1, groups))
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    return STOCK(q, k, v, is_causal = attn_bias is not None, scale = scale).transpose(1, 2)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("at_once", [1, 4, 6])
def test_xformers_result_and_gradients(monkeypatch, on_a_gtx10, at_once, causal):
    qkv = [t.detach().transpose(1, 2).requires_grad_() for t in _qkv(s = 20)]
    _slices(monkeypatch, qkv, at_once, dim = 2)
    bias = LowerTriangularMask() if causal else None
    got = G.wrap_xformers(_stand_in_xformers)(*qkv, attn_bias = bias)
    ref = [t.detach().float().requires_grad_() for t in qkv]
    want = _stand_in_xformers(*ref, attn_bias = bias)
    assert torch.allclose(got.float(), want, atol = 2e-3)
    weight = torch.randn_like(want)
    (want * weight).sum().backward()
    (got.float() * weight).sum().backward()
    for a, b in zip(qkv, ref):
        assert torch.allclose(a.grad.float(), b.grad, atol = 5e-3, rtol = 5e-3)


def test_xformers_with_grouped_queries(monkeypatch, on_a_gtx10):
    monkeypatch.setattr(G, "SLICE_BYTES", 1)
    monkeypatch.setattr(G, "BACKWARD_SLICE_BYTES", 1)
    q = torch.randn(2, 20, 3, 2, 16, dtype = torch.float16)
    k, v = (
        torch.randn(2, 20, 3, 1, 16, dtype = torch.float16).expand(2, 20, 3, 2, 16) for _ in range(2)
    )
    got = G.wrap_xformers(_stand_in_xformers)(q, k, v, attn_bias = LowerTriangularMask())
    want = _stand_in_xformers(q.float(), k.float(), v.float(), attn_bias = LowerTriangularMask())
    assert got.shape == want.shape and torch.allclose(got.float(), want, atol = 2e-3)


def test_a_compiled_model_on_a_newer_card_sees_only_torch(monkeypatch):
    def asked(*qkv):
        raise AssertionError("asked inside a compiled model")

    monkeypatch.setattr(G, "_in_half", asked)
    call = G.wrap(STOCK)
    q, k, v = (t.float() for t in _qkv())
    got = torch.compile(lambda a, b, c: call(a, b, c), backend = "eager", fullgraph = True)(q, k, v)
    assert torch.equal(got, STOCK(q, k, v))


def test_packed_rows_take_the_same_way(monkeypatch, on_a_gtx10):
    from unsloth.utils import hf_packed_attention as packed

    seen = []

    class Kernel:
        @staticmethod
        def apply(query, key, value, cu_seqlens, longest, scale, window, causal):
            seen.append((query.dtype, query.shape[2], causal))
            q, k, v = (t.transpose(1, 2) for t in (query, key, value))
            return STOCK(q, k, v, is_causal = causal, scale = scale).transpose(1, 2)

    monkeypatch.setattr(packed, "_EfficientVarlenAttention", Kernel)
    monkeypatch.setattr(packed, "runs_in_half", lambda query: query.dtype == torch.float16)
    q, k, v = (t.requires_grad_() for t in _qkv(batch = 1, s = 20))
    _slices(monkeypatch, (q, k, v), 4)
    out = packed._efficient_varlen(q, k, v, torch.tensor([0, 20]), 20, 0.25, None)
    out.float().sum().backward()
    assert out.dtype == torch.float16 and out.shape == (1, 20, 6, 16)
    assert seen == [(torch.float32, 4, True), (torch.float32, 2, True)] * 2
    want = STOCK(q.float(), k.float(), v.float(), is_causal = True, scale = 0.25).transpose(1, 2)
    assert torch.allclose(out.float(), want, atol = 2e-3)
    seen.clear()
    packed._efficient_varlen(q.float(), k.float(), v.float(), torch.tensor([0, 20]), 20, 0.25, None)
    assert seen == [(torch.float32, 6, True)]


def test_one_query_stays_float16_on_a_timed_card_only(monkeypatch):
    _cards(monkeypatch, (7, 5), (6, 1))
    monkeypatch.setattr(G, "_plain_cuda", lambda tensors: True)
    monkeypatch.setattr(G, "TIMED_SLOW", {0})
    for index, queries, expected in ((0, 1, False), (0, 2, True), (1, 1, True), (1, 2, True)):
        tensors = [_tensor(index = index) for _ in range(3)]
        for t in tensors:
            t.shape = (1, 4, queries, 8)
        assert G._in_half(*tensors) is expected


@pytest.fixture
def on_a_full_gtx16(monkeypatch):
    """Dtypes of the calls to the stock function, which finds no memory in float32."""
    monkeypatch.setattr(G, "_plain_cuda", lambda tensors: True)
    monkeypatch.setattr(G, "TIMED_SLOW", {torch.empty(1).device.index})
    seen = []

    def stock(q, k, v, **kwargs):
        seen.append(q.dtype)
        if q.dtype == torch.float32:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return STOCK(q, k, v, **kwargs)

    return stock, seen


@pytest.mark.parametrize("at_once", [1, 6])
def test_a_full_gtx16_goes_on_in_float16(monkeypatch, on_a_full_gtx16, at_once):
    stock, seen = on_a_full_gtx16
    qkv, ref = _qkv(grad = True), _qkv(grad = True)
    _slices(monkeypatch, qkv, at_once)
    mask = torch.zeros(20, 28, dtype = torch.float16)
    out = G.wrap(stock)(*qkv, attn_mask = mask)
    assert seen == [torch.float32, torch.float16]  # at once, not part by part
    good = STOCK(*ref, attn_mask = mask)
    assert out.dtype == torch.float16 and torch.allclose(out.float(), good.float(), atol = 4e-3)
    for t in (out, good):
        t.float().square().sum().backward()
    for a, b in zip(qkv, ref):
        assert a.grad.dtype == torch.float16
        assert torch.allclose(a.grad.float(), b.grad.float(), atol = 4e-2)


def test_a_full_gtx16_keeps_the_finite_values_of_a_float32_mask(monkeypatch, on_a_full_gtx16):
    stock, seen = on_a_full_gtx16
    q = torch.zeros(1, 1, 3, 8, dtype = torch.float16)
    inf = float("inf")
    mask = torch.tensor([[0.0, -1e9, -1e9], [-1e9, -1e9, -1e9], [0.0, 0.0, -inf]])
    v = torch.tensor([1.0, 2.0, 4.0], dtype = torch.float16)[None, None, :, None].expand(1, 1, 3, 8)
    got = G.wrap(stock)(q, q, v, attn_mask = mask)
    assert seen == [torch.float32, torch.float16]
    assert torch.allclose(got.float(), STOCK(q.float(), q.float(), v.float(), mask), atol = 4e-3)


def test_a_mask_in_float16_takes_one_bool_beside_it():
    from torch.utils._python_dispatch import TorchDispatchMode

    made = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            made.append((out.untyped_storage()._cdata, out.dtype))
            return out

    inf = float("inf")
    mask = torch.tensor([0.0, 5.0, -1e9, -inf]).expand(2, 1, 3, 4)
    with Watch():
        cast = G._mask_as(mask, torch.float16)
    assert cast[1, 0, 2].tolist() == [0.0, 5.0, torch.finfo(torch.float16).min, -inf]
    assert sorted(str(dtype) for _, dtype in set(made)) == ["torch.bool", "torch.float16"]


def test_a_full_gtx16_gets_every_block_back_before_float16(monkeypatch, on_a_full_gtx16):
    from torch.utils._python_dispatch import TorchDispatchMode

    stock, seen = on_a_full_gtx16
    copies, left = [], []

    class Copies(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            if func is torch.ops.aten._to_copy.default and out.dtype == torch.float32:
                copies.append(weakref.ref(out))
            return out

    def empty_cache():
        seen.append("empty")
        left.extend(c() for c in copies if c() is not None)

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    qkv = _qkv(grad = True)
    _slices(monkeypatch, qkv, 4)
    with Copies():
        out = G.wrap(stock)(*qkv)
        assert copies and not left and seen == [torch.float32, "empty", torch.float16]
        seen.clear()
        out.backward(torch.ones_like(out))
    # One head at a time: the output is computed again, which the stock backward does not need.
    assert not left and seen == [torch.float32, "empty"] * 2 + [torch.float16] * 6


def test_a_full_gtx16_needs_one_set_of_gradients(monkeypatch, on_a_full_gtx16):
    stock, seen = on_a_full_gtx16
    q, k, v = _qkv(grad = True)
    mask = torch.zeros(2, 1, 20, 28, dtype = torch.float16)
    out = G.wrap(stock)(q, k[:1].expand_as(k), v[:, :1].expand_as(v), attn_mask = mask)
    sets = []
    monkeypatch.setattr(torch, "empty_like", lambda t: sets.append(t) or torch.zeros_like(t))
    monkeypatch.setattr(G, "_parts", lambda *a: [slice(None)])
    out.float().sum().backward()
    assert len(sets) == 2 * 3 and seen[-1] == torch.float16  # for the two tries in float32 only
    assert all(t.grad.dtype == torch.float16 for t in (q, k, v))


def test_the_result_lies_in_memory_as_the_stock_one(monkeypatch, on_a_gtx10):
    rows_first = lambda *qkv, **kwargs: (  # noqa: E731 - as the CUDA kernel
        STOCK(*qkv, **kwargs).transpose(1, 2).contiguous().transpose(1, 2)
    )
    for at_once in (1, 2, 6):
        qkv = _qkv()
        _slices(monkeypatch, qkv, at_once)
        assert G.wrap(rows_first)(*qkv).transpose(1, 2).is_contiguous()


def test_dropout_in_training_is_left_to_the_kernel_below_autograd(on_a_full_gtx16):
    stock, seen = on_a_full_gtx16
    out = G.wrap(stock)(*_qkv(grad = True), dropout_p = 0.5)
    out.float().sum().backward()
    assert out.dtype == torch.float16 and seen == [torch.float16]  # no float32 copy for autograd


def test_another_error_on_a_gtx16_is_raised(on_a_full_gtx16):
    def broken(*args, **kwargs):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with pytest.raises(RuntimeError, match = "illegal memory access"):
        G.wrap(broken)(*_qkv())
