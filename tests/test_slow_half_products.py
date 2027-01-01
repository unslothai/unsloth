# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest

torch = pytest.importorskip("torch")

from tests._card_errors import FULL_CARD, full_card_errors  # noqa: E402
from unsloth import _gtx10_attention as G  # noqa: E402
from unsloth import _slow_half as S  # noqa: E402

HALF, FULL, BRAIN = torch.float16, torch.float32, torch.bfloat16
LEAST_WORK = S.LEAST_WORK


def _cards(
    monkeypatch,
    *cards,
    hip = None,
):
    for name in (S.ENV, S._FOUND, "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "")  # so that what the code sets is undone
        monkeypatch.delenv(name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(cards))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = 0: cards[index][0])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = 0: f"Card {index}")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index = 0: types.SimpleNamespace(multi_processor_count = cards[index][1]),
    )
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    timed, registered = [], []
    monkeypatch.setattr(S, "_timed", lambda index: timed.append(index) or cards[index][2])
    monkeypatch.setattr(S, "register", lambda: registered.append(True))
    monkeypatch.setattr(S, "SLOW", set())
    monkeypatch.setattr(G, "TIMED_SLOW", set())
    return timed, registered


GTX_1660_TI = ((7, 5), 24, 4.7)


@pytest.mark.parametrize(
    "card",
    [
        ((7, 5), 40, 4.7),
        ((7, 5), 30, 4.7),
        ((6, 1), 20, 4.7),
        ((7, 0), 80, 4.7),
        ((8, 6), 16, 4.7),
        ((12, 0), 24, 4.7),
    ],
)
def test_every_other_card_is_neither_timed_nor_changed(monkeypatch, card):
    timed, registered = _cards(monkeypatch, card)
    assert S.float32_products_on_gtx16() is False
    assert (timed, registered, S.SLOW, G.TIMED_SLOW) == ([], [], set(), set())


RTX_3060 = ((8, 6), 28, 0.3)


def test_a_quicker_first_card_does_not_pay_for_a_gtx16_beside_it(monkeypatch):
    timed, registered = _cards(monkeypatch, RTX_3060, GTX_1660_TI)
    assert S.float32_products_on_gtx16() is False
    assert (timed, registered, S.SLOW, G.TIMED_SLOW) == ([], [], set(), set())


def test_a_gtx16_that_comes_first_is_changed_beside_other_cards(monkeypatch):
    timed, registered = _cards(monkeypatch, GTX_1660_TI, RTX_3060, GTX_1660_TI)
    assert S.float32_products_on_gtx16() is True
    assert (timed, registered, S.SLOW, G.TIMED_SLOW) == ([0, 2], [True], {0, 2}, {0, 2})
    assert not G._slow_card(1) and G._slow_card(2)


def test_a_gtx16_that_is_quick_in_float16_keeps_it(monkeypatch):
    timed, registered = _cards(monkeypatch, ((7, 5), 16, 1.1))
    assert S.float32_products_on_gtx16() is False
    assert (timed, registered, G.TIMED_SLOW) == ([0], [], set())


@pytest.mark.parametrize("ratio, slow", [(4.7, {0, 2}), (1.1, set())])
def test_a_spawned_worker_takes_the_answer_of_its_parent(monkeypatch, ratio, slow):
    card = ((7, 5), 24, ratio)
    timed, _ = _cards(monkeypatch, card, RTX_3060, card)
    assert S.float32_products_on_gtx16() is bool(slow) and timed == [0, 2]
    monkeypatch.setattr(S, "SLOW", set())
    assert S.float32_products_on_gtx16() is bool(slow)
    assert (timed, S.SLOW) == ([0, 2], slow)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1,0")
    S.float32_products_on_gtx16()
    assert timed == [0, 2, 0, 2]


def test_switches_rocm_and_a_failed_timing(monkeypatch):
    _, registered = _cards(monkeypatch, GTX_1660_TI)
    monkeypatch.setenv(S.ENV, "0")
    assert S.float32_products_on_gtx16() is False
    monkeypatch.delenv(S.ENV)
    monkeypatch.setattr(torch.version, "hip", "7.0", raising = False)
    assert S.float32_products_on_gtx16() is False
    monkeypatch.setattr(torch.version, "hip", None, raising = False)

    def fails(index):
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(S, "_timed", fails)
    assert S.float32_products_on_gtx16() is False
    assert registered == [] and S.SLOW == set()
    monkeypatch.setenv(S.ENV, "1")
    assert S.float32_products_on_gtx16() is True


def _stock(start, a, b, beta, alpha, out):
    # numpy, since on the CPU baddbmm calls addmm_, which is overridden here.
    np = pytest.importorskip("numpy")
    left, right = a.double().numpy(), b.double().numpy()
    result = float(alpha) * np.einsum("bmk,bkn->bmn", left, right)
    if beta != 0:
        result = result + float(beta) * start.double().numpy()
    return out.copy_(torch.from_numpy(result))


@pytest.fixture
def on_the_cpu(monkeypatch):
    monkeypatch.setattr(S, "_multiply", _stock)
    monkeypatch.setattr(S, "LEAST_WORK", 0)
    monkeypatch.setattr(S, "SLOW", {torch.empty(1).device.index})
    monkeypatch.setattr(S, "_LIBRARY", [])
    monkeypatch.setattr(S, "CALLS", dict.fromkeys(S.CALLS, 0))
    yield lambda: S.register("CPU")
    for library in S._LIBRARY:
        library._destroy()


def _results(dtype):
    generator = torch.Generator().manual_seed(0)

    def random(*size):
        return torch.randn(*size, generator = generator).to(dtype)

    a, b, whole = random(300, 200), random(200, 500), random(300, 500)
    yield a @ b
    yield b.t() @ a.t()
    yield torch.mm(a, b, out = torch.empty(0, dtype = dtype))
    yield torch.addmm(whole, a, b, beta = 0.5, alpha = 2.0)
    yield torch.addmm(random(500), a, b)
    yield torch.addmm(torch.full((1,), float("nan"), dtype = dtype), a, b, beta = 0, alpha = 0.5)
    yield whole.clone().addmm_(a, b, alpha = 0.5)
    yield torch.zeros(500, 300, dtype = dtype).t().addmm_(a, b, beta = 0)
    yield torch.bmm(random(5, 40, 60), random(5, 60, 30))
    yield torch.baddbmm(random(30), random(5, 40, 60), random(5, 60, 30), alpha = 0.5)
    yield random(5, 40, 30).baddbmm_(random(5, 40, 60), random(5, 60, 30), beta = 0.5)
    yield a[:3] @ b
    yield a[:1] @ b
    yield a @ b[:, :1].contiguous()  # with a stride, PyTorch 2.10 itself is wrong on the CPU
    yield a[:0] @ b
    yield a[:, :0] @ b[:0]
    x, w, c = (random(*s).requires_grad_() for s in ((2, 40, 200), (70, 200), (70,)))
    y = torch.nn.functional.linear(x, w, c)
    y.float().square().mean().backward()
    yield from (y.detach(), x.grad, w.grad, c.grad)


@pytest.mark.parametrize("part_bytes", [64 << 20, 40_000])
@pytest.mark.parametrize("dtype, close", [(HALF, 2e-3), (FULL, 1e-5), (BRAIN, 5e-2)])
def test_products_and_their_backward_agree_with_stock(
    monkeypatch, on_the_cpu, dtype, close, part_bytes
):
    expected = [t.clone() for t in _results(dtype)]
    monkeypatch.setattr(S, "PART_BYTES", part_bytes)
    on_the_cpu()
    found = list(_results(dtype))
    assert len(found) == len(expected)
    for ours, theirs in zip(found, expected):
        assert (ours.shape, ours.dtype) == (theirs.shape, theirs.dtype)
        if theirs.numel():
            assert (ours.float() - theirs.float()).abs().max() <= close * theirs.float().abs().max()
    assert (S.CALLS["float32"] > 8) == (dtype == HALF) and S.CALLS["stock"] > 0


@pytest.mark.skipif("dtype" not in torch.ops.aten.mm.overloads(), reason = "from PyTorch 2.8 on")
@pytest.mark.parametrize("part_bytes", [64 << 20, 40_000])
def test_a_float32_result_of_float16_inputs(monkeypatch, on_the_cpu, part_bytes):
    monkeypatch.setattr(S, "PART_BYTES", part_bytes)
    on_the_cpu()
    a, b, c = torch.randn(300, 200).half(), torch.randn(200, 500).half(), torch.randn(300, 500)
    good = torch.from_numpy(a.double().numpy() @ b.double().numpy())
    out = torch.empty(300, 500)
    found = {
        "mm": (torch.mm(a, b, out_dtype = FULL), good),
        "mm out": (torch.mm(a, b, out_dtype = FULL, out = out), good),
        "bmm": (torch.bmm(a[None], b[None], out_dtype = FULL)[0], good),
        "addmm": (torch.addmm(c, a, b, out_dtype = FULL, alpha = 0.5), c + 0.5 * good),
        "addmm half": (torch.addmm(c.half(), a, b, out_dtype = FULL), c.half() + good),
    }
    assert found["mm out"][0] is out and S.CALLS == {**S.CALLS, "float32": 5, "stock": 0}
    before = c.clone()
    torch.addmm(c, a, b, out_dtype = FULL, out = c)
    found["addmm in place"] = c, before + good
    for name, (ours, exact) in found.items():
        assert ours.dtype == FULL and (ours - exact).abs().max() < 1e-4 * exact.abs().max(), name


def test_autograd_keeps_float16_tensors_only(on_the_cpu):
    on_the_cpu()
    saved = []
    x, w = (torch.randn(*s, dtype = HALF, requires_grad = True) for s in ((40, 64), (32, 64)))
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: saved.append(t.dtype) or t, lambda t: t
    ):
        torch.nn.functional.linear(x, w)
    assert set(saved) == {HALF} and S.CALLS["float32"] == 1


def test_no_float32_copy_is_larger_than_the_limit(monkeypatch, on_the_cpu):
    on_the_cpu()
    limit, seen = 1 << 20, []
    monkeypatch.setattr(S, "PART_BYTES", limit)

    def stock(start, a, b, beta, alpha, out):
        seen.extend(4 * t.numel() for t in (a, b, out) if t.dtype == FULL)
        return _stock(start, a, b, beta, alpha, out)

    monkeypatch.setattr(S, "_multiply", stock)
    for m, k, n in ((64, 32, 20_000), (64, 20_000, 32), (20_000, 32, 64), (900, 900, 900)):
        a, b = torch.randn(m, k).to(HALF) / 8, torch.randn(k, n).to(HALF) / 8
        expected = torch.from_numpy(a.double().numpy() @ b.double().numpy())
        assert torch.allclose((a @ b).double(), expected, atol = 2e-2, rtol = 2e-3)
    assert 0 < max(seen) <= limit


@FULL_CARD
@pytest.mark.parametrize("beta", [0, 1])
def test_a_part_without_memory_is_made_in_float16(monkeypatch, on_the_cpu, beta, full_card):
    on_the_cpu()
    monkeypatch.setattr(S, "PART_BYTES", 60_000)
    import weakref

    calls, copies = [], []

    def stock(start, a, b, beta, alpha, out):
        calls.append(out.dtype)
        if out.dtype == HALF:
            assert copies and all(copy() is None for copy in copies)
        copies[:] = [weakref.ref(t) for t in (a, b, out) if t.dtype == FULL]
        if out.dtype == FULL and len(calls) % 3 == 0:
            raise full_card_errors()[full_card]
        return _stock(start, a, b, beta, alpha, out)

    monkeypatch.setattr(S, "_multiply", stock)
    a, b, whole = (torch.randn(*s).to(HALF) for s in ((200, 100), (100, 300), (200, 300)))
    expected = beta * whole.float() + a.float() @ b.float()
    whole.addmm_(a, b, beta = beta)
    assert (whole.float() - expected).abs().max() < 0.1
    assert S.CALLS["no_memory"] > 0 and HALF in calls


def test_compiled_attention_is_float32_inside_and_float16_outside(monkeypatch):
    seen = []

    def forward(q, k, v, bias, *rest, scale):
        seen.append((q.dtype, q.shape, bias.dtype, rest[-3:]))
        extra = torch.zeros((), dtype = torch.int64)
        return q + v.mean(), torch.ones(2, 4, 32), extra, extra, 0, 0

    def backward(grad, q, k, v, bias, out, *rest, scale):
        seen.append((grad.dtype, out.dtype, rest[2:4], rest[-2:]))
        return q * 2, k * 2, v * 2, None

    ops = types.SimpleNamespace(
        _efficient_attention_forward = forward, _efficient_attention_backward = backward
    )
    monkeypatch.setattr(S.torch, "ops", types.SimpleNamespace(aten = ops))
    monkeypatch.setattr(S, "CALLS", dict.fromkeys(S.CALLS, 0))
    index = torch.empty(1).device.index
    for slow, inside in (({index}, FULL), (set(), HALF)):
        monkeypatch.setattr(S, "SLOW", slow)
        seen.clear()
        q, k, v = (torch.randn(2, 4, n, 8, dtype = HALF) for n in (10, 12, 12))
        bias = torch.zeros(2, 4, 10, 12, dtype = HALF)
        out, lse, seed, offset = S._attention(q, k, v, bias, True, 0.0, True, scale = 0.5)
        assert out.dtype == HALF and out.shape == q.shape and lse.dtype == FULL
        grads = S._attention_backward(
            q, q, k, v, bias, out, lse, seed, offset, 0.0, [True, True, True, False], True
        )
        assert [g.dtype for g in grads[:3]] == [HALF] * 3 and grads[3] is None
        assert all(torch.equal(g, 2 * t) for g, t in zip(grads, (q, k, v)))
        assert seen[0] == (inside, (2, 10, 4, 8), inside, (0.0, 1, True))
        assert seen[1] == (inside, inside, (10, 12), (1, False))
    assert S.CALLS["attention"] == 2
    monkeypatch.setattr(S, "SLOW", {index})
    seen.clear()
    S._attention(q[:, :, :1], k, v, bias[:, :, :1], False)
    assert seen[0][0] == HALF and S.CALLS["attention"] == 2


@pytest.mark.parametrize("last", [False, True])
def test_convolutions_are_float32_inside(monkeypatch, last):
    seen = []

    def convolve(out, x, w, padding, stride, dilation, groups, *flags):
        seen.append(x.dtype)
        found = torch.nn.functional.conv2d(
            x.float(), w.float(), None, stride, padding, dilation, groups
        )
        assert found.shape == out.shape
        return out.copy_(found)

    monkeypatch.setattr(S, "_convolve", convolve)
    monkeypatch.setattr(S, "CALLS", dict.fromkeys(S.CALLS, 0))
    x, w = torch.randn(2, 6, 21, 17).half(), torch.randn(8, 3, 3, 2).half()
    x = x.to(memory_format = torch.channels_last) if last else x
    rest = [2, 1], [2, 3], [1, 2], 2, False, False, True
    good = torch.nn.functional.conv2d(x.float(), w.float(), None, [2, 3], [2, 1], [1, 2], 2)
    for slow, inside in (({x.device.index}, FULL), (set(), HALF)):
        monkeypatch.setattr(S, "SLOW", slow)
        out = S._convolution(x, w, *rest)
        assert out.dtype == HALF and seen.pop() == inside
        assert torch.equal(out, good.half())
        assert out.is_contiguous(memory_format = torch.channels_last) == last
    monkeypatch.setattr(S, "SLOW", {x.device.index})
    monkeypatch.setattr(
        S, "_convolve_backward", lambda g, i, w, *r: (seen.append(g.dtype), i * 2, None)[1:] + (w,)
    )
    grads = S._convolution_backward(x, x, w, None)
    assert seen.pop() == FULL and grads[0].dtype == grads[2].dtype == HALF and grads[1] is None
    assert S.CALLS["convolution"] == 2


def test_small_products_stay_float16(monkeypatch, on_the_cpu):
    monkeypatch.setattr(S, "LEAST_WORK", LEAST_WORK)
    monkeypatch.setattr(S, "_multiply", lambda start, a, b, beta, alpha, out: out)
    on_the_cpu()
    for rows, inner, columns, wide in (
        (1, 1024, 65536, False),
        (2, 64, 1024, False),
        (2, 512, 512, False),
        (2, 1024, 512, True),
        (32, 1024, 16, False),
        (32, 1024, 3072, True),
        (1024, 1024, 16, True),
        (1024, 16, 512, False),
        (1024, 16, 1024, True),
        (2048, 2048, 1, False),
    ):
        a, b = torch.zeros(rows, inner).half(), torch.zeros(inner, columns).half()
        before = dict(S.CALLS)
        assert (a @ b).shape == (rows, columns)
        assert (S.CALLS["float32"] > before["float32"]) == wide, (rows, inner, columns)
        assert (S.CALLS["stock"] > before["stock"]) != wide
    before = S.CALLS["float32"]
    torch.bmm(torch.zeros(8, 2, 64).half(), torch.zeros(8, 64, 4096).half())
    assert S.CALLS["float32"] == before


def test_the_copies_of_a_part_are_gone_before_the_next(monkeypatch, on_the_cpu):
    import weakref

    on_the_cpu()
    monkeypatch.setattr(S, "PART_BYTES", 40_000)
    alive = []

    def stock(start, a, b, beta, alpha, out):
        if out.dtype == FULL:
            assert not [ref for ref in alive if ref() is not None]
            alive[:] = [weakref.ref(a), weakref.ref(b)]
        return _stock(start, a, b, beta, alpha, out)

    monkeypatch.setattr(S, "_multiply", stock)
    a, b = torch.randn(64, 4000).half(), torch.randn(4000, 64).half()
    a @ b
    assert len(alive) == 2


@FULL_CARD
def test_float32_gradients_of_a_convolution_are_gone_before_its_retry(monkeypatch, full_card):
    import weakref

    made, seen, to = [], [], torch.Tensor.to

    def backward(grad, x, w, *rest):
        seen.append(grad.dtype)
        found = (x * 2, w * 2, None)
        made.extend(weakref.ref(t) for t in found[:2] if t.dtype == FULL)
        return found

    def no_room(self, *args, **kwargs):
        if self.dtype == FULL and HALF in args:
            raise full_card_errors()[full_card]
        return to(self, *args, **kwargs)

    def empty_cache():
        assert len(made) == 2 and all(t() is None for t in made)
        seen.append("empty")

    monkeypatch.setattr(S, "SLOW", {torch.empty(1).device.index})
    monkeypatch.setattr(S, "_convolve_backward", backward)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    grad, x, w = (torch.randn(2, 3, 4, 4).to(HALF) for _ in range(3))
    monkeypatch.setattr(torch.Tensor, "to", no_room)
    found = S._convolution_backward(grad, x, w)
    assert seen == [FULL, "empty", HALF]
    assert torch.equal(found[0], x * 2) and torch.equal(found[1], w * 2) and found[2] is None


def test_depthwise_convolutions_stay_float16(monkeypatch):
    seen = []
    monkeypatch.setattr(S, "_convolve_backward", lambda grad, *rest: seen.append(grad.dtype))
    monkeypatch.setattr(S, "_convolve", lambda out, x, *rest: seen.append(x.dtype))
    monkeypatch.setattr(S, "SLOW", {torch.empty(1).device.index})
    x, w = torch.ones(1, 4, 9, 9).half(), torch.ones(4, 1, 3, 3).half()
    S._convolution(x, w, [1, 1], [1, 1], [1, 1], 4, False, False, True)
    S._convolution_backward(x, x, w, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 4, [True] * 3)
    assert seen == [HALF, HALF]


def _message(call):
    with pytest.raises(RuntimeError) as error:
        call()
    return str(error.value).splitlines()[0]


def test_mistakes_raise_the_errors_of_pytorch(on_the_cpu):
    def ones(*size):
        return torch.ones(*size, dtype = HALF)

    calls = [
        lambda: ones(20, 4) @ ones(3, 4),
        lambda: ones(1, 4) @ ones(3, 4),
        lambda: torch.bmm(ones(2, 20, 4), ones(2, 3, 4)),
        lambda: torch.bmm(ones(2, 20, 4), ones(3, 4, 4)),
    ]
    expected = [_message(call) for call in calls]
    on_the_cpu()
    for call, theirs in zip(calls, expected):
        assert theirs.removeprefix("mm: ") == _message(call)
    for call in (
        lambda: torch.mm(ones(1, 4), ones(4)),
        lambda: torch.mm(ones(2, 3, 4), ones(4, 4)),
        lambda: torch.bmm(ones(20, 4), ones(3, 4, 4)),
        lambda: torch.mm(ones(20, 4), torch.ones(4, 4)),
        lambda: torch.mm(ones(20, 4), ones(4, 4), out = torch.ones(20, 4)),
        lambda: torch.zeros(3, 3).addmm_(torch.ones(20, 4), torch.ones(4, 4)),
    ):
        _message(call)


@pytest.mark.parametrize("columns", [13, 16, 61])
def test_rows_of_a_float32_mask_are_aligned_and_shared_by_the_heads(columns):
    mask = torch.randn(2, 1, 20, columns, dtype = HALF)
    for shape in ((2, 8, 20, columns), (2, 1, 20, columns)):
        wide = S._wide_mask(mask.expand(shape))
        assert wide.dtype == FULL and torch.equal(wide, mask.expand(shape).float())
        # The kernel refuses strides that are no multiple of 16 bytes.
        assert all(step % 4 == 0 for step in wide.stride()[:-1]) and wide.stride(-1) == 1
        assert wide.untyped_storage().nbytes() == 4 * 2 * 20 * -(-columns // 16) * 16
    assert S._wide_mask(None) is None
    one_column = torch.ones(1, 1, 20, 1, dtype = HALF).expand(1, 1, 20, columns)
    assert torch.equal(S._wide_mask(one_column), one_column.float())


def _attention_without_memory(monkeypatch, full_card):
    seen = []

    def checked(q):
        seen.append((q.shape[0], q.dtype))
        if q.dtype == FULL:
            raise full_card_errors()[full_card]

    def forward(q, k, v, bias, *rest, scale):
        checked(q)
        extra = torch.zeros((), dtype = torch.int64)
        return q * 2, q.sum(-1).transpose(1, 2).float(), extra, extra, 0, 0

    def backward(grad, q, k, v, bias, out, a, b, m, n, log_sumexp, *rest, scale):
        checked(q)
        return grad + out, k * 2, v * 2, None

    ops = types.SimpleNamespace(
        _efficient_attention_forward = forward, _efficient_attention_backward = backward
    )
    monkeypatch.setattr(S.torch, "ops", types.SimpleNamespace(aten = ops))
    monkeypatch.setattr(S, "CALLS", dict.fromkeys(S.CALLS, 0))
    monkeypatch.setattr(S, "SLOW", {torch.empty(1).device.index})
    return seen


def _there_and_back(q, k, v):
    out, log_sumexp, seed, offset = S._attention(q, k, v, None, True)
    mask = [True, True, True, False]
    return out, S._attention_backward(out, q, k, v, None, out, log_sumexp, seed, offset, 0.0, mask)


@FULL_CARD
def test_attention_without_memory_is_made_in_float16(monkeypatch, full_card):
    seen = _attention_without_memory(monkeypatch, full_card)
    q, k, v = (torch.randn(2, 4, n, 8, dtype = HALF) for n in (10, 12, 12))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: seen.append("empty"))
    out, grads = _there_and_back(q, k, v)
    assert seen == [(2, FULL), "empty", (2, HALF)] * 2 and S.CALLS["no_memory"] == 2
    assert torch.equal(out, q * 2) and torch.equal(grads[0], q * 4) and grads[3] is None


@pytest.mark.parametrize("masked", [False, True])
def test_a_batch_too_large_for_the_attention_kernel_is_split(monkeypatch, masked):
    sizes = []

    def forward(q, k, v, bias, *rest, scale):
        sizes.append((len(q), len(k), len(v), None if bias is None else len(bias)))
        extra = torch.zeros((), dtype = torch.int64)
        log_sumexp = q.sum(-1).transpose(1, 2).float().contiguous()
        return (q * 2).contiguous(), log_sumexp, extra, extra, 0, 0

    ops = types.SimpleNamespace(_efficient_attention_forward = forward)
    monkeypatch.setattr(S.torch, "ops", types.SimpleNamespace(aten = ops))
    monkeypatch.setattr(S, "SLOW", {torch.empty(1).device.index})
    q, k, v = (torch.randn(7, 4, n, 8, dtype = HALF) for n in (10, 12, 12))
    bias = torch.zeros(7, 4, 10, 12, dtype = HALF) if masked else None
    whole = S._attention(q, k, v, bias, True)
    monkeypatch.setattr(S, "MOST_BATCHES", 3)
    split = S._attention(q, k, v, bias, True)
    assert sizes == [(n,) * 3 + (n if masked else None,) for n in (7, 3, 3, 1)]
    for a, b in zip(split, whole):
        assert torch.equal(a, b) and a.dtype == b.dtype and a.stride() == b.stride()
    sizes.clear()
    S._attention(q, k, v, bias, True, 0.1)  # the kernel refuses it: the seeds would differ
    S._attention(q[:0], k[:0], v[:0], None, True)
    assert [n for n, *_ in sizes] == [7, 0]


@pytest.mark.parametrize("masked", [False, True])
def test_the_backward_of_a_batch_too_large_for_the_kernel_is_split(monkeypatch, masked):
    sizes = []

    def backward(grad, q, k, v, bias, out, _a, _b, _m, _n, log_sumexp, *rest, scale):
        tensors = (grad, q, k, v, bias, out, log_sumexp)
        sizes.append({len(t) for t in tensors if t is not None})
        found = (t.contiguous() for t in (grad * 2, k * 3, v * 4))
        return *found, bias + 5 if rest[-1] else None

    ops = types.SimpleNamespace(_efficient_attention_backward = backward)
    monkeypatch.setattr(S.torch, "ops", types.SimpleNamespace(aten = ops))
    monkeypatch.setattr(S, "SLOW", {torch.empty(1).device.index})
    q, k, v = (torch.randn(7, 4, n, 8, dtype = HALF) for n in (10, 12, 12))
    bias = torch.zeros(7, 4, 10, 12, dtype = HALF) if masked else None
    log_sumexp, wanted = torch.zeros(7, 4, 10), [True, True, True, masked]

    def call(dropout = 0.0):
        seed = torch.zeros((), dtype = torch.int64)
        return S._attention_backward(q, q, k, v, bias, q, log_sumexp, seed, seed, dropout, wanted)

    whole = call()
    monkeypatch.setattr(S, "MOST_BATCHES", 3)
    split = call()
    assert sizes == [{7}, {3}, {3}, {1}]
    assert (split[3] is None) is not masked
    for a, b in zip(split[: 3 + masked], whole):
        assert torch.equal(a, b) and a.dtype == b.dtype and a.stride() == b.stride()
    sizes.clear()
    call(0.1)  # its seeds cannot be split: the kernel refuses it
    assert sizes == [{7}]
