# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GTX 16 cards: float32 inside and float16 outside, no change elsewhere, one answer per card for good."""

import functools
import importlib
import inspect

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from core import _gtx10_attention as gtx10  # noqa: E402
from core.inference import diffusion_native_quant as nq, diffusion_slow_half as maths  # noqa: E402

G = gtx10.shared_module()
STOCK = {
    name: getattr(F, name)
    for name in ("linear", "conv2d", "conv3d", "scaled_dot_product_attention")
}


@pytest.fixture(autouse = True)
def torch_as_it_was(monkeypatch):
    for name, stock in STOCK.items():
        monkeypatch.setattr(F, name, stock)
    monkeypatch.setattr(maths, "_SLOW", {})
    monkeypatch.setattr(G, "TIMED_SLOW", set())
    monkeypatch.delenv(maths.ENV, raising = False)
    G._slow_half.cache_clear()
    yield
    G._slow_half.cache_clear()


class _Disk(dict):
    """What one card has stored."""

    def get(self, index, slot):
        return super().get((index, slot))

    def put(self, index, slot, value):
        self[index, slot] = value
        return True


@pytest.fixture
def card(monkeypatch):
    def of(
        capability,
        ratio,
        hip = None,
    ):
        asked = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = 0: capability)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = 0: "Card")
        monkeypatch.setattr(torch.version, "hip", hip, raising = False)
        monkeypatch.setattr(maths, "_STORE", _Disk())
        monkeypatch.setattr(maths, "_timed", lambda _torch, index: asked.append(index) or ratio)
        return asked

    return of


def _functions():
    return {name: getattr(F, name) for name in STOCK}


@pytest.mark.parametrize(
    "capability, ratio, hip, taken, timed",
    [
        ((7, 5), 4.7, None, True, 1),  # GTX 1660 Ti
        ((7, 5), 0.1, None, False, 1),  # T4, RTX 20
        ((7, 5), 1.4, None, False, 1),  # no clear lead: as before
        ((6, 1), 9.0, None, False, 0),
        ((7, 0), 9.0, None, False, 0),
        ((8, 6), 9.0, None, False, 0),
        ((12, 0), 9.0, None, False, 0),
        ((7, 5), 9.0, "6.4", False, 0),
    ],
)
def test_only_a_card_timed_as_slow_gets_other_functions(card, capability, ratio, hip, taken, timed):
    asked = card(capability, ratio, hip)
    assert maths.float32_where_half_is_slow(0) is taken
    now = _functions()
    assert all((now[name] is STOCK[name]) is not taken for name in STOCK)
    assert maths.half_is_slow(torch.device("cuda", 0)) is taken
    assert maths.float32_where_half_is_slow(0) is taken  # the second load neither times nor wraps
    assert _functions() == now
    assert len(asked) == timed


@pytest.mark.parametrize("first, later", [(4.7, 0.9), (1.4, 1.6), (0.1, 9.0)])
def test_every_start_of_studio_gives_the_first_answer(card, monkeypatch, first, later):
    asked = card((7, 5), first)
    taken = maths.float32_where_half_is_slow(0)
    monkeypatch.setattr(maths, "_timed", lambda *_a: asked.append("again") or later)
    for _ in range(9):
        maths._SLOW.clear()
        assert maths.float32_where_half_is_slow(0) is taken
    assert asked == [0]


def test_the_answer_is_kept_for_this_card_driver_and_pytorch(monkeypatch, tmp_path):
    from core.inference import diffusion_probe_cache as cache

    fp = {"gpu_uuid": "a", "driver": "1", "torch": "2.14"}
    monkeypatch.setattr(cache, "enabled", lambda: True)
    monkeypatch.setattr(cache, "_cache_file", lambda: tmp_path / "probe.json")
    monkeypatch.setattr(cache, "fingerprint", lambda _card: dict(fp))
    maths._STORE.forget()
    assert maths._STORE.put(0, maths._SLOT, 4.7)
    maths._STORE.forget()
    assert maths._STORE.get(0, maths._SLOT) == 4.7
    for field in fp:
        maths._STORE.forget()
        monkeypatch.setattr(cache, "fingerprint", lambda _card: {**fp, field: "new"})
        assert maths._STORE.get(0, maths._SLOT) is None
    maths._STORE.forget()


def test_the_switch_and_a_load_without_pytorch_change_nothing(card, monkeypatch):
    import sys

    asked = card((7, 5), 9.0)
    monkeypatch.setenv(maths.ENV, "0")
    assert maths.float32_where_half_is_slow(0) is False
    monkeypatch.delenv(maths.ENV)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert maths.float32_where_half_is_slow(0) is False
    assert not asked and _functions() == STOCK


def test_a_card_that_cannot_be_timed_is_asked_again(card, monkeypatch):
    card((7, 5), 9.0)
    timed = maths._timed

    def full_card(*_a):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(maths, "_timed", full_card)
    assert maths.float32_where_half_is_slow(0) is False
    monkeypatch.setattr(maths, "_timed", timed)
    assert maths.float32_where_half_is_slow(0) is True


@pytest.fixture
def slow(monkeypatch):
    """This processor as the slow card; what torch's own functions are given."""
    seen = []
    monkeypatch.setattr(maths, "half_is_slow", lambda _device: True)
    monkeypatch.setattr(nq, "half_is_slow", lambda _device: True)

    def spy(name):
        def stock(input, *args, **kwargs):
            seen.append((name, input.dtype, input.shape[0]))
            return STOCK[name](input, *args, **kwargs)

        return stock

    monkeypatch.setattr(F, "linear", maths._wrap_linear(torch, spy("linear")))
    monkeypatch.setattr(F, "conv2d", maths._wrap_conv(torch, spy("conv2d")))
    return seen


@pytest.mark.parametrize("bias", [True, False])
def test_a_linear_multiplies_in_float32_and_answers_in_float16(slow, monkeypatch, bias):
    torch.manual_seed(0)
    layer = torch.nn.Linear(64, 32, bias = bias).to(torch.float16)
    # Whole numbers: the size of a part changes no bit of the sums.
    x = torch.randint(-4, 5, (2, 700, 64)).to(torch.float16)
    for p in layer.parameters():
        p.data = torch.randint(-4, 5, p.shape).to(torch.float16)
    monkeypatch.setattr(maths, "_PART_BYTES", 4 * 64 * 20)
    with torch.inference_mode():
        got = layer(x)
        want = STOCK["linear"](
            x.float(), layer.weight.float(), layer.bias.float() if bias else None
        )
    assert got.dtype == torch.float16 and got.shape == (2, 700, 32)
    assert torch.equal(got, want.to(torch.float16))
    assert len(slow) > 100 and {dtype for _n, dtype, _r in slow} == {torch.float32}


def test_a_convolution_keeps_its_arguments(slow):
    torch.manual_seed(0)
    layer = torch.nn.Conv2d(8, 16, 3, stride = 2, padding = 1, groups = 2).to(torch.float16)
    x = torch.randn(1, 8, 32, 32, dtype = torch.float16)
    with torch.inference_mode():
        got = layer(x)
        want = STOCK["conv2d"](x.float(), layer.weight.float(), layer.bias.float(), 2, 1, 1, 2)
    assert torch.equal(got, want.to(torch.float16))
    assert slow == [("conv2d", torch.float32, 1)]


def test_a_video_convolution_runs_in_float32_too():
    assert set(maths._WRAPPERS) | {"scaled_dot_product_attention"} == set(STOCK)


def test_what_is_left_alone(slow):
    wide = torch.randn(40, 64)
    F.linear(wide, torch.randn(32, 64))  # float32 already
    F.linear(wide.half()[:4], torch.randn(32, 64).half())  # too few rows to pay for the copy
    weight = torch.randn(32, 64).half().requires_grad_()
    assert F.linear(wide.half(), weight).requires_grad  # training
    assert [dtype for _n, dtype, _r in slow] == [torch.float32, torch.float16, torch.float16]


@pytest.mark.parametrize("name", ["linear", "conv2d"])
def test_a_full_card_goes_on_in_float16(monkeypatch, name):
    monkeypatch.setattr(maths, "half_is_slow", lambda _device: True)
    dtypes = []

    def stock(input, *args, **kwargs):
        dtypes.append(input.dtype)
        if input.dtype == torch.float32:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return STOCK[name](input, *args, **kwargs)

    monkeypatch.setattr(
        F, name, {"linear": maths._wrap_linear, "conv2d": maths._wrap_conv}[name](torch, stock)
    )
    x, w = (
        (torch.randn(40, 64), torch.randn(32, 64))
        if name == "linear"
        else (torch.randn(1, 4, 8, 8), torch.randn(4, 4, 3, 3))
    )
    with torch.inference_mode():
        got = getattr(F, name)(x.half(), w.half())
        assert torch.equal(got, STOCK[name](x.half(), w.half()))
    assert dtypes == [torch.float32, torch.float16]


def test_a_compiled_model_multiplies_in_float32_too(monkeypatch):
    monkeypatch.setitem(maths._SLOW, 0, True)
    monkeypatch.setattr(maths, "half_is_slow", lambda _device: True)
    F.linear, F.conv2d = maths._wrap_linear(torch, F.linear), maths._wrap_conv(torch, F.conv2d)
    dtypes = []

    def backend(graph, _inputs):
        for node in graph.graph.nodes:
            if node.op == "call_method" and node.target == "float":
                dtypes.append(node.target)
        return graph.forward

    model = torch.nn.Sequential(
        torch.nn.Conv2d(4, 4, 3), torch.nn.Flatten(2), torch.nn.Linear(36, 8)
    )
    model.to(torch.float16)
    x = torch.randn(1, 4, 8, 8, dtype = torch.float16)
    with torch.no_grad():
        got = torch.compile(model, backend = backend, fullgraph = True)(x)
        assert torch.allclose(got.float(), model(x).float(), atol = 1e-2)
    assert dtypes


def test_attention_joins_without_the_gtx_10_chip(monkeypatch):
    q = torch.randn(1, 2, 8, 16, dtype = torch.float16)
    monkeypatch.setattr(G, "_plain_cuda", lambda tensors: True)
    monkeypatch.setattr(G, "_slow_half", functools.lru_cache(lambda _index: False))
    assert G._in_half(q, q, q) is False
    G.TIMED_SLOW.add(q.device.index)
    assert G._in_half(q, q, q) is True


@pytest.mark.parametrize("name", ["diffusion", "video"])
def test_a_load_times_its_own_card(name):
    source = inspect.getsource(importlib.import_module(f"core.inference.{name}"))
    asked = 'float32_where_half_is_slow(kwargs.get("gpu_ordinal"), logger)'
    assert source.count(asked) == 1
    assert source.index("ensure_triton_builds(\n") < source.index(asked)


def test_the_text_encoder_process_times_its_card_too():
    from core.inference import video_ltx25_te_worker as worker
    assert "        float32_where_half_is_slow()\n" in inspect.getsource(worker)


def test_torch_jit_script_still_reads_a_model_afterwards(card):
    if not hasattr(torch.jit, "script"):
        pytest.skip("this torch has no torch.jit.script")
    card((7, 5), 4.7)
    assert maths.float32_where_half_is_slow(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(4, 4, 3), torch.nn.Flatten(2), torch.nn.Linear(36, 8)
    )
    x = torch.randn(1, 4, 8, 8)
    assert torch.equal(torch.jit.script(model)(x), model(x))


def test_torchao_files_its_handlers_under_torchs_own_function(card, monkeypatch):
    import builtins

    seen, load = [], builtins.__import__

    def spy(name, *args, **kwargs):
        if name == "torchao.quantization":
            seen.append(F.linear)
            raise ImportError(name)
        return load(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", spy)
    card((7, 5), 0.1)
    assert maths.float32_where_half_is_slow(0) is False and seen == []
    maths._SLOW.clear()
    card((7, 5), 4.7)
    assert maths.float32_where_half_is_slow(0) and maths.float32_where_half_is_slow(0)
    assert seen == [STOCK["linear"]]


def test_the_vision_encoder_of_h3_on_another_card_keeps_float32(card):
    from core.inference.h3_vision_fp32 import _float32_mode_class

    layer = torch.nn.Linear(64, 32).to(torch.float16)
    x = torch.randn(40, 64)
    card((7, 5), 4.7)
    assert maths.float32_where_half_is_slow(1)
    with torch.no_grad(), _float32_mode_class()([x]):
        assert layer(x).dtype == torch.float32


def test_the_rotation_of_a_packed_int8_layer_runs_in_float32(monkeypatch):
    from types import SimpleNamespace

    from core.inference import diffusion_grouped_int8 as grouped

    h = torch.linalg.qr(torch.randn(16, 16))[0]
    x = torch.randn(40, 32, dtype = torch.float16)
    layer = SimpleNamespace(rot_group = 16, in_features = 32, rot_h = h)
    rotate = grouped.grouped_linear_class()._rotate
    before = (x.reshape(40, 2, 16) @ h.half()).reshape(40, 32)
    assert torch.equal(rotate(layer, x), before)
    monkeypatch.setattr(grouped, "half_is_slow", lambda _device: True)
    want = (x.float().reshape(40, 2, 16) @ h).reshape(40, 32)
    assert torch.equal(rotate(layer, x), want.to(torch.float16))


@pytest.mark.parametrize("rotate", ["compiled", "eager"])
def test_the_rotation_of_an_int8_layer_runs_in_float32(monkeypatch, rotate):
    monkeypatch.setattr(nq, "half_is_slow", lambda _device: True)
    h = torch.linalg.qr(torch.randn(16, 16))[0]
    x = torch.randn(40, 32, dtype = torch.float16)
    want = (x.float().reshape(40, 2, 16) @ h).reshape(40, 32)
    if rotate == "compiled":
        codes, scales = nq._w8a8_codes(x, h)
        assert torch.allclose(codes * scales, want, atol = float(scales.max()))
        return
    dense = torch.nn.Linear(32, 64)
    layer = nq.native_linear_class()(dense, nq.NATIVE_INT8, act_int8 = True, rot_group = 16)
    layer.rot_h = h
    assert torch.equal(layer._rotate(x), want.to(torch.float16))
