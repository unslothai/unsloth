# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GTX 16 refuses int8 products that other cards take: the same numbers come from smaller ones."""

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_native_quant as nq  # noqa: E402

CPU = torch.device("cpu")
INT_MM = torch._int_mm


@pytest.fixture(autouse = True)
def no_card_has_refused(monkeypatch):
    monkeypatch.setattr(nq, "_INT_MM_TAKES", {})


REFUSED = (
    "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul with transpose_mat1 1"
)


@pytest.fixture
def refusing(monkeypatch):
    """A card that takes int8 products of up to 4,000 output values."""
    asked = []

    def int_mm(a, b):
        asked.append(a.shape[0])
        if a.shape[0] * b.shape[1] > 4000:
            raise RuntimeError(REFUSED)
        return INT_MM(a, b)

    monkeypatch.setattr(torch, "_int_mm", int_mm)
    return asked


def _int8_layer(bias = True, rot = 0):
    torch.manual_seed(0)
    dense = torch.nn.Linear(32, 64, bias = bias, dtype = torch.float32)
    return nq.native_linear_class()(dense, nq.NATIVE_INT8, act_int8 = True, rot_group = rot)


@pytest.mark.parametrize("bias, rot", [(True, 0), (False, 0), (True, 16), (False, 16)])
@pytest.mark.parametrize("route", ["eager", "compiled"])
def test_a_refused_product_is_asked_in_parts_and_gives_the_same_bits(
    monkeypatch, refusing, route, bias, rot
):
    layer = _int8_layer(bias, rot)
    x = torch.randn(1, 200, 32)
    run = layer._forward_int_mm if route == "eager" else layer._forward_fused
    if route == "compiled":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(nq, "_fused_w8a8", lambda _device: nq._w8a8_rows)
        monkeypatch.setattr(layer, "_forward_rotq75", lambda *_a: None)
        monkeypatch.setitem(nq._FUSED_STATE, "into", nq._w8a8_rows_into)
        monkeypatch.setitem(nq._FUSED_STATE, "codes", None)
    with torch.no_grad():
        with monkeypatch.context() as whole:
            whole.setattr(torch, "_int_mm", INT_MM)
            want = run(x)
        got = run(x)
        assert torch.equal(got, want)
        assert refusing == [200, 100, 50, 50, 50, 50]
        assert nq._INT_MM_TAKES == {CPU: 50 * 64}
        refusing.clear()
        assert torch.equal(run(x), want)  # the next picture knows the size
    assert refusing == [50] * 4
    assert nq._FUSED_STATE.get("devices", {}).get(CPU) is None  # the compiled route stays


def test_a_grouped_layer_asks_for_less_too(monkeypatch, refusing):
    from core.inference import diffusion_grouped_int8 as grouped

    class Layer:
        in_features, out_features, bias, rot_h, _tuned = 32, 64, None, None, False
        weight_s_channel = torch.rand(64)

        def decoded_int8(self):
            return torch.arange(64 * 32).remainder(200).sub(100).to(torch.int8).view(64, 32)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(nq, "_fused_w8a8", lambda _device: nq._w8a8_rows)
    run, x = grouped.grouped_linear_class()._int8, torch.randn(1, 200, 32)
    with monkeypatch.context() as whole:
        whole.setattr(torch, "_int_mm", INT_MM)
        want = run(Layer(), x)
    assert torch.equal(run(Layer(), x), want)
    assert refusing == [200, 100, 50, 50, 50, 50]


def test_the_refused_size_of_a_layer_read_on_a_small_pc(refusing):
    a = torch.randint(-9, 9, (200, 32), dtype = torch.int8)
    w = torch.randint(-9, 9, (64, 32), dtype = torch.int8)
    got = nq.int_mm_in_taken_sizes(a, w.t())
    assert torch.equal(got, a.int() @ w.int().t())
    assert nq._INT_MM_TAKES == {CPU: 50 * 64}


@pytest.mark.parametrize("text", ["CUDA error: an illegal memory access was encountered", REFUSED])
def test_another_error_or_one_that_stays_is_raised(monkeypatch, text):
    def int_mm(_a, _b):
        raise RuntimeError(text)

    monkeypatch.setattr(torch, "_int_mm", int_mm)
    with pytest.raises(RuntimeError, match = text.split(" when")[0]):
        _int8_layer()._forward_int_mm(torch.randn(1, 200, 32))


def test_a_card_that_takes_the_product_is_asked_once(monkeypatch):
    asked = []
    monkeypatch.setattr(torch, "_int_mm", lambda a, b: (asked.append(a.shape[0]), INT_MM(a, b))[1])
    _int8_layer()._forward_int_mm(torch.randn(1, 200, 32))
    assert asked == [200] and nq._INT_MM_TAKES == {}
