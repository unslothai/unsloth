# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GTX 16 takes int8 products of 32, 64, 96, ... rows only: the same numbers come from such parts."""

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_native_quant as nq  # noqa: E402

CPU = torch.device("cpu")
INT_MM = torch._int_mm


@pytest.fixture(autouse = True)
def no_card_has_refused(monkeypatch):
    monkeypatch.setattr(nq, "_INT_MM_IN_32S", set())


REFUSED = (
    "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul with transpose_mat1 1"
)


@pytest.fixture
def refusing(monkeypatch):
    """What a GTX 1660 Ti does: it took 32, 1024, 2080 and 4192 rows, and refused 17, 77, 2064 and 2096."""
    asked = []

    def int_mm(a, b):
        asked.append(a.shape[0])
        if a.shape[0] % 32 or b.shape[1] % 32:
            raise RuntimeError(REFUSED)
        return INT_MM(a, b)

    monkeypatch.setattr(torch, "_int_mm", int_mm)
    return asked


def _int8_layer(
    bias = True,
    rot = 0,
    out = 64,
):
    torch.manual_seed(0)
    dense = torch.nn.Linear(32, out, bias = bias, dtype = torch.float32)
    return nq.native_linear_class()(dense, nq.NATIVE_INT8, act_int8 = True, rot_group = rot)


@pytest.mark.parametrize("bias, rot", [(True, 0), (False, 0), (True, 16), (False, 16)])
@pytest.mark.parametrize("route", ["eager", "compiled"])
@pytest.mark.parametrize(
    "rows, at_once, first, then",
    [
        (200, 1000, [200], [224]),  # one part, filled up
        (192, 180, [96], [96, 96]),  # both halves are taken
        (
            224,
            150,
            [112],
            [128, 96],
        ),  # a taken size cut into refused halves, as 4192 rows into 2 x 2096
        (230, 100, [77], [96, 96, 64]),
    ],
)
def test_a_refused_product_comes_in_32s_and_gives_the_same_bits(
    monkeypatch, refusing, route, bias, rot, rows, at_once, first, then
):
    monkeypatch.setattr(nq, "_INT_MM_CHUNK_ELEMS", at_once * 64)
    monkeypatch.setattr(nq, "_INT_MM_FUSED_CHUNK_ELEMS", at_once * 64)
    layer = _int8_layer(bias, rot)
    x = torch.randn(2, rows // 2, 32)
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
        assert torch.equal(got, want) and got.shape == (2, rows // 2, 64)
        if first[0] % 32:
            assert refusing == first + then
            assert nq._INT_MM_IN_32S == {CPU}
        else:
            assert refusing == then and not nq._INT_MM_IN_32S
        refusing.clear()
        assert torch.equal(run(x), want)  # the next picture asks for nothing that is refused
    assert refusing == then
    assert nq._FUSED_STATE.get("devices", {}).get(CPU) is None  # the compiled route stays


def test_a_few_rows_keep_their_own_way(monkeypatch, refusing):
    nq._INT_MM_IN_32S.add(CPU)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert _int8_layer()._forward_fused(torch.randn(1, 16, 32)) is None
    assert refusing == []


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
    assert refusing == [200, 224]


@pytest.mark.parametrize("compiled", [True, False])
def test_a_layer_of_another_width_is_computed_without_int8(monkeypatch, refusing, compiled):
    """72 columns are refused in any number of rows; such a layer can come in a file from elsewhere."""
    layer = _int8_layer(rot = 16, out = 72)
    x = torch.randn(1, 224, 32)
    fused = layer._forward_fused
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(nq, "_fused_w8a8", lambda _device: nq._w8a8_rows if compiled else None)
    monkeypatch.setattr(layer, "_forward_rotq75", lambda *_a: None)
    monkeypatch.setitem(nq._FUSED_STATE, "into", None)
    monkeypatch.setitem(nq._FUSED_STATE, "codes", None)
    for _ in range(2):
        assert fused(x) is None and layer._forward_int_mm(x) is None
    assert refusing == [224]  # asked once
    if not compiled:
        monkeypatch.setattr(layer, "_forward_fused", lambda _x: None)

    class OnCard(torch.Tensor):
        is_cuda = True
        __torch_function__ = torch._C._disabled_torch_function_impl

    got = layer(x.as_subclass(OnCard))
    rotated = layer._rotate(x)
    want = torch.nn.functional.linear(rotated, layer._forward_weight(rotated), layer.bias)
    assert torch.equal(torch.as_tensor(got), want)


def test_a_grouped_layer_of_another_width_too():
    from types import SimpleNamespace
    from core.inference import diffusion_grouped_int8 as grouped

    layer = SimpleNamespace(
        _mode = "int8",
        _int8_ok = lambda _x: True,
        _placed = lambda _x: None,
        _int8 = lambda _x: None,
        _dense = lambda _x: "without int8",
    )
    assert grouped.grouped_linear_class().forward(layer, torch.randn(1, 200, 32)) == "without int8"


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
    assert asked == [200] and not nq._INT_MM_IN_32S


def test_another_card_that_refused_changes_nothing_here(monkeypatch):
    asked = []
    monkeypatch.setattr(torch, "_int_mm", lambda a, b: (asked.append(a.shape[0]), INT_MM(a, b))[1])
    nq._INT_MM_IN_32S.add(torch.device("cuda", 1))
    _int8_layer()._forward_int_mm(torch.randn(1, 200, 32))
    assert asked == [200] and CPU not in nq._INT_MM_IN_32S


@pytest.mark.parametrize("route", ["eager", "compiled"])
def test_no_memory_for_the_smaller_parts_stays_an_out_of_memory_error(monkeypatch, route):
    def int_mm(a, _b):
        if a.shape[0] % 32:
            raise RuntimeError(REFUSED)
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(torch, "_int_mm", int_mm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(nq, "_fused_w8a8", lambda _device: nq._w8a8_rows)
    layer = _int8_layer()
    run = layer._forward_int_mm if route == "eager" else layer._forward_fused
    with pytest.raises(torch.cuda.OutOfMemoryError):
        run(torch.randn(1, 200, 32))
    assert nq._FUSED_STATE.get("devices", {}).get(CPU) is None


@pytest.mark.parametrize(
    "error, eager",
    [
        (RuntimeError(REFUSED), True),
        (RuntimeError("CUDA error: an illegal memory access was encountered"), False),
        (torch.cuda.OutOfMemoryError("CUDA out of memory."), False),
    ],
)
def test_a_compiled_block_that_is_refused_runs_eager(error, eager):
    from core.inference import diffusion_speed

    def compiled(_x):
        raise error

    guard = diffusion_speed._CompileGuard(None)
    run = guard.wrap(compiled, lambda x: x + 1, torch.nn.Identity())
    if eager:
        assert run(1) == 2 and "NOT_SUPPORTED" in guard.error
    else:
        with pytest.raises(RuntimeError):
            run(1)
        assert guard.error is None
