# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth.models import gguf_packed as gp

K, N = 64, 32


@pytest.fixture(params = [True, False], ids = ["timed", "other"])
def ops(request, monkeypatch):
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    monkeypatch.setattr(gp, "_timed_radeon", lambda device: request.param)
    monkeypatch.setattr(gp, "_zoo_unpacks_well", lambda device, ggml_type: True)
    calls = []

    def make(name):
        def dequantize(
            packed,
            ggml_type,
            shape,
            dtype = torch.float32,
        ):
            calls.append(name)
            return packed.to(dtype)

        return types.SimpleNamespace(
            name = name,
            dequantize = dequantize,
            linear = lambda x, p, t, s, bias = None: torch.nn.functional.linear(
                x, dequantize(p, t, s, x.dtype), bias
            ),
            linear_backward_input = lambda g, p, t, s: g @ dequantize(p, t, s, g.dtype),
        )

    reference, kernels = make("reference"), make("kernels")
    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: kernels)
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: True)
    yield calls
    assert calls == ["kernels" if request.param else "reference"]


def _with_triton(
    monkeypatch,
    triton,
    pieces = False,
    arch = "gfx1151",
):
    monkeypatch.setattr(gp, "_zoo_unpacks_in_pieces", lambda: pieces)
    monkeypatch.setattr(gp, "_faster_in_pieces", gp._faster_in_pieces.__wrapped__)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(gcnArchName = arch)
    )
    kernels = pytest.importorskip("unsloth_zoo.gguf_kernels")
    monkeypatch.setattr(kernels.ops, "_HAS_TRITON", triton)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("UNSLOTH_GGUF_TRITON", raising = False)


@pytest.mark.parametrize(
    "arch, rocm, timed",
    [
        ("gfx1201", True, True),
        ("gfx1151:xnack-", True, True),
        ("gfx1200", True, True),
        ("gfx1100", True, False),
        ("", False, False),
    ],
)
def test_which_cards_were_timed(arch, rocm, timed, monkeypatch):
    monkeypatch.setattr(gp, "_ON_ROCM", rocm)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(gcnArchName = arch)
    )
    assert gp._timed_radeon.__wrapped__(torch.device("cuda", 0)) is timed
    assert gp._timed_radeon.__wrapped__(torch.device("cpu")) is False


@pytest.mark.parametrize(
    "pieces, arch, ggml_type, faster",
    [
        (True, "gfx1151", 8, True),
        (True, "gfx1151:xnack-", 12, True),
        (True, "gfx1151", 14, True),
        # Q5_K was slower in pieces, Q4_0 and the other chips were not measured.
        (True, "gfx1151", 13, False),
        (True, "gfx1151", 2, False),
        (True, "gfx1200", 8, False),
        (True, "gfx1201", 8, False),
        (False, "gfx1151", 8, False),
    ],
)
@pytest.mark.parametrize("triton,switch", [(True, None), (True, "0"), (False, None)])
def test_a_radeon_without_triton_unpacks_in_pieces_only_where_that_was_faster(
    monkeypatch, triton, switch, pieces, arch, ggml_type, faster
):
    reference, eager = types.SimpleNamespace(name = "reference"), object()
    _with_triton(monkeypatch, triton, pieces, arch)
    if switch is not None:
        monkeypatch.setenv("UNSLOTH_GGUF_TRITON", switch)
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: eager)
    monkeypatch.setattr(gp, "_timed_radeon", lambda device: True)
    gp._zoo_unpacks_with_triton.cache_clear()
    try:
        want = eager if faster or triton and switch is None else reference
        assert gp._inference_ops(torch.device("cuda", 0), ggml_type) is want
    finally:
        gp._zoo_unpacks_with_triton.cache_clear()


def test_q8_0_unpacks_in_pieces_on_a_radeon_without_triton(monkeypatch):
    """The peak of one layer: the whole weight at once needed twice the memory for Q8_0."""
    zoo_ops = pytest.importorskip("unsloth_zoo.gguf_kernels.ops")
    if not hasattr(zoo_ops, "_unpack_in_pieces"):
        pytest.skip("an older unsloth_zoo")
    assert gp._zoo_unpacks_in_pieces.__wrapped__()
    monkeypatch.setattr(zoo_ops, "_HAS_TRITON", False)
    decode, sizes = gp._ref.dequantize_gguf, []

    def dequantize(packed, ggml_type, shape, *args, **kwargs):
        sizes.append(shape[0] * shape[1])
        return decode(packed, ggml_type, shape, *args, **kwargs)

    monkeypatch.setattr(gp._ref, "dequantize_gguf", dequantize)
    shape = (1536, 2048)
    packed = torch.randint(0, 64, (shape[0], shape[1] // 32 * 34), dtype = torch.uint8)
    out = zoo_ops._dequantize_impl(packed, 8, shape, torch.float16)
    assert max(sizes) <= 1 << 21 and sum(sizes) == shape[0] * shape[1]
    assert torch.equal(out, decode(packed, 8, shape, torch.float16))


class _OnCard(torch.Tensor):
    is_cuda = property(lambda self: True)
    device = property(lambda self: torch.device("cuda", 0))
    __torch_function__ = torch._C._disabled_torch_function_impl


@pytest.mark.parametrize(
    "rocm,triton,pieces,ggml_type",
    [
        (True, True, False, 8),
        (True, False, False, 8),
        (True, False, True, 8),
        (True, False, True, 13),
        (True, True, True, 13),
        (False, True, False, 8),
        (False, False, False, 8),
    ],
)
def test_evaluation_and_training_unpack_with_the_same_choice_in_every_layer(
    monkeypatch, rocm, triton, pieces, ggml_type
):
    zoo = pytest.importorskip("unsloth_zoo.gguf_kernels")
    _with_triton(monkeypatch, triton, pieces)
    decode, calls = gp._ref.dequantize_gguf, []

    def unpack(name):
        def dequantize(
            packed,
            ggml_type,
            shape,
            dtype = torch.float32,
            **_,
        ):
            calls.append(name)
            return decode(packed.as_subclass(torch.Tensor), ggml_type, shape, dtype)

        return dequantize

    kernels = unpack("zoo")
    monkeypatch.setattr(gp._ref, "dequantize_gguf", unpack("reference"))
    monkeypatch.setattr(zoo, "dequantize_gguf", kernels)
    monkeypatch.setattr(
        zoo,
        "gguf_linear",
        lambda x, p, t, s, b: torch.nn.functional.linear(x, kernels(p, t, s, x.dtype), b),
    )
    monkeypatch.setattr(
        zoo, "gguf_linear_backward_input", lambda g, p, t, s: g @ kernels(p, t, s, g.dtype)
    )
    monkeypatch.setattr(zoo, "COMPILE_TRACED_DEQUANTIZE", False)
    monkeypatch.setattr(gp, "_ON_ROCM", rocm)
    monkeypatch.setattr(gp, "_OPS", [])
    monkeypatch.setattr(gp, "_EAGER_OPS", [])
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        gp, "_resident_packed", lambda layer: layer.weight_packed.as_subclass(_OnCard)
    )
    gp._zoo_unpacks_with_triton.cache_clear()
    layers, K = [], 256
    for _ in range(5):
        blocks = torch.zeros(K, {8: K // 32 * 34, 13: 176}[ggml_type], dtype = torch.uint8)
        layer = gp.UnslothGGUFLinear.from_packed(
            blocks, ggml_type, K, K, compute_dtype = torch.float32
        )
        layer.__dict__["_unsloth_gguf_packed_home"] = (
            None  # so that the layer reads _resident_packed
        )
        layers.append(layer)
    want = "reference" if rocm and not (triton or pieces and ggml_type == 8) else "zoo"
    try:
        x = torch.randn(1, 7, K)
        with torch.no_grad():
            for layer in layers:
                x = layer.eval()(x)
        assert calls == [want] * 5
        calls.clear()
        x = y = torch.randn(1, 7, K, requires_grad = True)
        for layer in layers:
            y = layer.train()(y)
        assert calls == [want] * 5
        y.sum().backward()
        assert calls == [want] * 10 and x.grad is not None
    finally:
        gp._zoo_unpacks_with_triton.cache_clear()


@pytest.mark.parametrize("order", [None, torch.arange(K - 1, -1, -1)], ids = ["as is", "permuted"])
@pytest.mark.parametrize("transposed", [False, True], ids = ["forward", "backward"])
def test_matmul_in_inference_mode(ops, order, transposed):
    weight = torch.randn(N, K)
    dense = weight if order is None else weight[:, order]
    x = torch.randn(5, N if transposed else K)
    with torch.inference_mode():
        y = gp._cached_matmul(x, weight, 12, (N, K), order, None, transposed)
    torch.testing.assert_close(y, x @ (dense if transposed else dense.t()))


def test_dense_weight_in_inference_mode(ops):
    weight = torch.randn(N, K)
    with torch.inference_mode():
        assert torch.equal(gp._cached_weight(weight, 12, (N, K), torch.float32, None, 5), weight)


@pytest.mark.parametrize("traced", [False, True], ids = ["before torch 2.14", "torch 2.14"])
def test_nvidia_takes_the_eager_kernels_where_they_cannot_be_traced(monkeypatch, traced):
    ops = types.SimpleNamespace(name = "kernels" if traced else "reference")
    eager = types.SimpleNamespace(name = "eager")
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    monkeypatch.setattr(gp, "gguf_ops", lambda: ops)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: eager)
    monkeypatch.setattr(gp, "_nvidia_kernels_launch", lambda device: device.type == "cuda")
    assert gp._inference_ops(torch.device("cuda", 0), 12) is (ops if traced else eager)
    assert gp._inference_ops(torch.device("cpu"), 12) is ops


@pytest.mark.parametrize("triton", [True, False])
def test_nvidia_without_triton_keeps_the_torch_decode(monkeypatch, triton):
    _with_triton(monkeypatch, triton)
    monkeypatch.setattr(gp, "_zoo_unpacks_with_triton", gp._zoo_unpacks_with_triton.__wrapped__)
    launch = gp._nvidia_kernels_launch.__wrapped__
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    assert launch(torch.device("cuda", 0)) is triton
    assert launch(torch.device("cpu")) is False
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    assert launch(torch.device("cuda", 0)) is False


@pytest.mark.parametrize("launch", [True, False])
def test_every_layer_of_a_chain_takes_the_same_path(monkeypatch, launch):
    calls = []

    def make(name):
        def linear(
            x,
            packed,
            ggml_type,
            shape,
            bias = None,
        ):
            calls.append(name)
            return gp._reference_linear(x, packed, ggml_type, shape, bias)

        return types.SimpleNamespace(name = name, linear = linear)

    reference, eager = make("reference"), make("eager")
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: eager)
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: True)
    monkeypatch.setattr(gp, "_nvidia_kernels_launch", lambda device: launch)
    blocks = torch.zeros(K, K // 32 * 34, dtype = torch.uint8)
    layers = [
        gp.UnslothGGUFLinear.from_packed(blocks, 8, K, K, compute_dtype = torch.float32).eval()
        for _ in range(5)
    ]
    for rows in (1, 7):
        x = torch.randn(1, rows, K)
        with torch.inference_mode():
            for layer in layers:
                x = layer(x)
    assert calls == ["eager" if launch else "reference"] * 10
