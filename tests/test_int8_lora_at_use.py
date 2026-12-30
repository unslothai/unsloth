# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The int8 LoRA base of 4-bit layers whose codes find no room: made for every product, never kept."""

import types

import pytest
import torch

AU = pytest.importorskip("unsloth.kernels.int8_at_use")
from unsloth.kernels import int8_lora as IL  # noqa: E402
from unsloth.kernels import utils as kutils  # noqa: E402
from unsloth.models import float8_training as f8t  # noqa: E402

from tests.test_int8_lora_nf4_auto import GIB, _nf4_linear  # noqa: E402
from tests.test_int8_lora_nf4_part import _settle, card  # noqa: E402, F401

CPU = torch.device("cpu")


@pytest.fixture
def at_use(card, monkeypatch):  # noqa: F811
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AT_USE", raising = False)
    monkeypatch.setattr(AU, "nf4_at_use_refusal", lambda module, device: None)
    monkeypatch.setattr(f8t, "enable_fp8_lora", lambda model, recipe = None: ["x"])
    return card


def _bases(state):
    return [m.base_layer for m in state.model.modules() if hasattr(m, "lora_A")]


def _kept(state):
    owner = state.model.__dict__
    return owner["_unsloth_int8_lora_nf4_part"], owner[f8t._NF4_AT_USE]


def test_layers_without_room_make_their_codes_at_every_use(at_use, capsys):
    assert _settle(at_use) == f8t.INT8_LORA_NF4_ON
    part, used = _kept(at_use)
    assert len(part) == 12 and len(used) == 8 and not part & set(used)
    assert part | set(used) == {id(b) for b in _bases(at_use)}
    assert "8 4-bit Linear layers stay 4-bit in memory" in capsys.readouterr().out


def test_no_room_at_all(at_use):
    at_use.free = 0.5 * GIB
    assert _settle(at_use) == f8t.INT8_LORA_NF4_ON
    part, used = _kept(at_use)
    assert not part and len(used) == 20


def test_all_kept_when_they_fit(at_use):
    at_use.free = 24 * GIB
    assert _settle(at_use) == f8t.INT8_LORA_NF4_ON
    assert f8t._NF4_AT_USE not in at_use.model.__dict__


@pytest.mark.parametrize("why", ["switch", "short run", "parallel", "largest activation"])
def test_when_a_layer_keeps_its_4bit_kernels(at_use, monkeypatch, why):
    at_use.free, steps, left = 0.5 * GIB, 0, 0
    if why == "switch":
        monkeypatch.setenv("UNSLOTH_INT8_LORA_AT_USE", "0")
    elif why == "short run":
        steps = 60
    elif why == "parallel":
        monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: True)
    else:
        left = 1
        monkeypatch.setattr(
            f8t, "int8_exact_linears", lambda model: frozenset([id(_bases(at_use)[3])])
        )
    mode = _settle(at_use, steps = steps)
    if left:
        assert mode == f8t.INT8_LORA_NF4_ON
        used = _kept(at_use)[1]
        assert len(used) == 19 and id(_bases(at_use)[3]) not in used
    else:
        assert mode == f8t.INT8_LORA_NF4_OFF


def test_offloaded_layers(at_use, monkeypatch, capsys):
    layers, at_use.free = at_use.model.layers, 24 * GIB
    swapper = types.SimpleNamespace(
        blocks = [types.SimpleNamespace(home = CPU) for _ in range(6)],
        indices = list(range(6)),
        host_copy = lambda index, param: None,
    )
    layers.__dict__["_unsloth_block_swap"] = swapper
    assert _settle(at_use) == f8t.INT8_LORA_NF4_ON
    part, used = _kept(at_use)
    # Codes that stay would take the room of layers that could stay on the card.
    assert not part and len(used) == 20
    at_use.model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    at_use.model._unsloth_int8_lora_auto = True
    monkeypatch.setenv("UNSLOTH_INT8_LORA_AT_USE", "0")
    assert _settle(at_use) == f8t.INT8_LORA_NF4_OFF
    assert "offloaded to host RAM" in capsys.readouterr().out


def test_the_state_follows_its_weight():
    base = _nf4_linear()
    qs = base.weight.quant_state
    qs.state2, qs.offset, qs.absmax, qs.code = None, None, torch.ones(1024), torch.ones(16)
    state = AU.Int8NF4AtUseState(base.weight, CPU)
    assert state.runs_int8 and state.wq is None and state.weight is base.weight
    assert state.proxy.shape == (256, 256)
    base.__dict__["_unsloth_fp8_lora"] = state
    assert kutils._int8_nf4_proxy(base, base.weight) is state.proxy
    other = _nf4_linear().weight
    other.quant_state = types.SimpleNamespace(**{**vars(qs), "absmax": torch.zeros(1024)})
    state.refresh(other)
    assert state.weight is other and state._packed()[1] is other.quant_state.absmax
    assert state.resident_bytes()["int8"] == 0


needs_card = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason = "needs a card newer than sm75",
)


def _packed(rows, cols, nested):
    import bitsandbytes as bnb

    g = torch.Generator().manual_seed(rows + cols)
    weight = torch.randn(rows, cols, generator = g) * 0.02
    layer = bnb.nn.Linear4bit(
        cols,
        rows,
        bias = False,
        compute_dtype = torch.bfloat16,
        quant_type = "nf4",
        compress_statistics = nested,
    )
    layer.weight = bnb.nn.Params4bit(
        weight, requires_grad = False, quant_type = "nf4", compress_statistics = nested
    )
    layer = layer.cuda()
    layer.weight.quant_state.dtype = torch.bfloat16
    return layer


@needs_card
@pytest.mark.gpu
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("rows, cols", [(130, 128), (257, 384), (512, 1280), (2048, 2560)])
def test_codes_from_one_kernel(rows, cols, nested):
    import bitsandbytes as bnb

    layer = _packed(rows, cols, nested)
    assert AU.nf4_at_use_refusal(layer, layer.weight.device) is None
    state = AU.Int8NF4AtUseState(layer.weight, layer.weight.device)
    q, s = AU.nf4_codes(*state._packed())
    layer.weight.quant_state.dtype = torch.float32  # the true values: bf16 ones favour the codes made from them
    dense = bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state)
    assert dense.dtype == torch.float32
    q0, s0 = IL.quantize_rotated_rows(dense.bfloat16())
    assert torch.allclose(s, s0, rtol = 0.01)
    assert (q.int() - q0.int()).abs().max() <= 1

    def error(codes, scales):
        return (IL.dequantize_weight(codes, scales, torch.float32) - dense).norm() / dense.norm()

    assert error(q, s) <= error(q0, s0) * 1.01


@needs_card
@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [False, True])
def test_products_and_gradients(compiled):
    layer = _packed(512, 1280, True)
    x = torch.randn(600, 1280, device = "cuda", dtype = torch.bfloat16)
    A = torch.randn(8, 1280, device = "cuda", dtype = torch.bfloat16) * 0.01
    B = torch.randn(512, 8, device = "cuda", dtype = torch.bfloat16) * 0.01
    dy = torch.randn(600, 512, device = "cuda", dtype = torch.bfloat16)
    state = AU.Int8NF4AtUseState(layer.weight, layer.weight.device)
    dense = IL._nf4_dense(layer.weight, layer.weight.quant_state, layer.weight.device).float()

    def run(x, dy):
        W = state.proxy
        y = state.lora_first(x, W, x @ A.t(), B.t(), 2.0)
        plain = state.matmul(x, W)
        delta = state.dgrad_accum(dy, W, (dy @ B) @ A)
        back = state.matmul(dy, W.t())
        return y, plain, delta, back

    if compiled:
        run = torch.compile(run)
    made = IL.INT8_LORA_STATS["quantize_at_use"]
    y, plain, delta, back = run(x, dy)
    assert IL.INT8_LORA_STATS["quantize_at_use"] - made == 4
    X, D = x.float(), dy.float()
    for got, want in (
        (y, X @ dense.t() + 2.0 * (X @ A.float().t()) @ B.float().t()),
        (plain, X @ dense.t()),
        (delta, D @ dense + (D @ B.float()) @ A.float()),
        (back, D @ dense),
    ):
        assert (got.float() - want).norm() / want.norm() < 0.02


@needs_card
@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [False, True])
def test_no_codes_live_from_the_forward_to_the_backward(compiled):
    layer = _packed(4096, 8192, True)
    IL.attach_int8_nf4_base(layer, offload = False, at_use = layer.weight.device)
    x = torch.randn(1, 64, 8192, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    dense = IL._nf4_dense(layer.weight, layer.weight.quant_state, layer.weight.device).float()
    run = torch.compile(lambda x: layer(x) * 1.0) if compiled else layer
    run(x).sum().backward()
    x.grad = None
    before = torch.cuda.memory_allocated()
    y = run(x)
    assert torch.cuda.memory_allocated() - before < 4096 * 8192 // 4
    y.sum().backward()
    want = dense.sum(0)
    assert (x.grad[0, 0].float() - want).norm() / want.norm() < 0.03
