# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""UNSLOTH_GGUF_LORA_INT8=1: a packed GGUF LoRA base runs its frozen GEMMs on the rotated int8 kernels (dispatch,
fallback, eager preparation and its GPU memory check; CPU, with the int8 kernels stubbed)."""

import types

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _packed_linear(rows = 256, cols = 256):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(0).integers(
        0, 256, size = (rows * cols // elems, size), dtype = np.uint8
    )
    raw[:, 0:2] = np.array([1e-3], dtype = np.float16).view(np.uint8)
    packed = torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, cols, rows, compute_dtype = torch.float32)


class _Fake:
    """Stand-in for kernels.int8_lora: records calls, returns the dense product (+ delta)."""

    _MIN_ROWS = 4

    def __init__(self):
        self.calls = []

    def quantize_weight(self, w):
        self.calls.append("quantize")
        return w.clone(), torch.ones(w.shape[0])

    def int8_lora_fwd(
        self,
        x,
        wq,
        ws,
        delta = None,
    ):
        self.calls.append("fwd" if delta is None else "fwd+delta")
        y = x @ wq.t()
        return y if delta is None else y + delta

    def int8_lora_dgrad(self, dy, wq, ws, wqt, delta):
        self.calls.append("dgrad" if delta is None else "dgrad+delta")
        y = dy @ wq
        return y if delta is None else y + delta


@pytest.fixture
def fake(monkeypatch):
    k = _Fake()
    monkeypatch.setattr(gp, "_int8_kernels", lambda: k)
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8", True)
    monkeypatch.setattr(gp, "_gguf_int8_refusal", lambda module: None)
    # CPU tensors stand in for CUDA ones
    monkeypatch.setattr(
        gp.GgufInt8PackedState,
        "_int8",
        lambda self, X: X.dtype == torch.float32
        and X.numel() // X.shape[-1] >= k._MIN_ROWS
        and self._codes() is not None,
    )
    return k


def test_state_class_follows_the_switch(monkeypatch, fake):
    m = _packed_linear()
    assert type(m.mxfp4_quant_state()) is gp.GgufInt8PackedState
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8", False)
    assert type(m.mxfp4_quant_state()) is gp.GgufPackedState


def test_refused_layers_keep_the_packed_state(monkeypatch, fake):
    monkeypatch.setattr(gp, "_gguf_int8_refusal", lambda module: "permuted input")
    assert type(_packed_linear().mxfp4_quant_state()) is gp.GgufPackedState


def test_dispatch_and_fallback(fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    w = m.dequantize_weight(torch.float32)
    W = m.weight_packed
    X = torch.randn(8, 256)
    dY = torch.randn(8, 256)
    torch.testing.assert_close(st.matmul(X, W), X @ w.t())
    torch.testing.assert_close(st.matmul(dY, W.t()), dY @ w)
    XA, Bt = torch.randn(8, 4), torch.randn(4, 256)
    torch.testing.assert_close(st.lora_first(X, W, XA, Bt, 0.5), X @ w.t() + 0.5 * XA @ Bt)
    d = torch.randn(8, 256)
    torch.testing.assert_close(st.dgrad_accum(dY, W, d.clone()), dY @ w + d)
    torch.testing.assert_close(st.dgrad(dY, W), dY @ w)
    assert fake.calls == ["quantize", "fwd", "dgrad", "fwd+delta", "dgrad+delta", "dgrad"]
    # under the row floor: the packed path, no int8 call
    fake.calls.clear()
    plain = gp.GgufPackedState(m)
    torch.testing.assert_close(st.matmul(X[:2], W), plain.matmul(X[:2], W))
    torch.testing.assert_close(st.dgrad(dY[:2], W), plain.matmul(dY[:2], W.t()))
    assert fake.calls == []


def test_traced_code_never_quantizes(monkeypatch, fake):
    m = _packed_linear()
    st = m.mxfp4_quant_state()
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    assert st._codes() is None and fake.calls == []
    monkeypatch.setattr(gp, "_compiling", lambda: False)
    assert st._codes() is not None and fake.calls == ["quantize"]
    # prepared codes are read under tracing
    monkeypatch.setattr(gp, "_compiling", lambda: True)
    assert st._codes() is not None and fake.calls == ["quantize"]


class _Lora(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base


def test_prepare_quantizes_lora_bases_once(monkeypatch, fake):
    bases = [_packed_linear(), _packed_linear()]
    model = nn.ModuleList(
        [_Lora(b) for b in bases] + [_packed_linear()]
    )  # the last one has no LoRA
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 40, 1 << 40))
    assert gp.prepare_gguf_int8(model) == 2
    assert fake.calls == ["quantize", "quantize"]
    assert gp.prepare_gguf_int8(model) == 0  # already prepared


def test_prepare_skips_when_the_codes_do_not_fit(monkeypatch, fake, capsys):
    base = _packed_linear()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (1 << 20, 1 << 40))
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(base)])) == 0
    assert "stays as is" in capsys.readouterr().out
    assert fake.calls == []
    assert type(base.mxfp4_quant_state()) is gp.GgufPackedState


def test_prepare_is_a_no_op_when_off(monkeypatch, fake):
    monkeypatch.setattr(gp, "_GGUF_LORA_INT8", False)
    assert gp.prepare_gguf_int8(nn.ModuleList([_Lora(_packed_linear())])) == 0
    assert fake.calls == []
