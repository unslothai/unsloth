# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""UNSLOTH_NF4_DEQUANT_CACHE auto admits GGUF packed Linears only where gguf_ops() is the torch reference decode;
on the zoo kernels they keep the packed path (the dense cache was slower there). An explicit on / cap admits any."""

import types

import numpy as np
import pytest
import torch

from unsloth.kernels import dequant_cache as dc
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


class _Cuda:
    is_cuda = True


def _gguf_model():
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.zeros((64 * 256 // elems, size), dtype = np.uint8)
    packed = torch.from_numpy(raw.reshape(64, ref.row_bytes(t, 256)).copy())
    return torch.nn.Sequential(gp.UnslothGGUFLinear.from_packed(packed, t, 256, 64))


@pytest.mark.parametrize(
    "mode, explicit, ops, admits",
    [
        ("auto", False, "reference", True),
        ("auto", False, "unsloth_zoo.gguf_kernels", False),
        ("auto", True, "unsloth_zoo.gguf_kernels", True),
        (None, False, "reference", False),
        (None, True, "unsloth_zoo.gguf_kernels", False),
    ],
)
def test_gguf_admission_gate(monkeypatch, mode, explicit, ops, admits):
    monkeypatch.setattr(dc, "_MODE", mode)
    monkeypatch.setattr(dc, "_GGUF_EXPLICIT", explicit)
    monkeypatch.setattr(dc, "_HAS_GGUF_OPS", True)
    monkeypatch.setattr(gp, "_OPS", [types.SimpleNamespace(name = ops)])
    assert gp._gguf_route(_Cuda()) is admits
    # The trainer scope (and its per-forward pre-hook) arms only when a GGUF Linear may be cached.
    assert dc._has_nf4_weights(_gguf_model()) is admits


@pytest.mark.parametrize(
    "raw, explicit",
    [
        (None, False),
        ("", False),
        ("auto", False),
        (" AUTO ", False),
        ("1", True),
        ("on", True),
        ("2.5", True),
        ("0", False),
    ],
)
def test_explicit_mode_parse(raw, explicit):
    assert dc.gguf_explicit(raw) is explicit
