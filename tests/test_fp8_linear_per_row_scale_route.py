# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An FP8Linear can hold per-channel scales: a compressed-tensors "channel" FP8 checkpoint rebuilt from vLLM's
state dict (fast_inference) keeps its (out_features, 1) scale in weight_scale_inv. Its forward went to the block
kernels, which raised "is not compatible with block size [128, 128]" on the first forward."""

from pathlib import Path

import pytest
import torch

from unsloth.kernels import fp8 as F8

REPO_ROOT = Path(__file__).resolve().parents[1]


def _row_weights(out_f, in_f):
    g = torch.Generator().manual_seed(out_f * 7 + in_f)
    w = (torch.randn(out_f, in_f, generator = g) * 2).to(torch.float8_e4m3fn)
    s = torch.rand(out_f, 1, generator = g) + 0.5
    return w, s


def _block_weights(
    out_f,
    in_f,
    block = (128, 128),
):
    g = torch.Generator().manual_seed(out_f * 11 + in_f)
    w = (torch.randn(out_f, in_f, generator = g) * 2).to(torch.float8_e4m3fn)
    s = torch.rand(-(-out_f // block[0]), -(-in_f // block[1]), generator = g) + 0.5
    return w, s


def _layer(
    w,
    s,
    bias = None,
    block = (128, 128),
):
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad = False)
    layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad = False)
    layer.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad = False)
    layer.block_size = list(block)
    return layer


def _row_reference(X, w, s):
    return X @ (w.float() * s.float()).to(X.dtype).t()


def test_imports_this_tree():
    assert Path(F8.__file__).resolve().is_relative_to(REPO_ROOT)


@pytest.mark.parametrize(
    "out_f, in_f",
    [
        (1024, 1152),  # Gemma 3 1B q_proj, the shape that failed
        (1152, 1024),  # Gemma 3 1B o_proj (out > in)
        (256, 64),  # in_features < 128: a per-row scale, not a one-column block grid
    ],
)
def test_fp8linear_per_row_scale_takes_rowwise_route(monkeypatch, out_f, in_f):
    if F8.FP8Linear is None:
        pytest.skip(reason = "this transformers version has no FP8Linear class to patch")
    w, s = _row_weights(out_f, in_f)
    seen = []

    def rowwise(
        X,
        weight,
        weight_scale,
        bias = None,
    ):
        seen.append(tuple(weight_scale.shape))
        return _row_reference(X, weight, weight_scale)

    monkeypatch.setattr(F8, "fbgemm_fp8_linear", rowwise)
    bias = torch.randn(out_f)
    X = torch.randn(2, 3, in_f)
    out = F8.FP8Linear.forward(_layer(w, s, bias), X)
    assert seen == [(out_f, 1)]
    torch.testing.assert_close(out, _row_reference(X, w, s) + bias, rtol = 1e-5, atol = 1e-4)


@pytest.mark.parametrize(
    "out_f, in_f",
    [
        (256, 384),  # 2 x 3 block grid
        (256, 64),  # one-column block grid (2, 1)
        (1, 64),  # a single row: (1, 1) stays with the block / per-tensor path
    ],
)
def test_block_scales_keep_the_block_route(out_f, in_f):
    w, s = _block_weights(out_f, in_f)
    calls = []
    forward = F8.module_forward_patch(
        lambda X, W, S: calls.append("block") or X.new_zeros(*X.shape[:-1], W.shape[0]),
        "weight_scale_inv",
        lambda X, W, S: calls.append("row") or X.new_zeros(*X.shape[:-1], W.shape[0]),
    )
    forward(_layer(w, s), torch.randn(2, in_f))
    assert calls == ["block"]


def test_per_row_scale_predicate():
    assert F8._is_per_row_scale(*_row_weights(1024, 1152))
    assert not F8._is_per_row_scale(*_block_weights(1024, 1152))
    assert not F8._is_per_row_scale(*_block_weights(256, 64))
