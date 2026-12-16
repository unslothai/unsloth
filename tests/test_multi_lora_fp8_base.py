# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Batched multi-LoRA on an FP8 base (transformers FP8Linear): the base matmul must apply the weight's block
scales. Compared against an fp64 reference built from the exact fp8 codes and scales."""

from __future__ import annotations

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import multi_lora as ml

fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")


def _fp8_linear(
    out_features,
    in_features,
    block_size,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    # transformers 4.x FP8Linear rejects block_size=None (per-tensor): build with one block, then clear it.
    base = fp8.FP8Linear(
        in_features, out_features, block_size = block_size or (out_features, in_features)
    )
    base.block_size = block_size
    w = torch.randn(out_features, in_features, generator = g, dtype = torch.float64)
    if block_size is None:
        scale = (w.abs().amax() / 448.0).float()
        codes = (w / scale.double()).to(torch.float8_e4m3fn)
        dense = codes.double() * scale.double()
    else:
        bo, bi = block_size
        blocks = w.reshape(out_features // bo, bo, in_features // bi, bi)
        scale = (blocks.abs().amax(dim = (1, 3)) / 448.0).float()
        codes = (
            (blocks / scale.double()[:, None, :, None])
            .reshape(out_features, in_features)
            .to(torch.float8_e4m3fn)
        )
        dense = (codes.double().reshape(blocks.shape) * scale.double()[:, None, :, None]).reshape(
            w.shape
        )
    with torch.no_grad():
        base.weight.data = codes
        base.weight_scale_inv.data = scale
    return base, dense


@pytest.mark.parametrize(
    "shape, block_size",
    [((128, 128), (128, 128)), ((256, 128), (128, 128)), ((128, 128), (64, 64)), ((64, 32), None)],
    ids = ["one_block", "one_column_grid", "block_64", "per_tensor"],
)
def test_fp8_base_output_and_input_grad_match_fp64(shape, block_size):
    base, dense = _fp8_linear(*shape, block_size)
    layer = ml.MultiLoraLinear(base, 2, r = 4, lora_alpha = 8)
    with torch.no_grad():
        for i, B in enumerate(layer.lora_B):
            B.normal_(generator = torch.Generator().manual_seed(10 + i))
    ids = torch.tensor([0, 1])
    layer.batch = ml.MultiLoraBatch.from_adapter_ids(ids, 2, seq_len = 3)
    x = torch.randn(2, 3, shape[1], generator = torch.Generator().manual_seed(1), requires_grad = True)
    y = layer(x)
    dy = torch.randn(y.shape, generator = torch.Generator().manual_seed(2))
    y.backward(dy)
    ref, dx_ref = [], []
    for row, u in enumerate(ids.tolist()):
        weff = dense + float(layer.scales[u]) * layer.lora_B[u].double() @ layer.lora_A[u].double()
        ref.append(x[row].detach().double() @ weff.T)
        dx_ref.append(dy[row].double() @ weff)
    ref, dx_ref = torch.stack(ref), torch.stack(dx_ref)
    assert ((y.double() - ref).norm() / ref.norm()).item() < 1e-5
    assert ((x.grad.double() - dx_ref).norm() / dx_ref.norm()).item() < 1e-5
