# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""int4 expert-stack export values: one FP32 scratch per call, bit-identical to the out-of-place formula, and the
master weight is never written (CPU)."""

import importlib.util
import pathlib

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

_SPEC = importlib.util.spec_from_file_location(
    "qat_expert_stacks",
    pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "qat_expert_stacks.py",
)
qes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qes)


def _reference(w, group_size):
    # The previous out-of-place formula: every step allocates a new full-size FP32 tensor.
    grouped = w.to(torch.float32).view(w.shape[0], -1, group_size)
    max_val = torch.amax(grouped, dim = -1, keepdim = True)
    min_val = torch.amin(grouped, dim = -1, keepdim = True)
    scale = torch.clamp(max_val - min_val, min = 1e-6) / 15
    zero_point = min_val + scale * 8
    codes = torch.round((grouped - min_val) / scale).clamp(0, 15) - 8
    out = codes * qes._round_to(scale, w.dtype) + qes._round_to(zero_point, w.dtype)
    return out.view(w.shape).to(w.dtype)


class _FullSizeFloat32(TorchDispatchMode):
    def __init__(self, numel):
        super().__init__()
        self.numel, self.new = numel, 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        seen = {a.untyped_storage().data_ptr() for a in args if isinstance(a, torch.Tensor)}
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.numel() == self.numel:
                self.new += (
                    t.untyped_storage().data_ptr() not in seen
                )  # not an in-place result or a view
        return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 128])
def test_int4_export_values_match_reference_bitwise(dtype, group_size):
    torch.manual_seed(0)
    w = (torch.randn(5, 256, 384) * 0.05).to(dtype)
    w[1, :3] = 0.25  # constant groups hit the scale clamp
    before = w.clone()
    got = qes._int4_export_values(w, group_size)
    assert got.dtype == dtype and got.shape == w.shape
    assert torch.equal(got, _reference(w, group_size))
    assert torch.equal(
        w, before
    )  # FP32 masters included: the in-place steps never touch the weight


def test_int4_export_values_reuse_one_float32_buffer():
    w = torch.randn(4, 128, 256, dtype = torch.bfloat16)
    mode = _FullSizeFloat32(w.numel())
    with mode:
        qes._int4_export_values(w, 128)
    # One FP32 scratch carries the codes through every step (the out-of-place chain made eight).
    assert mode.new == 1, mode.new
