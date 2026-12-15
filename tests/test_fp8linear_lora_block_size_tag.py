# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A transformers FP8Linear with a non 128 x 128 block_size must hand that block size to the fused LoRA kernels."""

import inspect
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason = "no float8 dtype")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _quant(out_f, in_f, block):
    g = torch.Generator().manual_seed(out_f * 13 + in_f + block[0])
    w = torch.randn(out_f, in_f, generator = g) * 0.05
    s = torch.rand(-(-out_f // block[0]), -(-in_f // block[1]), generator = g) * 1e-3 + 5e-4
    expanded = s.repeat_interleave(block[0], 0)[:out_f].repeat_interleave(block[1], 1)[:, :in_f]
    q = (w / expanded).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, s, q.float() * expanded


def _lora_proj(
    block,
    out_f = 256,
    in_f = 384,
):
    FP8Linear = pytest.importorskip("transformers.integrations.finegrained_fp8").FP8Linear
    kwargs = dict(in_features = in_f, out_features = out_f, block_size = block)
    params = inspect.signature(FP8Linear.__init__).parameters
    kwargs["has_bias" if "has_bias" in params else "bias"] = False
    layer = FP8Linear(**kwargs)
    q, s, ref = _quant(out_f, in_f, block)
    layer.weight = torch.nn.Parameter(q, requires_grad = False)
    layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad = False)
    proj = torch.nn.Module()
    proj.base_layer = layer
    proj.merged = False
    proj.disable_adapters = True
    return proj, ref


def test_imports_this_tree():
    from unsloth.kernels import utils
    assert Path(utils.__file__).resolve().is_relative_to(REPO_ROOT)


@pytest.mark.parametrize("getter", ["get_lora_parameters", "get_lora_parameters_bias"])
@pytest.mark.parametrize("block", [[64, 128], [128, 64]])
def test_non_128_block_size_reaches_the_kernels(getter, block):
    from unsloth.kernels import utils
    from unsloth.kernels.fp8 import fp8_linear

    proj, ref = _lora_proj(block)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proj.to(device)
    ref = ref.to(device)
    W, W_quant = getattr(utils, getter)(proj)[:2]
    assert getattr(W, "block_size", None) == block
    assert getattr(W_quant, "block_size", None) == block
    # LoRA_MLP backward multiplies by W.t(): the dequantized product must use the layer's blocks.
    X = torch.randn(4, ref.shape[0], dtype = torch.bfloat16, device = device)
    out = fp8_linear(X, W.t(), W_quant)
    torch.testing.assert_close(out.float(), X.float() @ ref, rtol = 2e-2, atol = 2e-2)
    if device == "cuda":
        # The forward runs the block kernel, which also quantizes X to FP8: compare relative norms.
        X = torch.randn(4, ref.shape[1], dtype = torch.bfloat16, device = device)
        out = fp8_linear(X, W, W_quant).float()
        expected = X.float() @ ref.t()
        assert ((out - expected).norm() / expected.norm()).item() < 0.1


@pytest.mark.parametrize("getter", ["get_lora_parameters", "get_lora_parameters_bias"])
def test_128_block_size_stays_untagged(getter):
    # The default needs no tag, and a tag would only add a torch.compile guard on the hot path.
    from unsloth.kernels import utils

    proj, _ = _lora_proj([128, 128])
    W, W_quant = getattr(utils, getter)(proj)[:2]
    assert getattr(W, "block_size", None) is None
    assert getattr(W_quant, "block_size", None) is None
