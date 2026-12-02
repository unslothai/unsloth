# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image: the int8 row pad (``H3ImageRowPad``) wraps int8 Linears only. fp8 (torchao Float8Tensor) GEMMs
have no row floor, so their Linears stay bare and the packed sequence is not copied by ``torch.cat`` on every call."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("diffusers")


@pytest.fixture(scope = "module")
def h3i():
    try:
        from core.inference import diffusion_minimax_h3_image
    except Exception as exc:  # noqa: BLE001 -- a diffusers build without the pipeline base
        pytest.skip(f"MiniMax-H3-Image module unavailable: {exc}")
    return diffusion_minimax_h3_image


def _float8_linear(k = 64, n = 32):
    """A per-row fp8 Linear as torchao's fp8 config builds it; built directly so it runs on CPU."""
    try:
        from torchao.quantization import PerRow
        from torchao.quantization.quantize_.workflows.float8.float8_tensor import (
            Float8Tensor,
            QuantizeTensorToFloat8Kwargs,
        )
    except Exception as exc:  # noqa: BLE001 -- older torchao layout
        pytest.skip(f"torchao Float8Tensor unavailable: {exc}")
    torch.manual_seed(0)
    linear = torch.nn.Linear(k, n, bias = False).to(torch.bfloat16)
    weight = Float8Tensor.from_hp(
        linear.weight.detach(),
        granularity = PerRow(),
        act_quant_kwargs = QuantizeTensorToFloat8Kwargs(granularity = PerRow()),
    )
    linear.weight = torch.nn.Parameter(weight, requires_grad = False)
    return linear


def _int8_linear(k = 256, n = 64):
    from torchao.quantization import quantize_

    from core.inference.diffusion_transformer_quant import _make_quant_config

    block = torch.nn.Sequential(torch.nn.Linear(k, n, bias = False)).to(torch.bfloat16)
    quantize_(block, _make_quant_config("int8"))
    return block[0]


def _block(**linears):
    attn = torch.nn.Module()
    for name, linear in linears.items():
        setattr(attn, name, linear)
    block = torch.nn.Module()
    block.attn = attn
    return block


def test_the_fp8_linear_is_per_row_and_would_have_been_padded(h3i):
    from core.inference.diffusion_quant_pad import (
        activation_granularity_is_per_row,
        is_quantized_linear,
    )

    linear = _float8_linear()
    # the premise: the pad's own eligibility test accepts it
    assert is_quantized_linear(linear)
    assert activation_granularity_is_per_row(linear) is True


def test_fp8_linears_are_not_wrapped_in_the_row_pad(h3i):
    block = _block(to_q = _float8_linear(), to_k = _float8_linear())
    assert h3i.wrap_row_multiple(block, ["attn.to_q", "attn.to_k"]) == 0
    assert type(block.attn.to_q).__name__ != "H3ImageRowPad"
    assert type(block.attn.to_k).__name__ != "H3ImageRowPad"


def test_restore_row_pads_leaves_fp8_linears_bare(h3i):
    transformer = torch.nn.Module()
    transformer.transformer_blocks = torch.nn.ModuleList([_block(to_q = _float8_linear())])
    assert h3i.restore_row_pads(transformer) == 0
    assert type(transformer.transformer_blocks[0].attn.to_q).__name__ != "H3ImageRowPad"


def test_int8_linears_keep_the_row_pad(h3i):
    block = _block(to_q = _int8_linear(), to_v = torch.nn.Linear(16, 16))
    # the dense Linear is skipped as before; the int8 one (torch._int_mm row floor) is padded
    assert h3i.wrap_row_multiple(block, ["attn.to_q", "attn.to_v"]) == 1
    assert type(block.attn.to_q).__name__ == "H3ImageRowPad"
    assert type(block.attn.to_v).__name__ == "Linear"


def test_mixed_block_pads_only_the_int8_linears(h3i):
    block = _block(to_q = _int8_linear(), to_k = _float8_linear(256, 64))
    assert h3i.wrap_row_multiple(block, ["attn.to_q", "attn.to_k"]) == 1
    assert type(block.attn.to_q).__name__ == "H3ImageRowPad"
    assert type(block.attn.to_k).__name__ != "H3ImageRowPad"


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.version, "hip", None) is not None
    or torch.cuda.get_device_capability() < (8, 9),
    reason = "fp8 GEMM needs CUDA sm89+ (torchao refuses gfx1151 and other non-MI300 ROCm cards)",
)
@pytest.mark.parametrize("m", [17, 31, 257, 4111, 4127, 4128])
def test_bare_fp8_linear_matches_the_padded_one_bit_for_bit(h3i, m):
    from torchao.quantization import quantize_

    from core.inference.diffusion_transformer_quant import _make_quant_config

    torch.manual_seed(0)
    block = torch.nn.Sequential(torch.nn.Linear(512, 256, bias = False)).to("cuda", torch.bfloat16)
    quantize_(block, _make_quant_config("fp8"))
    bare = block[0]
    padded = h3i._row_pad_class()(bare)
    x = torch.randn(1, m, 512, device = "cuda", dtype = torch.bfloat16)
    x[0, 0] *= 40  # a large-amplitude row beside ordinary ones: per-row scales stay per row
    with torch.no_grad():
        assert torch.equal(bare(x), padded(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU (CUDA or ROCm)")
def test_int8_linear_keeps_the_row_pad_on_the_device(h3i):
    from torchao.quantization import quantize_

    from core.inference.diffusion_transformer_quant import _make_quant_config

    torch.manual_seed(0)
    block = torch.nn.Sequential(torch.nn.Linear(256, 64, bias = False)).to("cuda", torch.bfloat16)
    ref_weight = block[0].weight.detach().float().clone()
    quantize_(block, _make_quant_config("int8"))
    assert h3i.wrap_row_multiple(block, ["0"]) == 1
    assert type(block[0]).__name__ == "H3ImageRowPad"
    seen = []
    block[0].inner.register_forward_pre_hook(lambda m, a: seen.append(a[0].shape[0]))
    x = torch.randn(1, 37, 256, device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        got = block[0](x)
    assert seen == [64] and got.shape == (1, 37, 64)
    want = x.float() @ ref_weight.t()
    rel = float((got.float() - want).norm() / want.norm())
    assert rel < 0.05, rel
