# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy

import pytest
import torch

from unsloth.models import gguf_packed as gp

E, H, K = 5, 64, 256  # experts, rows of each half, columns
PAIRS = [("IQ2_S", "IQ2_XXS"), ("IQ2_XXS", "IQ2_S"), ("Q4_K", "Q5_K"), ("IQ2_XXS", "Q8_0")]


def _skip():
    if gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")


def _stack(
    first,
    second,
    device = "cpu",
    K = K,
):
    from unsloth_zoo.gguf_kernels import GGMLType, dequantize_reference
    from unsloth_zoo.gguf_kernels.testing import random_packed

    types = [int(getattr(GGMLType, name)) for name in (first, second)]
    halves = [
        random_packed(t, E * H, K, seed = i, special = False).view(E, H, -1)
        for i, t in enumerate(types)
    ]
    dense = torch.cat(
        [
            dequantize_reference(h.reshape(-1), t, (E * H, K), torch.float32).view(E, H, K)
            for h, t in zip(halves, types)
        ],
        dim = 1,
    )
    width = max(h.shape[-1] for h in halves)
    data = torch.cat([torch.nn.functional.pad(h, (0, width - h.shape[-1])) for h in halves], dim = 1)
    param = gp.gguf_expert_param_class()(
        data.to(device),
        ggml_type = gp._halves_type(*types),
        packed_cols = K,
        packed_dtype = torch.float32,
    )
    return param, dense.to(device)


@pytest.mark.parametrize("pair", PAIRS)
def test_decodes_to_both_halves(pair):
    _skip()
    param, dense = _stack(*pair)
    assert param._original_shape == dense.shape == (E, 2 * H, K)
    assert torch.equal(param.dequantize(dtype = torch.float32), dense)
    assert torch.equal(param.dequantize_experts(1, 3, dtype = torch.float32), dense[1:3])
    clone = copy.deepcopy(param)
    assert clone.ggml_type == param.ggml_type and torch.equal(clone.data, param.data)


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("transpose_b", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_product(pair, transpose_b, device):
    _skip()
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    param, dense = _stack(*pair, device = device)
    counts = torch.tensor([3, 0, 17, 1, 8], device = device)
    rows = int(counts.sum())
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    x = torch.randn(rows, K if transpose_b else 2 * H, device = device, dtype = dtype)
    got = param.packed_grouped_mm(x, counts, transpose_b)
    if got is None:
        pytest.skip("no grouped kernel here")
    owner = torch.repeat_interleave(torch.arange(E, device = device), counts)
    w = dense[owner]
    want = torch.einsum("mk,mnk->mn" if transpose_b else "mn,mnk->mk", x.float(), w)
    assert got.dtype == dtype and got.shape == want.shape
    torch.testing.assert_close(got.float(), want, rtol = 0, atol = 2e-2 * float(want.abs().max()))


def test_a_written_token_does_not_copy_the_stack(monkeypatch):
    _skip()
    from real_accelerator import has_real_cuda

    if not has_real_cuda() or torch.version.cuda is None:
        pytest.skip("needs an NVIDIA GPU")
    from unsloth.kernels import packed_experts_cuda as few

    monkeypatch.setattr(few, "_ENV", "all")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(False) else torch.float16
    param, dense = _stack("IQ2_XXS", "IQ2_XS", device = "cuda", K = 2048)
    counts = torch.tensor([1, 0, 2, 0, 0], device = "cuda")
    x = torch.randn(3, 2048, device = "cuda", dtype = dtype)
    copied, copies = param._halves, []
    monkeypatch.setattr(type(param), "_halves", lambda self, c: copies.append(1) or copied(c))
    before = few.STATS["calls"]
    with torch.no_grad():
        got = param.packed_grouped_mm(x, counts, True)
    assert few.STATS["calls"] - before == 2 and not copies
    want = torch.einsum("mk,mnk->mn", x.float(), dense[torch.tensor([0, 2, 2])])
    torch.testing.assert_close(got.float(), want, rtol = 0, atol = 2e-2 * float(want.abs().max()))


def test_type_codes():
    types = {name: t for t, name in gp._ref.GGML_TYPE_NAMES.items()}
    wide, narrow = types["IQ2_S"], types["IQ2_XXS"]
    code = gp._halves_type(wide, narrow)
    assert gp._type_halves(code) == (wide, narrow) and gp._type_halves(narrow) is None
    assert (
        gp._expert_row_bytes(code, 2560)
        == gp._expert_row_bytes(wide, 2560)
        > gp._expert_row_bytes(narrow, 2560)
    )
    assert gp._expert_type_name(code) == "IQ2_S + IQ2_XXS"
