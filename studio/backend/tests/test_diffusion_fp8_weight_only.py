# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FamilyProfile.fp8_weight_only_tokens: after fp8 quantisation the named Linears hold their dequantised fp8 weight as
dense bf16 (no activation quant); other Linears, other schemes and other families are untouched."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")

import core.inference.diffusion_transformer_quant as tq  # noqa: E402

FAMILY = "qwen-image-2.1"


def test_imports_own_tree():
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    assert os.path.realpath(tq.__file__).startswith(root + os.sep), tq.__file__


def _fp8(w):
    from torchao.quantization import Float8Tensor
    from torchao.quantization.granularity import PerRow
    return torch.nn.Parameter(Float8Tensor.from_hp(w, granularity = PerRow()), requires_grad = False)


class _Dit(torch.nn.Module):
    """The Qwen-Image-2.1 names the tokens target, plus a block Linear that must stay fp8."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)

        def lin(i, o):
            m = torch.nn.Linear(i, o, bias = False, dtype = torch.bfloat16)
            m.weight = _fp8(torch.randn(o, i, generator = g).to(torch.bfloat16))
            return m

        self.modulation = torch.nn.Sequential(torch.nn.SiLU(), lin(32, 96))
        self.norm_out = torch.nn.Module()
        self.norm_out.linear = lin(32, 64)
        self.time_text_embed = torch.nn.Module()
        self.time_text_embed.timestep_embedder = torch.nn.Module()
        self.time_text_embed.timestep_embedder.linear_2 = lin(32, 32)
        self.block = torch.nn.Module()
        self.block.to_q = lin(32, 32)


KEPT = ("modulation.1", "norm_out.linear", "time_text_embed.timestep_embedder.linear_2")


def test_family_declares_tokens():
    assert tq._FP8_FAMILY_WEIGHT_ONLY_NAME_TOKENS[FAMILY] == (
        "modulation",
        "norm_out",
        "time_text_embed",
    )


def test_fp8_named_linears_become_dense_dequantised():
    dit = _Dit()
    want = {n: dict(dit.named_modules())[n].weight.dequantize() for n in KEPT}
    done = tq.apply_fp8_weight_only(dit, tq.TQ_FP8, FAMILY)
    assert sorted(done) == sorted(KEPT)
    mods = dict(dit.named_modules())
    for n in KEPT:
        w = mods[n].weight
        assert type(w) is torch.nn.Parameter and w.dtype == torch.bfloat16 and not w.requires_grad
        assert torch.equal(w.data, want[n])
    assert type(mods["block.to_q"].weight).__name__ == "Float8Tensor"
    # idempotent: a second post-quant pass (cache reload, re-finalise) finds nothing left to convert
    assert tq.apply_fp8_weight_only(dit, tq.TQ_FP8, FAMILY) == ()


def test_zero_row_guard_site_applies_it():
    dit = _Dit()
    tq.apply_zero_row_guard(dit, tq.TQ_FP8, FAMILY)
    assert type(dict(dit.named_modules())["modulation.1"].weight).__name__ == "Parameter"


@pytest.mark.parametrize(
    "scheme, family",
    [
        ("int8", FAMILY),
        ("mxfp8", FAMILY),
        ("nvfp4", FAMILY),
        ("fp8", "qwen-image"),
        ("fp8", "flux.1"),
        ("fp8", None),
    ],
)
def test_other_schemes_and_families_untouched(scheme, family):
    dit = _Dit()
    assert tq.apply_fp8_weight_only(dit, scheme, family) == ()
    assert all(
        type(m.weight).__name__ == "Float8Tensor"
        for n, m in dit.named_modules()
        if isinstance(m, torch.nn.Linear)
    )
