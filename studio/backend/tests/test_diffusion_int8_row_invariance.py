# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Batched INT8 W8A8 rows must not depend on their neighbours (batching gate G2a).

At a fixed execution shape, changing only the other images' activations (another seed, x100, one x100 outlier token,
all zero) must leave the target image's INT8 Linear output bit-identical: activation scales are per row (token), the
int32 accumulation is exact, and no statistic is shared across rows. A change of batch shape (M) may pick another
kernel; that is measured separately and not asserted here.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
nn = torch.nn

from core.inference import diffusion_transformer_quant as tq  # noqa: E402

FAMILY = "flux.2-klein"
SCHEME = "int8"
TOKENS = 64
BATCH = 4


class _KleinLike(nn.Module):
    """Linears named like FLUX.2 klein's rotated ones (ConvRot group 256 needs K % 256 == 0)."""

    def __init__(
        self,
        dim: int = 512,
        hidden: int = 1536,
    ) -> None:
        super().__init__()
        self.context_embedder = nn.Linear(dim, dim)
        self.ff = nn.Module()
        self.ff.linear_in = nn.Linear(dim, hidden, bias = False)
        self.ff.linear_out = nn.Linear(hidden, dim, bias = False)

    def forward(self, x):
        h = self.context_embedder(x)
        g = self.ff.linear_in(h)
        return self.ff.linear_out(torch.nn.functional.silu(g))


def _quantized(device: str = "cpu") -> nn.Module:
    from torchao.quantization import quantize_

    torch.manual_seed(0)
    model = _KleinLike().to(torch.bfloat16)
    filter_fn = tq.make_filter_fn(
        tq.DEFAULT_MIN_LINEAR_FEATURES,
        exclude_name_tokens = tq.exclude_tokens_for_scheme(SCHEME, FAMILY) + ("lora_",),
        require_divisible = tq.divisible_for_scheme(SCHEME),
    )
    rotated = tq.apply_runtime_convrot(model, SCHEME, FAMILY, filter_fn)
    assert len(rotated) == 3, rotated
    quantize_(model, tq._make_quant_config(SCHEME), filter_fn = filter_fn)
    return model.to(device).eval()


def _batch(seed: int, device: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH, TOKENS, 512, generator = g).to(torch.bfloat16).to(device)


def _neighbour_cases(x: torch.Tensor) -> dict:
    other = _batch(99, x.device)
    cases = {}
    a = x.clone()
    a[1:] = other[1:]
    cases["other_seed"] = a
    b = x.clone()
    b[1:] *= 100
    cases["x100"] = b
    c = x.clone()
    c[3, 5] *= 100  # one outlier token in one neighbour
    cases["one_outlier_token_x100"] = c
    d = x.clone()
    d[1:] = 0
    cases["zero"] = d
    return cases


def _assert_row0_invariant(model: nn.Module, x: torch.Tensor) -> None:
    with torch.no_grad():
        ref = model(x)[0].clone()
        again = model(x)[0]
        # same-shape noise floor first: a re-run of the identical batch must be bit-identical
        assert torch.equal(ref, again)
        for name, xi in _neighbour_cases(x).items():
            got = model(xi)[0]
            assert torch.equal(
                got, ref
            ), f"{name}: row 0 moved by {float((got.float() - ref.float()).abs().max())}"


def test_int8_convrot_rows_ignore_neighbours_cpu():
    model = _quantized("cpu")
    _assert_row0_invariant(model, _batch(1, "cpu"))


def test_int8_activation_scales_are_per_row_cpu():
    from core.inference.diffusion_convrot_quant import rotquant_reference

    x = _batch(1, "cpu").reshape(-1, 512)
    q, s = rotquant_reference(x, 256, "v2")
    y = x.clone()
    y[TOKENS:] *= 100  # every row of images 1..3
    q2, s2 = rotquant_reference(y, 256, "v2")
    assert torch.equal(q[:TOKENS], q2[:TOKENS]) and torch.equal(s[:TOKENS], s2[:TOKENS])
    assert not torch.equal(s[TOKENS:], s2[TOKENS:])  # the neighbours' own scales did move


@pytest.mark.gpu
def test_int8_studio_gemm_rows_ignore_neighbours_cuda(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip(reason = "requires a CUDA device for the Studio int8 kernels")
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_gemm as g

    # force the Studio kernels on any sm80+ card (the swap would keep the stock path on an untuned arch)
    monkeypatch.setenv(g.INT8_GEMM_ENV, "force")
    monkeypatch.setenv(cq.INT8_ROTQUANT_ENV, "force")
    model = _quantized("cuda")
    if not g.install(model):
        pytest.skip(
            reason = "Studio int8 GEMM is not installable on this card or Triton build (stock path would run)"
        )
    calls, rotq = g.call_count(), cq.rotquant_call_count()
    _assert_row0_invariant(model, _batch(1, "cuda"))
    # the Studio GEMM and the fused rotation + act quant really ran (no silent stock fallback)
    assert g.call_count() > calls
    assert cq.rotquant_call_count() > rotq
