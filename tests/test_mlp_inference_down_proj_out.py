# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""fast_swiglu_inference / fast_geglu_inference reuse `up` as down_proj's output buffer only when it is wide
enough: with intermediate_size < hidden_size, up[..., :hidden] is narrower than down_proj's output and the GEMV,
bitsandbytes gemm_4bit and stand-in rows paths write or copy into it (a size mismatch error on T4 at every batch)."""

import types

import pytest
import torch

llama = pytest.importorskip("unsloth.models.llama")
gemma = pytest.importorskip("unsloth.models.gemma")


@pytest.mark.parametrize(
    "module, fn", [(llama, "fast_swiglu_inference"), (gemma, "fast_geglu_inference")]
)
@pytest.mark.parametrize("hidden, intermediate", [(64, 32), (32, 64), (48, 48)])
@pytest.mark.parametrize("bsz", [1, 5])
def test_down_proj_out_matches_its_output(monkeypatch, module, fn, hidden, intermediate, bsz):
    torch.manual_seed(0)
    mlp = types.SimpleNamespace(
        gate_proj = torch.nn.Linear(hidden, intermediate, bias = False),
        up_proj = torch.nn.Linear(hidden, intermediate, bias = False),
        down_proj = torch.nn.Linear(intermediate, hidden, bias = False),
    )
    outs = []

    def fast_linear_forward(
        proj,
        X,
        temp_lora = None,
        out = None,
    ):
        result = proj(X)
        outs.append(out)
        # The decode kernels write `out` in place: it must have the result's shape.
        return result if out is None else out.copy_(result)

    monkeypatch.setattr(module, "fast_linear_forward", fast_linear_forward)
    X = torch.randn(bsz, 1, hidden)
    with torch.no_grad():
        y = getattr(module, fn)(mlp, X)
        act = (
            torch.nn.functional.silu
            if module is llama
            else (lambda t: torch.nn.functional.gelu(t, approximate = "tanh"))
        )
        ref = mlp.down_proj(act(mlp.gate_proj(X)) * mlp.up_proj(X))
    torch.testing.assert_close(y, ref)
    # The buffer is still reused where it fits.
    assert (outs[-1] is not None) == (intermediate >= hidden)
