# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest
import torch

llama = pytest.importorskip("unsloth.models.llama")
gemma = pytest.importorskip("unsloth.models.gemma")
fast_lora = pytest.importorskip("unsloth.kernels.fast_lora")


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
    assert (outs[-1] is not None) == (intermediate >= hidden)
    assert outs[-1] is None or outs[-1].is_contiguous()


class _Float32ReLU(torch.nn.Module):
    def forward(self, x):
        return x.float().relu()


@pytest.mark.parametrize(
    "module, fn, activation",
    [
        (llama, "fast_swiglu_inference", torch.nn.SiLU),
        (llama, "fast_swiglu_inference", torch.nn.ReLU),
        (llama, "fast_swiglu_inference", torch.nn.GELU),
        (llama, "fast_swiglu_inference", _Float32ReLU),
        (gemma, "fast_geglu_inference", lambda: torch.nn.GELU(approximate = "tanh")),
        (gemma, "fast_geglu_inference", torch.nn.ReLU),
        (gemma, "fast_geglu_inference", torch.nn.SiLU),
    ],
)
def test_cached_mlp_uses_the_same_activation_as_prefill(module, fn, activation):
    torch.manual_seed(0)
    mlp = types.SimpleNamespace(
        gate_proj = torch.nn.Linear(16, 32, bias = False).bfloat16(),
        up_proj = torch.nn.Linear(16, 32, bias = False).bfloat16(),
        down_proj = torch.nn.Linear(32, 16, bias = False).bfloat16(),
        act_fn = activation(),
    )
    X = torch.randn(1, 4, 16).bfloat16()

    def forward(X):
        return mlp.down_proj((mlp.act_fn(mlp.gate_proj(X)) * mlp.up_proj(X)).bfloat16())

    with torch.no_grad():
        cached = getattr(module, fn)(mlp, X[:, -1:])
        torch.testing.assert_close(cached, forward(X)[:, -1:])

    want = torch.autograd.grad(forward(X).float().sum(), mlp.gate_proj.weight)
    got = torch.autograd.grad(getattr(module, fn)(mlp, X).float().sum(), mlp.gate_proj.weight)
    torch.testing.assert_close(got, want)


def test_legacy_gemma_gelu_stays_tanh():
    """Gemma 1 configs name the exact GELU, but the model was trained with the tanh one."""
    from transformers.activations import ACT2FN

    for name in ("gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
        assert fast_lora.has_gelu_activation(types.SimpleNamespace(act_fn = ACT2FN[name]))
    for name in ("relu", "silu", "quick_gelu"):
        assert not fast_lora.has_gelu_activation(types.SimpleNamespace(act_fn = ACT2FN[name]))
