# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Grouped multi-LoRA MoE runs the experts' own gate epilogue (transformers' ``_apply_gate``).

DeepSeek V4, Step 3.7 and Bailing hybrid experts clamp gate and up before act_fn(gate) * up. The grouped
parity probe samples four rows per adapter, which stay below the clamp, so a plain act_fn(gate) * up passed
the probe and then gave unclamped outputs and gradients on every later row that crossed it.
"""

from __future__ import annotations

import importlib

import pytest
import torch
import unsloth  # noqa: F401

from real_accelerator import has_real_cuda
from unsloth.kernels import multi_lora as ml

E, H, I, T, k = 4, 32, 16, 16, 2
LIMIT = 1.0


# Zoo's MoE forward launches Triton whenever CUDA is up, so on a GPU host everything runs on the GPU.
DEVICE = torch.device("cuda" if has_real_cuda() else "cpu")


def _dtype():
    """float32 where the grouped GEMM takes it (CPU, sm90+), else bfloat16 / float16 through Zoo's Triton route."""
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        if DEVICE.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        if ml._grouped_supported(DEVICE, dtype):
            return dtype
    pytest.skip(f"no grouped GEMM on {DEVICE} with torch {torch.__version__}")


def _tol(dtype):
    return dict(atol = 1e-4, rtol = 1e-4) if dtype == torch.float32 else dict(atol = 3e-2, rtol = 3e-2)


class _ClampedExperts(torch.nn.Module):
    """Fused experts in transformers' layout with a clamped SwiGLU epilogue, as DeepSeek V4."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * I, H, generator = g) * 0.3)
        self.down_proj = torch.nn.Parameter(torch.randn(E, H, I, generator = g) * 0.3)
        self.act_fn = torch.nn.SiLU()
        self.limit = LIMIT

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim = -1)
        gate = gate.clamp(max = self.limit)
        up = up.clamp(min = -self.limit, max = self.limit)
        return self.act_fn(gate) * up

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for t in range(hidden_states.shape[0]):
            for j, e in enumerate(top_k_index[t].tolist()):
                h = self._apply_gate(hidden_states[t] @ self.gate_up_proj[e].t())
                out[t] = out[t] + (h @ self.down_proj[e].t()) * top_k_weights[t, j]
        return out


def _transformers_experts(model_type):
    transformers = pytest.importorskip("transformers")
    try:
        module = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
        config = transformers.AutoConfig.for_model(model_type)
    except Exception:
        pytest.skip(f"transformers {transformers.__version__} has no {model_type}")
    cls = next(
        (
            getattr(module, name)
            for name in dir(module)
            if name.endswith("Experts") and "_apply_gate" in vars(getattr(module, name))
        ),
        None,
    )
    if cls is None:
        pytest.skip(
            f"{model_type} experts have no _apply_gate in transformers {transformers.__version__}"
        )
    config = getattr(config, "text_config", None) or config
    for name, value in dict(
        num_local_experts = E,
        n_routed_experts = E,
        hidden_size = H,
        moe_intermediate_size = I,
        intermediate_size = I,
        hidden_act = "silu",
        swiglu_limit = LIMIT,
        swiglu_limits = [LIMIT] * 4,
        num_hidden_layers = 4,
    ).items():
        try:
            setattr(config, name, value)
        except Exception:
            pass
    try:
        experts = cls(config, 0)
    except TypeError:
        experts = cls(config)
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)
        experts.gate_up_proj.copy_(torch.randn(experts.gate_up_proj.shape, generator = g) * 0.3)
        experts.down_proj.copy_(torch.randn(experts.down_proj.shape, generator = g) * 0.3)
    return experts


def _wrapped(base, ids):
    experts = ml.MultiLoraExperts(base, ["gate_up_proj", "down_proj"], 2, [4, 4], [8.0, 8.0], False)
    with torch.no_grad():
        for adapter in experts.adapters.values():
            adapter.reset_parameters()
            for B in adapter.lora_B:
                g = torch.Generator().manual_seed(B.numel())
                B.copy_(torch.randn(B.shape, generator = g) * 0.1)
    ml.set_multi_lora_batch(experts, ids.to(DEVICE))
    return experts


def _inputs(dtype = torch.float32):
    g = torch.Generator().manual_seed(1)
    hidden = torch.randn(T, H, generator = g) * 0.05
    # The probe reads each adapter's first rows (tokens 0-7 here) below the clamp; tokens 8+ cross it.
    hidden[8:] *= 200.0
    index = torch.randint(0, E, (T, k), generator = g)
    weights = torch.rand(T, k, generator = g)
    return hidden.to(DEVICE, dtype), index.to(DEVICE), weights.to(DEVICE, dtype)


def _run(experts, hidden, index, weights):
    hidden = hidden.clone().requires_grad_()
    out = experts(hidden, index, weights)
    out.square().sum().backward()
    grads = [hidden.grad] + [
        p.grad for adapter in experts.adapters.values() for p in (*adapter.lora_A, *adapter.lora_B)
    ]
    for adapter in experts.adapters.values():
        for p in (*adapter.lora_A, *adapter.lora_B):
            p.grad = None
    return out.detach(), grads


def _oracle(experts, hidden, index, weights, ids):
    """float64, route by route, with each token's adapter folded into the expert weights."""
    base = experts.base_layer
    out = torch.zeros(hidden.shape, dtype = torch.float64)
    for t in range(T):
        u = int(ids[t])
        for j in range(k):
            e = int(index[t, j])

            def proj(name, x):
                W = getattr(base, name)[e].double().cpu()
                A = experts.adapters[name].lora_A[u][e].double().cpu()
                B = experts.adapters[name].lora_B[u][e].double().cpu()
                return x @ (W + 2.0 * B @ A).t()

            gate, up = proj("gate_up_proj", hidden[t].double()).chunk(2, dim = -1)
            inter = torch.nn.functional.silu(gate.clamp(max = LIMIT)) * up.clamp(-LIMIT, LIMIT)
            out[t] += proj("down_proj", inter) * float(weights[t, j])
    return out


def test_grouped_clamps_like_a_float64_oracle(monkeypatch):
    dtype = _dtype()
    monkeypatch.delenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", raising = False)
    ids = torch.tensor([0, 1] * (T // 2))
    experts = _wrapped(_ClampedExperts().to(DEVICE, dtype), ids)
    hidden, index, weights = _inputs(dtype)
    out, _ = _run(experts, hidden, index, weights)
    assert experts.mode == "grouped"
    want = _oracle(experts, hidden.cpu(), index.cpu(), weights.cpu(), ids)
    # Without the clamp the saturated rows reach hundreds; with it every output stays small.
    assert want.abs().max() < 10
    torch.testing.assert_close(out.cpu().double(), want, **_tol(dtype))


@pytest.mark.parametrize("model_type", ["deepseek_v4", "step3p7", "bailing_hybrid"])
def test_grouped_matches_one_adapter_at_a_time(monkeypatch, model_type):
    dtype = _dtype()
    base = _transformers_experts(model_type).to(DEVICE, dtype)
    monkeypatch.delenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", raising = False)
    ids = torch.tensor([0, 1] * (T // 2))
    experts = _wrapped(base, ids)
    hidden, index, weights = _inputs(dtype)
    out, grads = _run(experts, hidden, index, weights)
    # Zoo runs Step 3.7 experts through its own backend under CUDA (the class carries _unsloth_own_apply_gate),
    # which keeps them one adapter at a time; otherwise the grouped path must engage and clamp.
    own_gate = getattr(type(base), "_unsloth_own_apply_gate", False)
    assert experts.mode == ("stash" if own_gate else "grouped")
    monkeypatch.setenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", "0")
    experts.mode = experts.peft_mode = None
    ref, ref_grads = _run(experts, hidden, index, weights)
    assert experts.mode != "grouped"
    # The clamp keeps every output small; without it the saturated rows reach hundreds.
    assert ref.abs().max() < 10
    torch.testing.assert_close(out, ref, **_tol(dtype))
    for got, want in zip(grads, ref_grads):
        scale = max(float(want.abs().max()), 1.0)
        torch.testing.assert_close(got.float() / scale, want.float() / scale, **_tol(dtype))
