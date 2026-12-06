# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Grouped multi-LoRA MoE must run the experts' own clamped ``_apply_gate`` (probe rows stay below the clamp)."""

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
    name = f"transformers.models.{model_type}"
    try:
        module = importlib.import_module(f"{name}.modeling_{model_type}")
    except ModuleNotFoundError as exc:
        # Only an absent model skips; a model that is present but fails to import or configure is a failure.
        if exc.name not in (name, f"{name}.modeling_{model_type}"):
            raise
        pytest.skip(f"transformers {transformers.__version__} has no {model_type}")
    config = transformers.AutoConfig.for_model(model_type)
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
                delta = B @ A
                # PEFT before 0.19 reads axis 1 of the (E, out, in) stack as in_features: B @ A is then (in, out).
                if experts.transposed:
                    delta = delta.t()
                return x @ (W + 2.0 * delta).t()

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
    # Zoo's own-gate flag (its Step 3.7 backend) runs grouped too, through the class's _apply_gate.
    assert experts.mode == "grouped"
    monkeypatch.setenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", "0")
    experts.mode = experts.peft_mode = None
    ref, ref_grads = _run(experts, hidden, index, weights)
    assert experts.mode != "grouped"
    assert ref.abs().max() < 10
    torch.testing.assert_close(out, ref, **_tol(dtype))
    for got, want in zip(grads, ref_grads):
        scale = max(float(want.abs().max()), 1.0)
        torch.testing.assert_close(got.float() / scale, want.float() / scale, **_tol(dtype))


class _OwnGateFp32Experts(_ClampedExperts):
    """Zoo's own-gate flags as on Unsloth's DeepSeek-V4.1 experts: clamp in fp32, no act_fn."""

    _unsloth_own_apply_gate = True
    _unsloth_moe_fp32_reference = True

    def __init__(self):
        super().__init__()
        del self.act_fn
        self.gate_dtypes = []

    def _apply_gate(self, gate_up):
        if (
            torch.is_grad_enabled()
        ):  # the grouped training call (the mode probes run without autograd)
            self.gate_dtypes.append(gate_up.dtype)
        gate, up = gate_up.chunk(2, dim = -1)
        return torch.nn.functional.silu(gate.clamp(max = self.limit)) * up.clamp(
            -self.limit, self.limit
        )


def test_own_gate_experts_run_grouped_in_fp32(monkeypatch):
    dtype = _dtype()
    if dtype == torch.float32:
        # A half compute dtype shows the fp32 upcast; fp32 is the fallback when no half grouped GEMM exists.
        for half in (torch.bfloat16, torch.float16):
            if (
                DEVICE.type == "cuda"
                and half == torch.bfloat16
                and not torch.cuda.is_bf16_supported()
            ):
                continue
            if ml._grouped_supported(DEVICE, half):
                dtype = half
                break
    monkeypatch.delenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", raising = False)
    ids = torch.tensor([0, 1] * (T // 2))
    base = _OwnGateFp32Experts().to(DEVICE, dtype)
    experts = _wrapped(base, ids)
    hidden, index, weights = _inputs(dtype)
    moe_utils = ml._zoo_moe_utils()
    combine_dtypes = []
    for name in ("weighted_unpermute", "combine_permuted_moe_outputs"):
        original = getattr(moe_utils, name)

        def record(
            y,
            order,
            *args,
            _original = original,
            _name = name,
            **kwargs,
        ):
            if torch.is_grad_enabled():
                combine_dtypes.append(args[0].dtype if _name == "weighted_unpermute" else y.dtype)
            return _original(y, order, *args, **kwargs)

        monkeypatch.setattr(moe_utils, name, record)
    out, _ = _run(experts, hidden, index, weights)
    assert experts.mode == "grouped"
    # Zoo's _apply_own_gate hands fp32-reference experts an fp32 gate_up, and its combine takes fp32 routing weights.
    assert set(base.gate_dtypes) == {torch.float32}
    assert combine_dtypes and set(combine_dtypes) == {torch.float32}
    want = _oracle(experts, hidden.cpu(), index.cpu(), weights.cpu(), ids)
    assert want.abs().max() < 10
    torch.testing.assert_close(out.cpu().double(), want, **_tol(dtype))


def test_own_gate_flag_without_apply_gate_stays_per_adapter():
    dtype = _dtype()
    base = _ClampedExperts().to(DEVICE, dtype)
    base._apply_gate = None
    base._unsloth_own_apply_gate = True
    experts = _wrapped(base, torch.tensor([0, 1] * (T // 2)))
    hidden, index, weights = _inputs(dtype)
    assert experts._grouped_unsupported(hidden, (index, weights)) == "a custom gate"


def _half_dtype():
    """A half compute dtype with a grouped GEMM here (shows an fp32 upcast); skip without one."""
    for half in (torch.bfloat16, torch.float16):
        if DEVICE.type == "cuda" and half == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        if ml._grouped_supported(DEVICE, half):
            return half
    pytest.skip(f"no half grouped GEMM on {DEVICE} with torch {torch.__version__}")


def test_unflagged_deepseek_v41_experts_stay_per_adapter(monkeypatch):
    """Unsloth's DeepSeek-V4.1 experts before Zoo flags them (loaded through transformers' auto classes) gate and
    combine in fp32 in their own forward; grouped mode would run both in half precision, so they stay per adapter."""
    modeling = pytest.importorskip("unsloth.models.deepseek_v41.modeling")
    from unsloth.models.deepseek_v41.configuration import DeepseekV41Config

    cls = modeling.DeepseekV41Experts
    for flag in ("_unsloth_own_apply_gate", "_unsloth_moe_fp32_reference"):
        if flag in vars(cls):
            monkeypatch.delattr(cls, flag)
    config = DeepseekV41Config().get_text_config()
    config.hidden_size, config.moe_intermediate_size, config.swiglu_limit = H, I, LIMIT
    base = cls(config, E)
    assert not callable(getattr(base, "act_fn", None))
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)
        base.gate_up_proj.copy_(torch.randn(base.gate_up_proj.shape, generator = g) * 0.3)
        base.down_proj.copy_(torch.randn(base.down_proj.shape, generator = g) * 0.3)
    dtype = _dtype()
    monkeypatch.delenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", raising = False)
    experts = _wrapped(base.to(DEVICE, dtype), torch.tensor([0, 1] * (T // 2)))
    hidden, index, weights = _inputs(dtype)
    assert experts._grouped_unsupported(hidden, (index, weights)) == "no act_fn"


class _Fp32ReferenceExperts(_ClampedExperts):
    """Declares only Zoo's fp32-reference flag (grouped mode then combines routes in fp32)."""

    _unsloth_moe_fp32_reference = True

    def __init__(self):
        super().__init__()
        self.gate_dtypes = []

    def _apply_gate(self, gate_up):
        if torch.is_grad_enabled():
            self.gate_dtypes.append(gate_up.dtype)
        return super()._apply_gate(gate_up)


def test_fp32_reference_flag_alone_gates_in_fp32(monkeypatch):
    dtype = _half_dtype()
    monkeypatch.delenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", raising = False)
    base = _Fp32ReferenceExperts().to(DEVICE, dtype)
    experts = _wrapped(base, torch.tensor([0, 1] * (T // 2)))
    hidden, index, weights = _inputs(dtype)
    _run(experts, hidden, index, weights)
    assert experts.mode == "grouped"
    assert base.gate_dtypes and set(base.gate_dtypes) == {torch.float32}


def test_fp8_experts_are_not_grouped():
    """FP8Experts keep raw float8 stacks with their scales beside them: refused before the probe runs."""
    dtype = _dtype()
    base = _ClampedExperts()
    base._unsloth_own_apply_gate = True
    with torch.no_grad():
        for name in ("gate_up_proj", "down_proj"):
            setattr(
                base,
                name,
                torch.nn.Parameter(
                    getattr(base, name).to(torch.float8_e4m3fn), requires_grad = False
                ),
            )
    base = base.to(DEVICE)
    experts = _wrapped(base, torch.tensor([0, 1] * (T // 2)))
    hidden, index, weights = _inputs(dtype)
    assert experts._grouped_unsupported(hidden, (index, weights)) == "FP8 experts"


def test_grouped_dequant_plan_sees_the_experts_module(monkeypatch):
    """Zoo's 4-bit dequant chunking (Inkling-2's scratch fraction, UNSLOTH_MOE_DEQUANT_MAX_MB) keys on the experts
    module, as in its single-job forward."""
    dtype = _dtype()
    moe_utils = ml._zoo_moe_utils()
    if moe_utils is None:
        pytest.skip("no Unsloth Zoo grouped MoE GEMMs")
    if (
        "experts_module"
        not in __import__("inspect").signature(moe_utils._selective_dequant_plan).parameters
    ):
        pytest.skip("this Unsloth Zoo's _selective_dequant_plan takes no experts_module")
    seen = []

    def plan(
        sources,
        counts,
        num_rows,
        experts_module = None,
        checkpoint_call = None,
    ):
        seen.append(experts_module)
        return None

    monkeypatch.setattr(moe_utils, "_selective_dequant_plan", plan)
    monkeypatch.setattr(moe_utils, "_moe_recompute_enabled", lambda *a, **k: True)
    monkeypatch.delenv("UNSLOTH_MULTI_LORA_MOE_GROUPED", raising = False)
    base = _ClampedExperts().to(DEVICE, dtype)
    experts = _wrapped(base, torch.tensor([0, 1] * (T // 2)))
    hidden, index, weights = _inputs(dtype)
    _run(experts, hidden, index, weights)
    assert experts.mode == "grouped"
    assert seen and all(module is base for module in seen)
