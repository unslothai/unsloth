# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The rotated int8 LoRA base on an AMD GPU (kernels/int8_lora.py, ROCm route: hipBLASLt torch._int_mm GEMMs,
Triton rotation / quantization / un-rotation with the backend-neutral libdevice) against fp64 references.
RDNA4 (gfx12) runs it for real; on other AMD GPUs the kernels still run (only the loader refuses them there),
so their numerics are checked on whatever ROCm GPU is present."""

import math
import os

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        # AMD SDK wheels (2.9.0+rocmsdk...) leave torch.version.hip unset; the version tag still names ROCm.
        not torch.cuda.is_available()
        or (torch.version.hip is None and "rocm" not in str(torch.__version__).lower()),
        reason = "needs an AMD GPU on ROCm torch",
    ),
]

IL = pytest.importorskip("unsloth.kernels.int8_lora")
if IL.triton is None or not hasattr(torch, "_int_mm"):
    pytest.skip(
        "the ROCm int8 route needs Triton and torch._int_mm (hipBLASLt), absent from this build",
        allow_module_level = True,
    )


def _h(device):
    return IL._hadamard_pm1(device, torch.float64) / math.sqrt(IL.GROUP)


def _rot(t, H):
    n, k = t.shape
    return (t.double().view(n, k // IL.GROUP, IL.GROUP) @ H).view(n, k)


def _rowq(t):
    amax = t.abs().amax(1).clamp_min(1e-30)
    return torch.round(t * (127.0 / amax)[:, None]).clamp(-127, 127), amax / 127.0


def _inputs(
    M,
    N,
    K,
    dtype,
    seed = 0,
):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    x = torch.randn((M, K), device = "cuda", generator = g)
    cols = torch.randperm(K, device = "cuda", generator = g)[: max(1, K // 64)]
    x[:, cols] *= 20.0  # outlier channels, as in post-norm LLM activations
    w = torch.randn((N, K), device = "cuda", generator = g) * 0.02
    dy = (
        torch.randn((M, N), device = "cuda", generator = g)
        * torch.rand((M, 1), device = "cuda", generator = g)
        * 1e-3
    )
    return x.to(dtype), w.to(dtype), dy.to(dtype)


def _rel(a, b):
    return float((a.double() - b).norm() / b.norm())


def test_rocm_runs_the_int_mm_route():
    arch = IL._arch(torch.device("cuda", torch.cuda.current_device()))
    assert arch.cublas and not arch.prefetch_off
    name = IL._rocm_arch_name(torch.cuda.current_device())
    why = IL.int8_lora_supported(torch.device("cuda"))
    assert (why is None) == _int8_runs_here(), (name, why)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "M,N,K",
    [(1024, 512, 2048), (2048, 1024, 4096), (1000, 768, 1024), (256, 2048, 1024), (12, 256, 512)],
)
def test_forward_and_dgrad_match_fp64(M, N, K, dtype):
    x, w, dy = _inputs(M, N, K, dtype)
    H = _h(x.device)
    wq, ws = IL.quantize_weight(w)
    IL.clear_int8_lora_cache()
    y = IL.int8_lora_fwd(x, wq, ws)
    dx = IL.int8_lora_dgrad(dy, wq, ws, None, None)
    assert torch.equal(dx, IL.int8_lora_dgrad(dy, wq, ws, wq.t().contiguous(), None))
    assert y.dtype == dtype and dx.dtype == dtype and y.shape == (M, N) and dx.shape == (M, K)
    xq, xs = _rowq(_rot(x, H))
    emu_y = (xq @ wq.double().t()) * xs[:, None] * ws.double()[None, :]
    dq, ds = _rowq(dy.double() * ws.double()[None, :])
    emu_dx = (((dq @ wq.double()) * ds[:, None]).view(M, K // IL.GROUP, IL.GROUP) @ H.t()).view(
        M, K
    )
    assert _rel(y, emu_y) < 4e-3, _rel(y, emu_y)
    assert _rel(dx, emu_dx) < 4e-3, _rel(dx, emu_dx)
    assert _rel(y, x.double() @ w.double().t()) < 0.03
    assert _rel(dx, dy.double() @ w.double()) < 0.03
    assert _rel(IL.dequantize_weight(wq, ws, torch.float32), w.double()) < 0.01


def test_rint_rounds_half_to_even():
    # The backend-neutral libdevice.rint must lower on AMD: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2.
    x = torch.zeros((1, 128), device = "cuda", dtype = torch.float32)
    x[0, 0], x[0, 1] = 127.0, 0.0
    q, s = IL.quantize_rows_scaled(x.to(torch.bfloat16), torch.ones(128, device = "cuda"))
    assert int(q[0, 0]) == 127 and float(s[0]) == pytest.approx(1.0)
    vals = torch.tensor([126.5, 125.5, 0.5, 1.5, 2.5, -2.5], device = "cuda")
    x = torch.zeros((1, 128), device = "cuda")
    x[0, :6] = vals
    x[0, 6] = 127.0  # row max 127: scale 1, codes = rint(values)
    q, _ = IL.quantize_rows_scaled(x, torch.ones(128, device = "cuda"))
    assert q[0, :6].tolist() == [126, 126, 0, 2, 2, -2]
    # The scale multiply must not fuse into the rounding add: fp32(1.51181102 * 127 / 128) is 1.5 -> 2 (the
    # exact product is just below 1.5, which a fused multiply-add rounds to 1).
    c = torch.zeros(128, device = "cuda")
    c[0], c[1] = 1.5118110179901123, 128.0
    q, _ = IL.quantize_rows_scaled(torch.ones((1, 128), device = "cuda", dtype = torch.bfloat16), c)
    assert q[0, :2].tolist() == [2, 127]


def _int8_runs_here():
    # The production gate: RDNA4 (gfx1200 / gfx1201) on Linux with the ROCm path on.
    name = IL._rocm_arch_name(torch.cuda.current_device())
    return name.startswith("gfx120") and os.name != "nt" and IL._ROCM_INT8


def test_epilogue_delta_and_nan_rows():
    M, N, K = 1024, 1024, 2048
    x, w, dy = _inputs(M, N, K, torch.bfloat16, seed = 1)
    wq, ws = IL.quantize_weight(w)
    delta = torch.randn((M, N), device = "cuda", dtype = torch.bfloat16)
    IL.clear_int8_lora_cache()
    plain = IL.int8_lora_fwd(x, wq, ws)
    assert _rel(IL.int8_lora_fwd(x, wq, ws, delta), plain.double() + delta.double()) < 5e-3
    x[7, 11] = float("nan")
    dy[9, 3] = float("nan")
    IL.clear_int8_lora_cache()
    y = IL.int8_lora_fwd(x, wq, ws)
    dx = IL.int8_lora_dgrad(dy, wq, ws, None, None)
    assert torch.isnan(y[7]).all() and torch.isfinite(torch.cat([y[:7], y[8:]])).all()
    assert torch.isnan(dx[9]).all() and torch.isfinite(torch.cat([dx[:9], dx[10:]])).all()


def test_linear_layer_trains_like_bf16(monkeypatch):
    """An attached nn.Linear: forward / input gradient close to the 16-bit layer, LoRA-style grads flow."""
    monkeypatch.setattr(
        IL, "_device_refusal", lambda device: None
    )  # gfx11 / gfx10 runners: numerics only
    monkeypatch.setattr(IL, "_MIN_ROWS", 0)
    torch.manual_seed(0)
    lin = torch.nn.Linear(
        2048, 1024, bias = False, dtype = torch.bfloat16, device = "cuda"
    ).requires_grad_(False)
    ref = torch.nn.Linear(
        2048, 1024, bias = False, dtype = torch.bfloat16, device = "cuda"
    ).requires_grad_(False)
    ref.weight.copy_(lin.weight)
    IL.attach_int8_lora_base(lin, offload = False)
    IL.reset_int8_lora_stats()
    x = torch.randn(4096, 2048, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    xr = x.detach().clone().requires_grad_()
    y, yr = lin(x), ref(xr)
    g = torch.randn_like(yr) * 1e-2
    y.backward(g)
    yr.backward(g)
    assert _rel(y, yr.double()) < 0.03 and _rel(x.grad, xr.grad.double()) < 0.03
    assert (
        IL.INT8_LORA_STATS["fwd_int_mm"] >= 1 and IL.INT8_LORA_STATS["dgrad_int_mm"] >= 1
    ), IL.INT8_LORA_STATS


def _tiny_lora_on_gpu(hidden = 2560):
    from peft import LoraConfig, get_peft_model
    from transformers import PretrainedConfig

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(hidden_size = hidden)
            self.q_proj = torch.nn.Linear(hidden, hidden, bias = False, dtype = torch.bfloat16)

        def forward(self, x):
            return self.q_proj(x)

    base = Tiny().to("cuda").requires_grad_(False)
    return get_peft_model(base, LoraConfig(r = 4, target_modules = ["q_proj"]))


@pytest.mark.parametrize("gate_open", [False, True])
def test_lora_bases_attach_on_amd_through_the_int8_gate(monkeypatch, gate_open):
    """The frozen-base attach loop asks the int8 kernels' own gate on ROCm (it used to skip every AMD GPU):
    RDNA4 converts; other AMD GPUs convert only with the gate opened here."""
    from unsloth.models import float8_training as f8t

    if gate_open:
        monkeypatch.setattr(IL, "_device_refusal", lambda device: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_loss", lambda m: None)
    monkeypatch.setattr(f8t, "_prepare_fp8_lora_operators", lambda m: None)
    model = _tiny_lora_on_gpu()
    converted = f8t.enable_fp8_lora(model, "int8_lora_rotated")
    assert bool(converted) is (gate_open or _int8_runs_here()), converted
