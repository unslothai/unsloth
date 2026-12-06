# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DoRA adapters run inside the fused LoRA kernels with PEFT's semantics.

PEFT's DoRA output is (m / ||W + s B A||_row) * (X W^T + s X A^T B^T) with the norm detached. The fused QKV, O
and MLP kernels compute the LoRA part as before and scale each output feature, so outputs and the gradients of X,
lora_A, lora_B and the magnitude match PEFT's forward (and a float64 oracle as closely as PEFT does).
"""

from __future__ import annotations

import collections
import copy

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import fast_lora
from unsloth.kernels.swiglu import _DWf_DW_dfg_traced

H, I = 64, 96
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(H, H, bias = False)
        self.k_proj = torch.nn.Linear(H, H // 2, bias = False)
        self.v_proj = torch.nn.Linear(H, H // 2, bias = False)
        self.o_proj = torch.nn.Linear(H, H, bias = False)
        self.gate_proj = torch.nn.Linear(H, I, bias = False)
        self.up_proj = torch.nn.Linear(H, I, bias = False)
        self.down_proj = torch.nn.Linear(I, H, bias = False)
        self.act_fn = torch.nn.SiLU()


def _swiglu_fg_reference(e, g):
    return torch.nn.functional.silu(e.float()).to(e.dtype) * g


@pytest.fixture(autouse = True)
def _torch_glu(monkeypatch):
    # The SwiGLU kernels are Triton; their traced twins run the same math on CPU.
    monkeypatch.setattr(fast_lora, "swiglu_fg_kernel", _swiglu_fg_reference)
    monkeypatch.setattr(fast_lora, "swiglu_DWf_DW_dfg_kernel", _DWf_DW_dfg_traced)
    # main has no fused DoRA route (nor its counter): the counter stays empty there and the tests fail.
    monkeypatch.setattr(fast_lora, "DORA_FUSED_STATS", collections.Counter(), raising = False)
    yield


def _dora_block(
    dtype,
    dropout = 0.0,
    targets = TARGETS,
):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(3407)
    cfg = LoraConfig(
        r = 4,
        lora_alpha = 8,
        lora_dropout = dropout,
        target_modules = targets,
        init_lora_weights = False,
        use_dora = True,
    )
    model = get_peft_model(_Block(), cfg).to("cpu", dtype)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_magnitude_vector" in name:
                # Move the magnitude off the initial norm so its scale is not 1.
                p.mul_(1.0 + 0.3 * torch.rand_like(p))
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name)
    model.train()
    return model, model.base_model.model


PATHS = {
    "qkv": (
        lambda b: (lambda X: fast_lora.apply_lora_qkv(b, X)),
        lambda b: (lambda X: (b.q_proj(X), b.k_proj(X), b.v_proj(X))),
    ),
    "o": (
        lambda b: (lambda X: fast_lora.apply_lora_o(b, X)),
        lambda b: b.o_proj,
    ),
    "mlp": (
        lambda b: (lambda X: fast_lora.apply_lora_mlp_swiglu(b, X)),
        lambda b: (lambda X: b.down_proj(b.act_fn(b.gate_proj(X)) * b.up_proj(X))),
    ),
}


def _run(fn, model, X0):
    X = X0.detach().clone().requires_grad_()
    out = fn(X * 1)  # a non-leaf: the fused backward may write dX into its input buffer
    outs = out if isinstance(out, tuple) else (out,)
    gen = torch.Generator(device = "cpu").manual_seed(11)
    loss = sum(
        (o.double() * torch.randn(o.shape, generator = gen, dtype = torch.float64)).sum() for o in outs
    )
    loss.backward()
    grads = {n: p.grad.double().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none = True)
    return [o.detach().double() for o in outs], X.grad.double().clone(), grads


def _rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("path", list(PATHS))
def test_fused_dora_matches_peft_and_fp64(dtype, path):
    model, block = _dora_block(dtype)
    X0 = torch.randn(2, 8, H if path != "mlp" else H, dtype = dtype)
    if path == "o":
        X0 = torch.randn(2, 8, H, dtype = dtype)
    fused = _run(PATHS[path][0](block), model, X0)
    assert fast_lora.DORA_FUSED_STATS["fused"] == {"qkv": 3, "o": 1, "mlp": 3}[path]
    fast_lora.DORA_FUSED_STATS.clear()
    peft = _run(PATHS[path][1](block), model, X0)
    assert fast_lora.DORA_FUSED_STATS["fused"] == 0

    ref_model = copy.deepcopy(model).double()
    oracle = _run(PATHS[path][1](ref_model.base_model.model), ref_model, X0.double())

    names = sorted(oracle[2])
    assert sorted(fused[2]) == sorted(peft[2]) == names
    assert any("lora_magnitude_vector" in n for n in names)
    tol = 2e-2 if dtype is torch.bfloat16 else 4e-3
    pairs = (
        list(zip(fused[0], oracle[0]))
        + [(fused[1], oracle[1])]
        + [(fused[2][n], oracle[2][n]) for n in names]
    )
    peft_pairs = (
        list(zip(peft[0], oracle[0]))
        + [(peft[1], oracle[1])]
        + [(peft[2][n], oracle[2][n]) for n in names]
    )
    for (f, o), (p, _) in zip(pairs, peft_pairs):
        err_f, err_p = _rel(f, o), _rel(p, o)
        # As close to float64 as PEFT itself, within the dtype's rounding.
        assert err_f <= max(2 * err_p, tol), (err_f, err_p)
    for n in names:
        assert _rel(fused[2][n], peft[2][n]) <= 2 * tol, n


def _swiglu_fg_exact(e, g):
    return torch.nn.functional.silu(e) * g


def _swiglu_backward_exact(DW, e, g):
    se = torch.sigmoid(e)
    f = se * e
    return f * g, DW * f, DW * g * se * (1.0 + e * (1.0 - se))


def test_magnitude_gradient_is_exact_in_float64(monkeypatch):
    # Without rounding the fused route equals PEFT's: a float64 block takes the fused route here.
    monkeypatch.setattr(fast_lora, "_dora_scales", _float64_scales(fast_lora._dora_scales))
    monkeypatch.setattr(fast_lora, "swiglu_fg_kernel", _swiglu_fg_exact)
    monkeypatch.setattr(fast_lora, "swiglu_DWf_DW_dfg_kernel", _swiglu_backward_exact)
    model, block = _dora_block(torch.float64)
    X0 = torch.randn(2, 8, H, dtype = torch.float64)
    for path in PATHS:
        fused = _run(PATHS[path][0](block), model, X0)
        peft = _run(PATHS[path][1](block), model, X0)
        for a, b in zip(fused[0], peft[0]):
            torch.testing.assert_close(a, b, rtol = 1e-10, atol = 1e-12)
        torch.testing.assert_close(fused[1], peft[1], rtol = 1e-10, atol = 1e-12)
        for n in peft[2]:
            torch.testing.assert_close(fused[2][n], peft[2][n], rtol = 1e-9, atol = 1e-12, msg = n)


def _float64_scales(real):
    def scales(
        module,
        projs,
        X,
        norm_dtype = None,
        mlp = False,
    ):
        out = []
        for proj in projs:
            adapter = fast_lora._active_lora_adapter(proj)
            layer = proj.lora_magnitude_vector[adapter]
            W = proj.get_base_layer().weight
            BA = proj.lora_B[adapter].weight @ proj.lora_A[adapter].weight
            norm = torch.linalg.norm(W + proj.scaling[adapter] * BA, dim = 1).detach()
            out.append((layer.weight, norm, X.dtype))
        fast_lora.DORA_FUSED_STATS["fused"] += len(out)
        return tuple(out)

    return scales


@pytest.mark.parametrize("path", list(PATHS))
def test_kill_switch_keeps_peft(monkeypatch, path):
    monkeypatch.setattr(fast_lora, "FUSED_DORA", False, raising = False)
    model, block = _dora_block(torch.bfloat16)
    X0 = torch.randn(2, 8, H, dtype = torch.bfloat16)
    fused = _run(PATHS[path][0](block), model, X0)
    peft = _run(PATHS[path][1](block), model, X0)
    assert fast_lora.DORA_FUSED_STATS["fused"] == 0
    for a, b in zip(fused[0], peft[0]):
        assert torch.equal(a, b)


@pytest.mark.parametrize("path", list(PATHS))
def test_factored_norm_off_keeps_peft(monkeypatch, path):
    # UNSLOTH_DORA_FACTORED_NORM=0 asks for PEFT's dense norm: the fused route (factored norm) must not run.
    monkeypatch.setattr(fast_lora, "DORA_FACTORED_NORM", False, raising = False)
    model, block = _dora_block(torch.bfloat16)
    X0 = torch.randn(2, 8, H, dtype = torch.bfloat16)
    fused = _run(PATHS[path][0](block), model, X0)
    peft = _run(PATHS[path][1](block), model, X0)
    assert fast_lora.DORA_FUSED_STATS["fused"] == 0
    for a, b in zip(fused[0], peft[0]):
        assert torch.equal(a, b)


def test_dropout_keeps_peft():
    model, block = _dora_block(torch.bfloat16, dropout = 0.1)
    X0 = torch.randn(2, 8, H, dtype = torch.bfloat16)
    _run(PATHS["qkv"][0](block), model, X0)
    _run(PATHS["mlp"][0](block), model, X0)
    assert fast_lora.DORA_FUSED_STATS["fused"] == 0


def test_dora_down_projection_is_not_skipped_in_replay():
    _, block = _dora_block(torch.bfloat16)
    assert fast_lora._has_active_dora_adapter(block.down_proj)

    class _Layer(torch.nn.Module):
        pass

    layer = _Layer()
    layer.mlp = block

    def tagged(self, x):
        return x

    tagged._unsloth_mlp_output_unread = True
    block.forward = fast_lora.apply_lora_mlp_swiglu.__get__(block)
    assert not fast_lora.block_skip_down_eligible(layer, tagged)


def test_replay_with_dora_matches_peft_under_checkpoint():
    # A reentrant checkpoint of the fused MLP: the replay must keep the down output the magnitude needs.
    from torch.utils.checkpoint import checkpoint

    model, block = _dora_block(torch.bfloat16)
    X0 = torch.randn(2, 8, H, dtype = torch.bfloat16)
    fn = PATHS["mlp"][0](block)
    ckpt = _run(lambda X: checkpoint(fn, X, use_reentrant = True), model, X0)
    plain = _run(fn, model, X0)
    for n in plain[2]:
        assert torch.equal(ckpt[2][n], plain[2][n]), n


def test_float32_glu_matches_autograd():
    # The float32 DoRA GLU (PEFT's float32 gate / up outputs) against autograd, in float64.
    from unsloth.kernels.dora import dora_glu_backward, dora_glu_forward

    torch.manual_seed(0)
    ez, gz, dh = (torch.randn(6, 10, dtype = torch.float64) for _ in range(3))
    cg, cu = torch.rand(10, dtype = torch.float64) + 0.5, torch.rand(10, dtype = torch.float64) + 0.5
    ez_, gz_ = ez.clone().requires_grad_(), gz.clone().requires_grad_()
    cg_, cu_ = cg.clone().requires_grad_(), cu.clone().requires_grad_()
    h_ref = torch.nn.functional.silu(ez_ * cg_) * (gz_ * cu_)
    h_ref.backward(dh)
    torch.testing.assert_close(dora_glu_forward(ez, gz, cg, cu), h_ref.detach())
    h, dgz, dez, sum_g, sum_u = dora_glu_backward(dh.clone(), ez.clone(), gz.clone(), cg, cu)
    torch.testing.assert_close(h, h_ref.detach())
    torch.testing.assert_close(dez, ez_.grad)
    torch.testing.assert_close(dgz, gz_.grad)
    # d(loss)/d(cg) = sum(de * ez): the magnitude gradient before dividing by the norm.
    torch.testing.assert_close(sum_g, cg_.grad)
    torch.testing.assert_close(sum_u, cu_.grad)


@pytest.mark.parametrize("path", list(PATHS))
def test_float32_outputs_where_peft_promotes(monkeypatch, path):
    # PEFT's bitsandbytes DoRA layers return float32 under autocast (float32 magnitude); the fused route does too,
    # and is then closer to float64 than with outputs in the compute dtype.
    model, block = _dora_block(torch.bfloat16)
    X0 = torch.randn(2, 8, H, dtype = torch.bfloat16)
    ref_model = copy.deepcopy(model).double()
    oracle = _run(PATHS[path][1](ref_model.base_model.model), ref_model, X0.double())
    monkeypatch.setattr(fast_lora, "_dora_out_dtype", lambda proj, X, m: torch.float32)
    hi_out = PATHS[path][0](block)(X0)
    hi_out = hi_out if isinstance(hi_out, tuple) else (hi_out,)
    assert all(o.dtype == torch.float32 for o in hi_out)
    hi = _run(PATHS[path][0](block), model, X0)
    monkeypatch.setattr(fast_lora, "_dora_out_dtype", lambda proj, X, m: X.dtype)
    lo = _run(PATHS[path][0](block), model, X0)
    err = (
        lambda r: sum(_rel(a, b) for a, b in zip(r[0], oracle[0]))
        + _rel(r[1], oracle[1])
        + sum(_rel(r[2][n], oracle[2][n]) for n in oracle[2])
    )
    assert err(hi) < err(lo), (err(hi), err(lo))


def test_float32_input_under_autocast_takes_fused_route():
    # PEFT's float32 DoRA outputs make the next block's input float32; under autocast the fused route casts it.
    model, block = _dora_block(torch.bfloat16)
    X0 = torch.randn(2, 8, H, dtype = torch.float32)
    X = X0.clone().requires_grad_()
    with torch.autocast("cpu", torch.bfloat16):
        outs = fast_lora.apply_lora_qkv(block, X * 1)
    assert fast_lora.DORA_FUSED_STATS["fused"] == 3
    sum(o.float().sum() for o in outs).backward()
    assert X.grad is not None and X.grad.dtype == torch.float32


def test_float32_input_keeps_peft_norm_dtype(monkeypatch):
    # PEFT computes the weight norm in x.dtype: float32 for a float32 block input, even under a 16-bit autocast.
    seen = []
    real = fast_lora._dora_norm

    def spy(
        proj,
        adapter,
        A,
        B,
        X,
        dtype = None,
    ):
        norm = real(proj, adapter, A, B, X, dtype)
        seen.append(norm.dtype)
        return norm

    monkeypatch.setattr(fast_lora, "_dora_norm", spy)
    model, block = _dora_block(torch.bfloat16)
    with torch.autocast("cpu", torch.bfloat16):
        fast_lora.apply_lora_qkv(block, torch.randn(2, 8, H, dtype = torch.float32))
    assert seen == [torch.float32] * 3


@pytest.mark.parametrize("promoted", [True, False])
def test_down_norm_dtype_follows_gate_up_outputs(monkeypatch, promoted):
    # PEFT's down projection computes its norm in the dtype of act(gate) * up: float32 after float32 DoRA outputs.
    seen = {}
    real = fast_lora._dora_norm

    def spy(
        proj,
        adapter,
        A,
        B,
        X,
        dtype = None,
    ):
        seen[id(proj)] = dtype
        return real(proj, adapter, A, B, X, dtype)

    monkeypatch.setattr(fast_lora, "_dora_norm", spy)
    out = torch.float32 if promoted else torch.bfloat16
    monkeypatch.setattr(fast_lora, "_dora_out_dtype", lambda proj, X, m: out)
    model, block = _dora_block(torch.bfloat16)
    fast_lora.apply_lora_mlp_swiglu(block, torch.randn(2, 8, H, dtype = torch.bfloat16))
    assert seen[id(block.gate_proj)] == seen[id(block.up_proj)] == torch.bfloat16
    assert seen[id(block.down_proj)] == out


@pytest.mark.parametrize("path", list(PATHS))
def test_fp16_dora_takes_one_rounding_order(monkeypatch, path):
    # fp16 DoRA asks the fused kernels for the LoRA-first order (one rounding of base + LoRA).
    from unsloth.kernels import utils

    calls = []
    real = utils._lora_fused_ok

    def spy(
        W,
        W_quant,
        dtype,
        allow_fp16 = False,
    ):
        calls.append(allow_fp16)
        return real(W, W_quant, dtype, allow_fp16)

    monkeypatch.setattr(fast_lora, "_lora_fused_ok", spy)
    model, block = _dora_block(torch.float16)
    PATHS[path][0](block)(torch.randn(2, 8, H, dtype = torch.float16))
    assert calls and all(calls)
