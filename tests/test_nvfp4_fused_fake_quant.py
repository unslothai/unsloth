# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The one-pass NVFP4 fake quantizer (quantize + dequantize in registers) returns the same bits as
`NVFP4Tensor.to_nvfp4(w, per_tensor_scale).dequantize(w.dtype)` for 2-D tensors and 3-D expert stacks with
per-expert scales, including non-contiguous views, zero experts, NaN / inf blocks and every finite bfloat16. The
CPU check runs the kernel in the Triton interpreter against torchao's eager arithmetic; the CUDA checks compare
with torchao and with the packed fused path directly."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from real_accelerator import has_real_cuda
import torch

pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "unsloth" / "kernels" / "nvfp4_fused_quant.py"

CASES = textwrap.dedent(
    """
    import torch

    def cases():
        gen = torch.Generator().manual_seed(0)
        grid = torch.tensor([0., .25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4., 5., 6., 5.5])
        allbf = torch.arange(0, 65536, dtype = torch.int32).to(torch.int16).view(torch.bfloat16)
        allbf = allbf[torch.isfinite(allbf.float())]
        allbf = allbf[: allbf.numel() // 16 * 16].reshape(-1, 16)
        zero_expert = torch.randn(3, 8, 32, generator = gen).bfloat16()
        zero_expert[1].zero_()
        stack = torch.randn(4, 48, 32, generator = gen) * torch.logspace(-3, 3, 4)[:, None, None]
        return {
            "ties": torch.cat([grid, -grid]).reshape(2, 16).repeat(3, 1),
            "neg_zero": torch.full((2, 32), -0.0),
            "zeros": torch.zeros(3, 48),
            "odd": torch.randn(37, 80, generator = gen),
            "odd_3d_bf16": torch.randn(5, 3, 48, generator = gen).bfloat16(),
            "zero_expert_bf16": zero_expert,
            "wide_range": torch.randn(16, 64, generator = gen) * torch.logspace(-8, 8, 16)[:, None],
            "all_bf16": allbf,
            # Views: (E, K, N) storage read along K (gpt-oss layout), a row-strided 2-D slice.
            "transposed_3d": stack.transpose(1, 2),
            "transposed_3d_bf16": stack.bfloat16().transpose(1, 2),
            "strided_2d": torch.randn(40, 96, generator = gen)[::3, 16:80],
            "expert_slice": stack[1:3],
        }

    def per_tensor_scale(x):
        x = x.float()
        a = torch.amax(x.abs(), dim = (1, 2), keepdim = True) if x.dim() == 3 else x.abs().max()
        s = a / 2688.0
        return torch.where(s == 0, torch.ones_like(s), s)
    """
)

INTERPRETER_SCRIPT = CASES + textwrap.dedent(
    """
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("fq", sys.argv[1])
    fq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fq)
    from torchao.prototype.mx_formats.kernels import f32_to_f4_unpacked, f4_unpacked_to_f32

    inv6 = torch.tensor(fq._INV_E2M1_MAX, dtype = torch.float32)

    def eager(x, pts):
        # torchao's nvfp4_quantize as CUDA evaluates it (`/ 6.0` is a multiply by float32(1 / 6)), then its
        # dequantize: value * (per_tensor * E4M3 scale) in float32 and one cast.
        x = x.contiguous()
        d = x.float().reshape(x.shape[0], -1, 16)
        bs = torch.amax(d.abs(), dim = -1) * inv6
        if pts is None:
            s8 = bs.clamp(min = 2.0**-6, max = 448.0).to(torch.float8_e4m3fn)
            d = d * (1.0 / s8.float()).unsqueeze(-1)
            hp = s8.float()
        else:
            p = pts.squeeze(-1) if pts.dim() == 3 else pts
            s8 = (bs / p).clamp(min = 2.0**-6, max = 448.0).to(torch.float8_e4m3fn)
            d = d * ((1.0 / p) / s8.float()).unsqueeze(-1)
            hp = p * s8.float()
        v = f4_unpacked_to_f32(f32_to_f4_unpacked(d.clamp(-6.0, 6.0)))
        return (v * hp.unsqueeze(-1)).view(x.shape)

    def bits(t):
        return t.reshape(-1).view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)

    bad = []
    for name, x in cases().items():
        for pts in (None, per_tensor_scale(x)):
            ref32 = eager(x, pts)
            p = None if pts is None else pts.reshape(-1).float().contiguous()
            got = fq._fake_quantize_launch(x, p, int(p is not None and p.numel() > 1))
            ok = got.is_contiguous() and got.shape == ref32.shape and got.dtype == x.dtype
            if ok and x.dtype == torch.float32:
                ok = torch.equal(bits(got), bits(ref32))
            elif ok:
                # The interpreter casts float32 -> bfloat16 by truncation (GPUs round to even): accept either cast
                # of the same float32 values, all elements one way.
                trunc = (bits(ref32) >> 16).to(torch.int16)
                ok = torch.equal(bits(got), bits(ref32.to(x.dtype))) or torch.equal(bits(got), trunc)
            if not ok:
                bad.append((name, pts is not None))
    print("BAD", bad)
    sys.exit(1 if bad else 0)
    """
)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def test_fused_fake_quant_matches_eager_arithmetic_in_interpreter():
    pytest.importorskip("torchao.prototype.mx_formats.kernels")
    env = dict(os.environ, TRITON_INTERPRET = "1", OMP_NUM_THREADS = "4")
    r = subprocess.run(
        [sys.executable, "-c", INTERPRETER_SCRIPT, str(KERNEL)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]


def test_fake_quant_kill_switches_and_cpu_decline(monkeypatch):
    from unsloth.kernels import nvfp4_fused_quant as fq

    monkeypatch.delenv(fq.NVFP4_FUSED_QUANT_ENV, raising = False)
    monkeypatch.delenv(fq.NVFP4_FUSED_FAKE_QUANT_ENV, raising = False)
    assert fq.nvfp4_fused_fake_quant_enabled()
    for env in (fq.NVFP4_FUSED_FAKE_QUANT_ENV, fq.NVFP4_FUSED_QUANT_ENV):
        monkeypatch.setenv(env, "0")
        assert not fq.nvfp4_fused_fake_quant_enabled()
        monkeypatch.delenv(env)
    # CPU, float16, a K that is not a multiple of 16 and 4-D tensors stay on the packed / torchao path.
    assert fq.nvfp4_fake_quantize_fused(torch.randn(4, 32)) is None
    # CPU amax keeps the eager reduction and matches it.
    w = torch.randn(3, 8, 32)
    assert torch.equal(fq.nvfp4_expert_amax(w), torch.amax(w.abs(), dim = (1, 2), keepdim = True))
    assert torch.equal(fq.nvfp4_expert_amax(w[0]), w[0].abs().max())


def _reference(w, config, fused_quant):
    """The pre-change path: per-expert amax over |w|, packed quantize (fused kernel or torchao), torchao dequantize."""
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, per_tensor_amax_to_scale
    from unsloth.kernels.nvfp4_fused_quant import to_nvfp4_fused
    from unsloth.models.qat_expert_stacks import nvfp4_nonzero_per_tensor_scale

    scale = None
    if config.use_per_tensor_scale:
        amax = (
            torch.amax(torch.abs(w), dim = (1, 2), keepdim = True)
            if w.dim() == 3
            else torch.max(torch.abs(w))
        )
        scale = nvfp4_nonzero_per_tensor_scale(per_tensor_amax_to_scale(amax))
    w = w.contiguous()
    q = to_nvfp4_fused(w, scale) if fused_quant else None
    if q is None:
        q = NVFP4Tensor.to_nvfp4(w, per_tensor_scale = scale)
    return q.dequantize(w.dtype)


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA")
@pytest.mark.parametrize("per_tensor", [True, False])
def test_fused_fake_quant_bit_identical_on_cuda(per_tensor, monkeypatch):
    pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
    from torchao.prototype.qat import NVFP4FakeQuantizeConfig
    from unsloth.kernels import nvfp4_fused_quant as fq
    from unsloth.models import qat_expert_stacks as qes

    monkeypatch.delenv(fq.NVFP4_FUSED_FAKE_QUANT_ENV, raising = False)
    monkeypatch.delenv(fq.NVFP4_FUSED_QUANT_ENV, raising = False)
    config = NVFP4FakeQuantizeConfig(use_per_tensor_scale = per_tensor)
    scope = {}
    exec(CASES, scope)
    cases = scope["cases"]()
    gen = torch.Generator().manual_seed(1)
    cases["experts_bf16"] = torch.randn(8, 256, 128, generator = gen).bfloat16()
    nanstack = torch.randn(3, 4, 64, generator = gen)
    nanstack[0, 1, 3], nanstack[2, 0, 20] = float("nan"), float("inf")
    cases["nan_inf"] = nanstack
    for name, x in cases.items():
        x = x.cuda()
        if not x.is_contiguous() and x.dim() == 3:
            pass
        launched = []
        real = fq._fake_quantize_launch
        monkeypatch.setattr(fq, "_fake_quantize_launch", lambda *a: launched.append(1) or real(*a))
        got = qes._qdq_2d_or_3d(x, config)
        monkeypatch.setattr(fq, "_fake_quantize_launch", real)
        assert launched, name  # the fused fake quantizer served it
        for fused_quant in (True, False):
            ref = _reference(x, config, fused_quant)
            assert got.dtype == ref.dtype and got.shape == ref.shape, name
            assert torch.equal(got.isnan(), ref.isnan()), name
            assert torch.equal(_bits(got.nan_to_num()), _bits(ref.nan_to_num())), (
                name,
                fused_quant,
            )
        # The kill switch restores the packed path, bit for bit.
        monkeypatch.setenv(fq.NVFP4_FUSED_FAKE_QUANT_ENV, "0")
        off = qes._qdq_2d_or_3d(x, config)
        monkeypatch.delenv(fq.NVFP4_FUSED_FAKE_QUANT_ENV)
        assert torch.equal(_bits(off.nan_to_num()), _bits(got.nan_to_num())), name


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA")
def test_amax_without_abs_temporary_matches_on_cuda():
    from unsloth.kernels import nvfp4_fused_quant as fq

    w = torch.randn(4, 64, 32, device = "cuda", dtype = torch.bfloat16)
    w[2].zero_()
    w[3, 5, 7] = float("nan")
    for t in (w, w.transpose(1, 2), w[1]):
        ref = torch.amax(t.abs(), dim = (1, 2), keepdim = True) if t.dim() == 3 else t.abs().max()
        got = fq.nvfp4_expert_amax(t)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert torch.equal(got.isnan(), ref.isnan())
        assert torch.equal(got.nan_to_num(), ref.nan_to_num())


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA")
def test_expert_stack_ste_transposed_and_compile():
    pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
    from torchao.prototype.qat import NVFP4FakeQuantizeConfig
    from unsloth.models import qat_expert_stacks as qes

    cfg = NVFP4FakeQuantizeConfig(use_per_tensor_scale = True)
    torch.manual_seed(0)
    # gpt-oss stores (E, K, N): the fused kernel reads the transposed view without a copy.
    w = torch.randn(3, 64, 48, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    out = qes.fake_quantize_expert_stack(w, cfg, transposed = True)
    ref = qes.fake_quantize_expert_stack_per_expert(w.detach(), cfg, transposed = True)
    assert torch.equal(_bits(out), _bits(ref))
    out.float().sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))
    # Under torch.compile the launch steps aside for torchao's traced path (float32: sm75 cannot compile bf16).
    x = torch.randn(2, 128, 64, device = "cuda")
    torch._dynamo.reset()
    compiled = torch.compile(lambda t: qes.fake_quantize_expert_stack(t, cfg), fullgraph = True)(x)
    eager = qes.fake_quantize_expert_stack(x, cfg)
    assert compiled.shape == eager.shape
    assert (compiled - eager).abs().max().item() <= (eager.abs().max().item() * 2**-6)
