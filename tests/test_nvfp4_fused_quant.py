# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The fused NVFP4 quantizer writes the same codes and E4M3 scales as torchao's eager `nvfp4_quantize` on CUDA:
exact E2M1 midpoints, negative zeros, all-zero blocks, odd row counts, 3-D per-expert scales and every finite
bfloat16 bit pattern. The CPU check runs the kernel in the Triton interpreter (TRITON_INTERPRET must be set
before triton imports, so in a subprocess) against the eager float32 arithmetic; the CUDA check compares with
torchao directly."""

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
        return {
            "ties": torch.cat([grid, -grid]).reshape(2, 16).repeat(3, 1),
            "ties_scaled": torch.cat([grid, -grid, torch.full((16,), 7.0)]).reshape(3, 16).repeat(2, 2),
            "neg_zero": torch.full((2, 32), -0.0),
            "zeros": torch.zeros(3, 48),
            "odd": torch.randn(37, 80, generator = gen),
            "odd_3d_bf16": torch.randn(5, 3, 48, generator = gen).bfloat16(),
            "wide_range": torch.randn(16, 64, generator = gen) * torch.logspace(-8, 8, 16)[:, None],
            "scale_ties": torch.arange(1, 1 + 16 * 64, dtype = torch.float32).reshape(64, 16) * 0.37,
            "all_bf16": allbf,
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
    from torchao.prototype.mx_formats.kernels import f32_to_f4_unpacked, pack_uint4

    inv6 = torch.tensor(fq._INV_E2M1_MAX, dtype = torch.float32)

    def eager(x, pts):
        # torchao's nvfp4_quantize as CUDA evaluates it: `max_abs / 6.0` is a multiply by float32(1 / 6).
        d = x.float().reshape(x.shape[0], -1, 16)
        bs = torch.amax(d.abs(), dim = -1) * inv6
        if pts is None:
            s8 = bs.clamp(min = 2.0**-6, max = 448.0).to(torch.float8_e4m3fn)
            d = d * (1.0 / s8.float()).unsqueeze(-1)
        else:
            p = pts.squeeze(-1) if pts.dim() == 3 else pts
            s8 = (bs / p).clamp(min = 2.0**-6, max = 448.0).to(torch.float8_e4m3fn)
            d = d * ((1.0 / p) / s8.float()).unsqueeze(-1)
        return s8, pack_uint4(f32_to_f4_unpacked(d.clamp(-6.0, 6.0).view(x.shape)))

    bad = []
    for name, x in cases().items():
        for pts in (None, per_tensor_scale(x)):
            s_ref, q_ref = eager(x, pts)
            s, q = fq.nvfp4_quantize_fused(x.contiguous(), pts)
            if not (torch.equal(s.view(torch.uint8).flatten(), s_ref.view(torch.uint8).flatten())
                    and q.shape == q_ref.shape and torch.equal(q, q_ref)):
                bad.append((name, pts is not None))
    print("BAD", bad)
    sys.exit(1 if bad else 0)
    """
)


def test_fused_quant_matches_eager_arithmetic_in_interpreter():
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


def test_kill_switch(monkeypatch):
    from unsloth.kernels import nvfp4_fused_quant as fq

    for value in ("0", "false", "off"):
        monkeypatch.setenv(fq.NVFP4_FUSED_QUANT_ENV, value)
        assert not fq.nvfp4_fused_quant_enabled()
    monkeypatch.delenv(fq.NVFP4_FUSED_QUANT_ENV)
    assert fq.nvfp4_fused_quant_enabled()
    # CPU tensors and unsupported layouts fall back to torchao's quantizer.
    assert fq.to_nvfp4_fused(torch.randn(4, 32)) is None
    assert fq.to_nvfp4_fused(torch.randn(4, 24)) is None


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA")
def test_fused_quant_matches_torchao_on_cuda(monkeypatch):
    nt = pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
    from unsloth.kernels import nvfp4_fused_quant as fq

    scope = {}
    exec(CASES, scope)
    for name, x in scope["cases"]().items():
        x = x.cuda().contiguous()
        for pts in (None, scope["per_tensor_scale"](x)):
            s_ref, q_ref = nt.nvfp4_quantize(x, 16, pts)
            s, q = fq.nvfp4_quantize_fused(x, pts)
            assert torch.equal(
                s.view(torch.uint8).flatten(), s_ref.view(torch.uint8).flatten()
            ), name
            assert torch.equal(q, q_ref), name
            ref = nt.NVFP4Tensor.to_nvfp4(x, per_tensor_scale = pts)
            got = fq.to_nvfp4_fused(x, pts)
            assert got is not None and got.scale.shape == ref.scale.shape, name
            assert torch.equal(got.dequantize(torch.float32), ref.dequantize(torch.float32)), name
            if x.dim() == 2:  # the weight layout torchao's NVFP4 QAT config asks for
                ref = nt.NVFP4Tensor.to_nvfp4(x, per_tensor_scale = pts, is_swizzled_scales = True)
                got = fq.to_nvfp4_fused(x, pts, True)
                assert got is not None and got.scale.shape == ref.scale.shape, name
                assert torch.equal(got.scale.view(torch.uint8), ref.scale.view(torch.uint8)), name
                assert torch.equal(got.qdata, ref.qdata), name
    monkeypatch.setenv(fq.NVFP4_FUSED_QUANT_ENV, "0")
    assert fq.to_nvfp4_fused(torch.randn(4, 32, device = "cuda")) is None


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA")
def test_fused_quant_nan_blocks_and_compile():
    nt = pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
    from torchao.prototype.qat import NVFP4FakeQuantizeConfig
    from unsloth.kernels import nvfp4_fused_quant as fq
    from unsloth.models import qat_expert_stacks as qes

    x = torch.randn(4, 64, device = "cuda")
    x[0, 3], x[1, 20] = float("nan"), float("inf")
    for pts in (None, torch.tensor(0.01, device = "cuda")):
        ref = nt.NVFP4Tensor.to_nvfp4(x, per_tensor_scale = pts).dequantize(torch.float32)
        got = fq.to_nvfp4_fused(x, pts).dequantize(torch.float32)
        assert torch.equal(ref.isnan(), got.isnan()) and ref.isnan().any()
        assert torch.equal(ref.nan_to_num(), got.nan_to_num())
    # Traced by Dynamo (expert stacks in a compiled forward), the fused launch steps aside for torchao's path.
    cfg = NVFP4FakeQuantizeConfig(use_per_tensor_scale = True)
    w = torch.randn(
        2, 128, 64, device = "cuda"
    )  # float32: sm75 cannot compile torchao's bf16 path either
    torch._dynamo.reset()
    torch.compile(lambda t: qes.fake_quantize_expert_stack(t, cfg), fullgraph = True)(w)


@pytest.mark.skipif(not has_real_cuda(), reason = "CUDA")
def test_fake_quant_contiguous_strided_and_roundtrip_parity():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_nvfp4_fq_parity", str(KERNEL))
    fq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fq)

    dtypes = [torch.float32]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)

    g = torch.Generator(device = "cuda").manual_seed(17)
    for dt in dtypes:
        # 2D contiguous, transposed (stride_k != 1), sliced (stride_n != K), odd rows, NaN/-0.0
        base_2d = torch.randn(137, 272, generator = g, device = "cuda", dtype = dt)
        base_2d[3, 17] = float("nan")
        base_2d[7, 0] = -0.0
        transposed_2d = torch.randn(128, 96, generator = g, device = "cuda", dtype = dt).t()
        sliced_2d = torch.randn(64, 160, generator = g, device = "cuda", dtype = dt)[:, :128]
        # 3D MoE expert stack (contiguous + transposed expert matrices)
        moe_3d = torch.randn(16, 64, 128, generator = g, device = "cuda", dtype = dt)
        moe_3d_t = torch.randn(8, 128, 64, generator = g, device = "cuda", dtype = dt).transpose(1, 2)

        for x in (base_2d, transposed_2d, sliced_2d, moe_3d, moe_3d_t):
            xc = x.contiguous()
            pts_list = [None]
            if x.dim() == 3:
                pts_list.append(
                    torch.full((x.shape[0], 1, 1), 0.25, device = "cuda", dtype = torch.float32)
                )
            else:
                pts_list.append(torch.tensor(0.25, device = "cuda", dtype = torch.float32))
            for pts in pts_list:
                out_any = fq.nvfp4_fake_quantize_fused(x, pts)
                out_contig = fq.nvfp4_fake_quantize_fused(xc, pts)
                assert out_any is not None and out_contig is not None
                assert torch.equal(out_any.isnan(), out_contig.isnan())
                m = ~out_contig.isnan()
                assert torch.equal(out_any[m], out_contig[m])

                # 2D quantize -> dequantize roundtrip must match one-pass fake_quantize bit-for-bit
                if xc.dim() == 2:
                    scale, qdata = fq.nvfp4_quantize_fused(xc, pts)
                    deq = fq.nvfp4_dequantize_fused(qdata, scale, pts, dt)
                    assert deq is not None
                    assert torch.equal(deq.isnan(), out_contig.isnan())
                    assert torch.equal(deq[m], out_contig[m])
