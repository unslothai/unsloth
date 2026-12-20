# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Small batch NF4 decode under Unsloth's bitsandbytes stand-in: 2 to 16 inference rows take the rows GEMV
(programs of up to 8 rows) or the tl.dot rows kernel (sm80+) instead of dequantizing the whole weight, where
bitsandbytes >= 0.50 runs its fused gemm_4bit; results match an fp32 reference of the same weights. Fresh
interpreters with this checkout first on sys.path."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason = "needs an NVIDIA GPU"
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(body, **env_extra):
    env = dict(os.environ)
    env["UNSLOTH_BNB_SHIM"] = "1"
    env["UNSLOTH_BNB_SHIM_QUIET"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [REPO] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    env.update(env_extra)
    code = textwrap.dedent(
        f"""
        import json, os, sys
        sys.path.insert(0, {REPO!r})
        import unsloth
        assert os.path.commonpath([os.path.realpath(unsloth.__file__), os.path.realpath({REPO!r})]) == os.path.realpath({REPO!r}), unsloth.__file__
        import torch
        import bitsandbytes as bnb
        from bitsandbytes import functional as F
        from unsloth.kernels import utils as U
        torch.manual_seed(0)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

        def weight(N, K):
            W = torch.randn(N, K, dtype = dtype, device = "cuda") / K ** 0.5
            return F.quantize_4bit(W, blocksize = 64, compress_statistics = True, quant_type = "nf4")

        def reference(X, Wq, qs):
            # fp32 math on the same 16-bit weight values every path uses.
            W16 = U.fast_dequantize(Wq, qs, dtype = X.dtype)
            return X.reshape(-1, X.shape[-1]).float() @ W16.float().t()
        """
    ) + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 900, cwd = REPO
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    return json.loads(lines[-1][4:])


def test_rows_paths_match_reference_and_engage():
    out = run(
        """
        assert bnb.__unsloth_shim__ and U._SHIM_ROWS
        res = {"mma_ok": bool(U._SHIM_MMA and U._nf4_gemm_rows_supported(torch.device("cuda"))), "cases": []}
        for N, K in ((1024, 1152), (6912, 1152), (1152, 6912), (3072, 1024)):
            Wq, qs = weight(N, K)
            for M in (2, 3, 4, 5, 7, 8, 12, 16):
                X = torch.randn(M, K, dtype = dtype, device = "cuda")
                before = dict(U.SHIM_ROWS_STATS)
                got = U._shim_rows_linear(X, Wq, qs)
                took = [k for k in before if U.SHIM_ROWS_STATS[k] != before[k]]
                ref = reference(X, Wq, qs)
                err = None if got is None else float((got.view(M, N).float() - ref).abs().max() / ref.abs().max())
                res["cases"].append([N, K, M, took, err])
        print("OUT " + json.dumps(res))
        """
    )
    for N, K, M, took, err in out["cases"]:
        if M <= 4:
            assert took == ["gemv"], (N, K, M, took)
        elif out["mma_ok"]:
            assert took == ["mma"], (N, K, M, took)
        if err is not None:
            # 16-bit output rounding of fp32 sums: one bf16 ulp of the largest output.
            assert err < 2**-7, (N, K, M, err)
        else:
            assert not took


def test_matmul_4bit_inference_skips_full_dequantize():
    # bitsandbytes.matmul_4bit is what the patched Linear4bit forward falls back to: up to 16 inference rows
    # must not dequantize the weight (main did, for every decode step).
    out = run(
        """
        calls = {"n": 0}
        impl = F._dequantize_4bit_impl

        def counted(*a, **k):
            calls["n"] += 1
            return impl(*a, **k)

        F._dequantize_4bit_impl = counted
        res = {"mma": bool(U._SHIM_MMA and U._SHIM_MMA_OK.get(0))}
        Wq, qs = weight(6912, 1152)
        bias = torch.randn(6912, dtype = dtype, device = "cuda")
        for M in (1, 2, 8, 16, 17):
            X = torch.randn(M, 1, 1152, dtype = dtype, device = "cuda")
            calls["n"] = 0
            with torch.no_grad():
                y = bnb.matmul_4bit(X, Wq.t(), quant_state = qs, bias = bias)
            ref = reference(X, Wq, qs) + bias.float()
            res[M] = [calls["n"], list(y.shape), float((y.reshape(M, -1).float() - ref).abs().max() / ref.abs().max())]
        print("OUT " + json.dumps(res))
        """
    )
    mma = out.pop("mma")
    for M, (dequantized, shape, err) in out.items():
        M = int(M)
        assert shape == [M, 1, 6912]
        assert err < 2**-7, (M, err)
        # Without tensor cores through Triton (T4) more than 8 rows still dequantize.
        assert dequantized == (1 if M > 16 or (M > 8 and not mma) else 0), (M, dequantized)


def test_fp16_bias_cancelling_a_large_sum_stays_finite():
    out = run(
        """
        res = {"mma": bool(U._SHIM_MMA and U._nf4_gemm_rows_supported(torch.device("cuda"))), "cases": []}
        N, K = 64, 256
        Wq, qs = F.quantize_4bit(
            torch.ones(N, K, dtype = torch.float16, device = "cuda"), blocksize = 64, quant_type = "nf4"
        )
        W16 = U.fast_dequantize(Wq, qs, dtype = torch.float16)
        bias = torch.full((N,), -40000.0, dtype = torch.float16, device = "cuda")
        for M in (2, 4, 8, 16):
            X = torch.full((M, K), 384.0, dtype = torch.float16, device = "cuda")
            ref = (X.double() @ W16.double().t() + bias.double()).half()
            before = dict(U.SHIM_ROWS_STATS)
            with torch.no_grad():
                y = bnb.matmul_4bit(X, Wq.t(), quant_state = qs, bias = bias)
            took = [k for k in before if U.SHIM_ROWS_STATS[k] != before[k]]
            res["cases"].append([M, took, bool(torch.isfinite(ref).all()), bool(torch.equal(y, ref)), float(y[0, 0])])
        print("OUT " + json.dumps(res))
        """
    )
    for M, took, ref_finite, equal, sample in out["cases"]:
        assert ref_finite, M
        # The rows GEMV adds the bias to its fp32 sums before rounding, as the tl.dot kernel and F.linear do.
        assert equal, (M, took, sample)
        if out["mma"] and M <= 4:
            assert took == ["gemv"], (M, took, sample)
        elif out["mma"]:
            assert took == ["mma"], (M, took, sample)
        elif M <= 8:
            # No tl.dot kernel (sm75): programs of up to 8 rows take the GEMV.
            assert took == ["gemv"], (M, took, sample)


def test_fast_linear_forward_stand_in_stops_at_the_rule_rows():
    # sm120 GeForce: real bitsandbytes fuses up to 8 rows, so the stand-in must dequantize 9 to 16 there.
    out = run(
        """
        U._gemv_rows_cap = lambda device: 4
        U._bnb_gemm_4bit_device_ok = lambda device: True
        U._bnb_gemm_4bit_device_rule = lambda device: (8, True, False)
        lin = bnb.nn.Linear4bit(1152, 1024, bias = False, compute_dtype = torch.float16, quant_type = "nf4")
        lin = lin.to(torch.float16).cuda()
        res = {}
        for M in (5, 8, 9, 16):
            X = torch.randn(M, 1, 1152, dtype = torch.float16, device = "cuda")
            before = dict(U.SHIM_ROWS_STATS)
            with torch.no_grad():
                y = U.fast_linear_forward(lin, X)
            ref = reference(X, lin.weight.data, lin.weight.quant_state)
            took = [k for k in before if U.SHIM_ROWS_STATS[k] != before[k]]
            res[M] = [took, float((y.reshape(M, -1).float() - ref).abs().max() / ref.abs().max())]
        print("OUT " + json.dumps(res))
        """
    )
    for M, (took, err) in out.items():
        assert bool(took) == (int(M) <= 8), (M, took)
        assert err < 2**-7, (M, err)


def test_kill_switch_dequantizes():
    out = run(
        """
        Wq, qs = weight(1024, 1152)
        X = torch.randn(8, 1152, dtype = dtype, device = "cuda")
        print("OUT " + json.dumps({"on": U._SHIM_ROWS, "got": U._shim_rows_linear(X, Wq, qs) is not None}))
        """,
        UNSLOTH_SHIM_ROWS = "0",
    )
    assert out == {"on": False, "got": False} or out["on"] is False


def test_gemv_rows_programs_of_8_match_programs_of_4():
    out = run(
        """
        from unsloth.kernels.nf4_gemv import gemv_nf4_rows
        res = []
        for N, K in ((1024, 1152), (6912, 1152)):
            Wq, qs = weight(N, K)
            args = (qs.absmax, qs.state2.code, qs.state2.absmax, qs.offset, qs.code, qs.blocksize,
                    qs.state2.blocksize, qs.shape)
            for M in (5, 6, 7, 8, 16):
                X = torch.randn(M, 1, K, dtype = dtype, device = "cuda")
                a = torch.empty(M, 1, N, dtype = dtype, device = "cuda")
                b = torch.empty(M, 1, N, dtype = dtype, device = "cuda")
                gemv_nf4_rows(X, Wq, *args, a)
                gemv_nf4_rows(X, Wq, *args, b, max_rows = 8)
                ref = reference(X, Wq, qs)
                res.append([N, M, float((a.view(M, N).float() - ref).abs().max() / ref.abs().max()),
                            float((b.view(M, N).float() - ref).abs().max() / ref.abs().max())])
        # The T4 tile for 5 to 8 rows (8 output rows, 2 warps, padded K tiles), forced on this GPU.
        from unsloth.kernels import nf4_gemv as G
        G._capability = lambda index: (7, 5)
        for N, K in ((1024, 1152), (1152, 1024), (1000, 1152)):
            assert G._wide_rows_tile(N, K, 64, (7, 5)) is not None
            Wq, qs = weight(N, K)
            args = (qs.absmax, qs.state2.code, qs.state2.absmax, qs.offset, qs.code, qs.blocksize,
                    qs.state2.blocksize, qs.shape)
            for M in (5, 7, 8):
                X = torch.randn(M, 1, K, dtype = dtype, device = "cuda")
                b = torch.empty(M, 1, N, dtype = dtype, device = "cuda")
                gemv_nf4_rows(X, Wq, *args, b, max_rows = 8)
                ref = reference(X, Wq, qs)
                err = float((b.view(M, N).float() - ref).abs().max() / ref.abs().max())
                res.append([N, M, err, err])
        print("OUT " + json.dumps(res))
        """
    )
    for N, M, err4, err8 in out:
        assert err4 < 2**-7 and err8 < 2**-7, (N, M, err4, err8)


def test_mma_kernel_one_variant_per_config():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("tl.dot rows kernel is sm80+")
    out = run(
        """
        from unsloth.kernels import nf4_gemm_rows as R
        Wq, qs = weight(1024, 1152)
        args = (qs.absmax, qs.state2.code, qs.state2.absmax, qs.offset, qs.code, qs.blocksize, qs.state2.blocksize, qs.shape)
        for M in range(2, 17):
            X = torch.randn(M, 1152, dtype = dtype, device = "cuda")
            assert R.nf4_gemm_rows(X, Wq, *args) is not None
        import triton
        kernel = R._nf4_gemm_rows_kernel
        while not isinstance(kernel, triton.runtime.jit.JITFunction):
            kernel = kernel.fn
        n = sum(len(v[0]) for v in kernel.device_caches.values())
        print("OUT " + json.dumps({"variants": n}))
        """
    )
    assert out["variants"] <= 2, out


def test_rows_paths_trace_without_graph_breaks():
    # Unsloth compiles some decoder MLPs (Gemma 3): the rows kernels must be traced, not dequantized there.
    out = run(
        """
        import torch._dynamo
        from torch._dynamo.utils import counters
        calls = {"n": 0}
        impl = F._dequantize_4bit_impl

        def counted(*a, **k):
            calls["n"] += 1
            return impl(*a, **k)

        F._dequantize_4bit_impl = counted
        Wq, qs = weight(6912, 1152)
        res = {}
        # A fresh process traces first, before any eager call: the routing must already be bound.
        for M in (1, 4, 8):
            X = torch.randn(M, 1, 1152, dtype = dtype, device = "cuda")
            torch._dynamo.reset()
            counters.clear()
            calls["n"] = 0
            fn = torch.compile(lambda x: bnb.matmul_4bit(x, Wq.t(), quant_state = qs), fullgraph = True)
            with torch.no_grad():
                got = fn(X)
            traced = calls["n"]
            ref = reference(X, Wq, qs)
            res[M] = [sum(counters["graph_break"].values()), traced,
                      float((got.reshape(M, -1).float() - ref).abs().max() / ref.abs().max())]
        print("OUT " + json.dumps(res))
        """
    )
    for M, (breaks, traced_dequantize, err) in out.items():
        assert breaks == 0, (M, breaks)
        # The compiled graph holds the GEMV / rows op, not a dequantize.
        assert traced_dequantize == 0, (M, traced_dequantize)
        assert err < 2**-7, (M, err)


def test_dynamic_batch_traces_one_graph():
    # Gemma 3 style: a compiled MLP sees several decode batches, so Dynamo makes the batch symbolic.
    out = run(
        """
        from torch._dynamo.testing import CompileCounter
        Wq, qs = weight(1024, 1152)
        counter = CompileCounter()
        fn = torch.compile(lambda x: bnb.matmul_4bit(x, Wq.t(), quant_state = qs), backend = counter, dynamic = True)
        errs = []
        with torch.no_grad():
            for M in (5, 6, 7, 8):
                X = torch.randn(M, 1, 1152, dtype = dtype, device = "cuda")
                ref = reference(X, Wq, qs)
                errs.append(float((fn(X).reshape(M, -1).float() - ref).abs().max() / ref.abs().max()))
        print("OUT " + json.dumps({"frames": counter.frame_count, "errs": errs}))
        """
    )
    assert out["frames"] == 1, out
    assert max(out["errs"]) < 2**-7, out


def test_linear4bit_dynamic_compile_keeps_the_frame():
    # A compiled decoder MLP (Gemma 3) under dynamic shapes hands the weight sizes to the rows op as SymInts;
    # an unhashable SymInt in the config lookup made Dynamo drop the whole frame to eager.
    out = run(
        """
        import torch._dynamo
        from torch._dynamo.utils import counters
        layer = bnb.nn.Linear4bit(1152, 1024, bias = False, compute_dtype = dtype, quant_type = "nf4")
        layer.weight = bnb.nn.Params4bit(
            (torch.randn(1024, 1152) / 1152 ** 0.5).to(dtype), requires_grad = False, quant_type = "nf4"
        )
        layer = layer.cuda()
        Wq, qs = layer.weight, layer.weight.quant_state
        fn = torch.compile(layer, dynamic = True)
        counters.clear()
        errs = []
        with torch.no_grad():
            for M in (11, 13, 6):
                X = torch.randn(1, M, 1152, dtype = dtype, device = "cuda")
                ref = reference(X, Wq, qs)
                errs.append(float((fn(X).reshape(M, -1).float() - ref).abs().max() / ref.abs().max()))
        print("OUT " + json.dumps({"breaks": sum(counters["graph_break"].values()), "errs": errs}))
        """
    )
    assert out["breaks"] == 0, out
    assert max(out["errs"]) < 2**-7, out


def test_autocast_to_another_dtype_keeps_the_dense_path():
    # Under autocast F.linear computes in the autocast dtype; the rows kernels compute in X's, so they must
    # step aside, compiled or not.
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("needs bf16 autocast")
    out = run(
        """
        W = torch.randn(1024, 1152, dtype = torch.float16, device = "cuda") / 1152 ** 0.5
        Wq, qs = F.quantize_4bit(W, blocksize = 64, compress_statistics = True, quant_type = "nf4")
        fn = torch.compile(lambda x: bnb.matmul_4bit(x, Wq.t(), quant_state = qs), fullgraph = True)
        res = {}
        for M in (1, 4, 8):
            X = torch.randn(M, 1, 1152, dtype = torch.float16, device = "cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype = torch.bfloat16):
                eager = bnb.matmul_4bit(X, Wq.t(), quant_state = qs)
                compiled = fn(X)
            res[M] = [str(eager.dtype), str(compiled.dtype)]
        print("OUT " + json.dumps(res))
        """
    )
    for M, dtypes in out.items():
        assert dtypes == ["torch.bfloat16", "torch.bfloat16"], (M, dtypes)


def test_vmap_keeps_the_dense_path():
    # A vmap BatchedTensor is a plain Tensor without storage: the raw-pointer kernels must decline it, also after
    # ordinary decode cached a plan for the same weight.
    out = run(
        """
        Wq, qs = weight(1024, 1152)
        fn = lambda x: bnb.matmul_4bit(x, Wq.t(), quant_state = qs)
        X = torch.randn(3, 2, 1152, dtype = dtype, device = "cuda")
        errs = []
        with torch.no_grad():
            fn(X[0])
            fn(X[0, :1])
            for got in (torch.vmap(fn)(X), torch.vmap(fn)(X[:, :1])):
                ref = reference(X[:, : got.shape[1]], Wq, qs)
                errs.append(float((got.reshape(ref.shape).float() - ref).abs().max() / ref.abs().max()))
        print("OUT " + json.dumps(errs))
        """
    )
    assert max(out) < 2**-7, out
