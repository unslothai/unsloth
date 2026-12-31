# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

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
            # One bf16 ulp of the largest output.
            assert err < 2**-7, (N, K, M, err)
        else:
            assert not took


def test_matmul_4bit_inference_skips_full_dequantize():
    out = run(
        """
        U._SHIM_ONE_LAUNCH = ()  # the kernels of the other cards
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
        # Without Triton tensor cores (T4), more than 8 rows still dequantize.
        assert dequantized == (1 if M > 16 or (M > 8 and not mma) else 0), (M, dequantized)


def test_one_launch_takes_many_rows_and_matches_the_reference():
    """Answers for several prompts and short prompts: one launch instead of a dequantized weight."""
    out = run(
        """
        from unsloth.kernels import nf4_lora_rows_cuda as Z
        major, minor = torch.cuda.get_device_capability()
        U._SHIM_ONE_LAUNCH = (10 * major + minor,)
        res = {"dtype": str(dtype), "card": 10 * major + minor, "cases": []}
        took = lambda before: {k: U.SHIM_ROWS_STATS[k] - before[k] for k in before if U.SHIM_ROWS_STATS[k] != before[k]}
        far = lambda y, ref: float((y.reshape(ref.shape).float() - ref).abs().max() / ref.abs().max())
        for N, K, biased in ((1024, 1152, False), (3072, 2048, True), (6912, 1152, True)):
            layer = bnb.nn.Linear4bit(K, N, bias = biased, compute_dtype = dtype, quant_type = "nf4")
            layer = layer.to(dtype).cuda()
            Wq, qs, bias = layer.weight, layer.weight.quant_state, layer.bias
            for shape in ((1, 1), (5, 1), (8, 1), (1, 33), (3, 20), (64, 1), (257, 1)):
                X = torch.randn(*shape, K, dtype = dtype, device = "cuda")
                before = dict(U.SHIM_ROWS_STATS)
                with torch.no_grad():
                    got = layer(X), bnb.matmul_4bit(X, Wq, quant_state = qs, bias = bias)
                n = took(before)
                with torch.no_grad():
                    again = U.shim_one_launch_again(X, Wq, qs, bias)  # the next token takes the short way
                    assert (again is not None) == (shape[0] * shape[1] <= 256), shape
                    assert again is None or torch.equal(again, got[0]) and torch.equal(layer(X), got[0])
                    halved = U.shim_one_launch_again(X[..., ::2], Wq, qs, bias)
                assert halved is None and U.shim_one_launch_again(X, Wq, qs, bias) is None  # gradients on
                ref = reference(X, Wq, qs) + (0 if bias is None else bias.float())
                res["cases"].append([N, shape, n, [list(y.shape) for y in got], [str(y.dtype) for y in got],
                                     max(far(y, ref) for y in got)])
        res["limit"] = [U._one_launch_rows(*s) for s in ((1024, 1152), (4096, 4096), (14336, 4096))]
        Z._FAILED.append(RuntimeError("off"))  # as after a launch that failed
        before = dict(U.SHIM_ROWS_STATS)
        with torch.no_grad():
            y = layer(X[:5])
        res["failed"] = [took(before), far(y, reference(X[:5], Wq, qs) + bias.float())]
        print("OUT " + json.dumps(res))
        """
    )
    limits = {75: [256, 96, 128], 80: [256, 128, 96]}
    assert out["limit"] == limits.get(out["card"], [256, 64, 200])
    for N, shape, took, shapes, dtypes, err in out["cases"]:
        assert shapes == [[*shape, N]] * 2 and dtypes == [out["dtype"]] * 2
        assert took == ({"one": 2} if shape[0] * shape[1] <= 256 else {}), (N, shape, took)
        assert err < 2**-7, (N, shape, err)
    took, err = out["failed"]
    assert "one" not in took and err < 2**-7, out["failed"]


def test_a_weight_quantized_from_another_dtype_takes_the_one_launch():
    """Its layer still computes in bf16 (fp16 on cards without it), as the kernel does."""
    out = run(
        """
        other = torch.float16 if dtype is torch.bfloat16 else torch.bfloat16
        res = {"applies": U.shim_most_rows(torch.empty(1, device = "cuda")) >= 256, "cases": []}
        for before in (torch.float32, other, dtype):
            for bias in (False, True):
                torch.manual_seed(1)
                layer = bnb.nn.Linear4bit(1024, 1024, bias = bias, compute_dtype = dtype, quant_type = "nf4")
                layer.weight = bnb.nn.Params4bit((torch.randn(1024, 1024) / 32).to(before), requires_grad = False, quant_type = "nf4")
                if bias:
                    layer.bias = torch.nn.Parameter(torch.randn(1024).to(dtype), requires_grad = False)
                layer = layer.cuda(); qs = layer.weight.quant_state
                for M in (1, 8, 64):
                    X = torch.randn(M, 1, 1024, dtype = dtype, device = "cuda")
                    W = F.dequantize_4bit(layer.weight, qs).float()
                    want = X.float() @ W.t() + (layer.bias.float() if bias else 0)
                    count = U.SHIM_ROWS_STATS["one"]
                    with torch.no_grad():
                        got = [layer(X) for _ in range(2)]
                    res["cases"].append([str(before), str(qs.dtype), bias, M, U.SHIM_ROWS_STATS["one"] - count,
                        got[0].dtype is dtype and torch.equal(*got), float((got[0].float() - want).abs().max() / want.abs().max())])
        print("OUT " + json.dumps(res))
        """
    )
    assert out["applies"] and len(out["cases"]) == 18
    for before, kept, bias, M, launches, same, err in out["cases"]:
        assert before == kept and launches == 2 and same and err < 2**-7, (
            before,
            kept,
            bias,
            M,
            launches,
            same,
            err,
        )


def test_fp16_bias_cancelling_a_large_sum_stays_finite():
    out = run(
        """
        U._SHIM_ONE_LAUNCH = ()  # the kernels of the other cards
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
        assert equal, (M, took, sample)
        if out["mma"] and M <= 4:
            assert took == ["gemv"], (M, took, sample)
        elif out["mma"]:
            assert took == ["mma"], (M, took, sample)
        elif M <= 8:
            # No tl.dot kernel (sm75): up to 8 rows take the GEMV.
            assert took == ["gemv"], (M, took, sample)


def test_fast_linear_forward_stand_in_stops_at_the_rule_rows():
    # sm120 GeForce: real bitsandbytes fuses up to 8 rows, so the stand-in must dequantize 9 to 16.
    out = run(
        """
        U._SHIM_ONE_LAUNCH = ()  # the kernels of the other cards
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


def test_two_to_four_answers_keep_one_launch_with_the_helper_in_python():
    # Without a C compiler Triton was off, and these rows took the one launch.
    out = run(
        """
        import types
        major, minor = torch.cuda.get_device_capability()
        assert 10 * major + minor in U._SHIM_ONE_LAUNCH
        lin = bnb.nn.Linear4bit(1152, 1024, bias = False, compute_dtype = dtype, quant_type = "nf4").to(dtype).cuda()
        U.shim_most_rows(lin.weight); U._SHIM_CARD[0] = 0  # a card that otherwise asks _gemv_rows first
        res = {}
        for helper in (None, types.SimpleNamespace(IN_USE = False), types.SimpleNamespace(IN_USE = True)):
            U._DRIVER["helper"] = helper
            for M in (1, 2, 3, 4):
                X = torch.randn(M, 1, 1152, dtype = dtype, device = "cuda")
                before = U.SHIM_ROWS_STATS["one"]
                with torch.inference_mode():
                    y = U.fast_linear_forward(lin, X)
                ref = reference(X, lin.weight.data, lin.weight.quant_state)
                err = float((y.reshape(M, -1).float() - ref).abs().max() / ref.abs().max())
                res[f"{getattr(helper, 'IN_USE', None)} {M}"] = [U.SHIM_ROWS_STATS["one"] - before, err, U._gemv_rows_cap(X.device)]
        print("OUT " + json.dumps(res))
        """
    )
    for case, (took, err, cap) in out.items():
        in_use, rows = case.split()
        assert took == int(rows != "1" and (in_use == "True" or int(rows) > cap)), (case, took, cap)
        assert err < 2**-6, (case, err)


def test_fast_linear_forward_answers_several_prompts_in_one_launch():
    # Unsloth's own decode loop does not call the layer.
    out = run(
        """
        major, minor = torch.cuda.get_device_capability()
        U._SHIM_ONE_LAUNCH = (10 * major + minor,)
        U._gemv_rows_cap = lambda device: 4
        U._one_launch_first = lambda X, state: X.shape[0] != 2  # by card and size, see the next test
        res = {}
        for biased in (False, True):
            lin = bnb.nn.Linear4bit(1152, 1024, bias = biased, compute_dtype = dtype, quant_type = "nf4").to(dtype).cuda()
            for M in (1, 2, 3, 4, 5, 8, 33, 256, 257):
                X = torch.randn(M, 1, 1152, dtype = dtype, device = "cuda")
                buffer = torch.empty(M, 1, 1024, dtype = dtype, device = "cuda")
                before = U.SHIM_ROWS_STATS["one"]
                with torch.inference_mode():
                    y, z = U.fast_linear_forward(lin, X), U.fast_linear_forward(lin, X, out = buffer)
                ref = reference(X, lin.weight.data, lin.weight.quant_state) + (lin.bias.float() if biased else 0)
                err = max(float((t.reshape(M, -1).float() - ref).abs().max() / ref.abs().max()) for t in (y, z))
                res[f"{M} {biased}"] = [U.SHIM_ROWS_STATS["one"] - before, z.data_ptr() == buffer.data_ptr(), err]
                if 3 <= M <= 256:  # the next token takes the short way, into the buffer only where that is safe
                    with torch.inference_mode():
                        state, W = lin.weight.quant_state, lin.weight
                        again = lambda o: U.shim_one_launch_again(X, W, state, lin.bias, o)
                        short = again(buffer)
                        res[f"{M} {biased}"][2] = max(err, float((short.reshape(M, -1).float() - ref).abs().max() / ref.abs().max()))
                        room = torch.empty(M, 2, 1024, dtype = dtype, device = "cuda")
                        whole = torch.empty(M * 1152 + M * 1024, dtype = dtype, device = "cuda"); whole[: M * 1152] = X.reshape(-1)
                        inside = whole[: M * 1152].view(M, 1, 1152)
                        assert short is buffer and again(room[:, :1]) is None and again(buffer.float()) is None
                        assert U.shim_one_launch_again(inside, W, state, lin.bias, whole[8 : 8 + M * 1024].view(M, 1, 1024)) is None
        print("OUT " + json.dumps(res))
        """
    )
    for case, (took, same_buffer, err) in out.items():
        assert took == (2 if 3 <= int(case.split()[0]) <= 256 else 0), (case, took)
        assert same_buffer and err < 2**-6, (case, err)


def test_two_to_four_answers_take_the_faster_kernel_of_the_card():
    out = run(
        """
        import types
        X = lambda rows: torch.empty(rows, 1, 1, device = "cuda")
        asked = lambda rows, *shape: U._one_launch_first(X(rows), types.SimpleNamespace(shape = shape))
        U.shim_most_rows(X(2)); sizes = ((2560, 2560), (9728, 2560), (4096, 4096), (14336, 4096), (4096, 14336), (1024, 4096))
        U._DRIVER["helper"] = None
        res = {}
        for card in (75, 80, 86, 89, 120):
            U._SHIM_CARD[0] = card; U._SHIM_MOST_ROWS[0] = 256
            res[card] = ["".join("x" if asked(rows, *size) else "." for size in sizes) for rows in (2, 3, 4)]
        U._DRIVER["helper"] = types.SimpleNamespace(IN_USE = True); res["python helper"] = asked(2, 4096, 4096)
        U._SHIM_ROWS = False; res["bitsandbytes"] = asked(2, 2560, 2560)
        print("OUT " + json.dumps(res))
        """
    )
    today, all_new = ["......"] * 3, ["xxxxxx"] * 3
    assert out == {
        "75": ["xx...x", "xxxxxx", "xxxxxx"],
        "80": today,
        "86": all_new,
        "89": today,
        "120": ["xx....", "xxx.xx", "xxxxxx"],
        "python helper": True,
        "bitsandbytes": False,
    }


def test_two_to_four_answers_of_an_fp4_layer_keep_the_rows_gemv():
    # The one launch reads nf4 only: what it declines goes on to _gemv_rows, not to an unpacked weight.
    out = run(
        """
        major, minor = torch.cuda.get_device_capability()
        U._SHIM_ONE_LAUNCH = (10 * major + minor,)
        U._gemv_rows_cap = lambda device: 4
        U._one_launch_first = lambda X, state: True
        inner, took = U._gemv_rows, []
        U._gemv_rows = lambda *a, **k: (lambda rows: (took.append(rows is not None), rows)[1])(inner(*a, **k))
        lin = bnb.nn.Linear4bit(1152, 1024, bias = False, compute_dtype = dtype, quant_type = "fp4").to(dtype).cuda()
        errs = []
        for M in (2, 3, 4):
            X = torch.randn(M, 1, 1152, dtype = dtype, device = "cuda")
            with torch.inference_mode():
                y = U.fast_linear_forward(lin, X)
            ref = reference(X, lin.weight.data, lin.weight.quant_state)
            errs.append(float((y.reshape(M, -1).float() - ref).abs().max() / ref.abs().max()))
        print("OUT " + json.dumps([lin.weight.quant_state.quant_type, U.SHIM_ROWS_STATS["one"], took, max(errs)]))
        """
    )
    assert out[:3] == ["fp4", 0, [True] * 3] and out[3] < 2**-6, out


def test_plain_and_recorded_steps_take_the_one_launch():
    out = run(
        """
        major, minor = torch.cuda.get_device_capability()
        U._SHIM_ONE_LAUNCH = (10 * major + minor,)
        U._gemv_rows_cap = lambda device: 4
        res = {}
        for N, K in ((1024, 1152), (2048, 2304)):
            lin = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dtype, quant_type = "nf4").to(dtype).cuda()
            ref = reference(torch.eye(K, dtype = dtype, device = "cuda"), lin.weight.data, lin.weight.quant_state).t()
            for M in (8, 16):
                X, buffer = torch.randn(M, 1, K, dtype = dtype, device = "cuda"), torch.empty(M, 1, N, dtype = dtype, device = "cuda")
                far = lambda y: float((y.reshape(M, N).float() - X.reshape(M, K).float() @ ref.t()).abs().max() / (X.reshape(M, K).float() @ ref.t()).abs().max())
                took, errs = [], []
                with torch.inference_mode():
                    for step in range(4):
                        before = U.SHIM_ROWS_STATS["one"]
                        if step == 2:
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph): U.fast_linear_forward(lin, X, out = buffer)
                            took.append(U.SHIM_ROWS_STATS["one"] - before)
                            X.copy_(torch.randn_like(X)); graph.replay(); errs.append(far(buffer)); continue
                        errs.append(far(U.fast_linear_forward(lin, X, out = buffer)))
                        took.append(U.SHIM_ROWS_STATS["one"] - before)
                res[f"{N} {M}"] = [took, max(errs)]
        print("OUT " + json.dumps(res))
        """
    )
    for case, (took, err) in out.items():
        assert took == [1, 1, 1, 1], (case, took)
        assert err < 2**-6, (case, err)


def test_small_layers_are_unpacked_only_in_the_step_before_a_recording():
    out = run(
        """
        major, minor = torch.cuda.get_device_capability()
        U._SHIM_ONE_LAUNCH = (10 * major + minor,)
        U._gemv_rows_cap = lambda device: 4
        res = {}
        for N, K in ((1024, 1152), (2048, 2304)):
            lin = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dtype, quant_type = "nf4").to(dtype).cuda()
            X, took, errs = torch.randn(8, 1, K, dtype = dtype, device = "cuda"), [], []
            ref = reference(X, lin.weight.data, lin.weight.quant_state)
            with torch.inference_mode():
                for warm in (True, True, False):
                    before = U.SHIM_ROWS_STATS["one"]
                    if warm:
                        with U.small_layers_unpacked(): y = U.fast_linear_forward(lin, X)
                    else: y = U.fast_linear_forward(lin, X)
                    took.append(U.SHIM_ROWS_STATS["one"] - before)
                    errs.append(float((y.reshape(8, N).float() - ref).abs().max() / ref.abs().max()))
            res[str(N)] = [took, max(errs)]
        print("OUT " + json.dumps(res))
        """
    )
    # The first call has no launch to keep ready for a recording, so it makes one.
    assert out["1024"][0] == [1, 0, 1] and out["2048"][0] == [1, 1, 1], out
    assert max(err for _, err in out.values()) < 2**-6, out


def test_a_kept_launch_follows_the_stream_and_the_weight():
    out = run(
        """
        from bitsandbytes.nn import Params4bit
        from torch.func import functional_call
        from unsloth.kernels import nf4_lora_rows_cuda as L
        major, minor = torch.cuda.get_device_capability()
        U._SHIM_ONE_LAUNCH = (10 * major + minor,)
        N, K, M = 1024, 1152, 8
        layer = lambda: bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dtype, quant_type = "nf4").to(dtype).cuda()
        lin, other = layer(), layer()
        X = torch.randn(M, 1, K, dtype = dtype, device = "cuda")
        res = {}

        def check(name, call, data, state, kept):
            ref = reference(X, data, state)
            y = call()
            again = U.shim_one_launch_again(X, lin.weight, lin.weight.quant_state)
            torch.cuda.current_stream().synchronize()
            res[name] = [float((y.reshape(M, N).float() - ref).abs().max() / ref.abs().max()), (again is not None) == kept]

        with torch.no_grad():
            own = (lin.weight.data, lin.weight.quant_state)
            lin(X)
            streams = [torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()]
            for turn in range(2):
                for i, stream in enumerate(streams):
                    stream.wait_stream(torch.cuda.default_stream())
                    with torch.cuda.stream(stream):
                        assert L._stream() == torch.cuda.current_stream().cuda_stream == stream.cuda_stream
                        check(f"stream {turn} {i}", lambda: lin(X), *own, True)
                    assert L._stream() == torch.cuda.default_stream().cuda_stream
            assert len({s.cuda_stream for s in streams}) == 3

            # functional_call puts another tensor of the same class into the layer.
            swap = lambda w: functional_call(lin, {"weight": w}, (X,))
            check("another weight", lambda: swap(other.weight), other.weight.data, other.weight.quant_state, True)
            mixed = Params4bit(other.weight.data, requires_grad = False, quant_state = own[1], bnb_quantized = True, module = lin)
            assert U.shim_one_launch_again(X, mixed, own[1]) is None
            check("other bytes, same state", lambda: swap(mixed), other.weight.data, own[1], False)
            check("its own weight again", lambda: lin(X), *own, True)
        print("OUT " + json.dumps(res))
        """
    )
    for case, (err, as_expected) in out.items():
        assert err < 2**-6 and as_expected, (case, err, as_expected)


def test_a_card_without_bf16_computes_an_fp16_model_in_fp16():
    out = run(
        """
        major, minor = torch.cuda.get_device_capability()
        U._SHIM_ONE_LAUNCH = (10 * major + minor,)
        res = {}
        half, bf = torch.float16, torch.bfloat16
        K, N = 1024, 640
        U.shim_most_rows(torch.empty(1, device = "cuda"))
        for bias in (False, True):
            layer = bnb.nn.Linear4bit(K, N, bias = bias, compute_dtype = bf, quant_type = "nf4").cuda().eval()
            if bias:
                layer.bias = torch.nn.Parameter(torch.randn(N, dtype = half, device = "cuda"), requires_grad = False)
            weight, qs = layer.weight, layer.weight.quant_state
            W = U.fast_dequantize(weight, qs, dtype = torch.float32)
            for rows in (1, 8):
                x = torch.randn(rows, 1, K, dtype = half, device = "cuda")
                exact = x.float() @ W.t() + (layer.bias.float() if bias else 0)
                def ask(cards, grad = False, training = False, autocast = False):
                    U._SHIM_T4.clear(); U._SHIM_T4.update(cards)
                    before = U.SHIM_ROWS_STATS["one"]
                    layer.train(training)
                    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype = half, enabled = autocast):
                        y = [layer(x) for _ in range(3)]
                    layer.eval()
                    assert all(torch.equal(y[0], other) for other in y) and y[0].dtype is half and y[0].shape == (rows, 1, N)
                    return U.SHIM_ROWS_STATS["one"] - before, float((y[0].float() - exact).norm() / exact.norm())
                res[f"{rows} {bias}"] = {"new": ask({0}), "other card": ask(set()), "grad": ask({0}, True)}
                for name in ("training", "autocast"):
                    same = ask({0}, **{name: True}), ask(set(), **{name: True})
                    assert same[0] == same[1], (name, same)
        U._SHIM_T4.clear(); U._SHIM_T4.update({0})
        chain = torch.nn.Sequential(*(
            bnb.nn.Linear4bit(K, K, bias = False, compute_dtype = bf, quant_type = "nf4") for _ in range(6)
        )).cuda().eval()
        before = U.SHIM_ROWS_STATS["one"]
        with torch.inference_mode():
            for rows in (5, 1, 1, 1):
                chain(torch.randn(1, rows, K, dtype = half, device = "cuda"))
        res["chain"] = U.SHIM_ROWS_STATS["one"] - before
        U._SHIM_T4.clear(); U._SHIM_T4.update({0})
        if torch.cuda.get_device_capability()[0] >= 8:
            with torch.inference_mode(), torch.autocast("cuda", dtype = bf):
                asked = layer(x)
                U._SHIM_T4.clear()
                res["autocast"] = torch.equal(asked, layer(x))
        print("OUT " + json.dumps(res))
        """
    )
    assert out.pop("autocast", True), "an autocast to bf16 decides"
    assert out.pop("chain") == 6 * 4, "every layer of a chain stays on the fast way"
    for case, got in out.items():
        launches, error = got["new"]
        assert launches == 3 and error < 5e-4, (case, got)
        assert got["other card"][1] > 1.5 * error and got["grad"][1] > 1.5 * error, (case, got)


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
        assert traced_dequantize == 0, (M, traced_dequantize)
        assert err < 2**-7, (M, err)


def test_dynamic_batch_traces_one_graph():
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
    # An unhashable SymInt in the config lookup made Dynamo drop the whole frame to eager.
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
    # Under autocast, rows kernels compute in X's dtype, not autocast's, so they must step aside.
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
    # BatchedTensor has no storage: raw-pointer kernels must decline it, even with a cached plan.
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
