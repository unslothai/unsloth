# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""Fused LoRA backward over a retained graph: the SwiGLU backward writes df / de over the saved e / g and
dX may reuse X, so a second traversal (retain_graph = True, or two autograd.grad calls on one forward)
read overwritten activations. Each traversal must match an fp64 eager oracle, and an ordinary single
backward must keep reusing the saved buffers (no extra allocation)."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[1]

_SCRIPT = textwrap.dedent(
    """
    import json, os, sys
    root, device = sys.argv[1], sys.argv[2]
    sys.path.insert(0, root)
    import torch
    import unsloth
    pkg = os.path.realpath(os.path.join(root, "unsloth"))
    assert os.path.realpath(unsloth.__file__).startswith(pkg + os.sep), (unsloth.__file__, pkg)
    print("UNSLOTH_FILE " + unsloth.__file__)
    from unsloth.kernels import fast_lora
    from unsloth.kernels.fast_lora import LoRA_MLP, LoRA_QKV
    from unsloth.kernels.swiglu import swiglu_fg_kernel, swiglu_DWf_DW_dfg_kernel

    D, H, R = 32, 48, 4
    results = {}

    def lora(x, W, A, B, S):
        return x @ W.t() + S * (x @ A.t()) @ B.t()

    def make(seed, dtype, n_proj, shapes):
        g = torch.Generator().manual_seed(seed)
        X = torch.randn(2, 5, D, generator = g)
        mats = []
        for out_f, in_f in shapes[:n_proj]:
            mats.append([
                torch.randn(out_f, in_f, generator = g) / in_f**0.5,
                torch.randn(R, in_f, generator = g) / in_f**0.5,
                torch.randn(out_f, R, generator = g) / R**0.5,
            ])
        to = lambda t: t.to(device = device, dtype = dtype)
        return to(X), [[to(t) for t in m] for m in mats]

    def cotangents(shape, dtype, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(shape, generator = g).to(device = device, dtype = dtype)

    def rel(a, b):
        return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()

    def run_mlp(dtype, scales, dropout_p, inplace, retain, seed = 0):
        X0, mats = make(seed, dtype, 3, [(H, D), (H, D), (D, H)])
        X_leaf = X0.clone().requires_grad_(True)
        X = X_leaf * 1  # a non-leaf activation, as the norm output feeding the MLP
        As = [m[1].clone().requires_grad_(True) for m in mats]
        Bs = [m[2].clone().requires_grad_(True) for m in mats]
        ptrs = {}

        def fwd(e, g):
            ptrs["e_fwd"], ptrs["g_fwd"] = e.data_ptr(), g.data_ptr()
            return swiglu_fg_kernel(e, g)

        def bwd(DW, e, g):
            ptrs.setdefault("e_bwd", []).append(e.data_ptr())
            ptrs.setdefault("g_bwd", []).append(g.data_ptr())
            return swiglu_DWf_DW_dfg_kernel(DW, e, g)

        args = [X]
        for (W, _, _), A, B, S in zip(mats, As, Bs, scales):
            args += [W, None, A, B, S]
        y = LoRA_MLP.apply(*args, fwd, bwd, inplace, dropout_p, None, None, None, False)
        params = [X] + As + Bs
        dY1 = cotangents(y.shape, dtype, 11)
        dY2 = cotangents(y.shape, dtype, 12)
        X_before = X.detach().clone()
        if retain:
            first = torch.autograd.grad(y, params, dY1, retain_graph = True)
            x_kept = torch.equal(X.detach(), X_before)
            second = torch.autograd.grad(y, params, dY2)
        else:
            first = torch.autograd.grad(y, params, dY1)
            second = None
            x_kept = None

        # fp64 eager oracle on the same inputs.
        Xd = X0.double().requires_grad_(True)
        Ad = [a.detach().double().requires_grad_(True) for a in As]
        Bd = [b.detach().double().requires_grad_(True) for b in Bs]
        Wd = [m[0].double() for m in mats]
        e = lora(Xd, Wd[0], Ad[0], Bd[0], scales[0])
        g = lora(Xd, Wd[1], Ad[1], Bd[1], scales[1])
        h = torch.nn.functional.silu(e) * g
        yd = lora(h, Wd[2], Ad[2], Bd[2], scales[2])
        pd = [Xd] + Ad + Bd
        ref1 = torch.autograd.grad(yd, pd, dY1.double(), retain_graph = True)
        ref2 = torch.autograd.grad(yd, pd, dY2.double())
        names = ["dX", "gateA", "upA", "downA", "gateB", "upB", "downB"]
        out = {
            "first": {n: rel(a, r) for n, a, r in zip(names, first, ref1)},
            "e_reused_first": ptrs["e_bwd"][0] == ptrs["e_fwd"],
            "g_reused_first": ptrs["g_bwd"][0] == ptrs["g_fwd"],
            "dX_into_X_first": first[0].data_ptr() == X.data_ptr(),
        }
        if retain:
            out["second"] = {n: rel(a, r) for n, a, r in zip(names, second, ref2)}
            out["x_kept"] = x_kept
        return out

    def run_qkv(dtype, inplace, retain, seed = 1):
        X0, mats = make(seed, dtype, 3, [(D, D), (D // 2, D), (D // 2, D)])
        X_leaf = X0.clone().requires_grad_(True)
        X = X_leaf * 1
        As = [m[1].clone().requires_grad_(True) for m in mats]
        Bs = [m[2].clone().requires_grad_(True) for m in mats]
        S = 0.5
        args = [X]
        for (W, _, _), A, B in zip(mats, As, Bs):
            args += [W, None, A, B, S]
        Q, K, V = LoRA_QKV.apply(*args, inplace)
        params = [X] + As + Bs
        dYs1 = [cotangents(t.shape, dtype, 21 + i) for i, t in enumerate((Q, K, V))]
        dYs2 = [cotangents(t.shape, dtype, 31 + i) for i, t in enumerate((Q, K, V))]
        if retain:
            first = torch.autograd.grad((Q, K, V), params, dYs1, retain_graph = True)
            second = torch.autograd.grad((Q, K, V), params, dYs2)
        else:
            first = torch.autograd.grad((Q, K, V), params, dYs1)
        Xd = X0.double().requires_grad_(True)
        Ad = [a.detach().double().requires_grad_(True) for a in As]
        Bd = [b.detach().double().requires_grad_(True) for b in Bs]
        outs = [lora(Xd, m[0].double(), a, b, S) for m, a, b in zip(mats, Ad, Bd)]
        pd = [Xd] + Ad + Bd
        ref1 = torch.autograd.grad(outs, pd, [d.double() for d in dYs1], retain_graph = True)
        ref2 = torch.autograd.grad(outs, pd, [d.double() for d in dYs2])
        names = ["dX", "QA", "KA", "VA", "QB", "KB", "VB"]
        out = {
            "first": {n: rel(a, r) for n, a, r in zip(names, first, ref1)},
            "dX_into_X_first": first[0].data_ptr() == X.data_ptr(),
        }
        if retain:
            out["second"] = {n: rel(a, r) for n, a, r in zip(names, second, ref2)}
        return out

    def guarded(fn, *args):
        try:
            return fn(*args)
        except RuntimeError as exc:  # e.g. the version counter catching dX written over the saved X
            return {"error": repr(exc)[:300]}

    dtypes = [torch.float32] + ([torch.bfloat16] if device == "cuda" and torch.cuda.is_bf16_supported() else [])
    mlp_paths = {
        "fused_shared": ((0.5, 0.5, 0.75), None),  # gateS == upS: one shared LoRA backward
        "fused_split": ((0.5, 0.25, 0.75), None),
        "unfused": ((0.5, 0.25, 0.75), (0.0, 0.0, 0.0)),  # dropout config: base-then-LoRA order
    }
    for dtype in dtypes:
        dn = str(dtype).split(".")[-1]
        for path, (scales, dropout_p) in mlp_paths.items():
            for inplace in (True, False):
                for retain in (True, False):
                    key = f"mlp-{dn}-{path}-inplace{int(inplace)}-retain{int(retain)}"
                    results[key] = guarded(run_mlp, dtype, scales, dropout_p, inplace, retain)
        for inplace in (True, False):
            for retain in (True, False):
                results[f"qkv-{dn}-inplace{int(inplace)}-retain{int(retain)}"] = guarded(run_qkv, dtype, inplace, retain)
    print("RESULTS " + json.dumps(results))
    """
)


def _run(device):
    # tests/conftest.py refuses the CPU route for in-process imports; this interpreter needs it.
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_DISABLE_CPU_FALLBACK"}
    if device == "cpu":
        env["TRITON_INTERPRET"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(REPO), device],
        cwd = str(REPO),
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULTS ")]
    assert proc.returncode == 0 and lines, (proc.stdout[-3000:], proc.stderr[-6000:])
    return json.loads(lines[-1][len("RESULTS ") :])


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope = "module", params = _DEVICES)
def results(request):
    if request.param == "cpu":
        pytest.importorskip("triton")
    return request.param, _run(request.param)


def _tol(key):
    # fp32 vs fp64: GEMM rounding only. bf16: activations and grads rounded to 8 bits.
    return 2e-2 if "bfloat16" in key else 1e-4


def _cases(results, prefix):
    device, res = results
    cases = {k: v for k, v in res.items() if k.startswith(prefix)}
    assert cases, (device, sorted(res))
    return cases


def test_mlp_each_traversal_matches_fp64(results):
    bad = {}
    for key, r in _cases(results, "mlp-").items():
        if "error" in r:
            bad[key] = r["error"]
            continue
        for which in ("first", "second"):
            for name, err in r.get(which, {}).items():
                if not err <= _tol(key):
                    bad[f"{key}:{which}:{name}"] = err
    assert not bad, (results[0], bad)


def test_qkv_each_traversal_matches_fp64(results):
    bad = {}
    for key, r in _cases(results, "qkv-").items():
        if "error" in r:
            bad[key] = r["error"]
            continue
        for which in ("first", "second"):
            for name, err in r.get(which, {}).items():
                if not err <= _tol(key):
                    bad[f"{key}:{which}:{name}"] = err
    assert not bad, (results[0], bad)


def test_retained_traversal_keeps_saved_input(results):
    bad = [k for k, r in results[1].items() if "retain1" in k and "error" in r]
    bad += [
        k for k, r in _cases(results, "mlp-").items() if "retain1" in k and r.get("x_kept") is False
    ]
    bad += [k for k, r in results[1].items() if "retain1" in k and r.get("dX_into_X_first")]
    assert not bad, (results[0], bad)


def test_single_backward_still_reuses_buffers(results):
    # Without retain_graph the SwiGLU backward writes into the saved e / g, and dX into X when inplace.
    bad = []
    for key, r in results[1].items():
        if "retain0" not in key:
            continue
        if "error" in r:
            bad.append(f"{key}:{r['error']}")
            continue
        if key.startswith("mlp-") and not (r["e_reused_first"] and r["g_reused_first"]):
            bad.append(f"{key}:eg")
        if "inplace1" in key and not r["dX_into_X_first"]:
            bad.append(f"{key}:dX")
    assert not bad, (results[0], bad)
