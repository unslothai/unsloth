# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import inspect
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

triton = pytest.importorskip("triton")

from real_accelerator import has_real_cuda  # noqa: E402

_PATH = os.path.join(
    os.path.dirname(__file__), "..", "unsloth", "kernels", "large_head_attention.py"
)
_HAS_CACHE_RESULTS = "cache_results" in inspect.signature(triton.autotune).parameters
_KERNELS = ("_lh_fwd", "_lh_bwd_dq", "_lh_bwd_dkdv")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not _HAS_CACHE_RESULTS, reason = "Triton without autotune(cache_results=)")
def test_autotuners_cache_results_and_kill_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LH_AUTOTUNE_CACHE", raising = False)
    on = _load("_lh_autotune_cache_on")
    assert on._AUTOTUNE_CACHE_KWARGS == {"cache_results": True}
    for name in _KERNELS:
        assert getattr(on, name).cache_results is True, name
    monkeypatch.setenv("UNSLOTH_LH_AUTOTUNE_CACHE", "0")
    off = _load("_lh_autotune_cache_off")
    assert off._AUTOTUNE_CACHE_KWARGS == {}
    for name in _KERNELS:
        # Kill switch: no disk cache, whatever Triton's global setting.
        assert getattr(off, name).cache_results is False, name


@pytest.mark.skipif(not _HAS_CACHE_RESULTS, reason = "Triton without autotune(cache_results=)")
def test_kill_switch_overrides_tritons_global_autotune_cache(monkeypatch):
    # vLLM exports TRITON_CACHE_AUTOTUNING=1; Triton ORs it into every autotuner's cache_results.
    monkeypatch.setenv("TRITON_CACHE_AUTOTUNING", "1")
    monkeypatch.setenv("UNSLOTH_LH_AUTOTUNE_CACHE", "0")
    off = _load("_lh_autotune_cache_off_global_on")
    for name in _KERNELS:
        assert getattr(off, name).cache_results is False, name
    monkeypatch.setenv("UNSLOTH_LH_AUTOTUNE_CACHE", "1")
    on = _load("_lh_autotune_cache_on_global_on")
    for name in _KERNELS:
        assert getattr(on, name).cache_results is True, name


_RUN = textwrap.dedent(
    """
    import importlib.util, json, sys
    import torch
    spec = importlib.util.spec_from_file_location("_lh", sys.argv[1])
    lh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lh)
    torch.manual_seed(0)
    B, H, HKV, S, D = 1, 4, 1, 160, 512
    dt = torch.bfloat16
    q = torch.randn(B, H, S, D, device = "cuda", dtype = dt, requires_grad = True)
    k = torch.randn(B, HKV, S, D, device = "cuda", dtype = dt, requires_grad = True)
    v = torch.randn(B, HKV, S, D, device = "cuda", dtype = dt, requires_grad = True)
    i = torch.arange(S, device = "cuda", dtype = torch.int32)
    lo = torch.zeros(B, S, device = "cuda", dtype = torch.int32)
    hi = i[None].expand(B, S).contiguous()
    o = lh.large_head_attention(q, k, v, lo, hi)
    o.float().square().sum().backward()
    torch.cuda.synchronize()
    benched = {n: hasattr(getattr(lh, n), "bench_time") for n in ("_lh_fwd", "_lh_bwd_dq", "_lh_bwd_dkdv")}
    torch.save([o.detach().cpu(), q.grad.cpu(), k.grad.cpu(), v.grad.cpu()], sys.argv[2])
    print("RESULT " + json.dumps(benched))
    """
)


def _run(tmp_path, tag, env_extra):
    env = dict(os.environ)
    # vLLM sets TRITON_CACHE_AUTOTUNING globally; test this file's own switch.
    env.pop("TRITON_CACHE_AUTOTUNING", None)
    env.update(env_extra)
    env["TRITON_CACHE_DIR"] = str(tmp_path / "triton_cache")
    env["UNSLOTH_LH_TILES"] = "0"  # autotuned path on every GPU
    out = tmp_path / f"{tag}.pt"
    proc = subprocess.run(
        [sys.executable, "-c", _RUN, os.path.abspath(_PATH), str(out)],
        env = env,
        capture_output = True,
        text = True,
    )
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and line, proc.stderr[-4000:]
    return json.loads(line[-1][len("RESULT ") :]), torch.load(out)


@pytest.mark.skipif(
    not (has_real_cuda() and torch.version.hip is None and _HAS_CACHE_RESULTS),
    reason = "CUDA + Triton cache_results",
)
@pytest.mark.skipif(
    has_real_cuda() and torch.cuda.get_device_capability()[0] < 8,
    reason = "sm80+ (bf16, shared memory)",
)
def test_second_process_skips_benchmarking_with_identical_outputs(tmp_path):
    first, out1 = _run(tmp_path, "first", {"UNSLOTH_LH_AUTOTUNE_CACHE": "1"})
    second, out2 = _run(tmp_path, "second", {"UNSLOTH_LH_AUTOTUNE_CACHE": "1"})
    assert all(first.values()), first
    assert not any(second.values()), second
    for a, b in zip(out1, out2):
        assert torch.equal(a, b)
    # Kill switch re-benchmarks and may pick another config, so outputs are not compared.
    third, _ = _run(tmp_path, "third", {"UNSLOTH_LH_AUTOTUNE_CACHE": "0"})
    assert all(third.values()), third
    # ... even when Triton's global switch (set by vLLM) would read the warm cache.
    fourth, _ = _run(
        tmp_path, "fourth", {"UNSLOTH_LH_AUTOTUNE_CACHE": "0", "TRITON_CACHE_AUTOTUNING": "1"}
    )
    assert all(fourth.values()), fourth
