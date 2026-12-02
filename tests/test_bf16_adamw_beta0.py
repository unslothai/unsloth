# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

MODULE = Path(__file__).resolve().parents[1] / "unsloth/optimizers/bf16_adamw.py"

# Runs the real Triton kernel on CPU through the interpreter, next to the CPU update.
_KERNEL_SCRIPT = r"""
import importlib.util, json, sys
import torch
spec = importlib.util.spec_from_file_location("_bf16_adamw_interp", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
out = {"module": mod.__file__}
for b1, b2 in ((0.0, 0.0), (0.0, 0.999), (0.9, 0.0), (0.9, 0.999)):
    p = torch.zeros(4, dtype = torch.bfloat16); m = torch.zeros(4); v = torch.zeros(4)
    pc = torch.zeros(4, dtype = torch.bfloat16); mc = torch.zeros(4); vc = torch.zeros(4)
    step = torch.zeros((), dtype = torch.int64); seed = torch.tensor(3407, dtype = torch.int64)
    for t, g in enumerate((8192.0, 1.0, -3.0), 1):
        step += 1
        grad = torch.full((4,), g, dtype = torch.bfloat16)
        mod._adamw_single[(1,)](p, grad, m, v, step, torch.tensor(1e-3), 4, seed, 0, b1, b2, 1e-8, 0.0, 256)
        pf = pc.float()
        mod._cpu_update(pf, grad, mc, vc, torch.tensor(t), 1e-3, 3407, 0, b1, b2, 1e-8, 0.0)
        pc = pf.to(torch.bfloat16)
    out[f"{b1},{b2}"] = [m.tolist(), v.tolist(), mc.tolist(), vc.tolist(), p.float().tolist(), pc.float().tolist()]
print("RESULT" + json.dumps(out))
"""


def _load():
    spec = importlib.util.spec_from_file_location("_test_bf16_adamw_beta0", MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_triton_kernel_moments_match_cpu_form_at_zero_betas():
    pytest.importorskip("triton")
    import json

    env = dict(os.environ, TRITON_INTERPRET = "1")
    proc = subprocess.run(
        [sys.executable, "-c", _KERNEL_SCRIPT, str(MODULE)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT")][-1]
    out = json.loads(line[len("RESULT") :])
    assert Path(out.pop("module")).resolve() == MODULE
    for key, (m, v, mc, vc, p, pc) in out.items():
        # beta = 0 must give m = g and v = g * g exactly; the lerp form cancelled to 0.
        torch.testing.assert_close(torch.tensor(m), torch.tensor(mc), rtol = 1e-6, atol = 0, msg = key)
        torch.testing.assert_close(torch.tensor(v), torch.tensor(vc), rtol = 1e-6, atol = 0, msg = key)
        # Stochastic rounding streams differ, so the parameters agree to one bf16 ulp.
        torch.testing.assert_close(
            torch.tensor(p), torch.tensor(pc), rtol = 2**-6, atol = 1e-6, msg = key
        )


def test_cpu_shard_draws_are_bounded_and_match_unsharded_stream(monkeypatch):
    api = _load()
    torch.manual_seed(0)
    n, offset = 4096, 3 * 4096
    full_p = (torch.randn(offset + n) * 1e-3).float()
    grad = torch.randn(offset + n).to(torch.bfloat16)

    ref = full_p.clone()
    api._cpu_update(
        ref,
        grad,
        torch.zeros(offset + n),
        torch.zeros(offset + n),
        torch.tensor(1),
        1e-3,
        3407,
        0,
        0.9,
        0.999,
        1e-8,
        0.0,
    )

    sizes = []
    real = torch.randint

    def spy(high, size, *args, **kwargs):
        sizes.append(int(torch.Size(size).numel()))
        return real(high, size, *args, **kwargs)

    monkeypatch.setattr(api.torch, "randint", spy)
    if hasattr(api, "_CPU_SKIP_CHUNK"):
        monkeypatch.setattr(api, "_CPU_SKIP_CHUNK", 1000)
    shard = full_p[offset:].clone()
    api._cpu_update(
        shard,
        grad[offset:],
        torch.zeros(n),
        torch.zeros(n),
        torch.tensor(1),
        1e-3,
        3407,
        offset,
        0.9,
        0.999,
        1e-8,
        0.0,
    )
    assert torch.equal(shard.view(torch.int32), ref[offset:].view(torch.int32))
    # The prefix is skipped in chunks: no single draw covers offset + numel elements.
    assert max(sizes) <= max(n, 1000), sizes
