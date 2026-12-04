# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Q-GaLore without weight quantization (the default) rounds the bfloat16 weight update stochastically. CPU."""

import importlib.util
import os
import subprocess
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PROBE = r"""
import importlib.machinery, importlib.util, os, sys, types
import torch
root = sys.argv[1]
for name, path in (("unsloth", "unsloth"), ("unsloth.optimizers", "unsloth/optimizers")):
    pkg = types.ModuleType(name)
    pkg.__path__ = [os.path.join(root, path)]
    pkg.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
    sys.modules[name] = pkg
spec = importlib.util.spec_from_file_location(
    "unsloth.optimizers.q_galore_adamw", os.path.join(root, "unsloth/optimizers/q_galore_adamw.py")
)
Q = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = Q
spec.loader.exec_module(Q)


def run(dtype, **group):
    torch.manual_seed(0)
    w = torch.nn.Parameter((torch.randn(64, 128) * 0.05).to(dtype))
    start = w.detach().float().clone()
    opt = Q.QGaLoreAdamW8bit([{"params": [w], "rank": 8, "update_proj_gap": 200, **group}], lr = 1e-4)
    for s in range(5):
        w.grad = (torch.randn(64, 128, generator = torch.Generator().manual_seed(s)) * 1e-2).to(dtype)
        opt.step()
    return w.detach().float() - start


ref = run(torch.float32).double()
kept = lambda d: float((d.double() * ref).sum() / (ref * ref).sum())
print("KEPT", kept(run(torch.bfloat16)), kept(run(torch.bfloat16, stochastic_round = False)))
"""


def _run(env):
    # Out of the suite's GPU-less guard: unsloth_zoo's device probe must pick the CPU here.
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_DISABLE_CPU_FALLBACK"} | {
        "UNSLOTH_IS_PRESENT": "1",
        **env,
    }
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, _ROOT], capture_output = True, text = True, env = env, timeout = 600
    )
    for line in out.stdout.splitlines():
        if line.startswith("KEPT "):
            return [float(x) for x in line.split()[1:]]
    if "No module named" in out.stderr or "bitsandbytes" in out.stderr:
        pytest.skip(out.stderr[-400:])
    pytest.fail(out.stdout[-2000:] + out.stderr[-3000:])


def test_bf16_weight_keeps_the_float32_update():
    pytest.importorskip("bitsandbytes")
    if importlib.util.find_spec("unsloth_zoo") is None:
        pytest.skip("unsloth_zoo not installed")
    on, opted_out = _run({"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "1"})
    off, _ = _run({"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "0"})
    # Round to nearest kept about 7% of the float32 run's update; stochastic rounding keeps it on average.
    assert abs(on - 1) < 0.1, on
    assert off < 0.3 and opted_out < 0.3, (off, opted_out)
