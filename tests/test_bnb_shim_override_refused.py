# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The bitsandbytes stand-in refuses skip_zeros / max_unorm in its constructors; a per-parameter GlobalOptimManager
override of either reaches update_step instead. It must be refused there too, before the weight or the optimizer
state change, not silently ignored (Lion with skip_zeros would move a weight on a zero-gradient step). CPU, fresh
interpreter that loads the installer by path."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

BODY = f"""
import importlib.util, json
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
import torch
import bitsandbytes as bnb
out = {{}}
for cls in ("Lion8bit", "Lion32bit", "AdamW8bit", "AdamW32bit", "AdEMAMix8bit"):
    for key, value in (("skip_zeros", True), ("max_unorm", 1.0)):
        torch.manual_seed(0)
        lin = torch.nn.Linear(64, 64)  # 4096-element weight: 8-bit state
        mng = bnb.optim.GlobalOptimManager.get_instance()
        mng.initialize()
        mng.register_parameters(lin.parameters())
        mng.override_config(lin.weight, key, value)
        opt = getattr(bnb.optim, cls)(lin.parameters(), lr = 1e-2)
        lin.weight.grad = torch.ones_like(lin.weight)
        lin.bias.grad = torch.ones_like(lin.bias)
        before = lin.weight.detach().clone()
        try:
            opt.step()
            refused = False
        except ValueError as error:
            refused = "skip_zeros" in str(error)
        st = opt.state.get(lin.weight, {{}})
        out[f"{{cls}}/{{key}}"] = {{"refused": refused, "weight_unchanged": bool(torch.equal(before, lin.weight)),
                                   "step": int(st.get("step", 0))}}
        mng.initialize()
print("OUT " + json.dumps(out))
"""


def test_per_parameter_unsupported_override_is_refused():
    env = dict(
        os.environ, UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1", CUDA_VISIBLE_DEVICES = ""
    )
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    for case, row in out.items():
        assert row["refused"] and row["weight_unchanged"] and row["step"] == 0, (case, row)
