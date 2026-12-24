# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The bitsandbytes stand-in refuses skip_zeros (and max_unorm outside Adam / AdamW) in its constructors; a
per-parameter GlobalOptimManager override of either reaches update_step instead. It must be refused there too,
before the weight or the optimizer state change, not silently ignored (Lion with skip_zeros would move a weight on
a zero-gradient step). Adam / AdamW apply a max_unorm override (32-bit state). CPU, fresh interpreter that loads
the installer by path."""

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
        for where in ("first", "last"):  # a refusal on a later weight must not leave earlier ones stepped
            torch.manual_seed(0)
            a, b = torch.nn.Linear(64, 64), torch.nn.Linear(64, 64)  # 4096-element weights: 8-bit state
            params = [*a.parameters(), *b.parameters()]
            mng = bnb.optim.GlobalOptimManager.get_instance()
            mng.initialize()
            mng.register_parameters(params)
            mng.override_config(a.weight if where == "first" else b.weight, key, value)
            opt = getattr(bnb.optim, cls)(params, lr = 1e-2)
            for p in params:
                p.grad = torch.ones_like(p)
            before = [p.detach().clone() for p in params]
            try:
                opt.step()
                refused = False
            except ValueError as error:
                refused = "skip_zeros" in str(error)
            except Exception as error:
                refused = repr(error)
            out[f"{{cls}}/{{key}}/{{where}}"] = {{
                "refused": refused,
                "weights_unchanged": all(torch.equal(x, p) for x, p in zip(before, params)),
                "stepped": sum(int(opt.state.get(p, {{}}).get("step", 0)) for p in params),
                "state_allocated": sum(len(opt.state.get(p, {{}})) > 0 for p in params),
            }}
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
        if case.startswith("AdamW") and "/max_unorm/" in case:
            # applied: every weight steps once
            assert row["refused"] is False and not row["weights_unchanged"], (case, row)
            assert row["stepped"] == 4 and row["state_allocated"] == 4, (case, row)
            continue
        assert row["refused"] is True and row["weights_unchanged"], (case, row)
        assert row["stepped"] == 0 and row["state_allocated"] == 0, (case, row)
