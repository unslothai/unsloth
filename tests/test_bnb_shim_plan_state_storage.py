# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The stand-in's multi-tensor plan holds raw addresses of each weight's optimizer state. A state tensor whose storage
was swapped in place (Tensor.set_, keeping the Python object) must not reuse the plan: the launch would update the
old memory. CPU, fresh interpreter that loads the installer by path."""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

BODY = f"""
import importlib.util, types
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
import torch
from bitsandbytes.optim import optimizer as O
p = torch.nn.Parameter(torch.zeros(4096))
st = dict(step = 3, state1 = torch.zeros(4096, dtype = torch.uint8), state2 = torch.zeros(4096, dtype = torch.uint8),
          absmax1 = torch.zeros(16), absmax2 = torch.zeros(16), qmap1 = torch.zeros(256), qmap2 = torch.zeros(256))
plan = types.SimpleNamespace(members = [[p, st, 0, O._state_ids(st), 3, p.data_ptr()]])
members = [(0, p, st)]
assert O._plan_matches(plan, members, {{0: 0}})
for key in ("state1", "state2", "absmax1", "absmax2"):
    old = st[key]
    keep = old.clone()  # the old storage stays alive: no allocator reuse can hide a stale pointer
    replacement = torch.zeros_like(old)
    st[key].set_(replacement)
    assert st[key] is old and st[key].data_ptr() != keep.data_ptr()
    assert not O._plan_matches(plan, members, {{0: 0}}), key
    plan.members[0][3] = O._state_ids(st)
    assert O._plan_matches(plan, members, {{0: 0}}), key
print("OK")
"""


def test_plan_not_reused_after_in_place_state_storage_swap():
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
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr
