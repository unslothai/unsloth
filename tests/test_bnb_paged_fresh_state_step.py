# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The multi-tensor step on an installed bitsandbytes' paged Adam creates fresh state once per weight, with the
weights' device current (bitsandbytes' fill runs on the current device and first touch places managed memory there),
and the fit gate sees it there. Runs the real bitsandbytes optimizer and state initializer through the step entry
on CPU; the second CUDA device, free memory and managed allocation are simulated."""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_PKG = os.path.join(REPO, "unsloth", "bnb_shim", "bitsandbytes", "__init__.py")

BODY = f"""
import importlib.util, json, sys, warnings
from types import SimpleNamespace
from unittest.mock import patch
import torch
import bitsandbytes
from bitsandbytes.optim.optimizer import Optimizer2State, Optimizer8bit

spec = importlib.util.spec_from_file_location("_unsloth_bnb_stand_in", {SHIM_PKG!r})
stand_in = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stand_in
spec.loader.exec_module(stand_in)
route = stand_in.optim.optimizer

GB = 1 << 30
weight_device = torch.device("cuda", 1)
native_device = torch.Tensor.device
current = [0]

class Device:
    def __init__(self, device):
        self.index = device.index
    def __enter__(self):
        self.prior, current[0] = current[0], self.index
    def __exit__(self, *_):
        current[0] = self.prior

class Admitted(Exception):
    pass

class Plan:
    def __init__(self, *_):
        raise Admitted

def run(duplicate):
    p = torch.nn.Parameter(torch.zeros(131072))
    p.grad = torch.ones_like(p)
    on_cuda1 = {{id(p), id(p.grad)}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt = bitsandbytes.optim.PagedAdamW32bit([p, p] if duplicate else [p])
    manager = opt.page_mng.paged_tensors
    manager.clear()
    current[0] = 0
    one = p.numel() * p.element_size()
    # cuda:1 holds exactly one moment plus the margin: fits only if the new state is known to sit on cuda:1
    free = {{0: 12 * GB, 1: 8 * GB if duplicate else route._paged_margin(16 * GB) + one}}
    fills = []

    def get_paged(*shape, dtype, device):  # bitsandbytes registers it with its page manager itself
        t = torch.empty(shape, dtype = dtype)
        t.is_paged, t.page_deviceid = True, device.index
        return t

    def fill(t, value):
        t.fill_(value)
        fills.append(current[0])
        free[current[0]] -= t.nbytes

    def device(t):
        return weight_device if id(t) in on_cuda1 else native_device.__get__(t)

    with (
        patch.object(torch.Tensor, "device", property(device)),
        patch.object(torch.cuda, "device", Device),
        patch.object(torch.cuda, "mem_get_info", lambda d: (free[d.index], 16 * GB)),
        patch.object(torch.cuda, "memory_reserved", lambda d: 0),
        patch.object(route, "_concurrent_managed_access", lambda d: True),
        patch.object(route, "_triton_kernels", lambda d: SimpleNamespace(MultiTensorPlan = Plan)),
        patch.object(bitsandbytes.functional, "get_paged", get_paged),
        patch.object(bitsandbytes.functional, "fill", fill),
    ):
        try:
            assert route._multi_tensor_step(opt, Optimizer2State, Optimizer8bit) is False
            decision = "declined"
        except Admitted:
            decision = "admitted"
    live = {{id(opt.state[p][k]) for k in ("state1", "state2")}}
    return dict(
        fills = fills,
        current = current[0],
        decision = decision,
        buffers = len(manager),
        orphaned = sum(id(t) not in live for t in manager),
    )

out = dict(single = run(False), duplicate = run(True))
print("RESULT " + json.dumps(out))
"""


def _run():
    pytest.importorskip("bitsandbytes")
    env = dict(
        os.environ,
        UNSLOTH_BNB_SHIM = "0",
        UNSLOTH_BNB_SHIM_MULTI_TENSOR = "1",
        CUDA_VISIBLE_DEVICES = "",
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
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout + proc.stderr
    import json

    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope = "module")
def result():
    return _run()


def test_fresh_paged_state_filled_on_weight_device(result):
    single = result["single"]
    # both moments zero-filled with cuda:1 current, the caller's cuda:0 restored afterwards
    assert single["fills"] == [1, 1], single
    assert single["current"] == 0, single
    # the new state is credited to cuda:1, which now has less than the margin free: bitsandbytes' own step
    assert single["decision"] == "declined", single
    assert single["buffers"] == 2 and single["orphaned"] == 0, single


def test_duplicate_weight_allocates_paged_state_once(result):
    duplicate = result["duplicate"]
    # [p, p] in one group (torch only warns): one pair of paged moments, none left behind in the page manager
    assert duplicate["fills"] == [1, 1], duplicate
    assert duplicate["buffers"] == 2, duplicate
    assert duplicate["orphaned"] == 0, duplicate
