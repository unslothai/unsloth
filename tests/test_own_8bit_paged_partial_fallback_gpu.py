# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A paged optimizer whose second multi-tensor launch fails steps the rest per tensor and still fences the launch
device before step() returns (the host may read managed state right after it). The weights are large enough for
bitsandbytes to page their state (100,000 elements or more), and the test checks that it did."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None, reason = "needs an NVIDIA GPU"
    ),
]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope = "module", autouse = True)
def _bitsandbytes_encoding():
    # Bit for bit against bitsandbytes, which lets a second moment encode to zero (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


BODY = r"""
import json
import torch
import unsloth
import bitsandbytes as bnb
from unsloth.optimizers import own_8bit
from unsloth.kernels import adam8bit_blockwise as K
assert not getattr(bnb, "__unsloth_shim__", False), "needs the real bitsandbytes"
out = {"concurrent_managed": bool(own_8bit._stand_in()._concurrent_managed_access(torch.device("cuda")))}
calls = {"launch": 0}
launch = K.MultiTensorPlan.launch


def flaky(self, *args, **kwargs):
    calls["launch"] += 1
    if calls["launch"] == 2:
        synced.clear()  # only fences after the failure count
        raise RuntimeError("simulated Triton launch failure")
    return launch(self, *args, **kwargs)


synced = []
K.MultiTensorPlan.launch = flaky
sync = torch.cuda.synchronize
torch.cuda.synchronize = lambda device = None: (synced.append(str(device)), sync(device))[1]
g = torch.Generator().manual_seed(0)
params = [
    torch.nn.Parameter((torch.randn(131072, generator = g) * 0.02).to("cuda", dtype))
    for dtype in (torch.float32, torch.float16)
]  # two dtypes: two launches
before = [p.detach().clone() for p in params]
opt = bnb.optim.PagedAdamW8bit(params, lr = 1e-3)
for p in params:
    p.grad = torch.randn(p.shape, generator = g).to("cuda", p.dtype)
opt.step()
out["launches"] = calls["launch"]
out["device"] = str(params[0].device)
out["paged"] = [
    bool(getattr(opt.state[p][k], "is_paged", False)) for p in params for k in ("state1", "state2")
]
out["steps"] = [int(opt.state[p]["step"]) for p in params]
out["synced"] = synced
out["moved"] = [bool((p.detach() != b).any()) for p, b in zip(params, before)]
out["routed"] = own_8bit.ROUTED["multi_tensor"]
print("OUT " + json.dumps(out))
"""


def test_partial_launch_fallback_still_fences():
    pytest.importorskip("bitsandbytes")
    env = dict(os.environ, UNSLOTH_BNB_SHIM = "0")
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True, text = True, env = env, timeout = 900, cwd = REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    print(out)
    if not out["concurrent_managed"]:
        pytest.skip("no concurrent managed access: paged optimizers keep bitsandbytes' own step")
    assert (
        out["launches"] == 2 and out["routed"] == 1
    ), out  # first launch ran, second failed, step routed
    assert (
        out["paged"] == [True] * 4
    ), out  # both moments of both weights are managed (paged) memory
    assert out["moved"] == [True, True] and out["steps"] == [
        1,
        1,
    ], out  # the failed partition stepped once per tensor
    assert out["device"] in out["synced"], out  # the weights' device was fenced after the failure
