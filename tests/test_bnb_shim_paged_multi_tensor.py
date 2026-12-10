# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An installed bitsandbytes' paged state (CUDA managed memory behind a CPU-typed tensor marked is_paged) is accepted
by the multi-tensor launch only on the weight's own device and only while all of it fits on the card (else bitsandbytes'
own paged step runs), and is prefetched through bitsandbytes before the launch."""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

BODY = f"""
import importlib.util, sys, types
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
import torch
from bitsandbytes.optim import optimizer as O
cuda0, cuda1, cpu = torch.device("cuda", 0), torch.device("cuda", 1), torch.device("cpu")

def paged(device_index):
    t = torch.zeros(8, dtype = torch.uint8)
    t.is_paged, t.page_deviceid = True, device_index
    return t

assert O._paged_on(paged(0), cuda0)
assert not O._paged_on(paged(1), cuda0)       # another device's pages
assert not O._paged_on(paged(0), cpu)         # CPU weights never launch
assert not O._paged_on(torch.zeros(8), cuda0) # plain host memory is not device accessible
plain = torch.zeros(8)
plain.page_deviceid = 0
assert not O._paged_on(plain, cuda0)

seen = []
F = types.ModuleType("bitsandbytes.functional")
F.prefetch_tensor = lambda t, to_cpu = False: seen.append((t, to_cpu))
real = sys.modules.get("bitsandbytes.functional")
sys.modules["bitsandbytes.functional"] = F
a, b = paged(0), paged(0)
O._prefetch([a, b])
assert [x for x, _ in seen] == [a, b] and not any(c for _, c in seen)
del F.prefetch_tensor
O._prefetch([a])  # a bitsandbytes without prefetch_tensor: nothing to do
sys.modules["bitsandbytes.functional"] = real

# fit gate: all paged state must fit beside the caching allocator's reservation plus a margin
GB = 1 << 30
mem = dict(free = 10 * GB, total = 16 * GB, reserved = 4 * GB)
torch.cuda.mem_get_info = lambda device = None: (mem["free"], mem["total"])
torch.cuda.memory_reserved = lambda device = None: mem["reserved"]
big = torch.zeros(1, dtype = torch.uint8).expand(2 * GB)  # nbytes 2 GiB, no memory behind it
assert O._paged_margin(16 * GB) == 16 * GB // 10 and O._paged_margin(4 * GB) == GB
assert O._paged_fits([big], cuda0)                 # 10 GiB free: no pressure
mem.update(free = GB // 2, reserved = 14 * GB)     # 1.5 GiB held (context + resident pages): 2 GiB will not fit
assert not O._paged_fits([big], cuda0)
mem.update(free = 2 * GB, reserved = 10 * GB)      # 4 GiB held: the 2 GiB already on the card count once
assert O._paged_fits([big], cuda0)
mem.update(free = GB, reserved = 10 * GB)          # 5 GiB held but only 2 GiB of it is this state
assert not O._paged_fits([big], cuda0)
# another process holds 11 GiB from the first step: never credited as this state's resident pages
O._PAGED_HELD_FLOOR.clear()
mem.update(free = 3 * GB, reserved = 2 * GB)
eight = torch.zeros(1, dtype = torch.uint8).expand(8 * GB)
assert not O._paged_fits([eight], cuda0)
mem.update(free = 11 * GB, reserved = 2 * GB)      # the other process left: 3 GiB held, 8 GiB state fits
assert O._paged_fits([eight], cuda0)
def boom(device = None):
    raise RuntimeError("no device")
torch.cuda.mem_get_info = boom
assert not O._paged_fits([big], cuda0)             # cannot tell: bitsandbytes' paged step

# concurrent managed access (0 on native Windows and WSL2): queried once per device, platform check without it
import platform
real_uname, real_platform = platform.uname, sys.platform
platform.uname = lambda: types.SimpleNamespace(release = "5.15.167.4-microsoft-standard-WSL2")
assert O._wsl_or_windows()
platform.uname = lambda: types.SimpleNamespace(release = "6.8.0-1020-aws")
assert not O._wsl_or_windows()
sys.platform = "win32"
assert O._wsl_or_windows()
sys.platform = real_platform
platform.uname = real_uname

calls = []
def query(value):
    def q(index):
        calls.append(index)
        return value
    return q
O._CONCURRENT_MANAGED.clear()
O._query_concurrent_managed = query(False)
assert not O._concurrent_managed_access(cuda0)
assert not O._concurrent_managed_access(cuda0) and calls == [0]  # cached per device
O._query_concurrent_managed = query(True)
assert O._concurrent_managed_access(cuda1) and calls == [0, 1]
for win, expected in ((True, False), (False, True)):  # attribute unavailable: platform check
    O._CONCURRENT_MANAGED.clear()
    O._query_concurrent_managed = query(None)
    O._wsl_or_windows = lambda win = win: win
    assert O._concurrent_managed_access(cuda0) is expected

# attribute 0: an installed bitsandbytes' paged optimizer declines the launch (bitsandbytes' own step runs)
class RealBnb2State:  # stands for bitsandbytes' Optimizer2State (base2 passed by own_8bit)
    pass
paged_opt = types.SimpleNamespace(is_paged = True)
plain_opt = types.SimpleNamespace(is_paged = False)
O._CONCURRENT_MANAGED.clear()
O._query_concurrent_managed = query(False)
assert O._paged_declined(paged_opt, RealBnb2State, cuda0)
assert not O._paged_declined(plain_opt, RealBnb2State, cuda0)        # not paged: unchanged
assert not O._paged_declined(paged_opt, O.Optimizer2State, cuda0)    # stand-in: paged is cosmetic
O._CONCURRENT_MANAGED.clear()
O._query_concurrent_managed = query(True)
assert not O._paged_declined(paged_opt, RealBnb2State, cuda0)
print("OK")
"""


def test_paged_state_gate_and_prefetch():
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
