# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An installed bitsandbytes' paged state (CUDA managed memory behind a CPU-typed tensor marked is_paged) is accepted
by the multi-tensor launch only on the weight's own device and only while free memory holds the part of it not
known to be on the card plus a margin (else bitsandbytes' own paged step runs), and is prefetched through
bitsandbytes before the launch."""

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

# fit gate: free memory holds the paged state not known to be on the card plus a margin. Known on the card: state
# created in this step (bitsandbytes fills it on the device) and state a fitting step left there, less any change of
# free + torch's reserved memory since. Device-wide usage alone is never credited.
GB = 1 << 30
mem = dict(free = 10 * GB, total = 16 * GB, reserved = 2 * GB)
torch.cuda.mem_get_info = lambda device = None: (mem["free"], mem["total"])
torch.cuda.memory_reserved = lambda device = None: mem["reserved"]
def fits(opt, state, free, fresh = 0, reserved = 2 * GB):
    mem.update(free = free, reserved = reserved)
    return O._paged_fits(opt, state, fresh, cuda0)
new = lambda: types.SimpleNamespace()
big = torch.zeros(1, dtype = torch.uint8).expand(2 * GB)  # nbytes 2 GiB, no memory behind it
assert O._paged_margin(16 * GB) == 16 * GB // 10 and O._paged_margin(4 * GB) == GB
assert fits(new(), [big], 10 * GB)                    # no pressure
assert not fits(new(), [big], GB // 2)
assert not fits(new(), [big], 2 * GB)                 # 14 GiB used, maybe this state's pages: not credited
assert fits(new(), [big], 2 * GB + 16 * GB // 10)     # exactly need + margin
# 8 GiB state: 13 GiB free, the launch brings it on the card (5 GiB free): resident, stays batched near capacity
eight = torch.zeros(1, dtype = torch.uint8).expand(8 * GB)
opt = new()
assert fits(opt, [eight], 13 * GB)
assert fits(opt, [eight], 5 * GB) and fits(opt, [eight], 5 * GB)
# torch then reserves 3 GiB more (activations): nothing left the card, still batched at 2 GiB free
assert fits(opt, [eight], 2 * GB, reserved = 5 * GB) and fits(opt, [eight], 2 * GB, reserved = 5 * GB)
assert not fits(opt, [eight], GB, reserved = 6 * GB)  # below the margin whatever is resident
assert fits(opt, [eight], 2 * GB, reserved = 5 * GB)  # torch released it again
# torch spikes 10 GiB past the 2 GiB free (8 GiB of the state evicted), then releases 3: 3 GiB free, 8 GiB missing
assert not fits(opt, [eight], 3 * GB, reserved = 12 * GB)
# another process took 2 GiB since: up to 2 GiB of the state may be off the card, 3 GiB free is short of 2 + 1.6
opt = new()
assert fits(opt, [eight], 13 * GB) and fits(opt, [eight], 5 * GB)
assert not fits(opt, [eight], 3 * GB)
# a later allocation by another process (13 GiB free, then 3 GiB free) never admits it
opt = new()
assert fits(opt, [eight], 13 * GB) and not fits(opt, [eight], 3 * GB)
# state bitsandbytes created this step is on the card: free memory needs only the margin
assert fits(new(), [eight], 2 * GB, fresh = 8 * GB)
assert not fits(new(), [eight], GB, fresh = 8 * GB)
assert not fits(new(), [eight], 2 * GB, fresh = 4 * GB)  # 4 GiB of it not known to be on the card
# fresh state that cannot sit on the card with the margin free is never credited (its creation may have evicted
# its own first buffers), nor is a declined creation remembered as resident
assert not fits(new(), [huge := torch.zeros(1, dtype = torch.uint8).expand(20 * GB)], 2 * GB, fresh = 20 * GB)
opt = new()
assert not fits(opt, [eight], GB, fresh = 8 * GB) and not fits(opt, [eight], 3 * GB)
# a state larger than the card is never admitted, however free memory moves afterwards
huge = torch.zeros(1, dtype = torch.uint8).expand(20 * GB)
opt = new()
assert not fits(opt, [huge], 13 * GB) and not fits(opt, [huge], 0) and not fits(opt, [huge], 3 * GB)
# other tensors than the resident ones: not credited
opt = new()
assert fits(opt, [eight], 13 * GB) and not fits(opt, [big, eight], 5 * GB)
def boom(device = None):
    raise RuntimeError("no device")
torch.cuda.mem_get_info = boom
assert not O._paged_fits(new(), [big], 0, cuda0)      # cannot tell: bitsandbytes' paged step

# concurrent managed access (0 on native Windows and WSL2): queried once per device, platform check without it
import platform
real_uname, real_platform = platform.uname, sys.platform
sys.platform = "linux"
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


FRESH_BODY = f"""
import importlib.util, types
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
import torch
from bitsandbytes.optim import optimizer as O
GB = 1 << 30
cuda1 = torch.device("cuda", 1)

# Two simulated devices, cuda:0 current, weights on cuda:1. bitsandbytes' init_state allocates paged state tagged with
# the weight's device (page_deviceid) and zero-fills it with a kernel on the current device, where its pages land.
current = [0]
free = {{0: 12 * GB, 1: 5 * GB}}
class device:  # torch.cuda.device
    def __init__(self, d):
        self.index = d.index if isinstance(d, torch.device) else d
    def __enter__(self):
        self.prev, current[0] = current[0], self.index
    def __exit__(self, *exc):
        current[0] = self.prev
torch.cuda.device = device
torch.cuda.mem_get_info = lambda d = None: (free[current[0] if d is None else d.index], 16 * GB)
torch.cuda.memory_reserved = lambda d = None: 0

class Opt:
    def __init__(self, params):
        self.state = {{p: {{}} for p in params}}
        self.calls = []
    def init_state(self, group, p, gindex, pindex):
        self.calls.append((p.name, current[0]))
        st = self.state[p]
        for k in ("state1", "state2"):
            t = torch.zeros(1, dtype = torch.uint8).expand(GB)  # 1 GiB, no memory behind it
            t.is_paged, t.page_deviceid = True, p.device.index
            free[current[0]] -= t.numel()  # first touch by the fill kernel
            st[k] = t
class P:
    def __init__(self, name):
        self.name, self.device = name, cuda1
a, b = P("a"), P("b")
opt = Opt([a, b])
active = [(0, 0, {{}}, a), (0, 1, {{}}, b)]

fresh = O._init_fresh(opt, active, cuda1)
assert fresh == {{id(a), id(b)}}
assert opt.calls == [("a", 1), ("b", 1)], opt.calls  # initialized with the weights' device current
assert current[0] == 0                                 # caller's device restored
assert free == {{0: 12 * GB, 1: GB}}, free             # the new state sits on cuda:1
# the gate credits it to cuda:1, where 1 GiB free is now short of the 1.6 GiB margin: bitsandbytes' own step
paged = [v for st in opt.state.values() for v in st.values()]
assert all(O._paged_on(v, cuda1) for v in paged)
assert not O._paged_fits(opt, paged, 4 * GB, cuda1)
free[1] = 3 * GB
assert O._paged_fits(opt, paged, 4 * GB, cuda1)

# a step with no new state never switches devices
def refuse(d):
    raise AssertionError("device switch without new state")
torch.cuda.device = refuse
assert O._init_fresh(opt, active, cuda1) == set() and len(opt.calls) == 2
print("OK")
"""


def test_fresh_state_initialized_on_weight_device():
    env = dict(
        os.environ, UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1", CUDA_VISIBLE_DEVICES = ""
    )
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(FRESH_BODY)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
        cwd = REPO,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr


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
