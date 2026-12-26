# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Per weight launch plans of Unsloth's 8-bit / 32-bit optimizer kernels (unsloth/kernels/adam8bit_blockwise.py):
a repeated per weight step (Adam, Lion, AdEMAMix; 8-bit and 32-bit state) launches through a cached plan, bit for bit
the checked launch's result; the plan bumps the weight's autograd version (backward through a graph saved before the
step raises); swapping a state tensor's storage (set_) or the weight's storage drops the plan; a new gradient tensor
each step is fine; UNSLOTH_OPTIM_LAUNCH_PLANS=0 turns plans off."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason = "needs an NVIDIA GPU"
)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope = "module", autouse = True)
def _bitsandbytes_encoding():
    # Bit for bit against bitsandbytes, which lets a second moment encode to zero (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


BODY = r"""
import json, torch
from unsloth.kernels import adam8bit_blockwise as A
from unsloth.kernels import lion_ademamix_8bit as L
dev = "cuda"
HALF = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def qmaps():
    # bitsandbytes' dynamic maps are not needed for equality: any sorted 256-entry signed / unsigned code works
    q1 = torch.linspace(-1, 1, 256, device = dev)
    q2 = torch.linspace(0, 1, 256, device = dev)
    return q1, q2


def operands(kind, n, dtype, seed):
    g = torch.Generator(device = dev).manual_seed(seed)
    p = torch.nn.Parameter((torch.randn(n, generator = g, device = dev) * 0.1).to(dtype))
    blocks = -(n // -256)
    q1, q2 = qmaps()
    u8 = lambda m: torch.full((m,), 128, dtype = torch.uint8, device = dev)
    f32 = lambda m: torch.zeros(m, device = dev)
    if kind == "adam8":
        st = [u8(n), torch.zeros(n, dtype = torch.uint8, device = dev), q1, q2, f32(blocks), f32(blocks)]
    elif kind == "adam32":
        st = [f32(n), f32(n)]
    elif kind == "lion8":
        st = [u8(n), q1, f32(blocks)]
    elif kind == "lion32":
        st = [f32(n)]
    elif kind == "ademamix8":
        st = [u8(2 * n), torch.zeros(n, dtype = torch.uint8, device = dev), q1, q2, f32(2 * blocks), f32(blocks)]
    else:
        st = [f32(2 * n), f32(n)]
    return p, st


def step(kind, p, g, st, t, lr = 1e-3, wd = 0.01):
    if kind == "adam8":
        A.adam_8bit_blockwise_step(p, g, *st, t, lr, 0.9, 0.999, 1e-8, wd)
    elif kind == "adam32":
        A.adam_32bit_step(p, g, *st, t, lr, 0.9, 0.999, 1e-8, wd)
    elif kind == "lion8":
        L.lion_8bit_blockwise_step(p, g, *st, t, lr, 0.9, 0.99, wd)
    elif kind == "lion32":
        L.lion_32bit_step(p, g, *st, t, lr, 0.9, 0.99, wd)
    elif kind == "ademamix8":
        L.ademamix_8bit_blockwise_step(p, g, *st, t, lr, 0.9, 0.999, 0.9999, 5.0, 1e-8, wd)
    else:
        L.ademamix_32bit_step(p, g, *st, t, lr, 0.9, 0.999, 0.9999, 5.0, 1e-8, wd)


def bits(x):
    return x.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[x.element_size()])


out = {"plans_on": A._PLANS_ON}
for kind in ("adam8", "adam32", "lion8", "lion32", "ademamix8", "ademamix32"):
    for n, dtype in ((65536, torch.float32), (5000, HALF), (4096, torch.float16)):
        pa, sa = operands(kind, n, dtype, 0)
        pb, sb = operands(kind, n, dtype, 0)
        planned = []
        bumped, raised, swap_unplanned = [], [], None
        for t in range(1, 9):
            gen = torch.Generator(device = dev).manual_seed(100 + t)
            grad = (torch.randn(n, generator = gen, device = dev) * 1e-2).to(dtype)  # a new tensor every step
            if t == 5:  # same values in new storage: the plan must not be used for this call
                with torch.no_grad():
                    sa[0].set_(sa[0].clone())
                    sb[0].set_(sb[0].clone())
            loss = (pa * pa).float().sum()  # the product saves pa itself for backward (any dtype)
            before, version = A.PLANNED_LAUNCHES[0], pa._version
            with torch.no_grad():
                step(kind, pa, grad.clone(), sa, t, wd = 0.01 if t < 7 else 0.0)
            used = A.PLANNED_LAUNCHES[0] - before
            planned.append(used)
            bumped.append(pa._version > version)  # planned and checked launches alike
            try:
                loss.backward()
                raised.append(False)
            except RuntimeError as error:
                raised.append("modified by an inplace operation" in str(error))
            if t == 5:
                swap_unplanned = used == 0
            on, A._PLANS_ON = A._PLANS_ON, False  # copy b: the checked launch every step
            try:
                with torch.no_grad():
                    step(kind, pb, grad.clone(), sb, t, wd = 0.01 if t < 7 else 0.0)
            finally:
                A._PLANS_ON = on
        torch.cuda.synchronize()
        equal = torch.equal(bits(pa.detach()), bits(pb.detach())) and all(
            torch.equal(bits(x), bits(y)) for x, y in zip(sa, sb)
        )
        out[f"{kind}/{n}/{str(dtype)[6:]}"] = {
            "equal": equal, "planned": sum(planned), "bumped": all(bumped) and bool(bumped),
            "raised": all(raised) and bool(raised), "swap_unplanned": swap_unplanned,
        }
# A weight whose layout changes in place (transpose_ keeps the address) must not reuse its plan: the checked
# launch refuses the non-contiguous weight instead of the kernel indexing it flat.
p2, s2 = operands("adam8", 65536, torch.float32, 1)
w = torch.nn.Parameter(p2.detach().view(256, 256).clone())
for t in (1, 2):
    with torch.no_grad():
        step("adam8", w, torch.full((256, 256), 1e-3, device = dev), s2, t)
before = A.PLANNED_LAUNCHES[0]
with torch.no_grad():
    w.transpose_(0, 1)
    try:
        step("adam8", w, torch.full((256, 256), 1e-3, device = dev), s2, 3)
        refused = False
    except Exception as error:
        refused = type(error).__name__
out["transposed"] = {"planned": A.PLANNED_LAUNCHES[0] - before, "refused": refused}
# Triton builds whose CompiledKernel has no packed_metadata (3.2) keep Triton's own launch: no plans there
out["direct_launch"] = any(entry[2] for entry in A._LAUNCHERS.values())
# A kernel launched with an option (num_warps) after the launcher convention was probed (adamw_4bit shares _run)
from unsloth.kernels.adamw_4bit import adamw_32bit_sr_step
gen = torch.Generator(device = dev).manual_seed(7)
p4, g4 = (torch.randn(5000, generator = gen, device = dev) for _ in range(2))
m4, v4 = torch.zeros_like(p4), torch.zeros_like(p4)
ref = p4 * 0.99 - 1e-3 * (0.1 * g4) / ((0.001 * g4 * g4).sqrt() * 10.0 + 1e-8)
try:
    adamw_32bit_sr_step(p4, g4, m4, v4, 0.9, 0.999, 1e-8, 0.99, 1e-3, 10.0, 0)
    torch.cuda.synchronize()
    out["option_kernel"] = bool(torch.allclose(p4, ref, rtol = 1e-5, atol = 1e-6))
except Exception as error:
    out["option_kernel"] = f"{type(error).__name__}: {error}"[:300]
print("OUT " + json.dumps(out))
"""


def _run(extra_env = None):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONPATH"] = REPO
    env.update(extra_env or {})
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True, text = True, env = env, timeout = 900, cwd = REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    return json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


def test_launch_plans_bitwise_versioned_and_dropped_on_storage_swap():
    out = _run()
    print(json.dumps(out, indent = 1))
    assert out["plans_on"] is True
    assert out.pop("option_kernel") is True
    transposed = out.pop("transposed")
    assert transposed["planned"] == 0 and transposed["refused"], transposed
    rows = {k: v for k, v in out.items() if isinstance(v, dict)}
    assert len(rows) == 18
    for name, row in rows.items():
        assert row["equal"], (name, row)
        assert row["bumped"] and row["raised"], (name, row)  # every step, planned or not
        if not out["direct_launch"]:
            assert row["planned"] == 0, (name, row)
            continue
        # step 1 (first launch), 5 (state storage swapped) and 7 (weight decay turned off) build a plan; the other
        # five steps go through it
        assert row["planned"] == 5, (name, row)
        assert row["swap_unplanned"], (name, row)


def test_launch_plans_kill_switch():
    out = _run({"UNSLOTH_OPTIM_LAUNCH_PLANS": "0"})
    assert out["plans_on"] is False
    assert out.pop("option_kernel") is True
    out.pop("transposed", None)
    rows = {k: v for k, v in out.items() if isinstance(v, dict)}
    for name, row in rows.items():
        assert row["equal"] and row["planned"] == 0, (name, row)
