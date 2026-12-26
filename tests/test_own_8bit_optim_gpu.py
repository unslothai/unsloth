# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An installed bitsandbytes' Adam / AdamW on Unsloth's Triton kernels (unsloth/optimizers/own_8bit.py)
against the same optimizers on bitsandbytes' own kernels (UNSLOTH_OWN_8BIT_OPTIM=0): weights and every
state tensor bit for bit over 60 steps, per weight and multi-tensor launches, 8-bit and 32-bit state,
paged state included, 32-bit overrides, NaN gradients, and checkpoints handed across."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU"),
]
NVIDIA_ONLY = pytest.mark.skipif(
    torch.version.hip is not None, reason = "bitwise equality: NVIDIA only"
)


@pytest.fixture(scope = "module", autouse = True)
def _bitsandbytes_encoding():
    # Bit for bit against bitsandbytes, which lets a second moment encode to zero (own_8bit.floors_second_moment).
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


def _rocm_routed_arch():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = str(torch.cuda.get_device_properties(0).gcnArchName).split(":", 1)[0].lower()
    return arch.startswith(
        ("gfx11", "gfx12", "gfx90a", "gfx94", "gfx95")
    )  # own_8bit._ROCM_ROUTE_ARCHS


ROCM_ONLY = pytest.mark.skipif(
    not _rocm_routed_arch(), reason = "the ROCm route (gfx11 / gfx12 / CDNA)"
)
# Largest weight difference from bitsandbytes' own ROCm kernel over the 60 steps, relative to the weight's scale. A
# 7900 XTX measured at most 3e-7 (float32), 1.2e-4 (float16), 0 (bfloat16); ROCm vs CUDA bitsandbytes differ by
# 1e-5 / 8e-4 / 4e-3 on the same inputs, for both kernels alike.
ROCM_MAX_REL = {"float32": 5e-6, "float16": 2e-3, "bfloat16": 1.6e-2}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BODY = r"""
import json, os, sys
import torch
import unsloth
import bitsandbytes as bnb
from unsloth.optimizers import own_8bit
assert not getattr(bnb, "__unsloth_shim__", False), "needs the real bitsandbytes"
dev = "cuda"
bf16 = torch.cuda.get_device_capability()[0] >= 8
SHAPES = [(257,), (4095,), (4097,), (33, 129), (65549,), (300, 1031), (1 << 17,)]
DTYPES = [torch.float32, torch.bfloat16 if bf16 else torch.float16, torch.float16]


def build(seed):
    g = torch.Generator().manual_seed(seed)
    params = []
    for i, shape in enumerate(SHAPES):
        dtype = DTYPES[i % len(DTYPES)]
        params.append(torch.nn.Parameter((torch.randn(shape, generator = g) * 0.02).to(dev, dtype)))
    return params


def grads(params, step):
    g = torch.Generator().manual_seed(1000 + step)
    out = []
    for p in params:
        x = torch.randn(p.shape, generator = g) * (10.0 ** ((step % 5) - 3))
        if step == 7 and p.numel() > 4096:
            x.view(-1)[5] = float("nan")
        out.append(x.to(dev, p.dtype))
    return out


PAGED = [0]


def run(cls, own, kwargs, steps = 60, override = False, handover = None):
    os.environ["UNSLOTH_OWN_8BIT_OPTIM"] = "1" if own else "0"
    params = build(0)
    groups = [{"params": params[:4], "weight_decay": 0.0}, {"params": params[4:], "lr": 5e-4}]
    if override:
        bnb.optim.GlobalOptimManager.get_instance().register_parameters(groups)
        bnb.optim.GlobalOptimManager.get_instance().override_config(params[3], "optim_bits", 32)
    opt = cls(groups, **kwargs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    for step in range(steps):
        if handover is not None and step == steps // 2:
            sd = opt.state_dict()
            os.environ["UNSLOTH_OWN_8BIT_OPTIM"] = "0" if own else "1"
            fresh = cls(groups, **kwargs)
            fresh.load_state_dict(sd)
            opt = fresh
            sched.optimizer = opt
        for p, g in zip(params, grads(params, step)):
            p.grad = g
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    if override:  # the manager is a process-wide singleton keyed by id(p): forget this run's weights
        bnb.optim.GlobalOptimManager.get_instance().initialize()
    state = {}
    PAGED[0] = sum(getattr(v, "is_paged", False) for st in opt.state.values() for v in st.values())
    for i, p in enumerate(params):
        st = opt.state[p]
        state[i] = [p.detach().clone()] + [v.clone() for k, v in sorted(st.items()) if torch.is_tensor(v)]
    return state


def bits(x):
    # bitwise view: NaNs (32-bit state keeps a non-finite gradient's NaN, as bitsandbytes does) compare equal
    return x.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[x.element_size()])


def same(a, b):
    return all(len(a[i]) == len(b[i]) and all(torch.equal(bits(x), bits(y)) for x, y in zip(a[i], b[i])) for i in a)


def detail(a, b):
    # per weight: dtype, elements of the weight that differ, largest difference in weight-dtype ulps
    out = []
    for i in a:
        x, y = a[i][0], b[i][0]
        ix = x.view({2: torch.int16, 4: torch.int32}[x.element_size()]).long()
        iy = y.view({2: torch.int16, 4: torch.int32}[y.element_size()]).long()
        d = (ix - iy).abs()
        states = [bool(torch.equal(bits(u), bits(v))) for u, v in zip(a[i][1:], b[i][1:])]
        # largest finite difference relative to the weight's scale, and elements finite on one side only
        fx, fy = torch.isfinite(x), torch.isfinite(y)
        both = fx & fy
        scale = y[both].double().abs().max().item() if both.any() else 1.0
        rel = (x[both].double() - y[both].double()).abs().max().item() / (scale or 1.0) if both.any() else 0.0
        out.append([str(x.dtype)[6:], tuple(x.shape), int((d > 0).sum()), int(d.max()), states, rel, int((fx != fy).sum())])
    return out


out = {"capability": list(torch.cuda.get_device_capability()), "gpu": torch.cuda.get_device_name()}
cases = {
    "AdamW8bit": (bnb.optim.AdamW8bit, {"lr": 1e-3, "weight_decay": 0.01}),
    "Adam8bit": (bnb.optim.Adam8bit, {"lr": 2e-3, "betas": (0.8, 0.95), "eps": 1e-6}),
    "AdamW32bit": (bnb.optim.AdamW32bit, {"lr": 1e-3}),
    "PagedAdamW8bit": (bnb.optim.PagedAdamW8bit, {"lr": 1e-3}),
    "PagedAdamW32bit": (bnb.optim.PagedAdamW32bit, {"lr": 1e-3}),
    "PagedAdamW8bit_wd": (bnb.optim.PagedAdamW8bit, {"lr": 1e-2, "weight_decay": 0.1}),
    "AdamW_bits8": (bnb.optim.AdamW, {"lr": 1e-3, "optim_bits": 8}),
    # lr * lr * wd = 1e-5 per step: the decay order (before / after the step) shows in every weight
    "AdamW8bit_wd": (bnb.optim.AdamW8bit, {"lr": 1e-2, "weight_decay": 0.1}),
    "AdamW32bit_wd": (bnb.optim.AdamW32bit, {"lr": 1e-2, "weight_decay": 0.1}),
}
for name, (cls, kwargs) in cases.items():
    for multi in ("1", "0"):
        os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = multi
        before = dict(own_8bit.ROUTED)
        ref = run(cls, False, kwargs)
        mid = dict(own_8bit.ROUTED)
        got = run(cls, True, kwargs)
        after = dict(own_8bit.ROUTED)
        out[f"{name}/multi{multi}"] = {
            "equal": same(ref, got),
            "detail": detail(ref, got),
            "routed_off": {k: mid[k] - before[k] for k in before},
            "routed_on": {k: after[k] - mid[k] for k in mid},
            "paged_states": PAGED[0],
        }
os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = "1"
ref = run(bnb.optim.AdamW8bit, False, {"lr": 1e-3}, override = True)
got = run(bnb.optim.AdamW8bit, True, {"lr": 1e-3}, override = True)
out["override32"] = {"equal": same(ref, got), "detail": detail(ref, got), "state1_dtype": str(got[3][1].dtype)}
for own in (True, False):
    ref = run(bnb.optim.AdamW8bit, own, {"lr": 1e-3})
    got = run(bnb.optim.AdamW8bit, own, {"lr": 1e-3}, handover = True)
    out[f"handover_from_own_{own}"] = {"equal": same(ref, got)}
out["bnb_version"] = bnb.__version__
# 0 on native Windows / WSL2: paged optimizers keep bitsandbytes' own step there
out["concurrent_managed"] = bool(own_8bit._stand_in()._concurrent_managed_access(torch.device(dev)))
out["decay_after_step_env"] = os.environ.get("UNSLOTH_BNB_DECAY_AFTER_STEP")
print("OUT " + json.dumps(out))
"""


def _run_body(body = BODY):
    pytest.importorskip("bitsandbytes")
    env = dict(os.environ)
    env["UNSLOTH_BNB_SHIM"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output = True, text = True, env = env, timeout = 1200, cwd = REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    return json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


@NVIDIA_ONLY
def test_routed_steps_bitwise_equal_to_bitsandbytes():
    pytest.importorskip("bitsandbytes")
    env = dict(os.environ)
    env.pop("UNSLOTH_BNB_SHIM", None)
    env["UNSLOTH_BNB_SHIM"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True, text = True, env = env, timeout = 1200, cwd = REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    print(json.dumps(out, indent = 1))
    rows = {k: v for k, v in out.items() if isinstance(v, dict)}
    assert "AdamW8bit_wd/multi1" in rows and "AdamW32bit_wd/multi0" in rows
    for name, row in rows.items():
        assert row["equal"], (name, row)
    for name, row in rows.items():
        if "routed_off" in row:
            assert sum(row["routed_off"].values()) == 0, (name, row)
            assert sum(row["routed_on"].values()) > 0, (name, row)
    # one launch per step when multi-tensor is on, per weight launches otherwise
    assert out["AdamW8bit/multi1"]["routed_on"]["multi_tensor"] == 60
    assert out["AdamW8bit/multi0"]["routed_on"]["multi_tensor"] == 0
    assert out["AdamW8bit/multi0"]["routed_on"]["8bit"] > 0
    assert out["AdamW32bit/multi0"]["routed_on"]["32bit"] > 0
    for name in ("PagedAdamW8bit", "PagedAdamW32bit", "PagedAdamW8bit_wd"):
        routed = 60 if out["concurrent_managed"] else 0  # ROUTED counts routed steps, not launches
        assert out[f"{name}/multi1"]["routed_on"]["multi_tensor"] == routed, (
            name,
            out["concurrent_managed"],
        )
        assert out[f"{name}/multi1"]["paged_states"] >= 2, name
    assert out["override32"]["state1_dtype"] == "torch.float32"


ROCM_LION = r"""
import json, os
import torch
import unsloth
import bitsandbytes as bnb
from unsloth.optimizers import own_8bit
os.environ["UNSLOTH_OWN_8BIT_OPTIM"] = "1"
out = {}
for name, cls in (("Lion8bit", bnb.optim.Lion8bit), ("AdEMAMix8bit", bnb.optim.AdEMAMix8bit)):
    p = torch.nn.Parameter(torch.randn(1 << 21, device = "cuda") * 0.02)
    opt = cls([p], lr = 1e-4)
    before = dict(own_8bit.ROUTED)
    for _ in range(3):
        p.grad = torch.randn_like(p) * 1e-3
        opt.step()
    torch.cuda.synchronize()
    out[name] = {k: own_8bit.ROUTED[k] - before[k] for k in before}
print("OUT " + json.dumps(out))
"""


@ROCM_ONLY
def test_rocm_routes_adam_within_rounding_of_bitsandbytes():
    """ROCm: bitsandbytes' 8-bit Adam launches one slow kernel per weight, so Adam / AdamW take Unsloth's Triton
    launch there too. 8-bit state matches bitsandbytes' ROCm kernel bitwise; weights are not bitwise (IEEE division and
    square root): every weight stays within rounding of bitsandbytes' own kernel over 60 steps (NaN gradients, bf16 / fp16 / fp32 weights, 8-bit and 32-bit state,
    paged state)."""
    out = _run_body()
    print(json.dumps(out, indent = 1))
    rows = {k: v for k, v in out.items() if isinstance(v, dict) and "routed_off" in v}
    assert "AdamW8bit_wd/multi1" in rows and "AdamW32bit_wd/multi0" in rows
    for name, row in rows.items():
        assert sum(row["routed_off"].values()) == 0, (name, row)
        assert sum(row["routed_on"].values()) > 0, (name, row)
        for dtype, shape, differing, ulps, states, rel, nonfinite in row["detail"]:
            # 8-bit state (codes, absmax) depends on the gradients only: bitwise equal to bitsandbytes' ROCm kernel
            assert len(states) <= 2 or all(states), (name, dtype, shape, states)
            assert rel <= ROCM_MAX_REL[dtype] and nonfinite == 0, (
                name,
                dtype,
                shape,
                differing,
                ulps,
                rel,
                nonfinite,
            )
    assert out["AdamW8bit/multi1"]["routed_on"]["multi_tensor"] == 60
    assert out["AdamW8bit/multi0"]["routed_on"]["8bit"] > 0
    assert out["AdamW32bit/multi0"]["routed_on"]["32bit"] > 0


@ROCM_ONLY
def test_rocm_keeps_lion_and_ademamix_on_bitsandbytes():
    out = _run_body(ROCM_LION)
    for name, routed in out.items():
        assert sum(routed.values()) == 0, (name, routed)
