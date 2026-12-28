# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AdEMAMix 8-bit sizes not divisible by 256 race in bitsandbytes' kernel: routing only checked."""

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
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


BODY = r"""
import json, os, sys
import torch
import unsloth
import bitsandbytes as bnb
from unsloth.optimizers import own_8bit
assert not getattr(bnb, "__unsloth_shim__", False), "needs the real bitsandbytes"
dev = "cuda"
bf16 = torch.cuda.get_device_capability()[0] >= 8
SHAPES = [(257,), (4095,), (4097,), (33, 129), (65549,), (300, 1031), (1 << 17,), (4352,), (96, 256), (24, 1024)]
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


def run(cls, own, kwargs, steps = 60, handover = None):
    os.environ["UNSLOTH_OWN_8BIT_OPTIM"] = own
    params = build(0)
    groups = [{"params": params[:5], "weight_decay": 0.0}, {"params": params[5:], "lr": kwargs.get("lr", 1e-3) / 2}]
    opt = cls(groups, **kwargs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    for step in range(steps):
        if handover is not None and step == steps // 2:
            sd = opt.state_dict()
            os.environ["UNSLOTH_OWN_8BIT_OPTIM"] = handover
            fresh = cls(groups, **kwargs)
            fresh.load_state_dict(sd)
            opt = fresh
            sched.optimizer = opt
        for p, g in zip(params, grads(params, step)):
            p.grad = g
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    state = {}
    for i, p in enumerate(params):
        st = opt.state[p]
        state[i] = [p.detach().clone()] + [v.clone() for k, v in sorted(st.items()) if torch.is_tensor(v)]
    return state


def bits(x):
    # bitwise view: NaNs (32-bit state keeps a non-finite gradient's NaN, as bitsandbytes does) compare equal
    return x.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[x.element_size()])


def compared(name):
    # AdEMAMix 8-bit weights with a partial last block stay on bitsandbytes (its racy absmax slot): not compared
    if "AdEMAMix" not in name or "32" in name:
        return list(range(len(SHAPES)))
    return [i for i, s in enumerate(SHAPES) if torch.Size(s).numel() < 4096 or torch.Size(s).numel() % 256 == 0]


def same(a, b, keep):
    return all(len(a[i]) == len(b[i]) and all(torch.equal(bits(x), bits(y)) for x, y in zip(a[i], b[i])) for i in keep)


def detail(a, b, keep):
    out = []
    for i in keep:
        x, y = a[i][0], b[i][0]
        ix = x.view({2: torch.int16, 4: torch.int32}[x.element_size()]).long()
        iy = y.view({2: torch.int16, 4: torch.int32}[y.element_size()]).long()
        d = (ix - iy).abs()
        states = [bool(torch.equal(bits(u), bits(v))) for u, v in zip(a[i][1:], b[i][1:])]
        out.append([str(x.dtype)[6:], tuple(x.shape), int((d > 0).sum()), int(d.max()), states])
    return out


out = {"capability": list(torch.cuda.get_device_capability()), "gpu": torch.cuda.get_device_name()}
O = bnb.optim
# bitsandbytes <= 0.50's AdEMAMix32bit subclasses Optimizer2State, not AdEMAMix: its state1 holds one moment, not two,
# and the 32-bit AdEMAMix kernel writes past it (non-finite weights, illegal memory accesses). There the same
# optimizer is AdEMAMix(optim_bits=32); Unsloth's kernels refuse the short state and leave it to bitsandbytes.
ADEMAMIX32_OK = issubclass(O.AdEMAMix32bit, O.AdEMAMix)
ADEMAMIX32, ADEMAMIX32_BITS = (O.AdEMAMix32bit, {}) if ADEMAMIX32_OK else (O.AdEMAMix, {"optim_bits": 32})
out["ademamix32bit_class_ok"] = ADEMAMIX32_OK
cases = {
    "Lion8bit": (O.Lion8bit, {"lr": 1e-4, "weight_decay": 0.1}),
    "Lion32bit": (O.Lion32bit, {"lr": 1e-4, "betas": (0.95, 0.98), "weight_decay": 0.1}),
    "Lion_bits8": (O.Lion, {"lr": 3e-4, "optim_bits": 8}),
    "PagedLion8bit": (O.PagedLion8bit, {"lr": 1e-4}),
    "AdEMAMix8bit": (O.AdEMAMix8bit, {"lr": 1e-3}),
    "AdEMAMix8bit_sched": (O.AdEMAMix8bit, {"lr": 1e-3, "t_alpha": 40, "t_beta3": 40}),
    "AdEMAMix32bit": (ADEMAMIX32, {"lr": 1e-3, "t_beta3": 25, **ADEMAMIX32_BITS}),
    "AdEMAMix_bits8": (O.AdEMAMix, {"lr": 1e-3, "optim_bits": 8, "betas": (0.9, 0.99, 0.999), "alpha": 8.0}),
    "PagedAdEMAMix8bit": (O.PagedAdEMAMix8bit, {"lr": 1e-3, "t_alpha": 30}),
    # lr * lr * wd = 1e-5 per step: the decay order (before / after the step) shows in every weight
    "AdEMAMix8bit_wd": (O.AdEMAMix8bit, {"lr": 1e-2, "weight_decay": 0.1}),
    "AdEMAMix32bit_wd": (ADEMAMIX32, {"lr": 1e-2, "weight_decay": 0.1, **ADEMAMIX32_BITS}),
}
for name, (cls, kwargs) in cases.items():
    keep = compared(name)
    before = dict(own_8bit.ROUTED)
    ref = run(cls, "0", kwargs)
    mid = dict(own_8bit.ROUTED)
    got = run(cls, "1", kwargs)
    after = dict(own_8bit.ROUTED)
    # the per-family switch: only Adam routed, so these stay on bitsandbytes
    adam_only = run(cls, "adam", kwargs)
    last = dict(own_8bit.ROUTED)
    out[name] = {
        "equal": same(ref, got, keep),
        # bitsandbytes' own kernels twice (all routing off, then Adam only routed): the reference is reproducible
        "bnb_reproducible": same(ref, adam_only, list(range(len(SHAPES))) if "AdEMAMix" not in name else keep),
        "compared": len(keep),
        "detail": detail(ref, got, keep),
        "routed_off": {k: mid[k] - before[k] for k in before},
        "routed_on": {k: after[k] - mid[k] for k in mid},
        "routed_adam_only": {k: last[k] - after[k] for k in after},
    }
for cls_name, kwargs in (("Lion8bit", {"lr": 1e-4, "weight_decay": 0.1}), ("AdEMAMix8bit", {"lr": 1e-3})):
    cls = getattr(O, cls_name)
    keep = compared(cls_name)
    for own, other in (("1", "0"), ("0", "1")):
        ref = run(cls, own, kwargs)
        got = run(cls, own, kwargs, handover = other)
        out[f"handover_{cls_name}_from_own_{own}"] = {"equal": same(ref, got, keep), "compared": len(keep)}
out["bnb_version"] = bnb.__version__
here = torch.device("cuda", torch.cuda.current_device())
out["concurrent_managed"] = bool(own_8bit._stand_in()._concurrent_managed_access(here))
out["paged_aliases"] = sum(v[1] is not None for v in own_8bit._PAGED_ALIASES.values())
out["decay_after_step_env"] = os.environ.get("UNSLOTH_BNB_DECAY_AFTER_STEP")
print("OUT " + json.dumps(out))
"""


def test_routed_lion_ademamix_bitwise_equal_to_bitsandbytes():
    pytest.importorskip("bitsandbytes")
    env = dict(os.environ)
    env["UNSLOTH_BNB_SHIM"] = "0"
    env["UNSLOTH_OWN_8BIT_MIN_NUMEL"] = (
        "0"  # every size routed: the bit for bit comparison covers them all
    )
    env.pop("UNSLOTH_BNB_DECAY_AFTER_STEP", None)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(BODY)],
        capture_output = True, text = True, env = env, timeout = 1800, cwd = REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    print(json.dumps(out, indent = 1))
    rows = {k: v for k, v in out.items() if isinstance(v, dict)}
    assert "AdEMAMix8bit_wd" in rows and "handover_AdEMAMix8bit_from_own_0" in rows
    for name, row in rows.items():
        assert row["equal"], (name, row)
        assert row["compared"] >= 5, (name, row)
    for name, row in rows.items():
        if "routed_off" not in row:
            continue
        assert row["bnb_reproducible"], (name, row)
        family = "lion" if name.startswith(("Lion", "PagedLion")) else "ademamix"
        assert sum(row["routed_off"].values()) == 0, (name, row)
        assert sum(row["routed_adam_only"].values()) == 0, (name, row)
        # Weights under min_8bit_size keep 32-bit state; the 8-bit classes route both kinds.
        assert row["routed_on"][f"{family}_32bit"] > 0, (name, row)
        if "32bit" not in name:
            assert row["routed_on"][f"{family}_8bit"] > 0, (name, row)
        else:
            assert row["routed_on"][f"{family}_8bit"] == 0, (name, row)
        assert row["routed_on"]["8bit"] == row["routed_on"]["32bit"] == 0, (name, row)
    # 4 of the 8 weights with 8-bit state are multiples of 256 elements.
    assert rows["AdEMAMix8bit"]["routed_on"]["ademamix_8bit"] == 60 * 4
    # Paged weights route only with concurrent managed access; else bitsandbytes steps them.
    paged, plain = (
        rows["PagedLion8bit"]["routed_on"]["lion_8bit"],
        rows["Lion8bit"]["routed_on"]["lion_8bit"],
    )
    assert plain == 60 * 8, rows["Lion8bit"]
    if out["concurrent_managed"]:
        assert paged == plain and out["paged_aliases"] > 0, (paged, plain, out["paged_aliases"])
    else:
        assert paged == 60 * 6 and out["paged_aliases"] == 0, (paged, plain, out["paged_aliases"])


MINUS_ZERO = r"""
import json, os, torch, unsloth
import bitsandbytes as bnb
from unsloth.optimizers import own_8bit
assert not getattr(bnb, "__unsloth_shim__", False), "needs the real bitsandbytes"
bf16 = torch.cuda.get_device_capability()[0] >= 8
out = {}
for switch in ("1", "0"):
    os.environ["UNSLOTH_8BIT_SECOND_MOMENT_FLOOR"] = switch
    for cls in (bnb.optim.Lion8bit, bnb.optim.PagedLion8bit):
        # the small one steps on bitsandbytes' own kernel, the large one on Unsloth's
        for shape in ((16, 8192), (1024, 1024)):
            for dtype in (torch.float32, torch.bfloat16 if bf16 else torch.float16):
                g = torch.Generator("cuda").manual_seed(0)
                p = torch.nn.Parameter(torch.zeros(shape, device = "cuda", dtype = dtype))
                still = torch.rand(shape, device = "cuda", generator = g) < 0.5
                opt, before = cls([p], lr = 1e-3), own_8bit.ROUTED["lion_8bit"]
                for _ in range(20):
                    grad = torch.randn(shape, device = "cuda", generator = g)
                    p.grad = torch.where(still, -0.0, grad).to(dtype)
                    opt.step()
                out[f"{switch} {cls.__name__} {shape} {str(dtype)[6:]}"] = [
                    int((p[still] != 0).sum()), int((p[~still] != 0).sum()), int((~still).sum()),
                    own_8bit.ROUTED["lion_8bit"] - before]
print("OUT " + json.dumps(out))
"""


def test_a_gradient_of_minus_zero_moves_no_weight():
    pytest.importorskip("bitsandbytes")
    env = {**os.environ, "UNSLOTH_BNB_SHIM": "0"}
    env.pop("UNSLOTH_OWN_8BIT_MIN_NUMEL", None)
    proc = subprocess.run(
        [sys.executable, "-c", MINUS_ZERO],
        capture_output = True, text = True, env = env, timeout = 900, cwd = REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    out = json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    print(json.dumps(out, indent = 1))
    assert len(out) == 16
    for name, (moved, trained, busy, own) in out.items():
        assert (moved == 0) == name.startswith("1"), (name, out)
        assert trained > 0.9 * busy, (name, out)
        if "PagedLion" not in name:
            assert own == (20 if "(1024, 1024)" in name else 0), (name, out)
