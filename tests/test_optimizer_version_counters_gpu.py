# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth's optimizer kernels write weights through raw pointers. Like an in-place torch op (torch.optim.AdamW), each
step must bump the weight's autograd version counter, so backward through a graph saved before the step raises instead
of silently using the stepped weight: the bitsandbytes stand-in (per weight and multi-tensor, 8-bit / 32-bit Adam, Lion,
AdEMAMix, fused bfloat16 stochastic rounding), an installed bitsandbytes routed onto the same kernels, and the 4-bit
AdamW. Each case also checks that the kernel path ran."""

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
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

COMMON = r"""
import json, os, torch
dev = "cuda"
HALF = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def stale_backward_raises(make_opt, dtype, n = 4096, prepare = None):
    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(n, device = dev, dtype = dtype) * 0.1) for _ in range(2)]
    opt = make_opt(ps)
    if prepare is not None:
        prepare(opt)
    for _ in range(2):  # the second step runs on initialized state (multi-tensor plans build on step 1)
        loss = sum((p * p).float().sum() for p in ps)  # mul saves the weights themselves for backward
        for p in ps:
            p.grad = torch.randn_like(p) * 1e-2
        before = [p._version for p in ps]
        opt.step()
    bumped = all(p._version > b for p, b in zip(ps, before))
    try:
        loss.backward()
        raised = False
    except RuntimeError as error:
        raised = "modified by an inplace operation" in str(error)
    return {"bumped": bumped, "raised": raised, "opt": opt}
"""

STAND_IN = (
    COMMON
    + r"""
import bitsandbytes as bnb
from unsloth.kernels import adam8bit_blockwise as K
from unsloth.kernels import lion_ademamix_8bit as L
assert getattr(bnb, "__unsloth_shim__", False)
variants = lambda k: (sum(len(c[0]) for c in k.device_caches.values()) if hasattr(k, "device_caches")
                      else sum(len(c) for c in k.cache.values()))  # Triton <= 3.2: JITFunction.cache
out = {}
for multi in ("0", "1"):
    os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = multi
    for name, make, dtype in (
        ("AdamW8bit", lambda ps: bnb.optim.AdamW8bit(ps, lr = 1e-3), torch.float32),
        ("AdamW8bit_half", lambda ps: bnb.optim.AdamW8bit(ps, lr = 1e-3), HALF),
        ("AdamW32bit", lambda ps: bnb.optim.AdamW32bit(ps, lr = 1e-3), torch.float32),
        ("Lion8bit", lambda ps: bnb.optim.Lion8bit(ps, lr = 1e-4), torch.float32),
        ("Lion32bit", lambda ps: bnb.optim.Lion32bit(ps, lr = 1e-4), torch.float32),
        ("AdEMAMix8bit", lambda ps: bnb.optim.AdEMAMix8bit(ps, lr = 1e-3), torch.float32),
        ("AdEMAMix32bit", lambda ps: bnb.optim.AdEMAMix32bit(ps, lr = 1e-3), torch.float32),
    ):
        r = stale_backward_raises(make, dtype)
        out[f"{name}/multi{multi}"] = {"bumped": r["bumped"], "raised": r["raised"],
                                       "multi_steps": r["opt"].__dict__.get("_unsloth_multi_tensor_steps", 0)}
out["kernels"] = {k.__name__: variants(k) for k in (K._adam8bit_blockwise_kernel, K._adam32bit_kernel,
                  K._adam8bit_multi_kernel, K._adam32bit_multi_kernel, L._lion8bit_blockwise_kernel,
                  L._lion32bit_kernel, L._ademamix8bit_blockwise_kernel, L._ademamix32bit_kernel)}
print("OUT " + json.dumps(out))
"""
)

INSTALLED = (
    COMMON
    + r"""
import unsloth  # noqa: F401  (routes an installed bitsandbytes' Adam onto Unsloth's kernels)
import bitsandbytes as bnb
from unsloth.optimizers import own_8bit
from unsloth.optimizers.bf16_stochastic_rounding import enable_bf16_stochastic_rounding
assert not getattr(bnb, "__unsloth_shim__", False)
out = {}
for multi in ("0", "1"):
    os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = multi
    for name, make, dtype in (
        ("AdamW8bit", lambda ps: bnb.optim.AdamW8bit(ps, lr = 1e-3), torch.float32),
        ("AdamW32bit", lambda ps: bnb.optim.AdamW32bit(ps, lr = 1e-3), torch.float32),
    ):
        before = dict(own_8bit.ROUTED)
        r = stale_backward_raises(make, dtype)
        out[f"{name}/multi{multi}"] = {"bumped": r["bumped"], "raised": r["raised"],
                                       "routed": {k: own_8bit.ROUTED[k] - before[k] for k in before}}
if HALF is torch.bfloat16:  # bfloat16 stochastic rounding fused into the multi-tensor launch
    os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = "1"
    r = stale_backward_raises(lambda ps: bnb.optim.AdamW8bit(ps, lr = 1e-3), torch.bfloat16,
                              prepare = lambda o: enable_bf16_stochastic_rounding(o, seed = 3407))
    out["sr_fused"] = {"bumped": r["bumped"], "raised": r["raised"],
                       "sr_steps": r["opt"].__dict__.get("_unsloth_sr_multi_tensor_steps", 0)}
try:
    from unsloth.optimizers.adamw_4bit import AdamW4bit
except Exception as error:  # older layout: report, the test asserts on the key
    AdamW4bit = None
if AdamW4bit is not None and HALF is torch.bfloat16:
    r = stale_backward_raises(lambda ps: AdamW4bit(ps, lr = 1e-3), torch.bfloat16, n = 1 << 14)
    out["adamw_4bit"] = {"bumped": r["bumped"], "raised": r["raised"], "kernel_calls": getattr(r["opt"], "kernel_calls", 0)}
print("OUT " + json.dumps(out))
"""
)


def _run(body, shim):
    env = dict(os.environ, UNSLOTH_BNB_SHIM = "1" if shim else "0", UNSLOTH_BNB_SHIM_QUIET = "1")
    prelude = ""
    if shim:
        env.pop("PYTHONPATH", None)
        prelude = textwrap.dedent(
            f"""
            import importlib.util
            spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
            shim = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(shim)
            assert shim.install()
            """
        )
    proc = subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(body)],
        capture_output = True, text = True, env = env, timeout = 900, cwd = REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    return json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


def test_stand_in_steps_bump_weight_versions():
    out = _run(STAND_IN, shim = True)
    kernels = out.pop("kernels")
    assert all(n > 0 for n in kernels.values()), kernels  # every kernel family ran
    for case, row in out.items():
        assert row["bumped"] and row["raised"], (case, row)
    assert (
        out["AdamW8bit/multi1"]["multi_steps"] > 0 and out["AdamW8bit/multi0"]["multi_steps"] == 0
    )


def test_installed_bitsandbytes_routed_steps_bump_weight_versions():
    pytest.importorskip("bitsandbytes")
    out = _run(INSTALLED, shim = False)
    for case, row in out.items():
        assert row["bumped"] and row["raised"], (case, row)
    assert out["AdamW8bit/multi1"]["routed"]["multi_tensor"] > 0
    assert (
        out["AdamW8bit/multi0"]["routed"]["8bit"] > 0
        and out["AdamW32bit/multi0"]["routed"]["32bit"] > 0
    )
    if "sr_fused" in out:
        assert out["sr_fused"]["sr_steps"] > 0
    if torch.cuda.get_device_capability()[0] >= 8:
        assert out["adamw_4bit"]["kernel_calls"] > 0
