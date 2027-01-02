# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA or ROCm GPU")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")
NVIDIA = torch.version.hip is None
# Triton has no bfloat16 below sm80 (T4): such weights take the torch path, so test float16 there.
_SM75 = NVIDIA and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8
BF16 = "torch.bfloat16"
HALF = "torch.float16" if _SM75 else BF16


@pytest.fixture(scope = "module", autouse = True)
def _bitsandbytes_encoding():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
        yield


def run(
    body,
    shim = True,
    argv = (),
    extra_env = None,
):
    env = dict(os.environ)
    env["UNSLOTH_BNB_SHIM"] = "1" if shim else "0"
    env["UNSLOTH_BNB_SHIM_QUIET"] = "1"
    env.pop("PYTHONPATH", None)
    env.update(extra_env or {})
    prelude = ""
    if shim:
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
        [sys.executable, "-c", prelude + textwrap.dedent(body).replace(BF16, HALF), *argv],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
        cwd = REPO,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    return json.loads(lines[-1][4:])


# AdEMAMix 8-bit sizes are multiples of 256: bitsandbytes' shared m2 absmax slot races otherwise.
TRAIN = """
import json, sys, torch
import bitsandbytes as bnb
cls_name, kwargs, out_path, save_path, resume_path, steps, save_at = sys.argv[1:8]
kwargs, steps, save_at = json.loads(kwargs), int(steps), int(save_at)
dev = "cuda"
new = not ("Lion" in cls_name or "AdEMAMix" in cls_name)
SPECS = [("w1", (300, 256), torch.bfloat16), ("w2", (4352,) if "AdEMAMix" in cls_name else (4097,), torch.float16),
         ("w3", (64, 128), torch.float32), ("b1", (300,), torch.float16 if new else torch.bfloat16), ("b2", (77,), torch.float32)]
gen = torch.Generator(device = dev).manual_seed(1234)
params = {n: torch.nn.Parameter((torch.randn(s, generator = gen, device = dev) * 0.1).to(d)) for n, s, d in SPECS}
groups = [{"params": [params[n] for n in ("w1", "w2", "w3", "b2")], "weight_decay": kwargs.pop("group_decay", 0.01)},
          {"params": [params["b1"]], "weight_decay": 0.0, "lr": 3e-4}]
opt = getattr(bnb.optim, cls_name)(groups, **kwargs)
base = [g["lr"] for g in opt.param_groups]
start = 1
if resume_path != "-":
    ck = torch.load(resume_path, weights_only = False)
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(ck["params"][n])
    opt.load_state_dict(ck["opt"])
    start = save_at + 1
for t in range(start, steps + 1):
    for gi, group in enumerate(opt.param_groups):
        group["lr"] = base[gi] * min(1.0, t / 5) * (1 - t / (steps + 1))
    g = torch.Generator(device = dev).manual_seed(10_000 + t)
    for n, s, d in SPECS:
        p = params[n]
        p.grad = (torch.sin(3.0 * p.detach().float()) + 0.3 * torch.randn(s, generator = g, device = dev)).to(d)
    opt.step()
    if save_path != "-" and t == save_at:
        torch.save({"params": {n: p.detach().cpu() for n, p in params.items()}, "opt": opt.state_dict()}, save_path)
state = {n: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in opt.state[p].items()} for n, p in params.items()}
torch.save({"params": {n: p.detach().cpu() for n, p in params.items()}, "state": state}, out_path)
print("OUT " + json.dumps({
    "shim": bool(getattr(bnb, "__unsloth_shim__", False)),
    "kinds": {n: str(state[n]["state1"].dtype) for n in state},
}))
"""

CASES = [
    ("Lion8bit", {"lr": 1e-4, "weight_decay": 0.1}),
    ("PagedLion8bit", {"lr": 1e-4}),
    ("Lion32bit", {"lr": 1e-4, "weight_decay": 0.1}),
    ("AdEMAMix8bit", {"lr": 1e-3}),
    ("AdEMAMix8bit", {"lr": 1e-3, "t_alpha": 40, "t_beta3": 40}),
    ("PagedAdEMAMix8bit", {"lr": 1e-3, "betas": [0.9, 0.99, 0.999], "alpha": 8.0, "t_alpha": 30}),
    ("AdEMAMix", {"lr": 1e-3, "optim_bits": 32, "t_beta3": 25}),
    ("SGD8bit", {"lr": 1e-2, "momentum": 0.9}),
    # bitsandbytes' 8-bit RMSprop / Adagrad use the undecayed gradient; the stand-in the decayed.
    ("RMSprop8bit", {"lr": 1e-3, "group_decay": 0.0}),
    ("Adagrad8bit", {"lr": 1e-2, "group_decay": 0.0}),
]
# bitsandbytes has no bfloat16 kernel for the 32-bit state of these
CASES_32 = [
    ("SGD32bit", {"lr": 1e-2, "momentum": 0.9}),
    ("RMSprop", {"lr": 1e-3}),
    ("Adagrad32bit", {"lr": 1e-2}),
    ("LARS", {"lr": 0.1, "momentum": 0.9}),
    ("LAMB32bit", {"lr": 1e-2}),
]


def _bnb_usable():
    probe = (
        "import bitsandbytes, torch;"
        "p = torch.nn.Parameter(torch.zeros(4096, device='cuda')); p.grad = torch.ones_like(p);"
        "bitsandbytes.optim.Lion8bit([p]).step(); torch.cuda.synchronize(); print('OK')"
    )
    env = dict(os.environ, UNSLOTH_BNB_SHIM = "0")
    proc = subprocess.run([sys.executable, "-c", probe], capture_output = True, text = True, env = env)
    return proc.returncode == 0 and "OK" in proc.stdout


def _bnb_decays_after_step():
    """bitsandbytes <= 0.50 decays after the Adam / AdEMAMix step; 0.375 means after, 0.25 first."""
    probe = (
        "import torch, bitsandbytes.functional as F; d = 'cuda';"
        "p, g = torch.ones(1, device = d), torch.ones(1, device = d);"
        "s1, s2 = torch.zeros(1, device = d), torch.zeros(1, device = d);"
        "F.optimizer_update_32bit('adam', g, p, s1, 0.9, 1e-8, 1, 0.5, state2 = s2, beta2 = 0.999, weight_decay = 0.5);"
        "print('ORDER', 'after' if p.item() > 0.3125 else 'first')"
    )
    env = dict(os.environ, UNSLOTH_BNB_SHIM = "0")
    proc = subprocess.run([sys.executable, "-c", probe], capture_output = True, text = True, env = env)
    assert "ORDER" in proc.stdout, proc.stdout + proc.stderr
    return "ORDER after" in proc.stdout


def _order_env():
    return {"UNSLOTH_BNB_DECAY_AFTER_STEP": "1"} if _bnb_decays_after_step() else {}


def _bits(x):
    if x.dtype.is_floating_point:
        return x.view({2: torch.int16, 4: torch.int32}[x.element_size()])
    return x


def _assert_near(a, b, label):
    # bitsandbytes adds LARS / LAMB norm blocks in any order, so its runs differ in the last bits.
    for n in a["params"]:
        pairs = [(a["params"][n], b["params"][n])]
        pairs += [(v, b["state"][n][k]) for k, v in a["state"][n].items() if torch.is_tensor(v)]
        for x, y in pairs:
            assert (x.float() - y.float()).norm() <= 1e-4 * y.float().norm(), (label, n)


def _assert_same(a, b, label):
    for n in a["params"]:
        assert torch.equal(_bits(a["params"][n]), _bits(b["params"][n])), (label, n)
        for k, v in a["state"][n].items():
            w = b["state"][n][k]
            if torch.is_tensor(v):
                assert torch.equal(_bits(v), _bits(w)), (label, n, k)
            else:
                assert int(v) == int(w), (label, n, k)


def test_stand_in_state_kinds():
    out = run(TRAIN, argv = ("AdEMAMix8bit", "{}", os.devnull, "-", "-", "3", "0"))
    assert out["shim"] is True
    assert out["kinds"] == {
        "w1": "torch.uint8",
        "w2": "torch.uint8",
        "w3": "torch.uint8",
        "b1": "torch.float32",
        "b2": "torch.float32",
    }


@pytest.mark.skipif(not NVIDIA, reason = "bit-exactness is the NVIDIA PTX path")
@pytest.mark.parametrize("cls, kwargs", CASES + CASES_32, ids = [c[0] for c in CASES + CASES_32])
def test_bit_identical_to_installed_bitsandbytes_and_checkpoints_cross(tmp_path, cls, kwargs):
    if not _bnb_usable():
        pytest.skip("no working bitsandbytes installed")
    kw = json.dumps(kwargs)
    train = TRAIN
    if (cls, kwargs) in CASES_32:
        train = train.replace("torch.bfloat16", "torch.float16")
    # float32 weight decay: last bits vary on sm_86
    same = _assert_near if (cls, kwargs) in CASES_32 else _assert_same
    load = lambda p: torch.load(p, weights_only = False)
    real, mine = tmp_path / "real.pt", tmp_path / "shim.pt"
    real_ck, mine_ck = tmp_path / "real_ck.pt", tmp_path / "shim_ck.pt"
    order = (
        _order_env()
    )  # the stand-in's AdEMAMix decays on the installed bitsandbytes' side of the step
    assert not run(train, shim = False, argv = (cls, kw, str(real), str(real_ck), "-", "100", "50"))[
        "shim"
    ]
    assert run(train, argv = (cls, kw, str(mine), str(mine_ck), "-", "100", "50"), extra_env = order)[
        "shim"
    ]
    same(load(real), load(mine), "uninterrupted")
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    run(train, shim = False, argv = (cls, kw, str(a), "-", str(mine_ck), "100", "50"))
    run(train, argv = (cls, kw, str(b), "-", str(real_ck), "100", "50"), extra_env = order)
    same(load(real), load(a), "stand-in checkpoint -> bitsandbytes")
    same(load(real), load(b), "bitsandbytes checkpoint -> stand-in")


KERNEL_VS_TORCH = """
import json, torch
import bitsandbytes as bnb
from bitsandbytes.optim import _lion_ademamix_torch as T
from unsloth.kernels import lion_ademamix_8bit as K
dev = "cuda"
out = {}
code1 = bnb.functional.create_dynamic_map(signed = True).to(dev)
code2 = bnb.functional.create_dynamic_map(signed = False).to(dev)
def ulps(a, b, prev, tol = 5e-4):
    # |a - b| beyond tol of the step, in units of b's spacing in the weight dtype (fast-math powf
    # in 1 - beta**t moves AdEMAMix's step by about 1e-4 of itself; Lion's step is exact)
    ity = torch.int32 if a.dtype == torch.float32 else torch.int16
    mag = b.abs()
    up = (mag.view(ity) + 1).view(a.dtype)
    spacing = (up.float() - mag.float()).clamp_min(torch.finfo(a.dtype).tiny)
    excess = ((a.float() - b.float()).abs() - tol * (b.float() - prev.float()).abs()).clamp_min(0)
    return excess / spacing
def states(kind, n, eight):
    blocks = -(n // -256)
    if kind == "lion":
        return dict(s1 = torch.zeros(n, dtype = torch.uint8, device = dev), a1 = torch.zeros(blocks, device = dev)) if eight \\
            else dict(s1 = torch.zeros(n, device = dev))
    if eight:
        return dict(s1 = torch.zeros(2 * n, dtype = torch.uint8, device = dev), s2 = torch.zeros(n, dtype = torch.uint8, device = dev),
                    a1 = torch.zeros(2 * blocks, device = dev), a2 = torch.zeros(blocks, device = dev))
    return dict(s1 = torch.zeros(2 * n, device = dev), s2 = torch.zeros(n, device = dev))
def step(kind, eight, fn_kind, p, g, st, t, cd):
    kw = {} if fn_kind == "triton" else {"compute_dtype": cd}
    if kind == "lion":
        if eight:
            f = K.lion_8bit_blockwise_step if fn_kind == "triton" else T.lion_8bit_blockwise_torch
            f(p, g, st["s1"], code1, st["a1"], t, 1e-3, 0.9, 0.99, 0.1, **kw)
        else:
            f = K.lion_32bit_step if fn_kind == "triton" else T.lion_32bit_torch
            f(p, g, st["s1"], t, 1e-3, 0.9, 0.99, 0.1, **kw)
    elif eight:
        f = K.ademamix_8bit_blockwise_step if fn_kind == "triton" else T.ademamix_8bit_blockwise_torch
        f(p, g, st["s1"], st["s2"], code1, code2, st["a1"], st["a2"], t, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01, **kw)
    else:
        f = K.ademamix_32bit_step if fn_kind == "triton" else T.ademamix_32bit_torch
        f(p, g, st["s1"], st["s2"], t, 1e-3, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01, **kw)
for kind in ("lion", "ademamix"):
    for eight in (True, False):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for n in (1, 255, 257, 4097, 65549):
                gen = torch.Generator(device = dev).manual_seed(n)
                p = torch.randn(n, generator = gen, device = dev).to(dtype)
                st = states(kind, n, eight)
                worst = dict(p_ulps = 0.0, oracle_ulps = 0.0, flips = 0, code = 0, absmax = 0.0, state = 0.0)
                for t in range(1, 9):
                    g = (torch.randn(n, generator = gen, device = dev) * 0.01).to(dtype)
                    if n > 8 and t == 4:
                        g[3] = float("nan")
                    # every arm steps from the Triton state, so each step is checked on its own
                    arms = {}
                    for name, cd in (("triton", None), ("torch", torch.float32), ("f64", torch.float64)):
                        q, s = p.clone(), {k: v.clone() for k, v in st.items()}
                        step(kind, eight, name, q, g, s, t, cd)
                        arms[name] = (q, s)
                    (q, s), (qr, sr), (qo, so) = arms["triton"], arms["torch"], arms["f64"]
                    for other, key in ((qr, "p_ulps"), (qo, "oracle_ulps")):
                        u = ulps(q, other, p)
                        u = torch.where(torch.isnan(q) & torch.isnan(other), 0.0, u)
                        if kind == "lion":
                            # a sign decided differently moves the weight by 2 * lr: counted apart
                            flip = (q.float() - other.float()).abs() > 1e-3
                            worst["flips"] += int(flip.sum())
                            u = torch.where(flip, 0.0, u)
                        worst[key] = max(worst[key], u.max().item())
                    for k in s:
                        if s[k].dtype == torch.uint8:
                            worst["code"] = max(worst["code"], (s[k].int() - sr[k].int()).abs().max().item())
                        elif k.startswith("a"):
                            worst["absmax"] = max(worst["absmax"], ((s[k] - sr[k]).abs() / sr[k].abs().clamp_min(1e-30)).max().item())
                        else:
                            # relative to the moment's scale: an element can cancel to near zero
                            ref = so[k].float().nan_to_num(0)
                            d = (s[k].nan_to_num(0) - ref).abs().max() / ref.abs().max().clamp_min(1e-30)
                            worst["state"] = max(worst["state"], d.item())
                    p, st = q, s
                out[f"{kind}-{8 if eight else 32}-{dtype}-{n}"] = worst
print("OUT " + json.dumps(out))
"""


@pytest.mark.parametrize("exact", [True, False], ids = ["ptx_fast_math", "ieee_rocm_path"])
def test_triton_matches_torch_path_and_float64_oracle(exact):
    body = KERNEL_VS_TORCH
    if not exact:
        # Forces the IEEE operations that ROCm and the Triton interpreter run.
        body = body.replace('dev = "cuda"\n', 'dev = "cuda"\nK._EXACT = False\n', 1)
    out = run(body)
    for case, w in out.items():
        # Fast-math vs IEEE float32: weights may differ by two representable values, codes by one.
        assert w["p_ulps"] <= 2 and w["oracle_ulps"] <= 2, (case, w)
        assert w["code"] <= 1 and w["absmax"] <= 1e-5, (case, w)
        assert w["state"] <= 1e-5, (case, w)
        assert w["flips"] <= 2, (case, w)


VARIANTS_COMPILE = """
import json, os, torch
import bitsandbytes as bnb
from unsloth.kernels import lion_ademamix_8bit as K
dev = "cuda"
out = {}
for dtype in (torch.bfloat16, torch.float32):
    for n in (4096, 65536, 300032, 1 << 20):
        for cls in (bnb.optim.Lion8bit, bnb.optim.AdEMAMix8bit):
            p = torch.nn.Parameter(torch.randn(n, device = dev).to(dtype))
            opt = cls([p], lr = 1e-4)
            for t in range(3):
                p.grad = torch.randn_like(p)
                opt.step()
cache = lambda k: sum(len(c[0]) for c in k.device_caches.values())
out["variants"] = [cache(K._lion8bit_blockwise_kernel), cache(K._ademamix8bit_blockwise_kernel)]
# torch.compile: each step is one opaque op, no graph break, the same bits as eager
n = 4096
code1 = bnb.functional.create_dynamic_map(signed = True).to(dev)
code2 = bnb.functional.create_dynamic_map(signed = False).to(dev)
def fresh():
    g = torch.Generator(device = dev).manual_seed(7)
    p = torch.randn(n, generator = g, device = dev)
    return dict(p = p, g = torch.randn(n, generator = g, device = dev), m = torch.zeros(2 * n, dtype = torch.uint8, device = dev),
                v = torch.zeros(n, dtype = torch.uint8, device = dev), am = torch.zeros(32, device = dev),
                av = torch.zeros(16, device = dev), l = torch.zeros(n, dtype = torch.uint8, device = dev),
                al = torch.zeros(16, device = dev))
def stepper(d, t):
    K.compiled_safe_ademamix_8bit_step(d["p"], d["g"], d["m"], d["v"], code1, code2, d["am"], d["av"], t, 1e-3,
                                       0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01)
    K.compiled_safe_lion_8bit_step(d["p"], d["g"], d["l"], code1, d["al"], t, 1e-4, 0.9, 0.99, 0.1)
    return d["p"].sum()
eager, comp = fresh(), fresh()
torch._dynamo.reset()
compiled = torch.compile(stepper, fullgraph = True)
for t in range(1, 4):
    stepper(eager, t)
    compiled(comp, t)
out["compiled_equal"] = all(torch.equal(eager[k], comp[k]) for k in eager)
# wrong operands: another device refuses, an unsupported dtype asks for the torch path
p = torch.randn(4096, device = dev)
try:
    K.lion_32bit_step(p, p.cpu(), torch.zeros(4096, device = dev), 1, 1e-4, 0.9, 0.99, 0.0)
    out["device"] = "ran"
except Exception as e:
    out["device"] = type(e).__name__
try:
    K.lion_32bit_step(p.double(), p.double(), torch.zeros(4096, device = dev), 1, 1e-4, 0.9, 0.99, 0.0)
    out["dtype"] = "ran"
except Exception as e:
    out["dtype"] = type(e).__name__
print("OUT " + json.dumps(out))
"""


def test_one_variant_per_dtype_and_compile():
    out = run(VARIANTS_COMPILE)
    assert out["variants"] == [2, 2], out
    assert out["compiled_equal"], out
    assert out["device"] == "Adam8bitUsageError" and out["dtype"] == "Adam8bitUnsupported", out


INT64 = """
import json, torch
import bitsandbytes as bnb
from unsloth.kernels import lion_ademamix_8bit as K
dev = "cuda"
n = (1 << 31) + 1000
code1 = bnb.functional.create_dynamic_map(signed = True).to(dev)
small = 4096 + 1000
torch.manual_seed(0)
tail = torch.randn(small, device = dev).to(torch.bfloat16)
gt = torch.randn(small, device = dev).to(torch.bfloat16)
p = torch.zeros(n, dtype = torch.bfloat16, device = dev)
g = torch.zeros(n, dtype = torch.bfloat16, device = dev)
p[-small:] = tail
g[-small:] = gt
s1 = torch.zeros(n, dtype = torch.uint8, device = dev)
a1 = torch.zeros(-(n // -256), device = dev)
K.lion_8bit_blockwise_step(p, g, s1, code1, a1, 1, 1e-3, 0.9, 0.99, 0.0)
ps, ss, aa = tail.clone(), torch.zeros(small, dtype = torch.uint8, device = dev), torch.zeros(-(small // -256), device = dev)
# the same values in a small weight, aligned to the same block boundary
off = n - small
assert off % 256 == 0
K.lion_8bit_blockwise_step(ps, gt, ss, code1, aa, 1, 1e-3, 0.9, 0.99, 0.0)
print("OUT " + json.dumps({"p": torch.equal(p[-small:], ps), "s1": torch.equal(s1[-small:], ss),
                           "a1": torch.equal(a1[-aa.numel():], aa)}))
"""


def test_offsets_past_int32():
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * (1 << 30):
        pytest.skip("needs about 11 GB of free GPU memory")
    out = run(INT64)
    assert out == {"p": True, "s1": True, "a1": True}, out


NEW_KERNEL_VS_TORCH = """
import json, torch
import bitsandbytes as bnb
from bitsandbytes.optim import _one_state_lamb_torch as T
from unsloth.kernels import one_state_lamb_8bit as K
dev = "cuda"
maps = {f"qmap{i}": bnb.functional.create_dynamic_map(signed = i == 1).to(dev) for i in (1, 2)}
HYPER = {"momentum": (0.01, 0.9, 0.0), "lars": (0.1, 0.9, 0.0), "rmsprop": (1e-3, 0.99, 1e-8), "adagrad": (1e-2, 0.0, 1e-10)}
UNORM = {"lars": 0.02, "lamb": 1.0}
def step(name, arm, p, g, st, t, wd):
    unorm = UNORM.get(name, 0.0)
    kw = {} if arm == "triton" else {"compute_dtype": torch.float64 if arm == "f64" else torch.float32}
    lr, beta, eps = HYPER.get(name, (1e-2, 0.9, 1e-8))
    scalars = (lr, beta, 0.999, eps, wd)
    if arm == "triton":
        members = [(p, {"step": t - 1, **st}, 0)]
        K.StepPlan(name, members, K.StepPlan.sign(members)).launch([p], [g], [scalars], unorm)
    elif name == "lamb":
        T.lamb_torch(p, g, st, t, *scalars, unorm, **kw)
    else:
        T.one_state_torch(name, p, g, st, t, *scalars, unorm, **kw)
out = {}
for name in ("momentum", "rmsprop", "adagrad", "lars", "lamb"):
    for eight in (True, False):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for n in (1, 255, 257, 4097, 65549):
                gen = torch.Generator(device = dev).manual_seed(n)
                p = (torch.randn(n, generator = gen, device = dev) * 0.1).to(dtype)
                st = {}
                for i in (1, 2) if name == "lamb" else (1,):
                    st[f"state{i}"] = torch.zeros(n, dtype = torch.uint8 if eight else torch.float32, device = dev)
                    if eight:
                        st[f"absmax{i}"] = torch.zeros(-(n // -256), device = dev)
                if name in UNORM:
                    st["unorm_vec"] = torch.zeros(1, device = dev)
                worst = dict(p = 0.0, oracle = 0.0, state = 0.0, absmax = 0.0, code = 0, moved = 0.0)
                for t in range(1, 7):
                    g = (torch.randn(n, generator = gen, device = dev) * 0.1).to(dtype)
                    arms = {}
                    for arm in ("triton", "torch", "f64"):
                        q, s = p.clone(), {k: v.clone() for k, v in st.items()}
                        full = {**s, **maps} if eight else s
                        step(name, arm, q, g, full, t, 0.05 if t % 2 else 0.0)
                        arms[arm] = (q, {k: full[k] for k in s})
                    (q, s), (qt, stt), (qo, _) = arms["triton"], arms["torch"], arms["f64"]
                    # beyond the weight's own rounding (two values), relative to the step
                    room = 2 * torch.finfo(dtype).eps * p.float().abs().max()
                    scale = (qt.float() - p.float()).abs().max()
                    worst["moved"] = max(worst["moved"], scale.item())
                    for other, key in ((qt, "p"), (qo, "oracle")):
                        d = ((q.float() - other.float()).abs() - room).clamp_min(0).max() / scale
                        worst[key] = max(worst[key], d.item())
                    for k, v in s.items():
                        if v.dtype == torch.uint8:
                            worst["code"] = max(worst["code"], (v.int() - stt[k].int()).abs().max().item())
                        else:
                            key = "absmax" if k.startswith("absmax") else "state"
                            d = (v - stt[k]).abs().max() / stt[k].abs().max()
                            worst[key] = max(worst[key], d.item())
                    p, st = q, s
                out[f"{name}-{8 if eight else 32}-{dtype}-{n}"] = worst
print("OUT " + json.dumps(out))
"""


@pytest.mark.parametrize("exact", [True, False], ids = ["ptx_fast_math", "ieee_rocm_path"])
def test_sgd_rmsprop_adagrad_lars_lamb_match_torch_path_and_float64_oracle(exact):
    body = NEW_KERNEL_VS_TORCH
    if not exact:
        body = body.replace('dev = "cuda"\n', 'dev = "cuda"\nK._EXACT = False\n', 1)
    for case, w in run(body).items():
        assert w["moved"] > 0, case
        assert w["p"] <= 1e-3 and w["oracle"] <= 1e-3, (case, w)
        assert w["code"] <= 1 and w["absmax"] <= 1e-5 and w["state"] <= 1e-3, (case, w)


NEW_CLASSES = """
import json, torch
import bitsandbytes as bnb
from bitsandbytes.optim import optimizer as OO
dev = "cuda"
out = {}
KW = {"SGD8bit": {"momentum": 0.9}, "LARS8bit": {"momentum": 0.9}}
for cls in ("SGD8bit", "RMSprop8bit", "Adagrad8bit", "LARS8bit", "LAMB8bit"):
    # LoRA like: an all zero B, bfloat16 weights, small ones with 32-bit state
    a = torch.nn.Parameter(torch.randn(16, 1024, device = dev, dtype = torch.bfloat16) * 0.02)
    b = torch.nn.Parameter(torch.zeros(1024, 16, device = dev, dtype = torch.bfloat16))
    c = torch.nn.Parameter(torch.zeros(64, device = dev, dtype = torch.bfloat16))
    x = torch.randn(256, 1024, device = dev, dtype = torch.bfloat16)
    y = x @ (torch.randn(1024, 1024, device = dev, dtype = torch.bfloat16) * 0.01)
    opt = getattr(bnb.optim, cls)([a, b, c], lr = {"SGD8bit": 1, "LARS8bit": 5, "LAMB8bit": 0.01}.get(cls, 3e-3), **KW.get(cls, {}))
    losses = []
    for t in range(80):
        loss = ((x @ a.t() @ b.t()) + c.mean() - y).float().square().mean()
        loss.backward()
        losses.append(loss.item())
        opt.step()
        opt.zero_grad()
    out[cls] = [losses[0], losses[-1], str(opt.state[a]["state1"].dtype), bool(b.any()), bool(c.any())]
out["triton"] = [OO._KERNELS["ok"], OO._KERNELS.get("one_state_lamb") is not None]
print("OUT " + json.dumps(out))
"""


def test_new_8bit_classes_train_bf16_lora_from_a_zero_b():
    out = run(NEW_CLASSES)
    assert out.pop("triton") == ([True, True] if HALF == BF16 else [None, False])
    for cls, (first, last, dtype, b_moved, c_moved) in out.items():
        assert last < 0.97 * first and dtype == "torch.uint8" and b_moved and c_moved, (
            cls,
            first,
            last,
        )


OFFLOAD = """
import json, torch
import bitsandbytes as bnb
from unsloth.optimizers.state_offload import offload_optimizer_state
KW = {"SGD": {"lr": 0.01, "momentum": 0.9}, "LARS": {"lr": 0.1, "momentum": 0.9}}
def train(name, bits, offload):
    torch.manual_seed(0)
    ps = [torch.nn.Parameter((torch.randn(n, device = "cuda") * 0.1).to(d))
          for n, d in ((300_000, torch.float32), (70_001, torch.bfloat16), (300, torch.bfloat16))]
    opt = getattr(bnb.optim, name + bits)(ps, weight_decay = 0.01, **KW.get(name, {"lr": 1e-3}))
    kept = offload_optimizer_state(opt, chunk_bytes = 1 << 18) if offload else None
    for t in range(6):
        for p in ps:
            p.grad = torch.sin(p.detach() * 3) + 0.1 * torch.randn_like(p)
        opt.step()
    torch.cuda.synchronize()
    on_gpu = sum(v.numel() for s in opt.state.values() for v in s.values() if torch.is_tensor(v) and v.is_cuda and v.numel() > 300)
    return ps, on_gpu, kept is not None
out = {}
for name in ("SGD", "RMSprop", "Adagrad", "LARS", "LAMB"):
    for bits in ("8bit", "32bit"):
        plain, held, _ = train(name, bits, False)
        moved, left, on = train(name, bits, True)
        out[name + bits] = [on, held > 0, left, all(torch.equal(a, b) for a, b in zip(plain, moved))]
print("OUT " + json.dumps(out))
"""


def test_new_classes_step_the_same_with_offloaded_state():
    for name, (on, held, left, same) in run(OFFLOAD).items():
        assert on and held and left == 0 and same, (name, on, held, left, same)


ALL_AT_ONCE = """
import json, os, torch
import bitsandbytes as bnb
from unsloth.kernels import one_state_lamb_8bit as K
launches = [0]
run = K._run
def counted(kernel, *args, **kwargs):
    launches[0] += 1
    return run(kernel, *args, **kwargs)
K._run = counted
KW = {"SGD": {"lr": 0.01, "momentum": 0.9}, "LARS": {"lr": 0.1, "momentum": 0.9}}
mng = bnb.optim.GlobalOptimManager.get_instance()
def train(name, together, groups = 6, shared = False):
    os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = "1" if together else "0"
    mng.initialize()  # overrides are kept by id(weight), and ids of freed weights come back
    torch.manual_seed(0)
    new = lambda n, d: torch.nn.Parameter((torch.randn(n, device = "cuda") * 0.1).to(d))
    ps = [new(n, d) for n in (1, 300, 4096, 70_001) for d in (torch.float32, torch.bfloat16, torch.float16)]
    odd = new((90, 100), torch.float32)
    odd.data = odd.data.t()  # strided: every weight takes its own step until the first one made it contiguous
    ps.append(odd)
    if shared:
        ps.append(torch.nn.Parameter(ps[-3].detach()[256:9000]))
    mng.override_config(ps[6], "optim_bits", 32)
    mng.override_config(ps[9], "weight_decay", 0.3)
    make = lambda: getattr(bnb.optim, name + "8bit")(
        [{"params": ps[i::groups], "lr": KW.get(name, {"lr": 1e-3})["lr"] * (1 + i), "weight_decay": 0.01 * i}
         for i in range(groups)], **KW.get(name, {}))
    opt = make()
    for t in range(8):
        for i, p in enumerate(ps):
            # weights that miss steps count their own; new gradient tensors move
            p.grad = None if (i + t) % 5 == 0 else torch.sin(p.detach() * 3) + 0.1 * torch.randn_like(p)
        if t == 4:
            saved, opt = opt.state_dict(), make()
            opt.load_state_dict(saved)
        launches[0] = 0
        opt.step()
    steps = [opt.state[p]["step"] for p in ps]
    return [p.detach().clone() for p in ps] + [
        v for p in ps for k, v in sorted(opt.state[p].items()) if torch.is_tensor(v)], steps, launches[0]
out = {}
for name in ("SGD", "RMSprop", "Adagrad", "LARS", "LAMB"):
    one, steps1, n1 = train(name, False)
    all_, steps2, n2 = train(name, True)
    same = lambda a, b: len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))
    out[name] = [same(one, all_), steps1 == steps2 and len(set(steps1)) > 1, n1, n2,
                 same(train(name, False, 2, True)[0], train(name, True, 2, True)[0])]
print("OUT " + json.dumps(out))
"""


@pytest.mark.skipif(_SM75, reason = "bfloat16 weights take the torch path")
def test_all_weights_in_one_launch_step_as_each_on_its_own():
    for name, (same, steps, each, together, shared) in run(ALL_AT_ONCE).items():
        per_launch = 3 if name in ("LARS", "LAMB") else 1
        assert same and steps and shared, (name, same, steps, shared)
        # 13 weights less those without a gradient, over 3 dtypes x 2 state kinds x 2 slices of 4 groups.
        assert each >= 10 * per_launch and together < each, (name, each, together)


TWO_DEVICES = """
import json, torch
import bitsandbytes as bnb
out = {}
for name, kw in (("RMSprop8bit", {}), ("LAMB8bit", {})):
    ps = [torch.nn.Parameter(torch.randn(5000, device = d)) for d in ("cuda", "cpu") for _ in range(3)]
    alone = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    opt = getattr(bnb.optim, name)(ps, **kw)
    each = [getattr(bnb.optim, name)(alone[i : i + 3], **kw) for i in (0, 3)]
    equal, calls = torch.equal, [0]
    def counted(a, b):
        calls[0] += 1
        return equal(a, b)
    for t in range(4):
        for p, q in zip(ps, alone):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        for o in each:
            o.step()
        calls[0], torch.equal = 0, counted
        opt.step()
        torch.equal = equal
    out[name] = [calls[0], all(equal(p, q) for p, q in zip(ps, alone))]
print("OUT " + json.dumps(out))
"""


def test_weights_on_two_devices_do_not_compare_their_codes_every_step():
    for name, (compared, same) in run(TWO_DEVICES).items():
        assert compared == 0 and same, (name, compared, same)


NEG_ZERO = """
import json, torch
import bitsandbytes as bnb
from unsloth.kernels import one_state_lamb_8bit as K
dev = "cuda"
q1 = bnb.functional.create_dynamic_map(signed = True).to(dev)
q2 = bnb.functional.create_dynamic_map(signed = False).to(dev)
zero_code = int((q1 == 0.0).nonzero()[0, 0].item())
out = {}
for name in ("momentum", "lars", "lamb"):
    p = torch.zeros(256, device = dev)
    g = torch.zeros(256, device = dev)
    g[0] = 100.0
    g[1] = -0.0
    st = {
        "state1": torch.full((256,), 0 if name == "lamb" else zero_code, dtype = torch.uint8, device = dev),
        "absmax1": torch.zeros(1, device = dev),
        "qmap1": q1,
        "unorm_vec": torch.zeros(1, device = dev),
    }
    if name == "lamb":
        st.update({"state2": torch.zeros(256, dtype = torch.uint8, device = dev), "absmax2": torch.zeros(1, device = dev), "qmap2": q2})
    members = [(p, {"step": 0, **st}, 0)]
    plan = K.StepPlan(name, members, K.StepPlan.sign(members))
    plan.launch([p], [g], [(0.1, 0.9, 0.999, 1e-8, 0.0)], 0.0)
    c1 = int(st["state1"][1].item())
    am = float(st["absmax1"][0].item())
    members = [(p, {"step": 1, **st}, 0)]
    K.StepPlan(name, members, K.StepPlan.sign(members)).launch([p], [torch.zeros_like(p)], [(0.1, 0.9, 0.999, 1e-8, 0.0)], 0.0)
    out[name] = [c1, zero_code, am, float(p[1].item())]
print("OUT " + json.dumps(out))
"""


def test_one_state_and_lamb_neg_zero_gradient_keeps_zero_code():
    for name, (c1, zero_code, am, p1) in run(NEG_ZERO).items():
        assert am > 0 and c1 == zero_code and p1 == 0.0, (name, c1, zero_code, am, p1)
