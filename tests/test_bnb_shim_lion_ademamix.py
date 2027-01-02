# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

PRELUDE = f"""
import importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
import torch
import bitsandbytes as bnb
"""


def run(body):
    env = dict(os.environ)
    env["UNSLOTH_BNB_SHIM"] = "1"
    env["UNSLOTH_BNB_SHIM_QUIET"] = "1"
    env["UNSLOTH_BNB_SHIM_CACHE"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = ""
    # The pytest process may hand down 16: on a busy host they wait for each other at every small operation.
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "1"
    env.pop("PYTHONPATH", None)
    code = PRELUDE + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 300
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    return json.loads(lines[-1][4:])


def test_classes_state_layout_checkpoints_and_refusals():
    out = run(
        """
        import copy, inspect
        from bitsandbytes.optim import Optimizer1State, Optimizer2State
        O = bnb.optim
        names = ["Lion", "Lion8bit", "Lion32bit", "PagedLion", "PagedLion8bit", "PagedLion32bit",
                 "AdEMAMix", "AdEMAMix8bit", "AdEMAMix32bit", "PagedAdEMAMix", "PagedAdEMAMix8bit",
                 "PagedAdEMAMix32bit"]
        sigs = {n: {k: (repr(v.default) if v.default is not inspect.Parameter.empty else None)
                    for k, v in inspect.signature(getattr(O, n).__init__).parameters.items() if k != "self"}
                for n in names}
        torch.manual_seed(0)
        big, tail, small = (torch.nn.Parameter(torch.randn(64, 80)), torch.nn.Parameter(torch.randn(4097)),
                            torch.nn.Parameter(torch.randn(300)))
        layouts, kinds = {}, {}
        for n in names:
            opt = getattr(O, n)([big, tail, small], lr = 1e-3)
            for q in (big, tail, small):
                q.grad = torch.randn_like(q)
            opt.step()
            kinds[n] = [type(opt).__mro__[1].__name__, isinstance(opt, Optimizer1State),
                        isinstance(opt, Optimizer2State), opt.is_paged]
            layouts[n] = {k: [str(v.dtype), list(v.shape)] if torch.is_tensor(v) else v
                          for k, v in sorted(opt.state[tail].items())}
            layouts[n + ":small"] = str(opt.state[small]["state1"].dtype)
        # checkpoint: save at step 3 of 6, resume in a fresh optimizer, same bits as uninterrupted
        def train(cls, kw, steps, resume = None, save_at = None):
            torch.manual_seed(1)
            ps = [torch.nn.Parameter(torch.randn(64, 80)), torch.nn.Parameter(torch.randn(300).to(torch.bfloat16))]
            opt = cls([{"params": [ps[0]], "weight_decay": 0.1}, {"params": [ps[1]], "lr": 2e-3}], **kw)
            saved, start = None, 1
            if resume is not None:
                with torch.no_grad():
                    for p, v in zip(ps, resume["params"]):
                        p.copy_(v)
                opt.load_state_dict(resume["opt"])
                start = resume["at"] + 1
            for t in range(1, steps + 1):
                g = torch.Generator().manual_seed(100 + t)
                grads = [torch.randn(p.shape, generator = g).to(p.dtype) for p in ps]
                if t < start:
                    continue
                for p, gr in zip(ps, grads):
                    p.grad = gr
                opt.step()
                if t == save_at:
                    # a copy, as torch.save would write (state_dict() holds the live tensors)
                    saved = {"params": [p.detach().clone() for p in ps], "opt": copy.deepcopy(opt.state_dict()), "at": t}
            return ps, opt, saved
        resumed = {}
        for n, kw in (("Lion8bit", {}), ("AdEMAMix8bit", {"t_alpha": 4, "t_beta3": 4}), ("AdEMAMix32bit", {})):
            cls = getattr(O, n)
            full, fopt, saved = train(cls, kw, 6, save_at = 3)
            sd = saved["opt"]
            wrapped = sorted(sd["state"][0][Optimizer2State._FSDP_WRAPPED_QUANT_STATE_KEY])
            again, aopt, _ = train(cls, kw, 6, resume = saved)
            same = all(torch.equal(a, b) for a, b in zip(full, again)) and all(
                torch.equal(fopt.state[a][k], aopt.state[b][k]) if torch.is_tensor(fopt.state[a][k])
                else fopt.state[a][k] == aopt.state[b][k]
                for a, b in zip(full, again) for k in fopt.state[a])
            resumed[n] = [same, wrapped, sd["state"][0]["step"], sd["param_groups"][1]["lr"]]
        errors = {}
        p = torch.nn.Parameter(torch.zeros(8))
        for label, make in (
            ("momentum", lambda: Optimizer1State("momentum", [p])),
            ("lamb2", lambda: Optimizer2State("lamb", [p])),
            ("unorm", lambda: O.Lion([p], lr = 1e-4) and Optimizer1State("lion", [p], max_unorm = 1.0)),
        ):
            try:
                make()
                errors[label] = "built"
            except (RuntimeError, ValueError) as err:
                errors[label] = str(err)
        # a torch Adam checkpoint is not mistaken for Lion state
        w = torch.nn.Parameter(torch.randn(5000))
        w.grad = torch.randn(5000)
        adam = torch.optim.AdamW([w])
        adam.step()
        lion = O.Lion8bit([w])
        lion.load_state_dict(adam.state_dict())
        print("OUT " + json.dumps({"sigs": sigs, "kinds": kinds, "layouts": layouts, "resumed": resumed,
                                   "errors": errors, "adam_kept": sorted(lion.state[w])}))
        """
    )
    sigs = out["sigs"]
    lion_kw = {"lr": "0.0001", "betas": "(0.9, 0.99)", "weight_decay": "0"}
    for n in ("Lion", "Lion8bit", "Lion32bit", "PagedLion", "PagedLion8bit", "PagedLion32bit"):
        assert all(sigs[n][k] == v for k, v in lion_kw.items()), (n, sigs[n])
        assert ("is_paged" in sigs[n]) == (not n.startswith("Paged")), n
        assert ("optim_bits" in sigs[n]) == (n in ("Lion", "PagedLion")), n
    ad_kw = {"lr": "0.001", "betas": "(0.9, 0.999, 0.9999)", "alpha": "5.0", "t_alpha": "None",
             "t_beta3": "None", "eps": "1e-08", "weight_decay": "0.01", "min_8bit_size": "4096"}  # fmt: skip
    for n in ("AdEMAMix", "AdEMAMix8bit", "AdEMAMix32bit", "PagedAdEMAMix", "PagedAdEMAMix8bit"):
        assert all(sigs[n][k] == v for k, v in ad_kw.items()), (n, sigs[n])
    kinds = out["kinds"]
    assert all(kinds[n][1] and not kinds[n][2] for n in kinds if "Lion" in n)
    assert all(kinds[n][2] and not kinds[n][1] for n in kinds if "AdEMAMix" in n)
    assert [n for n in kinds if kinds[n][3]] == [n for n in kinds if n.startswith("Paged")]
    lay = out["layouts"]
    blocks = 17  # 4097 elements
    assert lay["Lion8bit"] == {
        "absmax1": ["torch.float32", [blocks]],
        "qmap1": ["torch.float32", [256]],
        "state1": ["torch.uint8", [4097]],
        "step": 1,
    }
    assert lay["Lion"] == lay["Lion32bit"] == {"state1": ["torch.float32", [4097]], "step": 1}
    assert (
        lay["AdEMAMix8bit"]
        == lay["PagedAdEMAMix8bit"]
        == {
            "absmax1": ["torch.float32", [2, blocks]],
            "absmax2": ["torch.float32", [blocks]],
            "qmap1": ["torch.float32", [256]],
            "qmap2": ["torch.float32", [256]],
            "state1": ["torch.uint8", [2, 4097]],
            "state2": ["torch.uint8", [4097]],
            "step": 1,
        }
    )
    assert lay["AdEMAMix32bit"] == {
        "state1": ["torch.float32", [2, 4097]],
        "state2": ["torch.float32", [4097]],
        "step": 1,
    }
    # under min_8bit_size: 32-bit state, as bitsandbytes
    assert lay["Lion8bit:small"] == lay["AdEMAMix8bit:small"] == "torch.float32"
    for n, (same, wrapped, step, lr) in out["resumed"].items():
        assert same and step == 3 and lr == 2e-3, (n, out["resumed"][n])
        assert wrapped == (
            ["absmax1", "qmap1", "state1"]
            if n == "Lion8bit"
            else (["state1", "state2"] if n == "AdEMAMix32bit" else
                  ["absmax1", "absmax2", "qmap1", "qmap2", "state1", "state2"])
        ), (n, wrapped)  # fmt: skip
    errors = out["errors"]
    assert all("bitsandbytes" in errors[k] for k in ("momentum", "lamb2")), errors
    assert "max_unorm" in errors["unorm"]
    assert "exp_avg" in out["adam_kept"] and "state1" not in out["adam_kept"]


def test_lion_does_not_move_on_a_gradient_of_minus_zero():
    out = run(
        """
        import types
        moved = {}
        for floor in (True, False):
            own = types.ModuleType("unsloth.optimizers.own_8bit")
            own.v_floor = lambda p, floor = floor: floor
            sys.modules["unsloth.optimizers.own_8bit"] = own
            p = torch.nn.Parameter(torch.zeros(20, 256))
            opt = bnb.optim.Lion8bit([p], lr = 1e-3)
            for _ in range(5):
                p.grad = torch.full_like(p, -0.0)
                p.grad[:, ::2] = 1.0
                opt.step()
            moved[str(floor)] = [int((p[:, 1::2] != 0).sum()), int((p[:, ::2] != 0).sum())]
        print("OUT " + json.dumps(moved))
        """
    )
    assert out["True"] == [0, 2560] and out["False"][0] > 0, out


def test_torch_path_matches_float64_oracle_and_textbook_updates():
    out = run(
        """
        from bitsandbytes.optim import _lion_ademamix_torch as T
        import math
        code1 = bnb.functional.create_dynamic_map(signed = True)
        code2 = bnb.functional.create_dynamic_map(signed = False)
        torch.manual_seed(0)
        worst = {"lion8": 0.0, "ad8": 0.0, "lion32": 0.0, "ad32": 0.0, "lion8_flips": 0}
        for n in (257, 5000):
            blocks = -(n // -256)
            for t in range(1, 6):
                g = torch.randn(n)
                p = torch.randn(n)
                s1 = torch.randint(0, 256, (n,), dtype = torch.uint8)
                a1 = torch.rand(blocks) * 0.1
                args = lambda: [p.clone(), g, s1.clone(), code1, a1.clone()]
                x, y = args(), args()
                T.lion_8bit_blockwise_torch(*x, t, 1e-2, 0.9, 0.99, 0.1)
                T.lion_8bit_blockwise_torch(*y, t, 1e-2, 0.9, 0.99, 0.1, compute_dtype = torch.float64)
                d = (x[0] - y[0]).abs()
                worst["lion8_flips"] += int((d > 1e-3).sum())  # a sign decided differently
                worst["lion8"] = max(worst["lion8"], (d[d <= 1e-3] / y[0].abs()[d <= 1e-3].clamp_min(1e-2)).max().item())
                m = torch.randint(0, 256, (2 * n,), dtype = torch.uint8)
                v = torch.randint(0, 256, (n,), dtype = torch.uint8)
                am = torch.rand(2 * blocks) * 0.1
                av = torch.rand(blocks) * 0.01
                args = lambda: [p.clone(), g, m.clone(), v.clone(), code1, code2, am.clone(), av.clone()]
                x, y = args(), args()
                T.ademamix_8bit_blockwise_torch(*x, t, 1e-2, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01)
                T.ademamix_8bit_blockwise_torch(*y, t, 1e-2, 0.9, 0.999, 0.9999, 5.0, 1e-8, 0.01,
                                                compute_dtype = torch.float64)
                # relative to the step taken (random states make some steps far larger than the weight)
                scale = torch.maximum((y[0] - p).abs(), y[0].abs().clamp_min(1e-2))
                worst["ad8"] = max(worst["ad8"], ((x[0] - y[0]).abs() / scale).max().item())
        # 32-bit state against the textbook rules in float64
        n, lr, wd, b1, b2, b3, alpha, eps = 3000, 1e-2, 0.1, 0.9, 0.99, 0.999, 5.0, 1e-8
        p32, pref = torch.randn(n), None
        pref = p32.double().clone()
        s = torch.zeros(n)
        mref = torch.zeros(n, dtype = torch.float64)
        pa, sa1, sa2 = p32.clone(), torch.zeros(2, n), torch.zeros(n)
        paref, m1, m2, nu = p32.double().clone(), *(torch.zeros(n, dtype = torch.float64) for _ in range(3))
        for t in range(1, 21):
            g = torch.randn(n)
            T.lion_32bit_torch(p32, g, s, t, lr, b1, b2, wd)
            gd = g.double()
            pref = pref * (1 - lr * wd) - lr * torch.sign(b1 * mref + (1 - b1) * gd)
            mref = b2 * mref + (1 - b2) * gd
            T.ademamix_32bit_torch(pa, g, sa1, sa2, t, lr, b1, b2, b3, alpha, eps, wd)
            m1 = b1 * m1 + (1 - b1) * gd
            m2 = b3 * m2 + (1 - b3) * gd
            nu = b2 * nu + (1 - b2) * gd * gd
            upd = (m1 / (1 - b1**t) + alpha * m2) / (nu.sqrt() / math.sqrt(1 - b2**t) + eps)
            paref = paref * (1 - lr * wd) - lr * upd  # decoupled decay of the old weight (bitsandbytes >= 0.51)
        worst["lion32"] = ((p32.double() - pref).abs().max() / lr).item()
        worst["ad32"] = ((pa.double() - paref).abs().max() / lr).item()
        # t_alpha / t_beta3: AdEMAMix32bit equals the 32-bit update with bitsandbytes' schedules
        torch.manual_seed(3)
        w = torch.nn.Parameter(torch.randn(1000))
        opt = bnb.optim.AdEMAMix32bit([w], lr = lr, t_alpha = 5, t_beta3 = 5)
        q, qs1, qs2 = w.detach().clone(), torch.zeros(2, 1000), torch.zeros(1000)
        same = True
        for t in range(1, 9):
            w.grad = torch.randn(1000)
            opt.step()
            a_t = min(t * 5.0 / 5, 5.0)
            l1, l3 = math.log(0.9), math.log(0.9999)
            sc = t / 5
            b3_t = min(math.exp((l1 * l3) / (((1 - sc) * l3) + (sc * l1))), 0.9999)
            T.ademamix_32bit_torch(q, w.grad, qs1, qs2, t, lr, 0.9, 0.999, b3_t, a_t, 1e-8, 1e-2)
            same = same and torch.equal(q, w.detach())
        worst["scheduled_same"] = same
        print("OUT " + json.dumps(worst))
        """
    )
    # AdEMAMix's m1 / c1 + alpha * m2 can cancel on random states, losing correct digits.
    assert out["lion8"] < 1e-5 and out["ad8"] < 1e-4, out
    assert out["lion8_flips"] <= 2, out
    # 20 steps from the same start: within float32 rounding of the textbook rules
    assert out["lion32"] < 1e-3 and out["ad32"] < 1e-3, out
    assert out["scheduled_same"], out


ONE_STATE_AND_LAMB = """
import contextlib, copy, inspect, io, math
O = bnb.optim
KW = {"SGD": {"lr": 1e-2, "momentum": 0.9}, "RMSprop": {"lr": 1e-3}, "Adagrad": {"lr": 1e-2},
      "LARS": {"lr": 0.1, "momentum": 0.9}, "LAMB": {"lr": 1e-2}}
"""


def test_sgd_rmsprop_adagrad_lars_lamb_state_errors_and_checkpoints():
    out = run(
        ONE_STATE_AND_LAMB
        + textwrap.dedent(
            """
        torch.manual_seed(0)
        def train(cls, kw, steps, resume = None, save_at = None):
            torch.manual_seed(1)
            ps = [torch.nn.Parameter(torch.randn(4097) * 0.1), torch.nn.Parameter((torch.randn(300) * 0.1).half())]
            opt = cls([{"params": [ps[0]], "weight_decay": 0.01}, {"params": [ps[1]]}], **kw)
            start, saved = 0, None
            if resume is not None:
                with torch.no_grad():
                    for p, q in zip(ps, resume["params"]):
                        p.copy_(q)
                opt.load_state_dict(resume["opt"])
                start = resume["at"]
            for t in range(1, steps + 1):
                g = torch.Generator().manual_seed(100 + t)
                grads = [torch.randn(p.shape, generator = g).to(p.dtype) for p in ps]
                if t <= start:
                    continue
                for p, gr in zip(ps, grads):
                    p.grad = gr
                opt.step()
                if t == save_at:
                    saved = {"params": [p.detach().clone() for p in ps], "opt": copy.deepcopy(opt.state_dict()), "at": t}
            return ps, opt, saved
        res = {}
        for name, kw in KW.items():
            for bits in ("", "8bit", "32bit"):
                full, fopt, saved = train(getattr(O, name + bits), kw, 6, save_at = 3)
                again, aopt, _ = train(getattr(O, name + bits), kw, 6, resume = saved)
                same = all(torch.equal(a, b) for a, b in zip(full, again)) and all(
                    torch.equal(v, aopt.state[b][k]) if torch.is_tensor(v) else v == aopt.state[b][k]
                    for a, b in zip(full, again) for k, v in fopt.state[a].items())
                res[name + bits] = {
                    "same": same, "small": str(fopt.state[full[1]]["state1"].dtype), "module": type(fopt).__module__,
                    "state": {k: [str(v.dtype)[6:], v.numel()] for k, v in fopt.state[full[0]].items() if k != "step"},
                    "sig": [f"{k}={v.default!r}" for k, v in inspect.signature(getattr(O, name + bits)).parameters.items()
                            if v.kind is not v.VAR_KEYWORD and v.default is not v.empty],
                }
        p = torch.nn.Parameter(torch.ones(8))
        errors = {}
        for label, make in {
            "sgd": lambda: O.SGD8bit([p], lr = 0.1), "lars": lambda: O.LARS([p], lr = 0.1),
            "alpha": lambda: O.RMSprop([p], alpha = 0), "centered": lambda: O.RMSprop8bit([p], centered = True),
            "lr_decay": lambda: O.Adagrad([p], lr_decay = 0.1), "bits": lambda: O.Adagrad8bit([p], optim_bits = 32),
            "accumulator": lambda: O.Adagrad32bit([p], initial_accumulator_value = 1.0),
            "amsgrad": lambda: O.LAMB8bit([p], amsgrad = True), "unorm": lambda: O.LAMB8bit([p], max_unorm = 2.0),
            "clip": lambda: O.RMSprop8bit([p], percentile_clipping = 50), "typo": lambda: O.SGD([p], 0.1, momentum = 0.9, momentun = 1),
        }.items():
            try:
                make()
                errors[label] = "built"
            except Exception as error:
                errors[label] = type(error).__name__
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            for _ in range(2):
                O.SGD8bit([p], lr = 0.1, momentum = 0.9, nesterov = True)
            O.LAMB([p], block_wise = True, percentile_clipping = 100)
        # a checkpoint of torch.optim, which the stand-in ran for these three before, goes on with 32-bit state
        moved = {}
        for name, base, kw in (("SGD8bit", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9, "weight_decay": 0.1}),
                               ("RMSprop8bit", torch.optim.RMSprop, {"lr": 0.01}), ("Adagrad8bit", torch.optim.Adagrad, {"lr": 0.01})):
            a = torch.nn.Parameter(torch.randn(5000))
            old = base([a], **kw)
            grad = lambda q: torch.cos(3 * q.detach())
            for _ in range(3):
                a.grad = grad(a)
                old.step()
            b = torch.nn.Parameter(a.detach().clone())
            new = getattr(O, name)([b], **kw)
            new.load_state_dict(copy.deepcopy(old.state_dict()))
            for _ in range(3):
                for q, o in ((a, old), (b, new)):
                    q.grad = grad(q)
                    o.step()
            moved[name] = [(a - b).abs().max().item(), sorted(new.param_groups[0]), str(new.state[b]["state1"].dtype)]
        print("OUT " + json.dumps({"res": res, "errors": errors, "printed": printed.getvalue(), "moved": moved}))
        """
        )
    )
    blocks = 17  # 4097 elements
    for name, got in out["res"].items():
        assert got["same"] and got["small"] == "torch.float32", (name, got)
        family = family_of(name)
        assert got["module"] == "bitsandbytes.optim." + family.lower()
        want = {"state1": ["float32", 4097]}
        if name.endswith("8bit"):
            want = {
                "state1": ["uint8", 4097],
                "qmap1": ["float32", 256],
                "absmax1": ["float32", blocks],
            }
        if family == "LAMB":
            want.update({k[:-1] + "2": v for k, v in list(want.items())})
        if family in ("LAMB", "LARS"):
            want["unorm_vec"] = ["float32", 1]
        assert got["state"] == want, name
    assert out["res"]["Adagrad8bit"]["sig"] == [
        "lr=0.01", "lr_decay=0", "weight_decay=0", "initial_accumulator_value=0", "eps=1e-10", "optim_bits=8",
        "args=None", "min_8bit_size=4096",
    ]  # fmt: skip
    assert out["errors"] == {
        "sgd": "NotImplementedError", "lars": "NotImplementedError", "alpha": "NotImplementedError",
        "centered": "NotImplementedError", "lr_decay": "ValueError", "bits": "ValueError", "accumulator": "ValueError",
        "amsgrad": "ValueError", "unorm": "ValueError", "clip": "ValueError", "typo": "TypeError",
    }  # fmt: skip
    assert out["printed"] == "Unsloth: `SGD8bit` ignores nesterov = True, as bitsandbytes does.\n"
    for name, (apart, group, dtype) in out["moved"].items():
        assert apart < 1e-6 and dtype == "torch.float32", (name, apart)
        assert group == ["betas", "eps", "lr", "params", "weight_decay"], name


def family_of(name):
    return name.replace("32bit", "").replace("8bit", "")


def test_sgd_rmsprop_adagrad_lars_lamb_follow_the_textbook_rule():
    """An all zero weight moves under LARS / LAMB: bitsandbytes scales its step by 0."""
    out = run(
        ONE_STATE_AND_LAMB
        + textwrap.dedent(
            """
        def rule(name, p, g, s, t, lr, wd):
            if name in ("SGD", "LARS"):
                g = g + wd * p
                s["m"] = g if t == 1 else 0.9 * s["m"] + g
                x, base = s["m"], p
            elif name in ("RMSprop", "Adagrad"):
                g = g + wd * p
                old = s.get("v", torch.zeros_like(p))
                s["v"] = 0.99 * old + 0.01 * g * g if name == "RMSprop" else old + g * g
                x, base = g / (s["v"].sqrt() + (1e-8 if name == "RMSprop" else 1e-10)), p
            else:
                s["m"] = 0.9 * s.get("m", torch.zeros_like(p)) + 0.1 * g
                s["v"] = 0.999 * s.get("v", torch.zeros_like(p)) + 0.001 * g * g
                x = (s["m"] / (1 - 0.9**t)) / ((s["v"] / (1 - 0.999**t)).sqrt() + 1e-8)
                base = p * (1 - lr * wd)
            limit = {"LARS": 0.02, "LAMB": 1.0}.get(name)
            scale = 1.0 if limit is None else min(1.0, limit * p.norm().item() / x.norm().item())
            return base - lr * scale * x
        apart, zero = {}, {}
        for name, kw in KW.items():
            for bits in ("8bit", "32bit"):
                torch.manual_seed(3)
                w = torch.nn.Parameter(torch.randn(5000) * 0.1)
                q, s = w.detach().double(), {}
                opt = getattr(O, name + bits)([w], weight_decay = 0.05, **kw)
                start = w.detach().clone()
                for t in range(1, 21):
                    g = torch.cos(5 * w.detach()) + 0.1 * torch.randn(5000)
                    w.grad = g
                    q = rule(name, q, g.double(), s, t, kw["lr"], 0.05)
                    opt.step()
                apart[name + bits] = ((w.double() - q).norm() / (q - start.double()).norm()).item()
            z = torch.nn.Parameter(torch.zeros(5000))
            z.grad = torch.randn(5000)
            getattr(O, name + "8bit")([z], **kw).step()
            zero[name] = z.abs().max().item()
        print("OUT " + json.dumps({"apart": apart, "zero": zero}))
        """
        )
    )
    for name, apart in out["apart"].items():
        assert apart < (0.05 if name.endswith("8bit") else 2e-5), (name, apart)
    assert all(v > 0 for v in out["zero"].values()), out["zero"]


def test_small_weights_stepped_side_by_side_keep_their_bits():
    out = run(
        ONE_STATE_AND_LAMB
        + textwrap.dedent(
            """
        def train(name, together):
            os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = "1" if together else "0"
            torch.manual_seed(0)
            ps = [torch.nn.Parameter((torch.randn(n) * 0.1).to(d)) for n in (1, 300, 4096, 9001, 70_001)
                  for d in (torch.float32, torch.bfloat16, torch.float16)]
            make = lambda: getattr(O, name + "8bit")([{"params": ps[::2], "weight_decay": 0.1}, {"params": ps[1::2]}], **KW[name])
            opt = make()
            for t in range(7):
                for i, p in enumerate(ps):
                    p.grad = None if (i + t) % 6 == 0 else torch.cos(3 * p.detach()) + 0.1 * torch.randn_like(p)
                if t == 3:
                    saved, opt = opt.state_dict(), make()
                    opt.load_state_dict(saved)
                opt.step()
            return ps + [v for p in ps for k, v in sorted(opt.state[p].items()) if torch.is_tensor(v)], [opt.state[p]["step"] for p in ps]
        from bitsandbytes.optim import _one_state_lamb_torch as T
        calls = [0]
        many = T.one_state_many_torch
        def counted(*args):
            calls[0] += 1
            return many(*args)
        T.one_state_many_torch = counted
        res = {}
        for name in KW:
            one, steps1 = train(name, False)
            before = calls[0]
            all_, steps2 = train(name, True)
            res[name] = [all(torch.equal(a, b) for a, b in zip(one, all_)), steps1 == steps2, before, calls[0]]
            calls[0] = 0
        print("OUT " + json.dumps(res))
        """
        )
    )
    for name, (same, steps, before, after) in out.items():
        assert same and steps and before == 0, (name, same, steps, before)
        assert (after > 0) == (name in ("SGD", "RMSprop", "Adagrad")), (name, after)


def test_one_state_neg_zero_gradient_keeps_zero_code():
    out = run(
        textwrap.dedent(
            """
            import json, torch
            import bitsandbytes as bnb
            from bitsandbytes.optim import _one_state_lamb_torch as T
            res = {}
            qmap = bnb.functional.create_dynamic_map(signed = True)
            zero_code = int((qmap == 0.0).nonzero()[0, 0].item())
            for name in ("momentum", "lars"):
                p = torch.zeros(256)
                g = torch.zeros(256)
                g[0] = 100.0
                g[1] = -0.0
                st = {
                    "state1": torch.full((256,), zero_code, dtype = torch.uint8),
                    "absmax1": torch.zeros(1),
                    "qmap1": qmap.clone(),
                    "unorm_vec": torch.zeros(1),
                }
                T.one_state_torch(name, p, g, st, 1, 0.1, 0.9, 0.0, 1e-8, 0.0)
                c1 = int(st["state1"][1].item())
                am = float(st["absmax1"][0].item())
                T.one_state_torch(name, p, torch.zeros(256), st, 2, 0.1, 0.9, 0.0, 1e-8, 0.0)
                res[name] = [c1, zero_code, am, float(p[1].item())]
            print("OUT " + json.dumps(res))
            """
        )
    )
    for name, (c1, zero_code, am, p1) in out.items():
        assert am > 0 and c1 == zero_code and p1 == 0.0, (name, c1, zero_code, am, p1)
