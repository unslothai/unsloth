# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The bitsandbytes stand-in's Lion and AdEMAMix on CPU (the torch path): bitsandbytes' classes,
defaults and state layout, checkpoints, the update rule against a float64 oracle and the textbook
formulas, the t_alpha / t_beta3 schedules, and LAMB / LARS still refusing. Fresh interpreters that
load the installer by path (no `import unsloth`)."""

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
            ("lamb", lambda: O.LAMB8bit([p])),
            ("lars", lambda: O.LARS([p], lr = 0.1)),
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
    assert all("bitsandbytes" in errors[k] for k in ("lamb", "lars", "momentum", "lamb2")), errors
    assert "max_unorm" in errors["unorm"]
    assert "exp_avg" in out["adam_kept"] and "state1" not in out["adam_kept"]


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
    # float32 rounding against float64, relative to the weight (or the step): AdEMAMix's
    # m1 / c1 + alpha * m2 can cancel on random states, which leaves fewer correct digits
    assert out["lion8"] < 1e-5 and out["ad8"] < 1e-4, out
    assert out["lion8_flips"] <= 2, out
    # 20 steps from the same start: within float32 rounding of the textbook rules
    assert out["lion32"] < 1e-3 and out["ad32"] < 1e-3, out
    assert out["scheduled_same"], out
