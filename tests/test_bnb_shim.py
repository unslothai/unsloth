# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_INIT = os.path.join(REPO, "unsloth", "bnb_shim", "__init__.py")

PRELUDE = f"""
import importlib.machinery, importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {SHIM_INIT!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
"""


def run(
    body,
    mode = "1",
    extra_env = None,
    windows_defaults = False,
):
    """windows_defaults = False: the rules of every other system, on Windows too (its own: test_bnb_shim_windows_int8.py)."""
    env = dict(os.environ)
    env["UNSLOTH_BNB_SHIM"] = mode
    env["UNSLOTH_BNB_SHIM_QUIET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["UNSLOTH_BNB_SHIM_INT8"] = "auto" if windows_defaults else "0"
    env.pop("PYTHONPATH", None)
    # The cross-process probe cache stays off unless a case turns it on (into its own directory).
    env["UNSLOTH_BNB_SHIM_CACHE"] = "0"
    env.update(extra_env or {})
    code = PRELUDE + ("" if windows_defaults else "shim._windows_default = lambda: False\n")
    code += textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 300
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [l for l in proc.stdout.splitlines() if l.startswith("OUT ")]
    assert lines, proc.stdout + proc.stderr
    return json.loads(lines[-1][4:])


def test_forced_install_serves_module_and_metadata():
    out = run(
        """
        assert shim.install() is True
        import importlib.metadata as md
        import bitsandbytes
        mapping = md.packages_distributions()
        print("OUT " + json.dumps({
            "shim": bitsandbytes.__unsloth_shim__,
            "file": bitsandbytes.__file__,
            "version": md.version("bitsandbytes"),
            "dunder": bitsandbytes.__version__,
            "spec": importlib.util.find_spec("bitsandbytes") is not None,
            "mapped": "bitsandbytes" in mapping.get("bitsandbytes", []),
            "finders": [type(f).__name__ for f in sys.meta_path],
            "devices": sorted(bitsandbytes.supported_torch_devices),
        }))
        """
    )
    assert out["shim"] is True
    assert out["file"].startswith(os.path.join(REPO, "unsloth", "bnb_shim", "bitsandbytes"))
    assert out["version"] == out["dunder"] == "0.49.2"
    assert out["spec"] and out["mapped"]
    # Ahead of a real install (forced over it), else after the path finders.
    assert "_ShimFinder" in out["finders"]
    assert "cuda" in out["devices"] and "cpu" in out["devices"]


def test_off_and_working_install_are_left_alone():
    out = run(
        """
        off = shim.install()
        os.environ["UNSLOTH_BNB_SHIM"] = "auto"
        shim._has_gpu = lambda: True
        shim._real_installed = lambda: True
        shim._real_unusable = lambda: False
        auto_working = shim.install()
        finders = [type(f).__name__ for f in sys.meta_path]
        print("OUT " + json.dumps({"off": off, "auto_working": auto_working, "finders": finders}))
        """,
        mode = "0",
    )
    assert out["off"] is False and out["auto_working"] is False
    assert "_ShimFinder" not in out["finders"]


def test_auto_registers_when_missing_or_unusable():
    out = run(
        """
        shim._has_gpu = lambda: True
        shim._real_installed = lambda: False
        missing = shim.install()
        appended = type(sys.meta_path[-1]).__name__
        reason_missing = shim._STATE["reason"]
        sys.meta_path.pop()
        shim._STATE["active"] = False
        shim._real_installed = lambda: True
        shim._real_unusable = lambda: True
        broken = shim.install()
        print("OUT " + json.dumps({
            "missing": missing, "appended": appended, "reason_missing": reason_missing,
            "broken": broken, "first": type(sys.meta_path[0]).__name__, "reason": shim._STATE["reason"],
        }))
        """,
        mode = "auto",
    )
    assert out["missing"] is True and out["appended"] == "_ShimFinder"
    assert "not installed" in out["reason_missing"]
    assert out["broken"] is True and out["first"] == "_ShimFinder"
    assert "native library" in out["reason"]


def test_transformers_and_peft_see_the_stand_in():
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    out = run(
        """
        shim.install()
        from transformers.utils import import_utils
        from peft.import_utils import is_bnb_4bit_available, is_bnb_available
        print("OUT " + json.dumps({
            "tf": bool(import_utils.is_bitsandbytes_available()),
            "peft": bool(is_bnb_available() and is_bnb_4bit_available()),
        }))
        """
    )
    assert out == {"tf": True, "peft": True}


def test_quant_state_packed_layout_matches_bitsandbytes():
    # The packed quant_state JSON and key names are what bnb-4bit checkpoints store.
    out = run(
        """
        shim.install()
        import torch
        from bitsandbytes import functional as F
        torch.manual_seed(0)
        x = torch.randn(4, 64, dtype = torch.bfloat16)
        q, st = F.quantize_4bit(x, blocksize = 64, quant_type = "nf4", compress_statistics = True)
        packed = st.as_dict(packed = True)
        blob = json.loads(bytes(packed["quant_state.bitsandbytes__nf4"].numpy()).decode())
        back = F.QuantState.from_dict({"weight." + k: v for k, v in packed.items()}, device = "cpu")
        print("OUT " + json.dumps({
            "keys": sorted(packed), "blob_keys": list(blob), "blob": blob,
            "q_shape": list(q.shape), "q_dtype": str(q.dtype),
            "roundtrip": bool(back == st), "nested": back.nested,
            "raw_json": bytes(packed["quant_state.bitsandbytes__nf4"].numpy()).decode(),
        }))
        """
    )
    assert out["keys"] == [
        "absmax",
        "nested_absmax",
        "nested_quant_map",
        "quant_map",
        "quant_state.bitsandbytes__nf4",
    ]
    assert out["blob_keys"] == [
        "quant_type",
        "blocksize",
        "dtype",
        "shape",
        "nested_blocksize",
        "nested_dtype",
        "nested_offset",
    ]
    assert out["blob"]["dtype"] == "bfloat16" and out["blob"]["nested_dtype"] == "float32"
    assert out["blob"]["shape"] == [4, 64] and out["blob"]["nested_blocksize"] == 256
    assert out["raw_json"].startswith('{"quant_type": "nf4", "blocksize": 64, "dtype": "bfloat16"')
    assert out["q_shape"] == [128, 1] and out["q_dtype"] == "torch.uint8"
    assert out["roundtrip"] and out["nested"]


def test_quant_state_nested_offset_keeps_its_dtype_under_a_bf16_default():
    out = run(
        """
        shim.install()
        import torch
        from bitsandbytes import functional as F
        torch.manual_seed(0)
        x = torch.randn(8, 256, dtype = torch.bfloat16) * 3 + 0.37
        q, st = F.quantize_4bit(x, blocksize = 64, quant_type = "nf4", compress_statistics = True)
        packed = {"weight." + k: v for k, v in st.as_dict(packed = True).items()}
        torch.set_default_dtype(torch.bfloat16)
        back = F.QuantState.from_dict(packed, device = "cpu")
        torch.set_default_dtype(torch.float32)
        offset = float(st.offset)
        print("OUT " + json.dumps({
            "dtype": str(back.offset.dtype), "exact": float(back.offset) == offset,
            "bf16_rounds": float(torch.tensor(offset, dtype = torch.bfloat16)) != offset,
            "dequant": bool(torch.equal(F.dequantize_4bit(q, st), F.dequantize_4bit(q, back))),
        }))
        """
    )
    assert out["bf16_rounds"], out
    assert out["dtype"] == "torch.float32" and out["exact"] and out["dequant"], out


def test_quantize_codes_nibbles_and_odd_sizes():
    out = run(
        """
        shim.install()
        import torch
        from bitsandbytes import functional as F
        code = F.get_4bit_type("nf4", device = "cpu")
        # Every NF4 level scaled by an absmax of 2 must code to its own index, high nibble first.
        x = (code * 2).repeat(4)
        q, st = F.quantize_4bit(x.view(1, -1), blocksize = 64, quant_type = "nf4", compress_statistics = False)
        nibbles = torch.stack([q.view(-1) >> 4, q.view(-1) & 15], -1).reshape(-1).tolist()
        dq = F.dequantize_4bit(q, st)
        # Odd element count: the padded last nibble codes the zero bitsandbytes pads with (index 7).
        y = torch.ones(65)
        qy, sy = F.quantize_4bit(y, blocksize = 64, quant_type = "nf4")
        # An all zero block: absmax 0, every element codes 0 (NaN through the comparison tree).
        z = torch.zeros(64)
        qz, sz = F.quantize_4bit(z, blocksize = 64, quant_type = "nf4")
        r = torch.randn(3, 333, dtype = torch.float16)
        qr, sr = F.quantize_4bit(r, blocksize = 128, quant_type = "fp4", compress_statistics = True)
        err = (F.dequantize_4bit(qr, sr).float() - r.float()).abs().max().item()
        print("OUT " + json.dumps({
            "nibbles": nibbles[:16], "exact": bool(torch.equal(dq.view(-1), x)),
            "odd_last": int(qy.view(-1)[-1]), "odd_len": qy.numel(),
            "zero": qz.view(-1).tolist()[:4], "zero_absmax": float(sz.absmax[0]),
            "fp4_err": err, "fp4_scale": float(r.abs().max()),
        }))
        """
    )
    assert out["nibbles"] == list(range(16))
    assert out["exact"]
    assert out["odd_len"] == 33 and out["odd_last"] == (15 << 4) | 7
    assert out["zero"] == [0, 0, 0, 0] and out["zero_absmax"] == 0.0
    assert out["fp4_err"] < 0.3 * out["fp4_scale"]


def test_linear4bit_quantizes_on_move_and_saves_bnb_keys():
    out = run(
        """
        shim.install()
        import torch
        import bitsandbytes as bnb
        from bitsandbytes import functional as F
        torch.manual_seed(0)
        dense = torch.nn.Linear(128, 64, bias = True).to(torch.bfloat16)
        layer = bnb.nn.Linear4bit(128, 64, bias = True, compute_dtype = torch.bfloat16,
                                  compress_statistics = True, quant_type = "nf4")
        layer.load_state_dict(dense.state_dict())
        layer = layer.to("cpu")
        w = layer.weight
        module_qs = layer.quant_state is w.quant_state
        x = torch.randn(2, 5, 128, dtype = torch.bfloat16, requires_grad = True)
        y = layer(x)
        W = F.dequantize_4bit(w.data, w.quant_state).to(torch.bfloat16)
        ref = torch.nn.functional.linear(x, W, layer.bias.to(torch.bfloat16))
        y.sum().backward()
        sd = layer.state_dict()
        # PEFT merge / accelerate rebuild a Params4bit from the live attribute dict.
        kwargs = dict(w.__dict__)
        kwargs["bnb_quantized"] = False
        kwargs.pop("data", None)
        rebuilt = bnb.nn.Params4bit(F.dequantize_4bit(w.data, w.quant_state), **kwargs).to("cpu")
        print("OUT " + json.dumps({
            "cls": type(w).__name__, "quantized": w.bnb_quantized, "module_qs": module_qs,
            "match": bool(torch.equal(y, ref)), "grad": x.grad is not None and bool(torch.isfinite(x.grad).all()),
            "keys": sorted(sd), "rebuilt_same": bool(torch.equal(rebuilt.data, w.data)),
            "is_linear": isinstance(layer, torch.nn.Linear),
        }))
        """
    )
    assert out["cls"] == "Params4bit" and out["quantized"] and out["module_qs"]
    assert out["match"] and out["grad"] and out["is_linear"]
    assert out["keys"] == [
        "bias",
        "weight",
        "weight.absmax",
        "weight.nested_absmax",
        "weight.nested_quant_map",
        "weight.quant_map",
        "weight.quant_state.bitsandbytes__nf4",
    ]
    assert out["rebuilt_same"]


def test_optimizers_keep_8bit_state_and_int8_refuses():
    out = run(
        """
        shim.install()
        import contextlib, io, pickle
        import torch
        import bitsandbytes as bnb
        from bitsandbytes.optim.optimizer import Optimizer2State, Optimizer8bit
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(5000))
        small = torch.nn.Parameter(torch.randn(10))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            # transformers' optim="paged_adamw_8bit": AdamW(optim_bits=8, is_paged=True)
            opt = bnb.optim.AdamW([p, small], lr = 0.1, betas = (0.9, 0.999), eps = 1e-8,
                                  weight_decay = 0.0, optim_bits = 8, is_paged = True)
            bnb.optim.AdamW8bit([p], lr = 0.1)
            bnb.optim.SGD8bit([p], lr = 0.1, momentum = 0.9)
        before = p.detach().clone()
        p.grad = torch.ones(5000)
        small.grad = torch.ones(10)
        opt.step()
        st, st_small = opt.state[p], opt.state[small]
        sd = opt.state_dict()
        pickle.loads(pickle.dumps(sd))
        wrapped = sd["state"][0]["__bnb_optimizer_quant_state__"]
        # Param groups given as generators (Trainer builds lists, others may not) keep their params.
        q = torch.nn.Parameter(torch.ones(3))
        grouped = bnb.optim.AdamW8bit(({"params": (t for t in [q]), "lr": 0.1},))
        group_sizes = [len(g["params"]) for g in grouped.param_groups]
        pickle.loads(pickle.dumps(bnb.optim.PagedAdamW8bit))
        h = torch.nn.Parameter(torch.ones(4096, dtype = torch.float16))
        h.grad = torch.full_like(h, 0.5)
        bnb.optim.AdamW8bit([h], lr = 1e-2).step()
        # a bitsandbytes checkpoint resumes, and lands on the same state
        twin = torch.nn.Parameter(before.clone())
        resumed = bnb.optim.AdamW([twin, torch.nn.Parameter(small.detach().clone())], lr = 0.1,
                                  weight_decay = 0.0, optim_bits = 8)
        resumed.load_state_dict(sd)
        rs = resumed.state[twin]
        same = all(torch.equal(rs[k], st[k]) for k in ("state1", "state2", "absmax1", "absmax2"))
        # a GlobalOptimManager override pins one weight to 32-bit state
        e = torch.nn.Parameter(torch.randn(8192))
        mng = bnb.optim.GlobalOptimManager.get_instance()
        mng.override_config(e, "optim_bits", 32)
        o2 = bnb.optim.Adam8bit([e])
        e.grad = torch.ones_like(e)
        o2.step()
        errors = {}
        for label, make in (
            ("amsgrad", lambda: bnb.optim.AdamW8bit([p], amsgrad = True)),
            ("clipping", lambda: bnb.optim.AdamW([p], percentile_clipping = 101)),
            ("clipping_ademamix", lambda: bnb.optim.optimizer.Optimizer2State("ademamix", [p], percentile_clipping = 50)),
            ("lamb", lambda: bnb.optim.LAMB8bit([p], max_unorm = 0.5)),
            ("int8", lambda: bnb.nn.Linear8bitLt(4, 4)),
        ):
            try:
                make()
                errors[label] = "built"
            except (RuntimeError, ValueError) as err:
                errors[label] = str(err)
        bnb.optim.AdamW([p], percentile_clipping = 100, block_wise = True)  # older defaults accepted
        # a transposed (non-contiguous) weight steps with contiguous 8-bit state
        tp = torch.nn.Parameter(torch.randn(64, 64).t())
        tp.grad = torch.randn(64, 64).t()
        o3 = bnb.optim.AdamW8bit([tp])
        o3.step()
        transposed = [str(o3.state[tp]["state1"].dtype), o3.state[tp]["state1"].is_contiguous()]
        # a checkpoint of the previous stand-in (torch AdamW moments) resumes as 32-bit state
        w = torch.nn.Parameter(torch.randn(5000))
        w.grad = torch.randn(5000)
        old = torch.optim.AdamW([w], lr = 1e-3)
        old.step()
        new = bnb.optim.AdamW8bit([w], lr = 1e-3)
        new.load_state_dict(old.state_dict())
        new.step()
        migrated = [str(new.state[w]["state1"].dtype), new.state[w]["step"], "exp_avg" in new.state[w]]
        print("OUT " + json.dumps({
            "bnb_class": isinstance(opt, Optimizer2State) and isinstance(opt, Optimizer8bit),
            "module": type(opt).__module__, "name": type(opt).__name__, "factory_module": bnb.optim.AdamW.__module__,
            # transformers >= 5 treats anything that is not a torch.optim.Optimizer subclass as a factory.
            "optimizer_subclass": all(
                isinstance(c, type) and issubclass(c, torch.optim.Optimizer)
                for c in (bnb.optim.AdamW, bnb.optim.AdamW8bit, bnb.optim.PagedAdamW8bit, bnb.optim.Adam8bit)
            ),
            "kinds": [str(st["state1"].dtype), str(st_small["state1"].dtype), str(o2.state[e]["state1"].dtype)],
            "keys": sorted(k for k in st), "wrapped": sorted(wrapped), "step": sd["state"][0]["step"],
            "absmax_blocks": st["absmax1"].numel(), "paged": opt.is_paged,
            "moved": float((p.detach() - before).abs().max()),
            "printed": printed.getvalue(),
            "fp16_moved": float((h.detach().float() - 1).abs().max()), "resumed_same": same,
            "errors": errors, "group_sizes": group_sizes,
            "transposed": transposed, "migrated": migrated,
            "manager": type(bnb.optim.GlobalOptimManager.get_instance()).__name__,
        }))
        """
    )
    assert (
        out["bnb_class"] and out["module"] == "bitsandbytes.optim.adamw" and out["name"] == "AdamW"
    )
    assert out["factory_module"] == "bitsandbytes.optim.adamw" and out["optimizer_subclass"]
    # >= min_8bit_size elements: 8-bit codes; under it, or overridden to 32 bits: float32 state.
    assert out["kinds"] == ["torch.uint8", "torch.float32", "torch.float32"]
    assert out["keys"] == ["absmax1", "absmax2", "qmap1", "qmap2", "state1", "state2", "step"]
    assert out["wrapped"] == ["absmax1", "absmax2", "qmap1", "qmap2", "state1", "state2"]
    assert out["step"] == 1 and out["absmax_blocks"] == 20 and out["paged"] is True
    # Adam's first step moves every weight by lr (sign of the gradient); no optimizer falls back to torch.
    assert abs(out["moved"] - 0.1) < 1e-3 and out["fp16_moved"] > 0
    assert out["printed"] == ""
    assert out["resumed_same"] and out["group_sizes"] == [1]
    assert (
        "amsgrad" in out["errors"]["amsgrad"] and "percentile_clipping" in out["errors"]["clipping"]
    )
    assert "bitsandbytes" in out["errors"]["clipping_ademamix"]
    assert "load_in_8bit" in out["errors"]["int8"] and "max_unorm" in out["errors"]["lamb"]
    assert out["transposed"] == ["torch.uint8", True]
    assert out["migrated"] == ["torch.float32", 2, False]
    assert out["manager"] == "GlobalOptimManager"


def test_torch_adam_path_matches_float64_oracle():
    # CPU tensors take the plain torch update: float32 rounding away from the float64 oracle.
    out = run(
        """
        shim.install()
        import torch
        import bitsandbytes as bnb
        from bitsandbytes.optim._adam_torch import adam_8bit_blockwise_torch
        torch.manual_seed(0)
        code1 = bnb.functional.create_dynamic_map(signed = True)
        code2 = bnb.functional.create_dynamic_map(signed = False)
        worst = 0.0
        for n in (257, 5000):
            p = torch.randn(n)
            st = [torch.zeros(n, dtype = torch.uint8), torch.zeros(n, dtype = torch.uint8),
                  torch.zeros(-(n // -256)), torch.zeros(-(n // -256))]
            for t in range(1, 6):
                g = torch.randn(n)
                ref = [x.clone() for x in [p] + st]
                adam_8bit_blockwise_torch(p, g, *st[:2], code1, code2, *st[2:], t, 1e-2, 0.9, 0.999, 1e-8, 0.01)
                adam_8bit_blockwise_torch(ref[0], g, ref[1], ref[2], code1, code2, ref[3], ref[4], t, 1e-2,
                                          0.9, 0.999, 1e-8, 0.01, compute_dtype = torch.float64)
                # relative to the weight, or to the step (lr) for weights near zero
                rel = ((p - ref[0]).abs() / ref[0].abs().clamp_min(1e-2)).max().item()
                worst = max(worst, rel)
        print("OUT " + json.dumps({"worst_rel": worst}))
        """
    )
    assert out["worst_rel"] < 1e-5, out


def test_torch_adam_steps_small_weights_together_with_the_same_bits():
    """Without Triton, step() handles many weights in one go; the search for the nearest code is a lookup now."""
    out = run(
        """
        shim.install()
        import io, torch, bitsandbytes as bnb
        from bitsandbytes.optim import _adam_torch as A, optimizer as O

        def search(code, x, signed):  # bitsandbytes' quantize_2D, step by step
            pivot = torch.full(x.shape, 127); high = torch.full_like(pivot, 255); low = torch.zeros_like(pivot)
            lower = torch.full_like(x, -1.0 if signed else 0.0); upper = torch.ones_like(x); val = code[pivot]
            for k in range(7):
                up = x > val
                low = torch.where(up, pivot, low); lower = torch.where(up, val, lower)
                high = torch.where(up, high, pivot); upper = torch.where(up, upper, val)
                pivot = torch.where(up, pivot + (64 >> k), pivot - (64 >> k)); val = code[pivot]
            return torch.where(x > val, torch.where(x > (upper + val) * 0.5, high, pivot),
                               torch.where(x < (lower + val) * 0.5, low, pivot))

        torch.manual_seed(0)
        codes = []
        for signed in (True, False):
            code = bnb.functional.create_dynamic_map(signed = signed)
            middle = (code[1:] + code[:-1]) * 0.5
            x = [middle, code, torch.tensor([float("nan"), 0.0, -0.0, 1.0, -1.0, (code[254] + 1) / 2])]
            for way in (float("inf"), -float("inf")):
                x.append(torch.nextafter(middle, torch.tensor(way)))
            x = torch.cat([*x, torch.rand(100000) * 2 - 1, torch.randn(100000) * 1e-4])
            codes.append(torch.equal(search(code, x, signed), A.quantize_2d_torch(code, x, signed)))

        def train(together, resume = False):
            O._steps_together = (lambda *a: False) if not together else real
            torch.manual_seed(0)
            shapes = [(16, 1024), (1024, 16), (16, 1023), (77, 77), (33,), (1100, 1000)] * 3
            ps = [torch.nn.Parameter(torch.randn(s) * 0.1) for s in shapes]
            make = lambda: bnb.optim.AdamW8bit([dict(params = ps[:9], lr = 1e-2), dict(params = ps[9:])], lr = 1e-3)
            opt = make()
            for i in range(4):
                if resume and i == 2:
                    file = io.BytesIO(); torch.save(opt.state_dict(), file); file.seek(0)
                    opt = make(); opt.load_state_dict(torch.load(file, weights_only = False))
                for j, p in enumerate(ps):
                    p.grad = torch.randn(p.shape) * 10.0 ** -(j % 7) if (i, j) != (1, 2) else None
                opt.step()
            maps = {id(opt.state[p]["qmap1"]) for p in ps if "qmap1" in opt.state[p]}
            state = [opt.state[p][k] for p in ps for k in ("state1", "state2", "absmax1", "absmax2") if k in opt.state[p]]
            return [p.detach() for p in ps] + state, len(maps)

        real, launches, one = O._steps_together, [], A.adam_8bit_blockwise_torch
        A.adam_8bit_blockwise_torch = lambda *a, **k: (launches.append(1), one(*a, **k))[1]
        alone, _ = train(False)
        launches.clear()
        many, maps = train(True)
        count = len(launches)
        again, maps_again = train(True, resume = True)
        same = lambda a, b: len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))

        def shared(together):  # weights over the same memory step one after the other
            O._steps_together = real if together else (lambda *a: False)
            out = []
            for case in range(4):
                memory = torch.linspace(-1, 1, 10000)
                views = [
                    lambda: [torch.nn.Parameter(memory)] * 2,
                    lambda: [torch.nn.Parameter(memory[:6000]), torch.nn.Parameter(memory[4000:])],
                    lambda: [torch.nn.Parameter(memory[:6000]), torch.nn.Parameter(memory[100:200])],  # 32-bit state
                    lambda: [torch.nn.Parameter(memory[:6000]), torch.nn.Parameter(memory.view(100, 100).t())],
                ]
                ps = views[case]()
                opt = bnb.optim.AdamW8bit([dict(params = ps)], lr = 1e-2)
                for _ in range(2):
                    for p in ps:
                        p.grad = torch.linspace(-1, 1, p.numel()).view(p.shape)
                    opt.step()
                out += [memory, *(p.detach() for p in ps)]
            return out
        print("OUT " + json.dumps(dict(codes = codes, many = same(alone, many), again = same(alone, again),
                                       shared = same(shared(False), shared(True)),
                                       maps = [maps, maps_again], count = count)))
        """
    )
    assert out["codes"] == [True, True], out
    assert out["many"] and out["again"] and out["shared"], out
    assert out["maps"] == [1, 1], out
    # 4 steps of 15 weights with 8-bit state
    assert out["count"] <= 4 * 8, out


@pytest.mark.parametrize("case, stand_in", [
    ("missing", True), ("installed", False), ("intel", False), ("mac", True), ("mac_mlx", False), ("off", False),
    ("old_zoo", False), ("no_zoo", False), ("old_zoo_card", True),
])  # fmt: skip
def test_auto_without_gpu_replaces_only_a_missing_package(tmp_path, case, stand_in):
    # Without a card the stand-in waits for an unsloth_zoo that loads 16-bit wherever it fits.
    zoo = tmp_path / "unsloth_zoo" / "cpu"
    zoo.mkdir(parents = True)
    if not case.startswith("old_zoo"):
        (zoo / "without_bitsandbytes.py").write_text("", encoding = "utf-8")
    out = run(
        f"""
        import importlib.metadata as metadata, platform
        os.environ.pop("UNSLOTH_FORCE_GPU_PATH", None)
        case = {case!r}
        real_version, real_spec = metadata.version, importlib.util.find_spec
        metadata.version = lambda name: ("2.12.0+xpu" if case == "intel" else "2.12.0") if name == "torch" else real_version(name)
        def spec(name, *a):
            if name == "bitsandbytes": return object() if case == "installed" else None
            if name == "mlx": return object() if case == "mac_mlx" else None
            if name == "unsloth_zoo":
                found = importlib.machinery.ModuleSpec(name, None, is_package = True)
                found.submodule_search_locations = [{str(tmp_path / "unsloth_zoo")!r}]
                return None if case == "no_zoo" else found
            return real_spec(name, *a)
        importlib.util.find_spec = spec
        shim._has_gpu = lambda: case == "old_zoo_card"
        real = sys.platform
        if case.startswith("mac"):
            sys.platform, platform.machine = "darwin", lambda: "arm64"
        got = shim.install()
        sys.platform = real
        print("OUT " + json.dumps({{"got": got, "finders": [type(f).__name__ for f in sys.meta_path]}}))
        """,
        mode = "0" if case == "off" else "auto",
    )
    assert out["got"] is stand_in and ("_ShimFinder" in out["finders"]) is stand_in


@pytest.mark.parametrize(
    "kind, stand_in", [("leftover", True), ("editable", False), ("broken library", False)]
)
def test_auto_without_gpu_looks_into_the_folder_it_finds(tmp_path, kind, stand_in):
    package = tmp_path / "bitsandbytes"
    (package / "__pycache__").mkdir(parents = True)
    if kind != "leftover":
        failed = "lib = None" if kind == "broken library" else ""
        (package / "__init__.py").write_text(
            f"__version__ = '0.51.0'\n{failed}\n", encoding = "utf-8"
        )
    out = run(
        f"""
        import importlib.machinery as machinery
        find = machinery.PathFinder.find_spec
        def only_here(name, path = None, target = None):
            return find(name, [{str(tmp_path)!r}] if name == "bitsandbytes" and path is None else path, target)
        class Editable:
            find_spec = staticmethod(lambda name, path = None, target = None: only_here(name) if name == "bitsandbytes" else None)
        if {kind!r} == "editable":  # pip's finder for one comes before Python's own
            sys.meta_path.insert(0, Editable)
        machinery.PathFinder.find_spec = only_here
        shim._has_gpu = lambda: False
        shim._mlx_serves = lambda: False
        shim._zoo_loads_16bit_first = lambda: True
        got = shim.install()
        import bitsandbytes
        print("OUT " + json.dumps([got, getattr(bitsandbytes, "__unsloth_shim__", False)]))
        """,
        mode = "auto",
    )
    assert out == [stand_in, stand_in]


def test_auto_with_gpu_needs_no_torch_metadata():
    out = run(
        """
        shim._real_installed = lambda: False
        shim._torch_not_intel = lambda: False
        shim._has_gpu = lambda: True
        print("OUT " + json.dumps(shim.install()))
        """,
        mode = "auto",
    )
    assert out is True


@pytest.mark.parametrize("card", ["timed", "not timed", "older unsloth_zoo", "no vLLM"])
def test_vllm_gate_and_int8_refusal(card):
    out = run(
        f"""
        import importlib.machinery, types
        sys.modules["vllm"] = None
        if {card!r} != "no vLLM":
            sys.modules["vllm"] = types.ModuleType("vllm")
            sys.modules["vllm"].__spec__ = importlib.machinery.ModuleSpec("vllm", None)
        nf4 = types.ModuleType("unsloth_zoo.vllm_nf4")
        if {card!r} != "older unsloth_zoo":
            nf4.serves_without_bitsandbytes = lambda: {card in ("timed", "no vLLM")}
        sys.modules["unsloth_zoo"] = types.ModuleType("unsloth_zoo")
        sys.modules["unsloth_zoo.vllm_nf4"] = nf4
        shim.install()
        g = shim.vllm_blocked
        try:
            shim.refuse_int8(True)
            int8 = "allowed"
        except RuntimeError:
            int8 = "refused"
        print("OUT " + json.dumps({{
            "4bit": g("unsloth/Qwen3-0.6B", True, False, False, False, None),
            "prequantized_name": g("unsloth/Qwen3-0.6B-unsloth-bnb-4bit", False, False, False, False, None),
            "bnb_config": g("org/model", False, False, False, False, {{"load_in_4bit": True}}),
            "8bit": g("unsloth/Qwen3-0.6B", False, True, False, False, None),
            "8bit_config": g("org/model", False, False, False, False, {{"load_in_8bit": True}}),
            "8bit_name": g("org/model-bnb-8bit", True, False, False, False, None),
            "16bit_4bit_name": g("org/model-bnb-4bit", False, False, True, False, None),
            "full_ft_4bit_name": g("org/model-bnb-4bit", False, False, False, True, None),
            "16bit": g("unsloth/Qwen3-0.6B", True, False, True, False, None),
            "full_ft": g("unsloth/Qwen3-0.6B", True, False, False, True, None),
            "int8": int8,
        }}))
        """
    )
    assert out == {
        "4bit": card != "timed",
        "prequantized_name": card != "timed",
        "bnb_config": card != "timed",
        "8bit": True,
        "8bit_config": True,
        "8bit_name": True,
        "16bit_4bit_name": True,
        "full_ft_4bit_name": True,
        "16bit": False,
        "full_ft": False,
        "int8": "refused",
    }


def test_native_library_reads_as_missing():
    # unsloth.bnb_availability must report the stand-in as having no native kernels.
    out = run(
        f"""
        shim.install()
        import bitsandbytes
        spec2 = importlib.util.spec_from_file_location("_bnb_av", {os.path.join(REPO, "unsloth", "bnb_availability.py")!r})
        av = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(av)
        handle = bitsandbytes.functional.lib.cdequantize_blockwise_fp32
        try:
            handle()
            called = "ran"
        except RuntimeError:
            called = "raised"
        print("OUT " + json.dumps({{"ready": av.native_kernels_ready(bitsandbytes, "cuda"), "called": called}}))
        """
    )
    assert out == {"ready": False, "called": "raised"}


def test_unusable_probe_pins_windows_rocm_version_first():
    # A Windows ROCm wheel only loads once BNB_ROCM_VERSION is pinned, so pin before importing.
    out = run(
        f"""
        import types, torch
        calls = []
        fake_fixes = types.ModuleType("unsloth.import_fixes")
        fake_fixes.maybe_set_windows_rocm_bnb_version = lambda: calls.append("pin")
        sys.modules.setdefault("unsloth", types.ModuleType("unsloth"))
        sys.modules["unsloth.import_fixes"] = fake_fixes
        class Probe:
            def find_spec(self, name, path = None, target = None):
                if name == "bitsandbytes":
                    calls.append("import")
                    raise ImportError("probe stop")
                return None
        sys.meta_path.insert(0, Probe())
        torch.cuda.is_available = lambda: True
        unusable = shim._real_unusable()
        print("OUT " + json.dumps({{"calls": calls, "unusable": unusable}}))
        """,
        mode = "auto",
    )
    assert out["calls"][:2] == ["pin", "import"], out


def test_matmul_4bit_bias_grad_matches_dense():
    # Unbatched (1-D) and batched inputs: the bias grad has the bias shape and equals the dense one.
    out = run(
        """
        shim.install()
        import torch
        import bitsandbytes as bnb
        from bitsandbytes import functional as F
        torch.manual_seed(0)
        w = torch.randn(32, 64)
        q, st = F.quantize_4bit(w, blocksize = 64, quant_type = "nf4")
        W = F.dequantize_4bit(q, st)
        res = {}
        for name, shape in (("unbatched", (64,)), ("batched", (2, 3, 64))):
            x = torch.randn(shape, requires_grad = True)
            b = torch.randn(32, requires_grad = True)
            bnb.matmul_4bit(x, q, st, bias = b).pow(2).sum().backward()
            x2 = x.detach().clone().requires_grad_(True)
            b2 = b.detach().clone().requires_grad_(True)
            torch.nn.functional.linear(x2, W, b2).pow(2).sum().backward()
            res[name] = [list(b.grad.shape), bool(torch.allclose(b.grad, b2.grad)),
                         bool(torch.allclose(x.grad, x2.grad))]
        print("OUT " + json.dumps(res))
        """
    )
    assert out["unbatched"] == [[32], True, True], out
    assert out["batched"] == [[32], True, True], out


def test_paged_optimizers_still_offload_their_state():
    # Stand-in "paged" state is device memory: state offload used to skip it as if bitsandbytes paged it.
    offload_path = os.path.join(REPO, "unsloth", "optimizers", "state_offload.py")
    out = run(
        f"""
        assert shim.install() is True
        import torch
        import bitsandbytes as bnb
        spec = importlib.util.spec_from_file_location("_unsloth_state_offload", {offload_path!r})
        offload = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(offload)
        result = {{}}
        for name in ("PagedAdamW8bit", "PagedAdamW32bit", "PagedAdamW", "AdamW8bit"):
            # Meta parameters: off the CPU, so only the paged check decides.
            p = torch.nn.Parameter(torch.empty(64, 64, device = "meta"))
            opt = getattr(bnb.optim, name)([p], lr = 1e-3)
            result[name] = [bool(opt.is_paged), offload.offload_optimizer_state(opt) is not None]
        # Real bitsandbytes paged state (unified memory) is still left alone.
        real = torch.optim.AdamW([torch.nn.Parameter(torch.empty(4, device = "meta"))])
        real.is_paged = True
        result["real_paged"] = offload.offload_optimizer_state(real) is None
        print("OUT " + json.dumps(result))
        """
    )
    assert out["PagedAdamW8bit"] == [True, True]
    assert out["PagedAdamW32bit"] == [True, True]
    assert out["PagedAdamW"] == [True, True]
    assert out["AdamW8bit"] == [False, True]
    assert out["real_paged"] is True


def test_a_weight_that_requires_grad_quantizes_without_a_graph():
    out = run(
        """
        assert shim.install()
        import torch, bitsandbytes.functional as F
        w = torch.nn.Parameter(torch.randn(8, 128))
        got = {}
        for nested in (False, True):
            packed, state = F.quantize_4bit(w, quant_type = "nf4", compress_statistics = nested)
            back = F.dequantize_4bit(packed, state)
            got[str(nested)] = [packed.requires_grad, state.absmax.requires_grad, back.requires_grad,
                                float((back - w).detach().norm() / w.detach().norm()) < 0.15]
        print("OUT " + json.dumps(got))
        """
    )
    assert out == {"False": [False, False, False, True], "True": [False, False, False, True]}


def test_a_kept_cpu_weight_is_handed_over_not_doubled():
    out = run(
        """
        assert shim.install()
        import torch, bitsandbytes as bnb, bitsandbytes.functional as F
        l = bnb.nn.Linear4bit(128, 64, bias = False, compute_dtype = torch.float32, quant_type = "nf4")
        l.weight = bnb.nn.Params4bit(torch.randn(64, 128), requires_grad = False, quant_type = "nf4", module = l).to("cpu")
        take = lambda: F.dequantize_4bit_to_keep(l.weight, l.weight.quant_state, torch.float32)
        want = take()
        got = [len(F._CPU_DENSE)]
        with torch.no_grad():
            l(torch.randn(2, 128))
        (entry,), held = F._CPU_DENSE.values(), F._CPU_DENSE_USE["held"]
        kept = take()
        got += [held > 0, kept is entry[3], torch.equal(kept, want), len(F._CPU_DENSE), F._CPU_DENSE_USE["held"]]
        with torch.no_grad():
            l(torch.randn(2, 128))
            l.weight.data[:32] = l.weight.data[32:64].clone()  # another weight now
        got.append(torch.equal(take(), F._dequantize_4bit_impl(l.weight.data, l.weight.quant_state)))
        got.append(len(F._CPU_DENSE))
        print("OUT " + json.dumps(got))
        """
    )
    assert out == [0, True, True, True, 0, 0, True, 0]


def test_scales_in_rows_decode_like_flat_ones():
    """Tensor parallel hands over a shard whose scales are rows of blocks. The package reads them in memory order."""
    out = run(
        """
        assert shim.install()
        import copy, torch, bitsandbytes.functional as F
        got = []
        for shape in ((64, 128), (128, 128), (64, 4096)):
            W, state = F.quantize_4bit(torch.randn(shape), quant_type = "nf4")
            rows = copy.copy(state)
            rows.absmax = state.absmax.view(shape[0], -1)
            got.append(torch.equal(F.dequantize_4bit(W, rows), F.dequantize_4bit(W, state)))
        print("OUT " + json.dumps(got))
        """
    )
    assert out == [True] * 3


def test_a_cpu_weight_without_room_is_decoded_into_one_buffer():
    out = run(
        """
        assert shim.install()
        import torch, bitsandbytes as bnb, bitsandbytes.functional as F
        from bitsandbytes.autograd import _functions as M
        def layer(seed):
            torch.manual_seed(seed)
            l = bnb.nn.Linear4bit(128, 64, bias = False, compute_dtype = torch.float32, quant_type = "nf4")
            l.weight = bnb.nn.Params4bit(torch.randn(64, 128), requires_grad = False, quant_type = "nf4", module = l).to("cpu")
            return l, F.dequantize_4bit(l.weight.data, l.weight.quant_state)
        (a, wa), (b, wb) = layer(0), layer(1)
        x = torch.randn(3, 128, requires_grad = True)
        y = b(a(x) @ torch.ones(64, 128) / 64)
        y.sum().backward()
        want = torch.autograd.grad(((x @ wa.T) @ torch.ones(64, 128) / 64 @ wb.T).sum(), x)[0]
        got = [torch.allclose(x.grad, want, rtol = 1e-5), len(F._CPU_DENSE)]
        with torch.no_grad():
            one = M._dense_weight(a.weight, a.weight.quant_state, torch.float32)
            got.append(torch.equal(one, wa))
            two = M._dense_weight(b.weight, b.weight.quant_state, torch.float32)
            got += [torch.equal(two, wb), one.data_ptr() == two.data_ptr()]
        # What a graph may hold, and what the caller gets, is its own.
        got.append(M._dense_weight(a.weight, a.weight.quant_state, torch.float32).data_ptr() != two.data_ptr())
        got.append(torch.equal(F.dequantize_4bit(a.weight.data, a.weight.quant_state), wa) and torch.equal(two, wb))
        print("OUT " + json.dumps(got))
        """,
        extra_env = {"UNSLOTH_BNB_SHIM_CPU_CACHE": "0"},
    )
    assert out == [True, 0, True, True, True, True, True]


@pytest.mark.parametrize("nested", [False, True])
def test_a_kept_cpu_weight_is_decoded_again_after_its_scales_change(nested):
    """A checkpoint loads new scales into the same tensors, with the same packed bytes."""
    out = run(
        """
        assert shim.install()
        import os, torch, bitsandbytes as bnb, bitsandbytes.functional as F
        nested = os.environ["NESTED"] == "1"
        l = bnb.nn.Linear4bit(128, 64, bias = False, compute_dtype = torch.float32, quant_type = "nf4", compress_statistics = nested)
        l.weight = bnb.nn.Params4bit(torch.randn(64, 128), requires_grad = False, quant_type = "nf4", compress_statistics = nested, module = l).to("cpu")
        x, state = torch.randn(3, 128), l.weight.quant_state
        before = l(x)
        kept = len(F._CPU_DENSE)
        for scales in ((state.offset, state.state2.absmax) if nested else (state.absmax,)):
            scales.data.mul_(2)
        got = [nested, kept, torch.allclose(l(x), 2 * before, rtol = 1e-5)]
        for scales in ((state.offset, state.state2.absmax) if nested else (state.absmax,)):
            scales.data.mul_(0.5)
        W = F.dequantize_4bit_to_keep(l.weight, state, torch.float32)
        print("OUT " + json.dumps(got + [torch.allclose(x @ W.T, before, rtol = 1e-4, atol = 1e-5)]))
        """,
        extra_env = {"NESTED": "1" if nested else "0"},
    )
    assert out == [nested, 1, True, True]


def test_parts_of_a_cpu_weight_are_kept_after_the_second_decode():
    out = run(
        """
        assert shim.install()
        import gc, torch, bitsandbytes.functional as F
        w = torch.randn(4, 16, 128)
        packed, state = F.quantize_4bit(w, quant_type = "nf4")
        packed = torch.nn.Parameter(packed, requires_grad = False)
        whole = F.dequantize_4bit(packed.data, state)
        def part(e, scales = None):  # a new view and a new QuantState at every call
            absmax = state.absmax[e * 32 : (e + 1) * 32].clone() if scales is None else scales
            one = F.QuantState(absmax = absmax, shape = torch.Size((16, 128)), code = state.code, blocksize = 64,
                               quant_type = "nf4", dtype = state.dtype)
            return F.dequantize_4bit(packed.data.reshape(-1)[e * 1024 : (e + 1) * 1024].unsqueeze(-1), one)
        got = {}
        got["first"] = torch.equal(part(1), whole[1]) and len(F._CPU_DENSE)
        got["second"] = torch.equal(part(1), whole[1]) and len(F._CPU_DENSE)
        kept = part(1)
        kept.zero_()  # the caller's own copy
        for write in (lambda x: x.view(-1)[3:9].fill_(9), lambda x: x.addmm_(torch.ones(16, 2), torch.ones(2, 128)),
                      lambda x: x.data.add_(1), lambda x: x.numpy().fill(5), lambda x: torch.from_dlpack(x).fill_(8),
                      lambda x: x.untyped_storage().fill_(3), lambda x: torch.add(x.clone(), 1, out = x)):
            write(part(1))
        got["third"] = torch.equal(part(1), whole[1]) and len(F._CPU_DENSE)
        got["scales"] = torch.equal(part(1, 2 * state.absmax[32:64]), 2 * whole[1])
        with torch.no_grad():
            packed.data[1024:2048] = packed.data[:1024].clone()  # new bytes at the same place
        got["bytes"] = torch.equal(part(1, state.absmax[:32].clone()), whole[0])
        for _ in range(3):
            part(2), part(3)
        with torch.no_grad():
            packed.data[2048:3072] = packed.data[3072:4096].clone()  # behind the version counter, with the same scales
        changed = state.absmax[64:96].clone()
        fresh, one = packed.data.reshape(-1)[2048:3072].clone().unsqueeze(-1), F.QuantState(
            absmax = changed, shape = torch.Size((16, 128)), code = state.code, blocksize = 64, quant_type = "nf4",
            dtype = state.dtype)
        got["hidden change"] = torch.equal(part(2), F.dequantize_4bit(fresh, one))
        # Another program takes the RAM: what is kept goes, the results stay.
        held, F._CPU_DENSE_CHECK_SECONDS = F._CPU_DENSE_USE["held"], 0
        F._free_ram = lambda: 0
        before = part(3)
        got["short"] = [held > 0, F._CPU_DENSE_USE["held"] <= held // 4, torch.equal(before, part(3))]
        F._free_ram = lambda: 1 << 30
        for _ in range(3):
            part(3)
        got["again"] = F._CPU_DENSE_USE["held"] > 0
        del packed, kept
        gc.collect()
        got["left"] = len(F._CPU_DENSE) + F._CPU_DENSE_USE["held"]
        print("OUT " + json.dumps(got))
        """
    )
    assert out == {
        "first": 0,
        "second": 1,
        "third": 1,
        "scales": True,
        "bytes": True,
        "hidden change": True,
        "short": [True, True, True],
        "again": True,
        "left": 0,
    }


@pytest.mark.parametrize("route", ["checkpoint", "one step", "one step with room", "8 bits"])
def test_torch_compile_does_not_keep_the_decoded_weights(route):
    """ "one step" is the GPU route, run here without a kernel."""
    out = run(
        """
        assert shim.install()
        import os, torch, bitsandbytes as bnb
        from bitsandbytes.autograd import _functions as M
        ran, decode = [], M.F._dequantize_4bit_impl
        route = os.environ["ROUTE"]
        if route.startswith("one"):
            M._room_to_keep = lambda W: route.endswith("room")
            M._one_step = lambda A, quant_state: torch.compiler.is_compiling()
            M.F._dequantize_4bit_impl = lambda *a: (ran.append(1), decode(*a))[1]
        layers = []
        for _ in range(3):
            w = torch.randn(256, 192) * 0.02
            if route == "8 bits":
                l = bnb.nn.Linear8bitLt(192, 256, bias = True, has_fp16_weights = False)
                l.weight = bnb.nn.Int8Params(w, requires_grad = False).to("cpu")
            else:
                l = bnb.nn.Linear4bit(192, 256, bias = True, compute_dtype = torch.float32, quant_type = "nf4")
                l.weight = bnb.nn.Params4bit(w, requires_grad = False, quant_type = "nf4", module = l).to("cpu")
            layers.append(torch.nn.Sequential(torch.nn.Linear(100, 192), l, torch.nn.Linear(256, 100)))
        model = torch.nn.Sequential(*layers)
        x = torch.randn(4, 100)
        want = model(x).sum()
        want.backward()
        grad = model[0][0].weight.grad.clone()
        model.zero_grad()
        ran.clear()
        traced, saved = torch.compile(model, backend = "aot_eager_decomp_partition"), []
        keep = lambda t: (saved.append((t.is_floating_point(), t.untyped_storage().nbytes())), t)[1]
        with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
            y = traced(x).sum()
        forward = len(ran)
        y.backward()
        got = [
            len(saved) > 0,
            sum(1 for floating, size in saved if floating and size == 256 * 192 * 4),
            torch.allclose(y, want, rtol = 1e-5),
            torch.allclose(model[0][0].weight.grad, grad, rtol = 1e-4, atol = 1e-6),
            [forward, len(ran) - forward],
        ]
        print("OUT " + json.dumps(got))
        """,
        extra_env = {"ROUTE": route, "UNSLOTH_BNB_SHIM_INT8": "1"},
    )
    decoded = {
        "checkpoint": [0, 0],
        "one step": [3, 3],
        "one step with room": [3, 0],
        "8 bits": [0, 0],
    }[route]
    assert out == [True, 0, True, True, decoded]


def test_a_compiled_gpu_model_keeps_its_decoded_weights_unless_the_gpu_gets_full():
    """GB: the card, free after the load, the packed 4-bit layers. The first is a 7B model on a 32 GB card."""
    cases = {
        (32, 28, 3.5): "keep",
        (24, 20, 3.5): "keep",
        (8, 5.7, 1.0): "keep",
        (100, 55, 10): "keep",
        (100, 54, 10): "twice",
        (16, 12, 3.5): "twice",
    }
    out = run(
        """
        assert shim.install()
        import os, torch
        from bitsandbytes.autograd import _functions as M
        class Layer:
            is_cuda, device = True, torch.device("cuda", 0)
            def __init__(self, gb): self.weight, self.bytes = self, int(gb * 2**30)
            numel, element_size = lambda self: self.bytes, lambda self: 1
        class Other(Layer): device = torch.device("cuda", 1)
        now = {}
        torch.cuda.mem_get_info = lambda index: (int((now["free"] - 2) * 2**30), int(now["total"] * 2**30))
        torch.cuda.memory_reserved, torch.cuda.memory_allocated = lambda index: 5 * 2**30, lambda index: 3 * 2**30
        got = []
        for now["total"], now["free"], packed in json.loads(os.environ["CASES"]):
            M._FITS.clear()
            layers = [Layer(packed / 2), Layer(packed / 2), Other(50)]
            M.LAYERS.clear(); M.LAYERS.update(layers)
            got.append(M._compiled_route(0))
            now["free"] = 0  # a later trace: part of the weights are decoded by now
            got[-1] = [got[-1], M._compiled_route(0)]
        class Kernel:
            most_rows = staticmethod(lambda index: 512)
        torch.version.hip, M._radeon_kernels = "7.2", lambda: Kernel
        got.append(M._compiled_route(0))
        print("OUT " + json.dumps(got))
        """,
        extra_env = {"CASES": json.dumps(list(cases))},
    )
    assert out == [[way, way] for way in cases.values()] + ["one step"]


def test_a_big_batch_is_left_to_torch_compile_while_the_gpu_has_room():
    """The own step saves memory: with few rows by its kernel, with many only where the weights cannot stay."""
    out = run(
        """
        assert shim.install()
        import math, torch
        from types import SimpleNamespace as N
        from bitsandbytes.autograd import _functions as M
        torch.compiler.is_compiling = lambda: True
        M._compiled_route = lambda index: "one step"
        state = N(quant_type = "nf4", code = 1, nested = False)
        got = []
        for fits in (True, False):
            M._fits = lambda index: fits
            for shape in ((1, 256, 64), (2, 128, 64), (257, 64), (2, 129, 64)):
                A = N(device = torch.device("cuda", 0), dtype = torch.bfloat16, shape = shape, numel = lambda: math.prod(shape))
                got.append(M._one_step(A, state))
        print("OUT " + json.dumps(got))
        """
    )
    assert out == [True, True, False, False] + [True] * 4


def test_the_layers_of_a_model_are_counted_while_it_lives():
    out = run(
        """
        assert shim.install()
        import gc, bitsandbytes as bnb
        from bitsandbytes.autograd import _functions as M
        layers = [bnb.nn.Linear4bit(64, 64), bnb.nn.LinearNF4(64, 64)]
        got = [len(M.LAYERS)]
        del layers; gc.collect()
        print("OUT " + json.dumps(got + [len(M.LAYERS)]))
        """
    )
    assert out == [2, 0]


@pytest.mark.parametrize("route", ["room", "no room", "kernel"])
def test_the_compiled_4bit_step_returns_the_layout_it_announces(route):
    """torch.compile refuses a tensor of another shape or stride at run time."""
    out = run(
        """
        assert shim.install()
        import os, torch, bitsandbytes.functional as F
        from bitsandbytes.autograd import _functions as M
        w, x = torch.randn(64, 128), torch.randn(2, 3, 128)
        packed, state = F.quantize_4bit(w, quant_type = "nf4", compress_statistics = True)
        W = F.dequantize_4bit(packed, state)
        M._room_to_keep = lambda W: os.environ["ROUTE"] == "room"
        class Kernel:
            applies = staticmethod(lambda A, state: True)
            nf4_linear = staticmethod(lambda A, B, state, bias: A @ W.T)
        M._radeon_kernels = lambda: Kernel if os.environ["ROUTE"] == "kernel" else None
        tensors, sizes = M._operands(state)
        out, kept = M._nf4_matmul(x, packed, *tensors, None, *sizes)
        fake = M._nf4_matmul_fake(x, packed, *tensors, None, *sizes)
        G = torch.randn_like(out)
        back = M._nf4_matmul_backward(G, kept, packed, *tensors, *sizes)
        print("OUT " + json.dumps([
            [(a.shape, a.stride()) == (b.shape, b.stride()) for a, b in zip((out, kept), fake)],
            kept.untyped_storage().nbytes(), torch.allclose(out, x @ W.T, atol = 1e-5), torch.allclose(back, G @ W, atol = 1e-5)]))
        """,
        extra_env = {"ROUTE": route},
    )
    assert out == [[True, True], 64 * 128 * 4 if route == "room" else 0, True, True]


def test_decoded_weights_stay_until_the_gpu_gets_full():
    out = run(
        """
        assert shim.install()
        import torch
        from bitsandbytes.autograd import _functions as M
        W, clock, free, asked = torch.zeros(5, 2, dtype = torch.float16), [100.0], [40], []  # 20 bytes
        M.time = type("T", (), {"monotonic": staticmethod(lambda: clock[0])})
        torch.cuda.mem_get_info = lambda device: (asked.append(1), (free[0], 100))[1]
        torch.cuda.memory_reserved, torch.cuda.memory_allocated = lambda device: 30, lambda device: 10
        got = [M._room_to_keep(W) for _ in range(4)]  # 60 of 100 free: 45 above the 15 that stay free, two weights
        clock[0], free[0] = 101.0, 14
        got.append(M._room_to_keep(W))
        clock[0], free[0] = 102.0, 15
        got.append(M._room_to_keep(W))
        print("OUT " + json.dumps([got, len(asked)]))
        """
    )
    assert out == [[True, True, False, False, False, True], 3]


@pytest.mark.parametrize(
    "dtype, autocast", [("bfloat16", 1), ("bfloat16", 0), ("float32", 1), ("float16", 1)]
)
def test_a_compiled_chain_takes_the_kernel_unless_autocast_has_another_dtype(dtype, autocast):
    """In every layer, forward and backward. The kernel computes in the input's dtype, F.linear in autocast's."""
    out = run(
        """
        assert shim.install()
        import inspect, os, torch, bitsandbytes as bnb
        from bitsandbytes.autograd import _functions as M
        dtype = getattr(torch, os.environ["DTYPE"])
        exec(inspect.getsource(M._one_step).replace('"cuda"', '"cpu"'), M.__dict__)
        M._compiled_route = lambda index: "one step"
        M._decode_twice = lambda A: False
        layers = []
        for _ in range(3):
            l = bnb.nn.Linear4bit(128, 128, bias = True, compute_dtype = dtype, quant_type = "nf4")
            w = torch.randn(128, 128) * 0.1
            l.weight = bnb.nn.Params4bit(w, requires_grad = False, quant_type = "nf4", module = l).to("cpu")
            l.bias = None
            layers.append(l)
        class Kernel:
            calls = 0
            applies = staticmethod(lambda A, state: True)
            def nf4_linear(A, B, state, bias):
                Kernel.calls += 1
                return A @ M.F._dequantize_4bit_impl(B.reshape(-1, 1), state).T
        M._radeon_kernels = lambda: Kernel
        model, graphs = torch.nn.Sequential(*layers), []
        x = torch.randn(4, 128, dtype = dtype, requires_grad = True)
        from functorch.compile import make_boxed_func
        from torch._dynamo.backends.common import aot_autograd
        keep = lambda graph, _: (graphs.append(str(graph.graph)), make_boxed_func(graph))[1]
        backend = aot_autograd(fw_compiler = keep, bw_compiler = keep)
        traced = torch.compile(model, backend = backend, fullgraph = True)
        grads = []
        with torch.autocast("cpu", dtype = torch.bfloat16, enabled = os.environ["AUTOCAST"] == "1"):
            for step in (model, traced):
                (grad,) = torch.autograd.grad(step(x).float().sum(), x)
                grads.append(grad.float())
        text = "".join(graphs)
        print("OUT " + json.dumps([
            Kernel.calls, text.count("shim.nf4_matmul.default"), text.count("shim.nf4_matmul_backward.default"),
            torch.allclose(*grads, rtol = 0.05, atol = 0.05)]))
        """,
        extra_env = {"DTYPE": dtype, "AUTOCAST": str(autocast)},
    )
    assert out == ([3, 3, 3, True] if dtype == "bfloat16" else [0, 0, 0, True])


def test_params4bit_to_preserves_packed_dtype_and_moves_quant_state():
    out = run(
        """
        assert shim.install()
        import torch, bitsandbytes as bnb
        res = {}
        for nested in (False, True):
            layer = bnb.nn.Linear4bit(
                128,
                64,
                bias = False,
                compute_dtype = torch.bfloat16,
                quant_type = "nf4",
                compress_statistics = nested,
            )
            layer.weight = bnb.nn.Params4bit(
                torch.randn(64, 128),
                requires_grad = False,
                quant_type = "nf4",
                compress_statistics = nested,
                module = layer,
            ).to("cpu")
            casted = layer.weight.to(dtype = torch.float16)
            moved = layer.weight.to("meta")
            qs = moved.quant_state
            res[str(nested)] = {
                "cast_dtype": str(casted.dtype),
                "weight_dev": moved.device.type,
                "absmax_dev": qs.absmax.device.type,
                "code_dev": qs.code.device.type,
                "offset_dev": qs.offset.device.type if nested else "meta",
                "state2_absmax_dev": qs.state2.absmax.device.type if nested else "meta",
                "state2_code_dev": qs.state2.code.device.type if nested else "meta",
            }
        print("OUT " + json.dumps(res))
        """
    )
    for nested, r in out.items():
        assert r == {
            "cast_dtype": "torch.uint8",
            "weight_dev": "meta",
            "absmax_dev": "meta",
            "code_dev": "meta",
            "offset_dev": "meta",
            "state2_absmax_dev": "meta",
            "state2_code_dev": "meta",
        }, (nested, r)


def test_empty_matmul_honors_out_and_casts_bias():
    out = run(
        """
        assert shim.install()
        import torch, bitsandbytes as bnb
        w4 = bnb.nn.Params4bit(torch.randn(64, 128), requires_grad = False, quant_type = "nf4").to("cpu")
        w8 = torch.zeros(64, 128, dtype = torch.int8)
        A = torch.empty(0, 128, dtype = torch.bfloat16)
        bias = torch.randn(64, dtype = torch.float32)
        out4 = torch.empty(0, 64, dtype = torch.bfloat16)
        out8 = torch.empty(0, 64, dtype = torch.bfloat16)
        r4 = bnb.matmul_4bit(A, w4.data, w4.quant_state, out = out4, bias = bias)
        r4_no_out = bnb.matmul_4bit(A, w4.data, w4.quant_state, bias = bias)
        r8 = bnb.matmul(A, w8, out = out8, bias = bias)
        r8_no_out = bnb.matmul(A, w8, bias = bias)
        print("OUT " + json.dumps({
            "r4_is_out": r4 is out4,
            "r4_meta": [list(r4.shape), str(r4.dtype)],
            "r4_no_out": [list(r4_no_out.shape), str(r4_no_out.dtype)],
            "r8_is_out": r8 is out8,
            "r8_meta": [list(r8.shape), str(r8.dtype)],
            "r8_no_out": [list(r8_no_out.shape), str(r8_no_out.dtype)],
        }))
        """
    )
    assert out == {
        "r4_is_out": True,
        "r4_meta": [[0, 64], "torch.bfloat16"],
        "r4_no_out": [[0, 64], "torch.bfloat16"],
        "r8_is_out": True,
        "r8_meta": [[0, 64], "torch.bfloat16"],
        "r8_no_out": [[0, 64], "torch.bfloat16"],
    }
