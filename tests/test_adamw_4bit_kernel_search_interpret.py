# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU, Triton interpreter: the 4-bit AdamW step (unsloth/kernels/adamw_4bit.py) writes the same bits with its
fast paths (one column modulo per block, 4-step binary search for the v and m codes, several row tiles per column
max program, 4 blocks per step program, no subnormal sqrt rescale) as with the reference paths (per element modulo,
15 comparisons per code, one row tile, 8 blocks, the rescale), over steps with zero, outlier, tiny, huge and nan gradients and every
weight dtype; and one multi-tensor launch over float32-state weights writes the per-weight kernel's bits.
TRITON_INTERPRET must be set before triton imports, so the check runs in a subprocess."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(
    """
    import sys, types, torch
    root = sys.argv[1]
    # bare packages: the kernel and optimizer modules without unsloth's (GPU probing) package imports
    for name in ("", ".kernels", ".optimizers"):
        path = root + "/unsloth" + name.replace(".", "/")
        name = "u4root" + name
        pkg = types.ModuleType(name)
        pkg.__path__ = [path]
        sys.modules[name] = pkg
    import importlib
    K = importlib.import_module("u4root.kernels.adamw_4bit")
    O = importlib.import_module("u4root.optimizers.adamw_4bit")

    def tables(params, states, it):
        T = len(params)
        cols = [st["v_col"].numel() if "v_col" in st else 0 for st in states]
        ptrs = torch.tensor(
            [[p.data_ptr() for p in params], [0] * T]
            + [[st[k].data_ptr() for st in states] for k in ("m_codes", "m_scale", "v_codes", "v_scale")]
            + [[st["v_col"].data_ptr() if "v_col" in st else st["v_scale"].data_ptr() for st in states]],
            dtype = torch.int64,
        )
        offs = [sum(cols[:i]) for i in range(T)]
        rows = [p.numel() // c if c else 0 for p, c in zip(params, cols)]
        return dict(
            ptrs = ptrs, cols = torch.tensor(cols), offs = torch.tensor(offs), rows = torch.tensor(rows),
            nblocks = torch.tensor([p.numel() // K.BLOCK for p in params]),
            scr = torch.zeros(max(1, sum(cols)), dtype = torch.float32),
            main = K._chunk_table([-(p.numel() // K.BLOCK // -(4 if it > 1 else 8)) for p in params], "cpu"),
            tile = K._chunk_table([-(r // -(K._RG * K._CM_ITER)) * (c // K.BLOCK) for r, c in zip(rows, cols)], "cpu"),
            col = K._chunk_table([-(c // -K._CB) for c in cols], "cpu"),
        )

    def step(params, grads, states, tb, table, t, fast):
        tb["ptrs"][1] = torch.tensor([g.data_ptr() for g in grads])
        T, dtype = len(params), K._TL_DTYPE[params[0].dtype]
        b1, b2, eps, lr, wd = 0.9, 0.999, 1e-8, 1e-3, 0.01
        ss, isb, wf = lr / (1 - b1**t), (1 - b2**t) ** -0.5, 1 - lr * wd
        n, bt, bj = tb["tile"]
        K._colmax_kernel[(n,)](tb["ptrs"], tb["cols"], tb["offs"], tb["rows"], bt, bj, tb["scr"], table, T,
                               b2, 1 - b2, DTYPE = dtype, RG = K._RG if fast else K._RG * K._CM_ITER,
                               ITER = K._CM_ITER if fast else 1, FASTCOL = fast,
                               SUBNORMAL_FIX = not fast)
        n, bt, bj = tb["main"]
        K._adamw4bit_kernel[(n,)](
            tb["ptrs"], tb["nblocks"], tb["cols"], tb["offs"], torch.zeros(T, dtype = torch.int32),
            torch.arange(T, dtype = torch.int32), bt, bj, tb["scr"], table, T, b1, b2, 1 - b1, 1 - b2, eps, isb,
            ss, ss, ss, ss, wf, wf, wf, wf, 1234 + t, DTYPE = dtype, NB = 4 if fast else 8, FASTCOL = fast, BSEARCH = fast,
            SUBNORMAL_FIX = not fast,
        )
        n, bt, bj = tb["col"]
        K._colcopy_kernel[(n,)](tb["ptrs"], tb["cols"], tb["offs"], bt, bj, tb["scr"], T, CB = K._CB)

    shapes = [(8, 256), (200, 128), (2, 2, 128), (3, 640), (2, 192), (1024,)]
    table = O._table()
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        runs = []
        for fast in (False, True):
            gen = torch.Generator().manual_seed(0)
            params = [(torch.randn(s, generator = gen) * 0.02).to(dtype) for s in shapes]
            opt = O.AdamW4bit([torch.nn.Parameter(p) for p in params], min_4bit_numel = 128)
            states = []
            for p in opt.param_groups[0]["params"]:
                st = {}
                opt._init_state(p, st, opt.param_groups[0])
                states.append(st)
            params = [p.data for p in opt.param_groups[0]["params"]]
            assert sum("v_col" in st for st in states) == 4 and all("m_codes" in st for st in states)
            tb = tables(params, states, 3 if fast else 1)
            for t in range(1, 6):
                grads = []
                for s in shapes:
                    g = torch.randn(s, generator = gen) * 10.0 ** float(torch.randint(-12, 2, (1,), generator = gen))
                    f = g.view(-1)
                    if t == 1:
                        f[: f.numel() // 3] = 0
                    elif t == 2:
                        f[::37] *= 1e6
                    elif t == 3:
                        f[: f.numel() // 2] *= 1e-30
                        f[f.numel() // 2 :] = torch.randn(f.numel() - f.numel() // 2, generator = gen) * 1e-20
                    elif t == 4 and g.dim() > 1:
                        g[..., 5] *= 1e4
                    elif t == 5 and g.dim() == 2 and g.shape[0] > K._RG:
                        g[: K._RG, 5] = float("nan")  # nan in one row tile of a column, finite in the next
                    grads.append(g.to(dtype))
                step(params, grads, states, tb, table, t, fast)
            runs.append((params, states))
        (p0, s0), (p1, s1) = runs
        for a, b in zip(p0, p1):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), dtype
        for x, y in zip(s0, s1):
            for k in x:
                if k == "step":
                    continue
                assert torch.equal(x[k].view(torch.uint8), y[k].view(torch.uint8)), (dtype, k)
        assert any(int(st["v_codes"].max()) > 0 for st in s1) and any(int(st["m_codes"].max()) > 0 for st in s1)
    # float32-state weights: one multi-tensor launch writes the per-weight kernel's bits
    sizes = (3, 1025, 2048, 70)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        gen = torch.Generator().manual_seed(1)
        make = lambda n, s, d = dtype: (torch.randn(n, generator = gen) * s).to(d)
        one = [[make(n, 0.05), make(n, 1e-3), make(n, 1e-3, torch.float32), make(n, 1e-6, torch.float32).abs()] for n in sizes]
        one[1][1][:300] = 0
        one[2][1][::7] = 1e-20 if dtype is not torch.float16 else 0
        many = [[x.clone() for x in w] for w in one]
        start = [w[0].clone() for w in one]
        slots, seeds = [0, 1, 0, 1], [5 + 2 * i for i in range(len(sizes))]
        b1, b2, eps, isb = 0.9, 0.999, 1e-8, 3.1
        ss, wf = (1e-3, 5e-4), (1 - 1e-5, 1 - 5e-5)
        for (p, g, m, v), k, seed in zip(one, slots, seeds):
            K._adamw32_sr_kernel[(-(p.numel() // -K._E32),)](
                p, g, m, v, p.numel(), b1, b2, 1 - b1, 1 - b2, eps, wf[k], ss[k], isb, seed, 0,
                IS_BF16 = dtype is torch.bfloat16, E = K._E32,
            )
        ptrs = torch.tensor([[w[i].data_ptr() for w in many] for i in range(4)], dtype = torch.int64)
        n, bt, bj = K._chunk_table([-(w[0].numel() // -K._E32) for w in many], "cpu")
        K._adamw32_sr_multi_kernel[(n,)](
            ptrs, torch.tensor(sizes), torch.tensor(slots, dtype = torch.int32), torch.tensor(seeds), bt, bj,
            len(sizes), b1, b2, 1 - b1, 1 - b2, eps, isb, ss[0], ss[1], 0.0, 0.0, wf[0], wf[1], 1.0, 1.0,
            DTYPE = K._TL_DTYPE[dtype], E = K._E32, SUBNORMAL_FIX = False,
        )
        for w0, w1 in zip(one, many):
            for a, b in zip(w0, w1):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), dtype
        assert all(not torch.equal(w[0], p0) for w, p0 in zip(many, start))  # every weight moved
    print("ADAMW4BIT_SEARCH_BITWISE_OK")
    """
)


def test_fast_paths_and_multi_tensor_write_the_reference_bits_interpreted(tmp_path):
    script = tmp_path / "check.py"
    script.write_text(SCRIPT, encoding = "utf-8")
    env = dict(os.environ, TRITON_INTERPRET = "1")
    out = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "ADAMW4BIT_SEARCH_BITWISE_OK" in out.stdout
