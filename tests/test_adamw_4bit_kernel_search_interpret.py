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

PRELUDE = textwrap.dedent(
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
    import numpy as np
    import triton.runtime.interpreter as interp
    K = importlib.import_module("u4root.kernels.adamw_4bit")
    O = importlib.import_module("u4root.optimizers.adamw_4bit")
    import triton, triton.language as tl

    # On a GPU tl.max and tl.maximum both ignore a nan operand (max.f32), so one 32-row column-max tile equals two
    # 16-row tiles combined with tl.maximum. The Triton 3.6 and 3.7 interpreters reduce tl.max nan-ignoring but run
    # tl.maximum (maxnum) as nan-propagating np.maximum; where the interpreter's tl.max ignores nan, give
    # tl.maximum / tl.minimum the same semantics (np.fmax / np.fmin), else both propagate and agree already.
    @triton.jit
    def _max_probe(X, Y):
        tl.store(Y, tl.max(tl.load(X + tl.arange(0, 2)), axis = 0))

    _probe = torch.zeros(1)
    _max_probe[(1,)](torch.tensor([float("nan"), 1.0]), _probe)
    if not bool(_probe.isnan().any()):
        _ib = type(interp.interpreter_builder)
        _ib.create_maxnumf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.fmax)
        _ib.create_minnumf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.fmin)
    # `mask & (cols > 0)` splats a scalar comparison into the block mask; the interpreter builds that block as int64,
    # which Triton 3.9's interpreter load rejects (the compiled kernel types it int1). See tests/_shared.
    sys.path.insert(0, root + "/tests/_shared")
    from triton_interpret_splat import fix_scalar_splat_dtype
    fix_scalar_splat_dtype()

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

    def step(params, grads, states, tb, table, t, fast, fix = None, b1 = 0.9, b2 = 0.999, eps = 1e-8):
        fix = (not fast) if fix is None else fix
        tb["ptrs"][1] = torch.tensor([g.data_ptr() for g in grads])
        T, dtype = len(params), K._TL_DTYPE[params[0].dtype]
        lr, wd = 1e-3, 0.01
        ss, isb, wf = lr / (1 - b1**t), (1 - b2**t) ** -0.5, 1 - lr * wd
        n, bt, bj = tb["tile"]
        K._colmax_kernel[(n,)](tb["ptrs"], tb["cols"], tb["offs"], tb["rows"], bt, bj, tb["scr"], table, T,
                               b2, 1 - b2, DTYPE = dtype, RG = K._RG if fast else K._RG * K._CM_ITER,
                               ITER = K._CM_ITER if fast else 1, FASTCOL = fast,
                               SUBNORMAL_FIX = fix)
        n, bt, bj = tb["main"]
        K._adamw4bit_kernel[(n,)](
            tb["ptrs"], tb["nblocks"], tb["cols"], tb["offs"], torch.zeros(T, dtype = torch.int32),
            torch.arange(T, dtype = torch.int32), bt, bj, tb["scr"], table, T, b1, b2, 1 - b1, 1 - b2, eps, isb,
            ss, ss, ss, ss, wf, wf, wf, wf, 1234 + t, DTYPE = dtype, NB = 4 if fast else 8, FASTCOL = fast, BSEARCH = fast,
            SUBNORMAL_FIX = fix,
        )
        n, bt, bj = tb["col"]
        K._colcopy_kernel[(n,)](tb["ptrs"], tb["cols"], tb["offs"], bt, bj, tb["scr"], T, CB = K._CB)

    """
)

SCRIPT = PRELUDE + textwrap.dedent(
    """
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


SUBNORMAL = PRELUDE + textwrap.dedent(
    """
    import triton
    for version, flushes in (("3.2.0", True), ("3.5.1", True), ("3.6.0", False), ("3.10.0", False), ("4.0.0", False)):
        real, triton.__version__ = triton.__version__, version
        try:
            assert K._triton_flushes_sqrt() == flushes, version
        finally:
            triton.__version__ = real

    # CUDA Triton < 3.6 lowers sqrt_rn to sqrt.rn.ftz.f32: a float32 subnormal input gives 0.
    ftz = interp.interpreter_builder.create_precise_sqrt
    def flushed(x):
        out = ftz(x)
        if x.data.dtype == np.float32:
            sub = (x.data > 0) & (x.data < np.float32(1.1754943508222875e-38))
            return interp.TensorHandle(np.where(sub, np.float32(0.0), out.data), out.dtype.scalar)
        return out
    interp.interpreter_builder.create_precise_sqrt = flushed

    table = O._table()
    for dtype in (torch.bfloat16, torch.float32):
        scales = {}
        for fix in (False, True):
            gen = torch.Generator().manual_seed(0)
            shapes = [(8, 256), (1024,)]
            opt = O.AdamW4bit([torch.nn.Parameter(torch.zeros(s, dtype = dtype)) for s in shapes], min_4bit_numel = 128)
            states = []
            for p in opt.param_groups[0]["params"]:
                st = {}
                opt._init_state(p, st, opt.param_groups[0])
                states.append(st)
            params = [p.data for p in opt.param_groups[0]["params"]]
            # ~1e-20 gradients: v = (1 - b2) g**2 is a float32 subnormal on the first step
            grads = [(torch.rand(s, generator = gen) * 1e-20 + 1e-20).to(dtype) for s in shapes]
            step(params, grads, states, tables(params, states, 3), table, 1, True, fix = fix, b1 = 0.0, b2 = 0.0,
                 eps = 1e-30)
            scales[fix] = [st["v_scale"].clone() for st in states]
            for p in params:
                assert torch.isfinite(p.float()).all(), (dtype, fix)
                if fix:  # lr 1e-3, betas 0: the update is lr * g / |g|, not g / eps
                    assert p.float().abs().max() <= 2e-3, (dtype, p.float().abs().max())
        assert all(int((s == 0).sum()) == s.numel() for s in scales[False]), "the flushing sqrt did not bite"
        assert all(bool((s > 0).all()) for s in scales[True]), (dtype, scales[True])

        # float32-state weights, multi-tensor launch
        out = {}
        for fix in (False, True):
            p = torch.zeros(2048, dtype = dtype)
            g = (torch.full((2048,), 1e-20)).to(dtype)
            m, v = torch.zeros(2048), torch.zeros(2048)
            ptrs = torch.tensor([[p.data_ptr()], [g.data_ptr()], [m.data_ptr()], [v.data_ptr()]], dtype = torch.int64)
            n, bt, bj = K._chunk_table([-(2048 // -K._E32)], "cpu")
            K._adamw32_sr_multi_kernel[(n,)](
                ptrs, torch.tensor([2048]), torch.zeros(1, dtype = torch.int32), torch.tensor([7]), bt, bj, 1,
                0.0, 0.0, 1.0, 1.0, 1e-30, 1.0, 1e-3, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
                DTYPE = K._TL_DTYPE[dtype], E = K._E32, SUBNORMAL_FIX = fix,
            )
            out[fix] = p.float().abs().max().item()
        assert out[False] > 1.0 and out[True] <= 2e-3, (dtype, out)
    print("ADAMW4BIT_SUBNORMAL_OK")
    """
)


def test_subnormal_v_survives_a_flushing_sqrt_interpreted(tmp_path):
    # CUDA Triton < 3.6 flushes a subnormal sqrt input to 0; with the rescale on (_SUBNORMAL_FIX there) a block of
    # ~1e-20 gradients keeps a non-zero v_scale and the float32-state launch a bounded update.
    script = tmp_path / "subnormal.py"
    script.write_text(SUBNORMAL, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "ADAMW4BIT_SUBNORMAL_OK" in out.stdout


OVERLAP = PRELUDE + textwrap.dedent(
    """
    import contextlib, warnings
    from unittest import mock

    class CudaParameter(torch.nn.Parameter):
        @property
        def is_cuda(self):
            return True

    def run(case, multi):
        backing = torch.ones(8)
        a = CudaParameter(torch.ones(8))
        b = CudaParameter(backing)
        c = CudaParameter(backing[2:] if case == "overlap" else torch.ones(8))
        for p, g in ((a, 0.125), (b, 0.5), (c, -0.25)):
            p.grad = torch.full_like(p, g)
        if case == "duplicate":
            groups = [dict(params = [a, b, a], lr = 0.125, eps = 0.125)]
        else:
            # a and c share eps (one batch); b, between them, has its own and steps before that batch
            groups = [dict(params = [a], lr = 0.125, eps = 0.125), dict(params = [b], lr = 0.25, eps = 0.25),
                      dict(params = [c], lr = 0.5, eps = 0.125)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt = O.AdamW4bit(groups, weight_decay = 0.5)
        opt._use_triton, opt._use_multi = True, multi
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch.cuda, "device", lambda d: contextlib.nullcontext()))
            stack.enter_context(mock.patch.object(K, "_run", lambda k, grid, args, **kw: k[grid](*args, **kw)))
            stack.enter_context(mock.patch.object(K._adamw32_sr_multi_kernel, "warmup", lambda *a, **k: None,
                                                  create = True))
            opt.step()
        return torch.cat([a.detach(), b.detach(), c.detach()]), getattr(opt, "kernel_32bit_calls", 0)

    # disjoint weights keep the one launch; overlapping or repeated ones step one by one, in step order
    for case, launches in (("disjoint", 1), ("overlap", 0), ("duplicate", 0)):
        serial, _ = run(case, False)
        multi, n = run(case, True)
        assert n == launches, (case, n)
        assert torch.equal(serial.view(torch.int32), multi.view(torch.int32)), (case, serial, multi)
    assert sorted(O._overlapping([(0, 0, 10), (0, 2, 4), (0, 5, 6), (0, 10, 12), (1, 0, 4), (0, 12, 12)])) == [0, 1, 2]
    print("ADAMW4BIT_OVERLAP_OK")
    """
)


def test_overlapping_weights_keep_step_order_interpreted(tmp_path):
    # The float32-state launch runs after the per-weight loop: a weight sharing bytes with another (or listed
    # twice) must stay on the per-weight path, or its update moves past the other weight's.
    script = tmp_path / "overlap.py"
    script.write_text(OVERLAP, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "ADAMW4BIT_OVERLAP_OK" in out.stdout


NO_REPLAY = PRELUDE + textwrap.dedent(
    """
    import contextlib, warnings
    from unittest import mock

    class CudaParameter(torch.nn.Parameter):
        @property
        def is_cuda(self):
            return True

    def run(fail):
        gen = torch.Generator().manual_seed(0)
        ps = [CudaParameter((torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16)) for s in ((8, 256), (4, 128))]
        for p in ps:
            p.grad = (torch.randn(p.shape, generator = gen) * 1e-2).to(torch.bfloat16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt = O.AdamW4bit(ps, min_4bit_numel = 128)
        opt._use_triton, opt._use_multi = True, True

        def fake_run(k, grid, args, **kw):
            k[grid](*args, **kw)
            if fail and k is K._colcopy_kernel:
                raise RuntimeError("launch failed after the update kernel")

        error = None
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch.cuda, "device", lambda d: contextlib.nullcontext()))
            stack.enter_context(mock.patch.object(K, "_run", fake_run))
            stack.enter_context(mock.patch.object(O, "_triton_dtype_ok", lambda p: True))
            for kernel in (K._adamw4bit_kernel, K._colmax_kernel, K._colcopy_kernel):
                stack.enter_context(mock.patch.object(kernel, "warmup", lambda *a, **k: None, create = True))
            try:
                opt.step()
            except K.StepAppliedError as e:
                error = e
        return torch.cat([p.detach().float().view(-1) for p in ps]), error, opt._use_triton

    clean, error, _ = run(False)
    assert error is None
    after, error, use_triton = run(True)
    # raised, not replayed on the torch path: the weights moved by exactly one step
    assert error is not None and use_triton, (error, use_triton)
    assert torch.equal(clean, after), (clean - after).abs().max()
    print("ADAMW4BIT_NO_REPLAY_OK")
    """
)


def test_failure_after_the_update_kernel_is_not_replayed_interpreted(tmp_path):
    # A launch failing after the 4-bit update kernel was queued must raise: replaying the batch on the torch path
    # would apply the step twice.
    script = tmp_path / "no_replay.py"
    script.write_text(NO_REPLAY, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "ADAMW4BIT_NO_REPLAY_OK" in out.stdout


def test_step_refuses_cuda_graph_capture(monkeypatch):
    # Host-side step scalars would be baked into a captured graph and repeated on every replay.
    import torch

    from unsloth.optimizers.adamw_4bit import AdamW4bit

    p = torch.nn.Parameter(torch.ones(8))
    p.grad = torch.ones(8)
    opt = AdamW4bit([p])
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match = "CUDA graph"):
        opt.step()
    assert torch.equal(p.detach(), torch.ones(8))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    opt.step()
    assert not torch.equal(p.detach(), torch.ones(8))


COMPILED = PRELUDE + textwrap.dedent(
    """
    for settings in ({"fullgraph": True}, {"fullgraph": True, "dynamic": True}):
        torch._dynamo.reset()
        p = torch.nn.Parameter(torch.ones(8))
        p.grad = torch.ones(8)
        q = torch.nn.Parameter(torch.ones(8))
        q.grad = torch.ones(8)
        opt, ref = O.AdamW4bit([p]), O.AdamW4bit([q])
        step = torch.compile(opt.step, backend = "eager", **settings)
        for _ in range(3):
            step()
            ref.step()
        assert float(opt.state[p]["step"]) == 3
        assert torch.equal(p.detach(), q.detach())
    print("ADAMW4BIT_COMPILED_OK")
    """
)


def test_compiled_step_traces_in_one_graph(tmp_path):
    # The weight overlap sweep does pointer arithmetic Dynamo cannot trace: a traced step must skip it.
    script = tmp_path / "compiled.py"
    script.write_text(COMPILED, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "ADAMW4BIT_COMPILED_OK" in out.stdout


_FAKE_GPU = """
    import contextlib, warnings
    from unittest import mock

    class CudaParameter(torch.nn.Parameter):
        @property
        def is_cuda(self):
            return True

    def fake_gpu(run = lambda k, grid, args, **kw: k[grid](*args, **kw)):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(torch.cuda, "device", lambda d: contextlib.nullcontext()))
        stack.enter_context(mock.patch.object(K, "_run", run))
        stack.enter_context(mock.patch.object(O, "_triton_dtype_ok", lambda p: True))
        for kernel in (K._adamw32_sr_multi_kernel, K._adamw4bit_kernel, K._colmax_kernel, K._colcopy_kernel):
            stack.enter_context(mock.patch.object(kernel, "warmup", lambda *a, **k: None, create = True))
        return stack

    def make(groups, multi = True, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt = O.AdamW4bit(groups, **kw)
        opt._use_triton, opt._use_multi = True, multi
        return opt
"""

ALIAS_ORDER = PRELUDE + textwrap.dedent(
    _FAKE_GPU
    + """
    # 1. A view restrided in place (set_ keeps its pointer and byte count) is swept again, not served a stale
    #    "disjoint" result: it overlaps its neighbour now and must step in order.
    def restride(multi):
        backing = torch.ones(16)
        a = CudaParameter(backing[:8])
        b = CudaParameter(backing[8:])
        c = CudaParameter(torch.ones(8))
        opt = make([dict(params = [b], lr = 0.25), dict(params = [a], lr = 0.5), dict(params = [c], lr = 0.125)],
                   multi, betas = (0.0, 0.0), eps = 0.125, weight_decay = 0.5)
        for p, g in ((a, -0.25), (b, 0.5), (c, 0.125)):
            p.grad = torch.full_like(p, g)
        with fake_gpu():
            opt.step()
            launches = opt.kernel_32bit_calls
            with torch.no_grad():
                a.set_(backing.untyped_storage(), 0, (8,), (2,))
            opt.step()
        return backing.clone(), opt.kernel_32bit_calls - launches

    serial, _ = restride(False)
    multi, launches = restride(True)
    assert launches == 0, launches
    assert torch.equal(serial, multi), (serial - multi).abs().max()

    # 2. A 4-bit-state weight aliasing a float32-state weight steps in parameter order, not after the loop.
    def mixed(sequential):
        backing = torch.ones(128)
        a, b = CudaParameter(backing), CudaParameter(backing)
        opt = make([dict(params = [a], lr = 0.5), dict(params = [b], lr = 0.25, optim_bits = 32)],
                   min_4bit_numel = 128, betas = (0.0, 0.0), eps = 0.125, weight_decay = 0.5)
        a.grad = torch.full_like(a, 0.125)
        with fake_gpu():
            if sequential:
                opt.step()
                a.grad = None
            b.grad = torch.full_like(b, -0.5)
            opt.step()
        assert opt.kernel_calls == 1
        return backing.clone()

    ordered, joint = mixed(True), mixed(False)
    assert torch.equal(ordered, joint), (ordered - joint).abs().max()
    print("ADAMW4BIT_ALIAS_ORDER_OK")
    """
)


def test_aliased_weights_step_in_order_interpreted(tmp_path):
    script = tmp_path / "alias_order.py"
    script.write_text(ALIAS_ORDER, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "ADAMW4BIT_ALIAS_ORDER_OK" in out.stdout


EXIT_HOOK = PRELUDE + textwrap.dedent(
    _FAKE_GPU
    + """
    # Triton's launch exit hook runs after the kernel was submitted and can raise: the update is then applied,
    # and replaying it on the torch path would step the weights twice.
    def run(fail, bits):
        gen = torch.Generator().manual_seed(0)
        shapes = ((8, 256), (4, 128)) if bits == 4 else ((64,), (32,))
        ps = [CudaParameter((torch.randn(s, generator = gen) * 0.02).to(torch.bfloat16)) for s in shapes]
        for p in ps:
            p.grad = (torch.randn(p.shape, generator = gen) * 1e-2).to(torch.bfloat16)
        opt = make(ps, min_4bit_numel = 128 if bits == 4 else 1 << 20)
        target = K._adamw4bit_kernel if bits == 4 else K._adamw32_sr_multi_kernel

        def fake_run(k, grid, args, **kw):
            k[grid](*args, **kw)
            if fail and k is target:
                raise RuntimeError("launch exit hook failed")

        error = None
        with fake_gpu(fake_run):
            try:
                opt.step()
            except K.StepAppliedError as e:
                error = e
        return torch.cat([p.detach().float().view(-1) for p in ps]), error, opt

    for bits in (4, 32):
        clean, error, opt = run(False, bits)
        assert error is None and (opt.kernel_calls if bits == 4 else opt.kernel_32bit_calls) == 1
        after, error, opt = run(True, bits)
        assert error is not None and opt._use_triton, (bits, error)
        assert torch.equal(clean, after), (bits, (clean - after).abs().max())
    print("ADAMW4BIT_EXIT_HOOK_OK")
    """
)


def test_failure_in_the_update_launch_is_not_replayed_interpreted(tmp_path):
    script = tmp_path / "exit_hook.py"
    script.write_text(EXIT_HOOK, encoding = "utf-8")
    out = subprocess.run(
        [sys.executable, str(script), str(ROOT)],
        env = dict(os.environ, TRITON_INTERPRET = "1"),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "ADAMW4BIT_EXIT_HOOK_OK" in out.stdout
