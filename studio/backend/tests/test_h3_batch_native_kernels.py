# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image batched forward without per-row work: the q/k RMSNorm + RoPE kernel takes a ``B > 1`` batch in
one launch (its own device check, keyed apart from the batch-1 verdict; per-row launches where it fails or is off),
and the AdaLN index is repeated once per index tensor instead of four times per block.

On CPU the kernel runs under the Triton interpreter (its inline PTX and libdevice calls emulated in float32), so
the pointer math is tested: one batched launch equals the per-row launches row for row. Bit identity of the real
kernel is a CUDA check (skipped without one)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core.inference import diffusion_minimax_h3_image_batch as B  # noqa: E402
from core.inference import video_minimax_h3_qknorm as Q  # noqa: E402

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "the Triton kernel runs on CUDA only"
)


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.setattr(Q, "_VERDICTS", {})
    monkeypatch.setattr(Q, "_BATCH_VERDICTS", {}, raising = False)
    monkeypatch.setattr(Q, "STATS", dict.fromkeys(Q.STATS, 0))
    monkeypatch.delenv(Q.QK_ROPE_MODE_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_H3_QK_ROPE_BATCHED", raising = False)


def _batch(
    device = "cpu",
    dtype = torch.bfloat16,
    batch = 3,
    seq = 37,
    heads = 3,
    dim = 128,
    rot = 96,
    strided = True,
):
    g = torch.Generator(device = "cpu").manual_seed(5)
    if strided:
        qkv = torch.randn(batch, seq, 3 * heads * dim, generator = g).to(dtype).to(device)
        x = qkv[..., : heads * dim].unflatten(-1, (heads, dim))
    else:
        x = torch.randn(batch, seq, heads, dim, generator = g).to(dtype).to(device)
    w = (1 + 0.2 * torch.randn(dim, generator = g)).to(dtype).to(device)
    ang = torch.rand(seq, rot // 2, generator = g) * 30
    ang = torch.cat((ang, ang), dim = -1).to(device)
    return x, w, ang.cos(), ang.sin()


# --- the kernel under the Triton interpreter ----------------------------------------------------------------------

_INTERP = textwrap.dedent(
    """
    import contextlib, os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, sys.argv[1])
    import numpy as np
    import torch
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    from triton.runtime import interpreter as I

    class Result:
        def __init__(self, handle):
            self.handle = handle

        def get_result(self, i):
            return self.handle

    def inline_asm(self, asm, constraints, values, ret, is_pure, pack):
        op = np.multiply if asm.startswith("mul") else np.add
        return Result(I.TensorHandle(op(values[0].data, values[1].data).astype(np.float32), tl.float32))

    I.InterpreterBuilder.create_inline_asm = inline_asm

    @triton.jit
    def _rsqrt(x):
        return tl.rsqrt(x)

    @triton.jit
    def _div(x, y):
        return x / y

    @triton.jit
    def _add(x, y):
        return x + y

    libdevice.rsqrt, libdevice.div_rn, libdevice.add_rn = _rsqrt, _div, _add
    torch.cuda.device = lambda d: contextlib.nullcontext()
    from core.inference import video_minimax_h3_qknorm as Q

    grids = []
    real = Q._kernel()
    class Spy:
        def __getitem__(self, grid):
            grids.append(len(grid))
            return real[grid]
    Q._kernel = lambda: Spy()

    g = torch.Generator().manual_seed(0)
    for strided in (True, False):
        if strided:
            qkv = torch.randn(3, 37, 3 * 3 * 128, generator = g).bfloat16()
            x = qkv[..., : 3 * 128].unflatten(-1, (3, 128))
        else:
            x = torch.randn(3, 37, 3, 128, generator = g).bfloat16()
        x[1] *= 1e-2
        w = (1 + 0.2 * torch.randn(128, generator = g)).bfloat16()
        ang = torch.rand(37, 48, generator = g) * 30
        ang = torch.cat((ang, ang), -1)
        cos, sin = ang.cos(), ang.sin()
        for norm in (True, False):
            for rounding in ("eager", "once"):
                grids.clear()
                got = Q._launch(x, w, cos, sin, 1e-5, norm = norm, rounding = rounding)
                assert grids == [2], grids
                rows = []
                for i in range(3):
                    rows.append(Q._launch(x[i : i + 1], w, cos, sin, 1e-5, norm = norm, rounding = rounding))
                assert grids == [2, 1, 1, 1], grids
                rows = torch.cat(rows)
                assert got.shape == x.shape and got.is_contiguous()
                assert torch.equal(got, rows), (strided, norm, rounding)
                xin = x if norm else torch.nn.functional.rms_norm(x, (128,), w, 1e-5)
                want = Q.reference_qk_norm_rope(xin, w, cos, sin, 1e-5, rounding) if norm else (
                    Q._reference_rope(x, cos, sin) if rounding == "eager" else Q._reference_rope_once(x, cos, sin)
                )
                # the emulation is not the device's rounding: close, and each row against its own input
                assert torch.allclose(got.float(), want.float(), rtol = 0.05, atol = 0.05), (strided, norm, rounding)
                assert not torch.equal(got[0], got[2])
    print("INTERP_OK")
    """
)


def test_one_launch_over_a_batch_equals_its_per_row_launches_under_the_interpreter(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "interp.py"
    script.write_text(_INTERP)
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    done = subprocess.run(
        [sys.executable, str(script), str(_BACKEND)],
        capture_output = True,
        text = True,
        timeout = 600,
        env = env,
    )
    assert done.returncode == 0 and "INTERP_OK" in done.stdout, (
        done.stdout[-2000:] + done.stderr[-4000:]
    )


# --- dispatch ---------------------------------------------------------------------------------------------------


def _record_launches(monkeypatch):
    launched = []

    def launch(
        x,
        w,
        cos,
        sin,
        eps,
        rounding = Q.ROUNDING_EAGER,
        norm = True,
        **k,
    ):
        launched.append((int(x.shape[0]), norm))
        if norm:
            return Q.reference_qk_norm_rope(x, w, cos, sin, eps, rounding)
        rope = Q._reference_rope_once if rounding == Q.ROUNDING_ONCE else Q._reference_rope
        return rope(x, cos, sin)

    monkeypatch.setattr(Q, "_launch", launch)
    return launched


@pytest.mark.parametrize("rounding", [Q.ROUNDING_EAGER, Q.ROUNDING_ONCE])
@pytest.mark.parametrize("form", ["fused", "rope"])
def test_a_checked_batch_is_one_launch(monkeypatch, rounding, form):
    launched = _record_launches(monkeypatch)
    monkeypatch.setattr(Q, "_mode", lambda x, w, c, *_r: form if x.shape[0] == 1 else None)
    asked = []
    monkeypatch.setattr(
        Q, "batch_verdict", lambda x, rot, f, r = Q.ROUNDING_EAGER: asked.append((f, r)) or True
    )
    x, w, cos, sin = _batch()
    got = Q.qk_norm_rope_impl(x, w, cos, sin, 1e-5, rounding)
    assert torch.equal(got, Q.reference_qk_norm_rope(x, w, cos, sin, 1e-5, rounding))
    assert launched == [(3, form == "fused")]
    assert asked == [(form, rounding)]
    prefix = "once_" if rounding == Q.ROUNDING_ONCE else ""
    assert Q.STATS[prefix + form] == 3  # counted per row, as the per-row loop did


@pytest.mark.parametrize(
    "case", ["verdict_failed", "env_off", "odd_batch_stride", "capturing", "launch_failed"]
)
def test_a_batch_keeps_the_per_row_launches(monkeypatch, case):
    launched = _record_launches(monkeypatch)
    monkeypatch.setattr(Q, "_mode", lambda x, w, c, *_r: "fused" if x.shape[0] == 1 else None)
    monkeypatch.setattr(
        Q,
        "batch_verdict",
        lambda *a, **k: {"verdict_failed": False, "capturing": None}.get(case, True),
    )
    if case == "env_off":
        monkeypatch.setenv("UNSLOTH_H3_QK_ROPE_BATCHED", "0")
    x, w, cos, sin = _batch()
    if case == "odd_batch_stride":
        x = torch.cat((x.reshape(3, -1), x.new_zeros(3, 1)), dim = 1)[:, :-1].view(x.shape)
        assert x.stride(0) % 16
    if case == "launch_failed":
        real = Q._launch

        def launch(x, *a, **k):
            if x.shape[0] > 1:
                raise RuntimeError("no batched kernel")
            return real(x, *a, **k)

        monkeypatch.setattr(Q, "_launch", launch)
    got = Q.qk_norm_rope_impl(x, w, cos, sin, 1e-5)
    assert torch.equal(got, Q.reference_qk_norm_rope(x, w, cos, sin, 1e-5))
    assert launched == [(1, True)] * 3
    assert Q.STATS["fused"] == 3 and Q.STATS["stock"] == 0


def test_batch_one_never_asks_the_batch_check(monkeypatch):
    launched = _record_launches(monkeypatch)
    monkeypatch.setattr(Q, "_mode", lambda x, w, c, *_r: "fused")

    def boom(*a, **k):
        raise AssertionError("batch 1 must not reach the batch check")

    monkeypatch.setattr(Q, "batch_verdict", boom)
    x, w, cos, sin = _batch(batch = 1)
    Q.qk_norm_rope_impl(x, w, cos, sin, 1e-5)
    assert launched == [(1, True)]


def test_the_batch_check_is_cached_apart_from_the_batch_one_verdict(monkeypatch):
    calls = []
    monkeypatch.setattr(
        Q,
        "_check_batch",
        lambda dev, dt, d, r, form, rounding: calls.append((d, r, form, rounding)) or True,
    )
    monkeypatch.setattr(Q, "_check", lambda *a, **k: pytest.fail("batch-1 check ran"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    capturing = {"on": True}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["on"])
    x, *_ = _batch()
    assert Q.batch_verdict(x, 96, "fused") is None and calls == []
    capturing["on"] = False
    assert Q.batch_verdict(x, 96, "fused") is True
    assert Q.batch_verdict(x, 96, "fused") is True
    Q.batch_verdict(x, 96, "rope")
    Q.batch_verdict(x, 96, "fused", Q.ROUNDING_ONCE)
    assert calls == [
        (128, 96, "fused", Q.ROUNDING_EAGER),
        (128, 96, "rope", Q.ROUNDING_EAGER),
        (128, 96, "fused", Q.ROUNDING_ONCE),
    ]
    assert Q._VERDICTS == {}


@pytest.mark.parametrize("mismatch", [False, True])
def test_the_batch_check_compares_one_launch_with_the_per_row_launches(monkeypatch, mismatch):
    seen = []

    def run_form(
        form,
        x,
        w,
        cos,
        sin,
        eps,
        rounding = Q.ROUNDING_EAGER,
    ):
        seen.append(int(x.shape[0]))
        out = Q.reference_qk_norm_rope(x, w, cos, sin, eps, rounding)
        if mismatch and x.shape[0] > 1:
            out = out.clone()
            out[-1, -1, -1, -1] += 1
        return out

    monkeypatch.setattr(Q, "_run_form", run_form)
    assert Q._check_batch("cpu", torch.bfloat16, 128, 96, "rope", Q.ROUNDING_ONCE) is (not mismatch)
    assert 3 in seen and seen.count(1) >= 3


def test_batch_probes_hold_three_distinct_rows_strided_and_contiguous():
    probes = Q._batch_probe_inputs("cpu", torch.float16, 128, 96, 31)
    assert [p[0].is_contiguous() for p in probes] == [False, True]
    for x, *_rest in probes:
        assert x.shape[0] == 3 and x.stride(0) % 16 == 0 and torch.isfinite(x).all()
        assert not torch.equal(x[0], x[1]) and not torch.equal(x[0], x[2])


# --- the AdaLN index, repeated once -------------------------------------------------------------------------------


class _RowMod:
    def __init__(self):
        self.idx = []

    def modulate(self, x, scale, shift, idx):
        self.idx.append(idx)
        return x * (1.0 + scale.index_select(0, idx)) + shift.index_select(0, idx)

    def gated_residual(self, residual, gate, out, idx):
        self.idx.append(idx)
        return residual + gate.index_select(0, idx) * out


def _block_inputs(
    b = 3,
    s = 11,
    d = 8,
):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(b, s, d, generator = g)
    tables = [torch.randn(4, d, generator = g) for _ in range(3)]
    idx = torch.randint(0, 4, (s,), generator = g)
    return x, tables, idx


def test_the_adaln_index_is_repeated_once_per_index_tensor():
    rm = _RowMod()
    x, (scale, shift, gate), idx = _block_inputs()
    for _ in range(4):  # four row ops per block, two blocks: one repeat
        y = B.batched_modulate(rm, x, scale, shift, idx)
        z = B.batched_gated_residual(rm, x, gate, y, idx)
    assert torch.equal(y, x * (1.0 + scale[idx]) + shift[idx])
    assert torch.equal(z, x + gate[idx] * y)
    assert all(t is rm.idx[0] for t in rm.idx) and torch.equal(rm.idx[0], idx.repeat(3))
    # a new step's index (a new tensor), another batch size or an in-place write: built again
    B.batched_modulate(rm, x[:2], scale, shift, idx)
    assert rm.idx[-1] is not rm.idx[0] and torch.equal(rm.idx[-1], idx.repeat(2))
    idx[0] = (idx[0] + 1) % 4
    B.batched_modulate(rm, x, scale, shift, idx)
    assert torch.equal(rm.idx[-1], idx.repeat(3))
    fresh = idx.clone()
    B.batched_modulate(rm, x, scale, shift, fresh)
    assert rm.idx[-1] is not rm.idx[-2]


def test_batch_one_and_compiled_code_take_the_plain_index(monkeypatch):
    from core.inference import video_minimax_h3_rowmod as rowmod

    rm = _RowMod()
    x, (scale, shift, gate), idx = _block_inputs(b = 1)
    B.batched_modulate(rm, x, scale, shift, idx)
    B.batched_gated_residual(rm, x, gate, x, idx)
    assert rm.idx == [idx, idx] and not hasattr(idx, B._REPEATED)
    monkeypatch.setattr(rowmod, "_tracing", lambda: True)
    traced = _RowMod()
    x, (scale, shift, gate), idx = _block_inputs()
    B.batched_modulate(traced, x, scale, shift, idx)
    B.batched_modulate(traced, x, scale, shift, idx)
    assert traced.idx[0] is not traced.idx[1] and not hasattr(idx, B._REPEATED)


# --- CUDA: the real kernel ----------------------------------------------------------------------------------------


@cuda
@pytest.mark.parametrize("rounding", [Q.ROUNDING_EAGER, Q.ROUNDING_ONCE])
@pytest.mark.parametrize("strided", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_one_batched_launch_is_bit_identical_to_the_per_row_launches(rounding, strided, dtype):
    x, w, cos, sin = _batch("cuda", dtype, batch = 4, seq = 257, heads = 6, strided = strided)
    for form in Q.MODES:
        if form == "fused" and not Q._fused_row_path(x[:1], w):
            continue
        rows = torch.cat(
            [Q._run_form(form, x[i : i + 1], w, cos, sin, 1e-5, rounding) for i in range(4)]
        )
        assert torch.equal(Q._run_form(form, x, w, cos, sin, 1e-5, rounding), rows), form


@cuda
@pytest.mark.parametrize("rounding", [Q.ROUNDING_EAGER, Q.ROUNDING_ONCE])
def test_a_strided_batch_engages_one_launch_and_matches_batch_one(rounding):
    x, w, cos, sin = _batch("cuda", torch.bfloat16, batch = 3, seq = 97, heads = 5)
    if Q._mode(x[:1], w, cos, rounding) is None:
        pytest.skip("no exact kernel form on this device")
    got = Q.qk_norm_rope_impl(x, w, cos, sin, 1e-5, rounding)
    assert Q._batch_mode(x, w, cos, rounding) is not None
    for i in range(3):
        assert torch.equal(
            got[i : i + 1], Q.qk_norm_rope_impl(x[i : i + 1], w, cos, sin, 1e-5, rounding)
        )
