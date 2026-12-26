# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""int8 layers on T4 / RTX 20: rotation + quantise in one kernel, and float32 layers on the CUTLASS GEMM."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_native_quant as nq
from core.inference import diffusion_native_rotq_sm75 as rotq75

_INTERPRETED = """
import contextlib
import numpy as np
import torch
import triton.language as tl
from triton.language.extra import libdevice
from triton.runtime.interpreter import TensorHandle

# the interpreter has no libdevice, and there is no card to enter
libdevice.rint = lambda x: tl.core.tensor(TensorHandle(np.rint(x.handle.data), x.handle.dtype), x.type)
torch.cuda.device = lambda *a: contextlib.nullcontext()
from core.inference import diffusion_native_rotq_sm75 as r

torch.manual_seed(0)
for dtype in (torch.float32, torch.float16):
    for m, k in ((3, 3072), (2, 8192), (5, 1792), (2, 12288)):
        x = torch.randn(m, k)
        x[:, ::211] *= 40.0
        x[-1] = 0
        x = x.to(dtype)
        want = r.reference(x)
        got = r._launch(x, r.tile_for(k))
        assert got[0].dtype == torch.int8 and got[1].shape == (m, 1)
        assert r.close(got, want), (dtype, m, k)
        assert not r.close((got[0], got[1] * 1.001), want)
        off = got[0].clone()
        off[0, 0] += 2 if off[0, 0] < 0 else -2
        assert not r.close((off, got[1]), want)
        for bad in (float("nan"), float("inf")):
            x[1, k // 2] = bad
            s = r._launch(x, r.tile_for(k))[1]
            assert not s[1].isfinite() and torch.equal(s[0], got[1][0])
print("INTERP_OK")
"""


def test_the_kernel_matches_float64_in_the_interpreter():
    pytest.importorskip("triton")
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
    }
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(rotq75.__file__).resolve().parents[2]), *sys.path]
    )
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_INTERPRETED)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert run.returncode == 0 and "INTERP_OK" in run.stdout, run.stderr[-3000:]


@pytest.mark.parametrize(
    "k, takes",
    [
        (3072, True),
        (8192, True),
        (12288, True),
        (16384, True),
        (16640, False),
        (3000, False),
        (128, False),
    ],
)
def test_widths_the_kernel_takes(k, takes):
    assert (rotq75.tile_for(k) is not None) is takes


@pytest.fixture
def card(monkeypatch):
    """The CPU stands in for a T4: real layer maths, the two kernels replaced by their float64 / exact forms."""
    seen = types.SimpleNamespace(codes = 0, gemm = 0)

    def launch(x2, tile):
        seen.codes += 1
        q, s = rotq75.reference(x2)
        return q, s.float()

    def gemm(xq, wq, xs, ws, tile):
        seen.gemm += 1
        acc = (xq.int() @ wq.int().t()).double()
        return (acc * xs.double().view(-1, 1) * ws.double().view(1, -1)).to(torch.float16)

    monkeypatch.setattr(
        rotq75, "_STATE", {"cards": {None: None}, "settled": {}, "codes": 0, "linears": 0}
    )
    monkeypatch.setattr(rotq75, "ready", lambda index: not rotq75.disabled())
    monkeypatch.setattr(
        rotq75,
        "_takes",
        lambda x2, g: rotq75.tile_for(x2.shape[1]) is not None and rotq75.ready(None),
    )
    monkeypatch.setattr(rotq75, "_settled", lambda index: {m: 4 for m in cut._NATIVE_RACE_M})
    monkeypatch.setattr(rotq75, "_launch", launch)
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    monkeypatch.setattr(cut, "native_gemm", gemm)
    monkeypatch.delenv(rotq75.ENV, raising = False)
    return seen


def _layer(bias, weight = None):
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 128, bias = bias)
    if weight is not None:
        lin.weight.data.mul_(weight)
    return nq.native_linear_class()(lin, "int8", act_int8 = True, rot_group = 256)


def _linear(layer, x, bias):
    return layer._forward_rotq75(x, x.shape[0], bias)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("size", [1.0, 3e6])
def test_a_float32_layer_equals_the_stock_maths(card, bias, size):
    """Also with inputs far outside float16: every row travels divided by its largest input."""
    layer = _layer(bias)
    x = torch.randn(64, 512) * size
    b = layer.bias.detach() if bias else None
    out = _linear(layer, x, b)
    assert out.dtype == torch.float32 and card.gemm == 1
    want = nq._w8a8_rows(x, layer.rot_h, layer.weight_q, layer.weight_scale, b)
    assert torch.isfinite(out).all()
    assert (out - want).norm() / want.norm() < 1e-3


def test_a_long_input_runs_in_parts_with_the_same_result(card, monkeypatch):
    layer, x = _layer(False), torch.randn(200, 512)
    whole = _linear(layer, x, None)
    monkeypatch.setattr(nq, "_INT_MM_FUSED_CHUNK_ELEMS", 64 * 512)
    assert torch.equal(_linear(layer, x, None), whole) and card.gemm == 1 + 4


def test_weights_that_could_leave_float16_keep_the_stock_maths(card):
    layer = _layer(False, weight = 1e6)
    assert _linear(layer, torch.randn(64, 512), None) is None and card.gemm == 0
    # one wide row is judged by its real sum, not by the size bound
    layer = _layer(False)
    layer.weight_scale.view(torch.float32)[3] = 1.0
    layer.weight_q[3] = 0
    assert _linear(layer, torch.randn(64, 512), None) is not None


def test_the_switch_and_a_failing_kernel_keep_the_stock_maths(card, monkeypatch):
    layer, x = _layer(False), torch.randn(64, 512)
    monkeypatch.setenv(rotq75.ENV, "0")
    assert _linear(layer, x, None) is None
    monkeypatch.delenv(rotq75.ENV)

    def boom(*a):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(cut, "native_gemm", boom)
    assert _linear(layer, x, None) is None
    assert "launch failed" in rotq75._STATE["cards"][None]


def test_a_card_check_that_ran_out_of_memory_is_asked_again(monkeypatch):
    monkeypatch.setattr(rotq75, "_STATE", {"cards": {}, "settled": {}, "codes": 0, "linears": 0})
    monkeypatch.setattr(cut, "_PROBED", {})
    answers = [None, {512: 1, 4096: 2}]
    monkeypatch.setattr(cut, "native_settled", lambda index: answers.pop(0))
    assert rotq75._settled(0) is None
    cut._PROBED[0] = (1, 2)
    assert rotq75._settled(0) == rotq75._settled(0) == {512: 1, 4096: 2}


def test_a_float16_layer_takes_the_one_pass_codes(card, monkeypatch):
    lin = torch.nn.Linear(512, 128, bias = False).to(torch.float16)
    layer = nq.native_linear_class()(lin, "int8", act_int8 = True, rot_group = 256)
    monkeypatch.setattr(
        cut,
        "_NATIVE_PLAN",
        {(None, 128, 512): {m: 4 for m in cut._NATIVE_RACE_M}},
    )
    monkeypatch.setattr(cut, "native_tile", lambda *a: 4)
    monkeypatch.setitem(nq._FUSED_STATE, "codes", lambda *a: pytest.fail("the compiled codes ran"))
    x = torch.randn(64, 512).to(torch.float16)
    out = layer._forward_cutlass16(x, layer.rot_h, 64)
    want = nq._w8a8_rows(x, layer.rot_h, layer.weight_q, layer.weight_scale, None)
    assert card.codes == 1 and out.dtype == torch.float16
    assert (out.float() - want.float()).norm() / want.float().norm() < 5e-3


def test_other_cards_are_not_touched(monkeypatch):
    monkeypatch.setattr(rotq75, "_STATE", {"cards": {}, "settled": {}, "codes": 0, "linears": 0})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(rotq75, "_verdict", lambda index: pytest.fail("probed"))
    assert rotq75.ready(0) is False and rotq75.ready(None) is False


def test_the_weight_range_check_reads_a_large_weight_in_parts():
    """One 28672 x 5376 weight summed at once takes 1.2 GB beside it."""
    largest = [0]

    class Seen(torch.Tensor):
        @classmethod
        def __torch_function__(
            cls,
            func,
            kinds,
            args = (),
            kwargs = None,
        ):
            out = super().__torch_function__(func, kinds, args, kwargs or {})
            if getattr(func, "__name__", "") == "sum":
                largest[0] = max(largest[0], args[0].shape[0])
            return out

    weight = torch.ones(3000, 64, dtype = torch.int8)
    weight[2999] = -127  # only the last part's row is the largest
    peak = 127 * 64
    for limit, fits in ((0.98, True), (1.02, False)):
        scale = torch.full((3000, 1), limit * 65504.0 / (1.01 * peak))
        scale[0] = 65504.0 / 1000  # the cheap bound alone cannot decide
        owner = types.SimpleNamespace()
        assert rotq75._fits_fp16(owner, weight.as_subclass(Seen), scale) is fits
        assert owner._rotq_fits_fp16 is fits
    assert 0 < largest[0] <= 1024
