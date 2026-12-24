# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MOSS-Image's float32 blocks on T4 / RTX 20 in fused kernels: Triton's interpreter on the CPU, no card."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import core.inference.diffusion_fp16_attention as half
import core.inference.diffusion_int8_cutlass as cut
import core.inference.diffusion_moss_image as moss
import core.inference.diffusion_moss_sm75 as sm75
import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_native_rotq_sm75 as rotq75

BACKEND = Path(__file__).resolve().parents[1]

_INTERPRETED = """
import contextlib, types
import numpy as np
import torch
import triton.language as tl
from triton.language.extra import libdevice
from triton.runtime.interpreter import TensorHandle

libdevice.rint = lambda x: tl.core.tensor(TensorHandle(np.rint(x.handle.data), x.handle.dtype), x.type)
torch.cuda.device = lambda *a: contextlib.nullcontext()
import core.inference.diffusion_int8_attention_dispatch as disp
import core.inference.diffusion_int8_cutlass as cut
import core.inference.diffusion_moss_image as moss
import core.inference.diffusion_moss_sm75 as sm75
import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_native_rotq_sm75 as rotq75

real = torch.device
torch.device = lambda *a: real("cpu")
assert sm75._probe(0) is None
torch.device = real
good = sm75._INV_127
sm75.add, kept = (lambda *a: kept(*a) * 1.001), sm75.add
torch.device = lambda *a: real("cpu")
assert "residual" in sm75._probe(0)
torch.device = real
sm75.add = kept

torch.manual_seed(0)
block = moss._Block(512, 1024, 4)
for name, layer in list(block.proj.items()):
    torch.nn.init.normal_(layer.weight, std = 0.03)
    block.proj[name] = nq.native_linear_class()(layer, "int8", act_int8 = True, rot_group = 256)
for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm):
    torch.nn.init.uniform_(norm.weight, 0.5, 1.5)
rows = 37
x = torch.randn(1, rows, 512) * 4
x[..., ::97] *= 300  # past float16 once squared, as the real stream
angle = torch.rand(rows, 64) * 50
rope = moss._rope_tables(torch.cat((angle.sin(), angle.cos()), -1)[None])
mod = torch.randn(1, 6, 512) * 0.3

def gemm(q, w, unit, scale, tile):
    out = (q.double() @ w.double().t()) * unit.double()[:, None] * scale.double()
    assert out.abs().max() < 65504
    return out.half()

cut.native_gemm = gemm
sdpa = torch.nn.functional.scaled_dot_product_attention
def attention(q, k, v, backend = None):
    assert q.dtype == k.dtype == v.dtype == torch.float16
    return sdpa(*(t.float().transpose(1, 2) for t in (q, k, v))).transpose(1, 2).half()

disp.routed_dispatch_attention_fn = attention
def linear(name, y):  # the layer's own W8A8 maths in float64: a CPU forward leaves the input unquantised
    layer = block.proj[name]
    codes, scale = rotq75.reference(y[0])
    out = codes.double() @ layer.weight_q.double().t()
    return (out * scale * layer.weight_scale.view(torch.float32).double())[None].float()

block._linear = linear
with torch.no_grad():
    want = moss._Block.forward(block, x, rope, mod)
    got = sm75._forward(block, x.clone(), rope, mod, 0)
    assert got.shape == want.shape and got.dtype == torch.float32
    error = float((got - want).norm() / (want - x).norm())
    assert error < 4e-3, error
print("INTERP_OK", error)
"""


def test_a_fused_block_matches_the_port_in_the_interpreter():
    pytest.importorskip("triton")
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run(
        [sys.executable, "-c", _INTERPRETED],
        cwd = BACKEND,
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert "INTERP_OK" in p.stdout, (p.stdout + p.stderr)[-4000:]


class _Device:
    """Card 0, equal to the CPU the test's weights are on."""

    index = 0

    def __eq__(self, other):
        return str(other) == "cpu"


class _Card:
    """A float32 CPU row that says it is on card 0."""

    is_cuda, requires_grad, dtype = True, False, torch.float32
    device = _Device()
    shape = (1, 4200, 512)

    def dim(self):
        return 3


@pytest.fixture
def ready_block(monkeypatch):
    block = moss._Block(512, 1024, 4)
    cls = nq.native_linear_class()
    for name, layer in list(block.proj.items()):
        block.proj[name] = cls(layer, "int8", act_int8 = True, rot_group = 256)
    monkeypatch.delenv(sm75.ENV, raising = False)
    monkeypatch.setattr(sm75, "ready", lambda index: index == 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(moss, "dispatch_attention_fn", half._attention)
    monkeypatch.setattr(rotq75, "_fits_fp16", lambda *a: True)
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    monkeypatch.setattr(rotq75, "_settled", lambda index: {cut.native_point(4200): 3})
    return block


def test_a_plain_int8_block_takes_the_kernels(ready_block):
    assert sm75._tile(ready_block, _Card()) == 3


@pytest.mark.parametrize(
    "why",
    [
        "switch",
        "float32 attention",
        "float32 backend",
        "lora",
        "hook",
        "layout",
        "overflow",
        "capture",
    ],
)
def test_anything_else_keeps_the_port(ready_block, monkeypatch, why):
    block = ready_block
    if why == "switch":
        monkeypatch.setenv(sm75.ENV, "0")
    elif why == "float32 attention":
        monkeypatch.setattr(moss, "dispatch_attention_fn", lambda *a, **k: None)
    elif why == "float32 backend":
        block.processor._attention_backend = types.SimpleNamespace(dtype = torch.float32)
    elif why == "lora":
        block.proj["o"] = torch.nn.Sequential(block.proj["o"])
    elif why == "hook":
        block.proj["v"].register_forward_hook(lambda *a: None)
    elif why == "layout":
        monkeypatch.setattr(cut, "eligible", lambda *a: False)
    elif why == "overflow":
        monkeypatch.setattr(rotq75, "_fits_fp16", lambda *a: False)
    else:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert sm75._tile(block, _Card()) is None


def test_a_failed_launch_falls_back_for_good(monkeypatch):
    monkeypatch.setitem(sm75._STATE, "cards", {0: None})
    monkeypatch.setattr(sm75, "_tile", lambda block, x: 3)
    monkeypatch.setattr(
        sm75, "_forward", lambda *a: (_ for _ in ()).throw(RuntimeError("no kernel"))
    )
    assert sm75.forward(None, _Card(), None, None) is None
    assert "no kernel" in sm75._STATE["cards"][0]


def test_a_failed_eligibility_check_keeps_the_port(monkeypatch):
    def broken(block, x):
        raise RuntimeError("no plan")

    monkeypatch.setitem(sm75._STATE, "cards", {0: None})
    monkeypatch.setattr(sm75, "_tile", broken)
    assert sm75.forward(None, _Card(), None, None) is None
    assert "no plan" in sm75._STATE["cards"][0]


@pytest.mark.parametrize("why", ["no Triton", "cannot compile", "differs", "out of memory"])
def test_a_card_that_fails_its_check_keeps_the_port(monkeypatch, why):
    asked = []

    def verdict(index):
        asked.append(index)
        if why == "cannot compile":
            raise OSError("blocked by policy")
        if why == "out of memory":
            raise torch.cuda.OutOfMemoryError("full")
        return None if index else "differs from float64"

    monkeypatch.delenv(sm75.ENV, raising = False)
    monkeypatch.setitem(sm75._STATE, "cards", {})
    monkeypatch.setattr(rotq75, "ready", lambda index: True)
    monkeypatch.setattr(sm75, "_kernels", lambda: None if why == "no Triton" else object())
    monkeypatch.setattr(sm75, "_verdict", verdict)
    assert not sm75.ready(0) and not sm75.ready(0)
    # out of memory is asked again; every other answer stands
    assert asked == {"no Triton": [], "out of memory": [0, 0]}.get(why, [0])
    if why == "differs":
        assert sm75.ready(1) and not sm75.ready(0)
