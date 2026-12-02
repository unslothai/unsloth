# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Arch-independent fixes in the fused int8 GEMM and the ConvRot rotation kernel:
- fp16 weight scales keep the (bf16 product) x scale in fp32 through the bias add, as torch does (both launchers);
- a tile race whose probe ran out of memory stores no race verdict;
- the eager rotation path re-raises OOM and retires a tile that failed to launch, like the compiled path.
The launch and gate tests fake the kernels and run on CPU; the numeric test needs NVIDIA CUDA and Triton."""

from __future__ import annotations

import contextlib
import json
import types

import pytest

from core.inference import diffusion_convrot_quant as cq
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None,
    reason = "NVIDIA CUDA required",
)


class _Kernel:
    def __init__(self, seen):
        self.seen = seen

    def __getitem__(self, grid):
        def launch(*args, **kw):
            self.seen.append(kw)

        return launch


@pytest.mark.parametrize(
    "ws_dtype, keep_fp32",
    [("bfloat16", False), ("float16", True), ("float32", True)],
)
@pytest.mark.parametrize("tma", [False, True])
def test_weight_scales_other_than_bf16_skip_the_early_rounding(
    monkeypatch, ws_dtype, keep_fp32, tma
):
    """The epilogue rounds (bf16 product) x scale to bf16 only for bf16 scales: torch promotes bf16 x fp16 to fp32."""
    seen: list = []
    kernels = types.SimpleNamespace(i8mm_dq = _Kernel(seen), i8mm_dq_tma = _Kernel(seen))
    monkeypatch.setattr(g8, "_kernels", lambda: kernels)
    monkeypatch.setattr(
        g8, "_tensor_descriptor", lambda: types.SimpleNamespace(from_tensor = lambda t, b: t)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    # ``_kernels`` publishes ``triton`` into the module; the fake one does not
    monkeypatch.setattr(
        g8, "triton", types.SimpleNamespace(cdiv = lambda x, y: -(-x // y)), raising = False
    )
    a = torch.zeros(64, 256, dtype = torch.int8)
    w = torch.zeros(128, 256, dtype = torch.int8)
    xs = torch.ones(64, dtype = torch.bfloat16)
    ws = torch.ones(128, dtype = getattr(torch, ws_dtype))
    bias = torch.zeros(128, dtype = torch.bfloat16)
    if tma:
        g8._launch_tma(a, w, xs, ws, bias, g8._FALLBACK_CONFIG)
    else:
        g8._launch(a, w, xs, ws, bias, g8._FALLBACK_CONFIG)
    assert seen and seen[0]["WS_FP32"] is keep_fp32


@needs_cuda
def test_fp16_weight_scales_with_a_bias_match_the_eager_epilogue_bit_for_bit():
    if not (g8._triton_version_ok() and g8._kernels() is not None):
        pytest.skip(reason = "Triton int8 GEMM kernels need Triton >= 3.2 and a CUDA build")
    dev = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(dev)
    cfg = g8.arch_config(cap) or g8._FALLBACK_CONFIG
    g = torch.Generator(device = "cpu").manual_seed(0)
    m, n, k = 257, 384, 512
    a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
    w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
    xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(torch.bfloat16).to(dev)
    ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).to(torch.float16).to(dev)
    b = (torch.randn(n, generator = g) * 0.1).to(torch.bfloat16).to(dev)
    assert torch.equal(g8._launch(a, w, xs, ws, b, cfg), g8.reference(a, w, xs, ws, b))


def test_tile_race_with_a_probe_out_of_memory_stores_no_verdict(monkeypatch, tmp_path):
    """A race tile that ran out of memory never raced: persisting the winner would pin it across restarts."""
    path = tmp_path / g8._RACE_CACHE_NAME
    monkeypatch.setattr(g8, "_race_cache_file", lambda: path)
    monkeypatch.setattr(g8, "_race_key", lambda index: "card0")
    monkeypatch.delenv(g8.INT8_GEMM_RACE_ENV, raising = False)
    oom_tile, ok_tile = (t for t in g8._UNLISTED_RACE_TILES if t != g8._FALLBACK_CONFIG)

    def probe(index, cfg):
        if cfg == oom_tile:
            g8._PROBE_OOMS[0] += 1
            return False
        return True

    monkeypatch.setattr(g8, "_probe", probe)
    monkeypatch.setattr(
        g8, "_unlisted_race", lambda index, cfgs: {c: (1.0 if c == ok_tile else 2.0) for c in cfgs}
    )
    monkeypatch.setattr(g8, "_UNLISTED_TILE", {})
    monkeypatch.setattr(g8, "_UNLISTED_RACE", {})
    assert g8._unlisted_tile(0) == ok_tile  # this process still serves the winner
    stored = json.loads(path.read_text()) if path.is_file() else {}
    assert "card0" not in stored


def test_tile_race_without_an_out_of_memory_probe_is_stored(monkeypatch, tmp_path):
    path = tmp_path / g8._RACE_CACHE_NAME
    monkeypatch.setattr(g8, "_race_cache_file", lambda: path)
    monkeypatch.setattr(g8, "_race_key", lambda index: "card0")
    monkeypatch.delenv(g8.INT8_GEMM_RACE_ENV, raising = False)
    ok_tile = next(t for t in g8._UNLISTED_RACE_TILES if t != g8._FALLBACK_CONFIG)
    monkeypatch.setattr(g8, "_probe", lambda index, cfg: True)
    monkeypatch.setattr(
        g8, "_unlisted_race", lambda index, cfgs: {c: (1.0 if c == ok_tile else 2.0) for c in cfgs}
    )
    monkeypatch.setattr(g8, "_UNLISTED_TILE", {})
    monkeypatch.setattr(g8, "_UNLISTED_RACE", {})
    assert g8._unlisted_tile(0) == ok_tile
    assert json.loads(path.read_text())["card0"] == list(ok_tile)


@pytest.fixture
def armed_rotation(monkeypatch):
    """A listed card's dense rotation tile armed on device index None (CPU tensors report None)."""
    cfg = cq._ROTQ_CONFIG[(8, 9)]
    monkeypatch.setattr(cq, "_ROTQ_HANDLE", "op")
    monkeypatch.setitem(cq._ROTQ_DEVICE, None, cfg)
    monkeypatch.setitem(cq._ROTQ_DEVICE_K, None, ())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    return cfg


def test_eager_rotation_reraises_out_of_memory(monkeypatch, armed_rotation):
    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(cq, "_rotq_launch", oom)
    x = torch.zeros(32, 1024, dtype = torch.bfloat16)
    with pytest.raises(torch.OutOfMemoryError):
        cq.convrot_act_quant(x, 256, True, exact = True)
    assert cq._ROTQ_DEVICE[None] == armed_rotation  # an OOM is no verdict on the tile


def test_eager_rotation_retires_a_tile_that_failed_to_launch(monkeypatch, armed_rotation):
    calls = []

    def refused(*a, **k):
        calls.append(1)
        raise RuntimeError("too many resources requested for launch")

    monkeypatch.setattr(cq, "_rotq_launch", refused)
    x = torch.zeros(32, 1024, dtype = torch.bfloat16)
    assert cq.convrot_act_quant(x, 256, True, exact = True) is None
    assert cq._ROTQ_DEVICE[None] is None
    assert cq.convrot_act_quant(x, 256, True, exact = True) is None
    assert calls == [1]  # not relaunched on every call
