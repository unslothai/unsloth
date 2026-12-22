# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Float32 image denoisers on Turing / Volta attend in float16 (CPU, tiny models)."""

from __future__ import annotations

import math
import types

import pytest
import torch

pytest.importorskip("diffusers")  # Backend CI has no diffusers
from core.inference import diffusion_flux3_half_attn as cards
from core.inference import diffusion_fp16_attention as fp16
from core.inference import diffusion_moss_image as moss


@pytest.fixture
def turing(monkeypatch):
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    monkeypatch.delenv(fp16.FP16_ATTENTION_ENV, raising = False)
    monkeypatch.setattr(fp16, "CALLS", [0])
    yield
    fp16.uninstall()


def _pipe(dtype = torch.float32):
    torch.manual_seed(0)
    dit = moss.MOSSImageTransformer(dim = 256, ffn_dim = 512, num_heads = 2, num_layers = 3, text_dim = 64)
    return types.SimpleNamespace(transformer = dit.to(dtype).eval())


def _run(pipe, dtype = torch.float32):
    g = torch.Generator().manual_seed(1)
    with torch.inference_mode():
        return pipe.transformer(
            torch.randn(1, 128, 4, 4, generator = g).to(dtype),
            torch.tensor([500.0]),
            torch.randn(1, 7, 64, generator = g).to(dtype),
            return_dict = False,
        )[0]


def test_moss_image_attends_in_float16_close_to_float32(turing):
    pipe = _pipe()
    exact = _run(pipe)
    assert fp16.install_image(pipe, "cuda")
    half = _run(pipe)
    assert fp16.CALLS[0] == 3 + 2  # three blocks and the two text blocks
    assert half.dtype == torch.float32
    assert (half - exact).norm() / exact.norm() < 2e-3
    fp16.uninstall()
    assert torch.equal(_run(pipe), exact) and fp16.CALLS[0] == 5


def test_large_values_do_not_overflow(turing):
    pipe = _pipe()
    with torch.no_grad():
        for block in pipe.transformer.layers:
            block.proj["v"].weight.mul_(1e6)
            block.proj["o"].weight.mul_(1e-6)
    exact = _run(pipe)
    assert fp16.install_image(pipe, "cuda")
    half = _run(pipe)
    assert fp16.CALLS[0] and torch.isfinite(half).all()
    assert (half - exact).norm() / exact.norm() < 2e-3


def test_moss_norm_bound_covers_every_block(turing):
    pipe = _pipe()
    dim = 128
    assert fp16.largest_value(pipe.transformer) == pytest.approx(math.sqrt(dim))
    with torch.no_grad():
        pipe.transformer.layers[1].q_norm.weight[5] = -900.0
        pipe.transformer.layers[1].k_norm.weight[5] = 700.0
    # longest_q * longest_k / sqrt(dim)
    assert fp16.largest_value(pipe.transformer) == pytest.approx(900 * 700 * math.sqrt(dim))
    assert not fp16.install_image(pipe, "cuda")


@pytest.mark.parametrize("case", ["card", "switch", "speed off", "float16", "unknown model"])
def test_other_loads_keep_their_attention(turing, monkeypatch, case):
    pipe, off = _pipe(torch.float16 if case == "float16" else torch.float32), False
    if case == "card":
        monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": False)
    elif case == "switch":
        monkeypatch.setenv(fp16.FP16_ATTENTION_ENV, "0")
    elif case == "speed off":
        off = True
    elif case == "unknown model":
        pipe.transformer = torch.nn.Linear(2, 2)
    before = moss.dispatch_attention_fn
    assert not fp16.install_image(pipe, "cuda", explicit_off = off)
    assert moss.dispatch_attention_fn is before


@pytest.mark.parametrize(
    "checked, half", [(torch.float16, True), (torch.bfloat16, False), (None, False)]
)
def test_a_routed_int8_kernel_gets_the_dtype_it_was_checked_for(turing, monkeypatch, checked, half):
    from core.inference import diffusion_int8_attention_dispatch as dispatch

    pipe = _pipe()
    exact = _run(pipe)
    for block in pipe.transformer.layers:
        block.processor._attention_backend = route = dispatch.Int8Route(None, 1, checked, 0, 128)
        if checked is None:
            del route.dtype
    assert fp16.install_image(pipe, "cuda")
    seen, stock = [], dispatch.routed_dispatch_attention_fn
    monkeypatch.setattr(
        dispatch,
        "routed_dispatch_attention_fn",
        lambda q, k, v, *a, **kw: (
            seen.append((q.dtype, kw["backend"])) or stock(q, k, v, *a, **{**kw, "backend": None})
        ),
    )
    out = _run(pipe)
    routed = [dtype for dtype, backend in seen if isinstance(backend, dispatch.Int8Route)]
    assert routed == [torch.float16 if half else torch.float32] * 3
    assert (out - exact).norm() / exact.norm() < 2e-3


def test_every_image_load_puts_the_shared_attention_back(turing):
    from pathlib import Path

    from core.inference import diffusion

    pipe = _pipe()
    before = moss.dispatch_attention_fn
    assert fp16.install_image(pipe, "cuda")
    assert moss.dispatch_attention_fn is not before
    # A load of a model that is not in the table must not leave the wrapper of the previous one.
    assert not fp16.install_image(types.SimpleNamespace(transformer = torch.nn.Linear(2, 2)), "cuda")
    assert moss.dispatch_attention_fn is before
    source = Path(diffusion.__file__).read_text(encoding = "utf-8")
    assert source.count("install_fp16_attention(") == 1
