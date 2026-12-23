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


def _load(pipe):
    from core.inference.diffusion_autoopt import patches

    target = types.SimpleNamespace(torch_device = "cuda", dtype = torch.float32)
    ctx = patches.PatchContext(pipe = pipe, target = target, device = "cuda", explicit_off = False)
    return patches.install_stage(patches.STAGE_LOAD, ctx).get("moss_fp16_attn")


def test_unload_puts_the_shared_attention_back(turing):
    from core.inference import diffusion
    before = moss.dispatch_attention_fn
    for _ in range(2):
        assert _load(_pipe())
        assert moss.dispatch_attention_fn is fp16._attention
        diffusion._uninstall_fused_dit_patches()
        assert moss.dispatch_attention_fn is before


@pytest.mark.parametrize("case", ["meta", "nan", "over the limit"])
def test_a_load_without_a_proven_bound_keeps_float32(turing, case):
    pipe = _pipe()
    norm = pipe.transformer.layers[0].q_norm
    if case == "meta":
        norm.to("meta")
    else:
        with torch.no_grad():
            norm.weight[3] = math.nan if case == "nan" else 1e4
    before = moss.dispatch_attention_fn
    assert _load(pipe) is False
    assert moss.dispatch_attention_fn is before


@pytest.mark.parametrize("bad", [0.0, 1e-38, 3e38, math.inf, -math.inf, math.nan])
def test_value_edge_cases_match_float32(turing, bad):
    from core.inference import diffusion_int8_attention_dispatch as dispatch

    g = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(1, 9, 2, 32, generator = g) for _ in range(3))
    v[:, :, 1] = 0.0 if bad == 0.0 else v[:, :, 1] * 1e-3
    v[0, 4, 1, 7] = bad
    exact = dispatch.routed_dispatch_attention_fn(q, k, v)
    half = fp16._attention(q, k, v)
    assert fp16.CALLS[0] == 1
    # one scale per head: the other head never notices
    assert (half[:, :, 0] - exact[:, :, 0]).norm() / exact[:, :, 0].norm() < 2e-3
    if math.isfinite(bad):
        assert torch.isfinite(half).all()
        assert torch.allclose(half, exact, rtol = 0.02, atol = 2e-3 * float(v.abs().max()))
    else:
        assert not torch.isfinite(half[~torch.isfinite(exact)]).any()


def test_a_lora_on_the_attention_keeps_the_bound(turing):
    peft = pytest.importorskip("peft")
    pipe = _pipe()
    bound = fp16.largest_value(pipe.transformer)
    config = peft.LoraConfig(r = 4, target_modules = ["q", "k", "v", "o"], init_lora_weights = False)
    peft.inject_adapter_in_model(config, pipe.transformer)
    with torch.no_grad():
        for name, weight in pipe.transformer.named_parameters():
            if "lora_B" in name:
                weight.mul_(300)
    exact = _run(pipe)
    assert fp16.largest_value(pipe.transformer) == bound
    assert fp16.install_image(pipe, "cuda")
    half = _run(pipe)
    assert fp16.CALLS[0] == 5
    assert (half - exact).norm() / exact.norm() < 1e-2
