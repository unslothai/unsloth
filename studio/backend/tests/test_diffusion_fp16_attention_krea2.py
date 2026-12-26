# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea-2 in float32 on Turing / Volta attends in float16, on one card and split over two (CPU, tiny model)."""

from __future__ import annotations

import math
import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "Krea2Transformer2DModel"):
    pytest.skip(reason = "needs a diffusers release that ships Krea 2", allow_module_level = True)

from core.inference import diffusion_flux3_half_attn as cards  # noqa: E402
from core.inference import diffusion_fp16_attention as fp16  # noqa: E402
from core.inference import diffusion_krea2_prefix_kv as pkv  # noqa: E402
from core.inference import diffusion_tp2 as tp2  # noqa: E402

TEXT, GRID, LAYERS, DIM, BLOCKS, HEAD_DIM = 12, 4, 3, 32, 3, 16


@pytest.fixture
def turing(monkeypatch):
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    for name in (fp16.FP16_ATTENTION_ENV, pkv.PREFIX_ENV, tp2.TP_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(fp16, "CALLS", [0])
    yield
    fp16.uninstall()


def _pipe(prefix = True, two_cards = False):
    torch.manual_seed(0)
    dit = diffusers.Krea2Transformer2DModel(
        in_channels = 8,
        num_layers = BLOCKS,
        attention_head_dim = HEAD_DIM,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        intermediate_size = 96,
        timestep_embed_dim = 16,
        text_hidden_dim = DIM,
        num_text_layers = LAYERS,
        text_num_attention_heads = 2,
        text_num_key_value_heads = 2,
        text_intermediate_size = 32,
        num_layerwise_text_blocks = 1,
        num_refiner_text_blocks = 1,
        axes_dims_rope = (4, 6, 6),
    ).eval()
    with torch.no_grad():
        for p in dit.parameters():
            p.normal_(0, 0.05)
    if prefix:
        assert pkv.install(dit) == BLOCKS
    if two_cards:
        tp2.install(dit, [torch.device("cpu")] * 2)
    return types.SimpleNamespace(transformer = dit)


def _run(pipe, valid = 7):
    g = torch.Generator().manual_seed(1)
    mask = torch.zeros(1, TEXT, dtype = torch.bool)
    mask[:, :valid] = True
    hh, ww = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing = "ij")
    img = torch.stack([torch.zeros_like(hh), hh, ww], dim = -1).reshape(-1, 3)
    with torch.no_grad():
        return pipe.transformer(
            hidden_states = torch.randn(1, GRID * GRID, 8, generator = g),
            encoder_hidden_states = torch.randn(1, TEXT, LAYERS, DIM, generator = g),
            timestep = torch.full((1,), 0.5),
            position_ids = torch.cat([torch.zeros(TEXT, 3, dtype = img.dtype), img]),
            encoder_attention_mask = mask,
            return_dict = False,
        )[0]


@pytest.mark.parametrize("two_cards", [False, True])
@pytest.mark.parametrize("prefix", [False, True])
def test_krea2_attends_in_float16_close_to_float32(turing, prefix, two_cards):
    pipe = _pipe(prefix, two_cards)
    exact = _run(pipe)
    assert fp16.install_image(pipe, "cuda")
    half = _run(pipe)
    # every block on every card, and the two text blocks
    assert fp16.CALLS[0] == BLOCKS * (1 + two_cards) + 2
    assert half.dtype == torch.float32
    assert (half - exact).norm() / exact.norm() < 2e-3
    fp16.uninstall()
    assert torch.equal(_run(pipe), exact)


def test_grouped_queries_scale_each_value_head_for_its_own_group(turing):
    from core.inference.diffusion_int8_attention_dispatch import original_dispatch

    stock, g = original_dispatch(), torch.Generator().manual_seed(2)
    q = torch.randn(2, 9, 4, HEAD_DIM, generator = g)
    k, v = torch.randn(2, 2, 9, 2, HEAD_DIM, generator = g).unbind(0)
    v = v * torch.tensor([1.0, 1e9]).view(1, 1, 2, 1)
    v[1, :, 0] = 0.0
    exact = stock(q, k, v, enable_gqa = True)
    half = fp16._attention(q, k, v, enable_gqa = True)
    assert fp16.CALLS[0] == 1
    error = (half - exact).norm(dim = (1, 3))
    assert (error <= 5e-3 * exact.norm(dim = (1, 3))).all()


@pytest.mark.parametrize("two_cards", [False, True])
def test_the_norm_bound_reads_one_plus_the_weight_of_every_block(turing, two_cards):
    pipe = _pipe()
    with torch.no_grad():
        attn = pipe.transformer.transformer_blocks[1].attn
        attn.norm_q.weight[5], attn.norm_k.weight[5] = -101.0, 199.0
    if two_cards:
        tp2.install(pipe.transformer, [torch.device("cpu")] * 2)
    # longest_q * longest_k / sqrt(head_dim)
    assert fp16.largest_value(pipe.transformer) == pytest.approx(100 * 200 * math.sqrt(HEAD_DIM))
    assert not fp16.install_image(pipe, "cuda")


def test_a_load_installs_it_and_an_unload_removes_it(turing):
    from core.inference import diffusion
    from core.inference.diffusion_autoopt import patches

    module = diffusers.models.transformers.transformer_krea2
    before = module.dispatch_attention_fn
    target = types.SimpleNamespace(torch_device = "cuda", dtype = torch.float32)
    for off in (False, True):
        ctx = patches.PatchContext(pipe = _pipe(), target = target, device = "cuda", explicit_off = off)
        assert patches.install_stage(patches.STAGE_LOAD, ctx).get("moss_fp16_attn") is not off
        assert (module.dispatch_attention_fn is fp16._attention) is not off
        diffusion._uninstall_fused_dit_patches()
        assert module.dispatch_attention_fn is before


def test_auto_keeps_float16_over_the_int8_kernel_on_a_t4(turing, monkeypatch):
    from core.inference import diffusion_int8_attention as int8
    from core.inference import diffusion_int8_attention_dispatch as dispatch

    monkeypatch.delenv(int8.INT8_ATTENTION_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    monkeypatch.setattr(int8, "_device_index", lambda dev: 0)
    monkeypatch.setattr(int8, "_is_rocm", lambda: False)
    reached = []
    monkeypatch.setattr(dispatch, "install_dispatch_route", lambda: reached.append(1) or 0)
    target = types.SimpleNamespace(device = "cuda", dtype = torch.float32)
    pipe = _pipe()
    for unset in (True, False):
        assert dispatch.install(pipe, target, speed_unset_only = unset) == 0
    assert not reached
    # a request by name, and float16 attention switched off, still reach the kernel's own checks
    dispatch.install(pipe, target, requested = int8.BACKEND)
    assert len(reached) == 1
    monkeypatch.setenv(fp16.FP16_ATTENTION_ENV, "0")
    dispatch.install(pipe, target)
    assert len(reached) == 2


@pytest.mark.parametrize(
    "cap, name, half",
    [
        ((7, 5), "Tesla T4", True),
        ((7, 5), "NVIDIA GeForce RTX 2080 Ti", True),
        ((7, 0), "Tesla V100-SXM2-16GB", True),
        ((7, 5), "NVIDIA GeForce GTX 1650", False),
        ((6, 1), "Tesla P100-PCIE-16GB", False),
        ((8, 0), "NVIDIA A100-SXM4-40GB", False),
        ((8, 6), "NVIDIA GeForce RTX 3060", False),
        ((8, 9), "NVIDIA L4", False),
        ((12, 0), "NVIDIA GeForce RTX 5090", False),
        ("rocm", "AMD Radeon RX 9070", False),
    ],
)
def test_only_cards_without_bf16_change(monkeypatch, cap, name, half):
    import core.inference.rocm_bf16 as rocm

    monkeypatch.delenv(fp16.FP16_ATTENTION_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *a: (8, 0) if cap == "rocm" else cap
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: name)
    monkeypatch.setattr(rocm, "is_rocm_torch", lambda t: cap == "rocm")
    monkeypatch.setattr(fp16, "CALLS", [0])
    module = diffusers.models.transformers.transformer_krea2
    pipe, before = _pipe(), module.dispatch_attention_fn
    exact = _run(pipe)
    try:
        assert fp16.install_image(pipe, "cuda") is half
        assert (module.dispatch_attention_fn is before) is not half
        got = _run(pipe)
        assert torch.equal(got, exact) is not half and (fp16.CALLS[0] > 0) is half
    finally:
        fp16.uninstall()


@pytest.mark.parametrize("case", ["prompt", "lora"])
def test_no_prompt_and_no_lora_gets_past_the_bound(turing, monkeypatch, case):
    """The norms fix the length of Q and K whatever they are fed, and V is scaled per call."""
    from core.inference import diffusion_int8_attention_dispatch as dispatch

    pipe = _pipe()
    bound = fp16.largest_value(pipe.transformer)
    if case == "lora":
        peft = pytest.importorskip("peft")
        config = peft.LoraConfig(
            r = 4, target_modules = ["to_q", "to_k", "to_v"], init_lora_weights = False
        )
        peft.inject_adapter_in_model(config, pipe.transformer)
        with torch.no_grad():
            for name, weight in pipe.transformer.named_parameters():
                if "lora_B" in name:
                    weight.mul_(1e6)
    else:
        with torch.no_grad():
            for block in pipe.transformer.transformer_blocks:
                for proj in (block.attn.to_q, block.attn.to_k, block.attn.to_v):
                    proj.weight.mul_(1e6)
    assert fp16.largest_value(pipe.transformer) == bound
    exact = _run(pipe)
    assert fp16.install_image(pipe, "cuda")
    seen, stock = [], dispatch.routed_dispatch_attention_fn

    def record(q, k, v, *a, **kw):
        out = stock(q, k, v, *a, **kw)
        lengths = [t.float().norm(dim = -1).amax() for t in (q, k)]
        seen.append(
            (
                q.dtype,
                float(lengths[0] * lengths[1] / math.sqrt(HEAD_DIM)),
                torch.isfinite(out).all(),
            )
        )
        return out

    monkeypatch.setattr(dispatch, "routed_dispatch_attention_fn", record)
    half = _run(pipe)
    assert len(seen) == BLOCKS + 2
    assert all(dtype == torch.float16 and finite for dtype, _, finite in seen)
    assert max(score for _, score, _ in seen) <= bound * 1.01
    assert torch.isfinite(half).all() and (half - exact).norm() / exact.norm() < 1e-2
