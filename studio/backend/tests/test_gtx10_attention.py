# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Attention on a GTX 10: float32 inside, float16 outside, and torch's own function on every other card."""

import inspect

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from core import _gtx10_attention as studio  # noqa: E402

G = studio.shared_module()

STOCK = F.scaled_dot_product_attention


@pytest.fixture(autouse = True)
def own_function(monkeypatch):
    monkeypatch.setattr(F, "scaled_dot_product_attention", STOCK)
    G._slow_half.cache_clear()
    yield
    G._slow_half.cache_clear()


def _cards(
    monkeypatch,
    *capabilities,
    hip = None,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = 0: capabilities[index])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = 0: f"Card {index}")
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)


@pytest.mark.parametrize(
    "capability, hip, taken",
    [
        ((6, 1), None, True),  # GTX 1050 to 1080 Ti
        ((5, 2), None, False),  # GTX 900
        ((6, 0), None, False),  # P100: quick in float16
        ((7, 0), None, False),
        ((7, 5), None, False),  # GTX 16, RTX 20
        ((8, 6), None, False),
        ((12, 0), None, False),
        ((6, 1), "6.4", False),  # not an NVIDIA build
    ],
)
def test_only_a_gtx10_gets_another_attention_function(monkeypatch, capability, hip, taken):
    _cards(monkeypatch, capability, hip = hip)
    assert studio.attend_in_float32_on_gtx10() is taken
    # Not even a wrapper elsewhere: nothing is asked per call.
    assert (F.scaled_dot_product_attention is STOCK) is not taken


def test_the_card_of_the_load_decides_and_a_second_load_wraps_nothing(monkeypatch):
    _cards(monkeypatch, (8, 6), (6, 1))
    assert studio.attend_in_float32_on_gtx10(0) is False
    assert F.scaled_dot_product_attention is STOCK
    assert studio.attend_in_float32_on_gtx10(1) is True
    once = F.scaled_dot_product_attention
    assert studio.attend_in_float32_on_gtx10(1) is True
    assert F.scaled_dot_product_attention is once and once.__wrapped__ is STOCK


def test_a_load_without_pytorch_does_not_import_it(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)
    assert studio.attend_in_float32_on_gtx10(0) is False


@pytest.mark.parametrize("name", ["diffusion", "video"])
def test_a_load_asks_for_its_own_card(name):
    import importlib

    source = inspect.getsource(importlib.import_module(f"core.inference.{name}"))
    asked = 'attend_in_float32_on_gtx10(kwargs.get("gpu_ordinal"), logger)'
    assert source.count(asked) == 1
    assert source.index("ensure_triton_builds(\n") < source.index(asked)


def test_studio_and_the_package_share_one_file():
    from pathlib import Path
    assert Path(G.__file__).parts[-2:] == ("unsloth", "_gtx10_attention.py")
    assert studio.shared_module() is G


@pytest.mark.parametrize(
    "file",
    [
        "training/diffusion_lora_trainer.py",
        "training/diffusion_ddp.py",
        "inference/video_ltx25_te_worker.py",
    ],
)
def test_picture_training_and_the_text_encoder_process_ask_too(file):
    from pathlib import Path
    source = (Path(studio.__file__).parent / file).read_text(encoding = "utf-8")
    assert (
        source.count("        attend_in_float32_on_gtx10()\n")
        + source.count("\n    attend_in_float32_on_gtx10()\n")
        == 1
    )


@pytest.mark.parametrize("half", [False, True])
def test_chunked_vae_attention_still_sees_the_call(monkeypatch, half):
    from core.inference import diffusion_vae_attn_chunked as chunked

    monkeypatch.setattr(chunked, "fused_sdpa_available", lambda *qkv: False)
    monkeypatch.setattr(G, "_in_half", lambda *qkv: half)
    monkeypatch.setattr(F, "scaled_dot_product_attention", G.wrap(STOCK))
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 1, 28, 16, dtype = torch.float16) for _ in range(3))
    with torch.no_grad(), chunked.chunked_attention_mode(budget = 1) as mode:
        got = F.scaled_dot_product_attention(q, k, v, attn_mask = None, dropout_p = 0.0)
    assert mode.chunked == 1
    assert torch.allclose(got.float(), STOCK(q.float(), k.float(), v.float()), atol = 2e-3)


@pytest.mark.parametrize(
    "error, full",
    [
        (torch.OutOfMemoryError("CUDA out of memory"), True),
        (RuntimeError("CUDA error: out of memory"), True),
        (RuntimeError("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED"), True),
        (RuntimeError("CUDA error: an illegal memory access was encountered"), False),
    ],
)
def test_the_file_knows_a_full_card_without_the_package(error, full):
    assert G.is_out_of_memory.__module__ == G.__name__
    assert G.is_out_of_memory(error) is full
