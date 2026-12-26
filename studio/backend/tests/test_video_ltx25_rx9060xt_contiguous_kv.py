# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers.models.attention_dispatch import (  # noqa: E402
    AttentionBackendName,
    _AttentionBackendRegistry,
)

from core.inference import diffusion_attention as da  # noqa: E402
from core.inference import video_ltx25  # noqa: E402

from . import test_video_batch_ltx25 as ltx  # noqa: E402
from .test_video_batch_ltx25 import _clip, _solo, saved  # noqa: E402, F401

LAYERS, FULL_SIZE_STEPS = 2, 3
TARGET = SimpleNamespace(
    device = "cuda", torch_device = "cuda:0", ordinal = 0, backend = "rocm", dtype = torch.float32
)
# Keys + values, 1280x704x121: 16x22x40 tokens, 32 heads of 128, bf16.
REAL_TOKENS, REAL_STRIDE = 14080, 32 * 128 * 2


@pytest.fixture
def backends(monkeypatch):
    table = _AttentionBackendRegistry._backends
    native = table[AttentionBackendName.NATIVE]
    monkeypatch.setitem(table, AttentionBackendName.NATIVE, getattr(native, "__wrapped__", native))
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {})
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_BYTES", {})
    monkeypatch.delenv(da.ROCM_CONTIGUOUS_KV_ENV, raising = False)
    monkeypatch.setattr(da, "_is_cuda_rocm", lambda target: True)
    monkeypatch.setattr(da, "guard_rocm_fused_sdpa", lambda *a, **k: ())
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(L2_cache_size = 4 << 20)
    )
    return table


def _calls(monkeypatch):
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(query, key, value, *args, **kwargs):
        if query.shape == key.shape:
            seen.append((key.shape[-2], key.is_contiguous(), value.is_contiguous()))
        return real(query, key, value, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    return seen


def _use_card(monkeypatch, pipe, arch, tokens):
    monkeypatch.setattr(da, "_rocm_gfx_arch", lambda target: arch)
    da.apply_attention_backend(pipe, None, target = TARGET)
    floor = da._ROCM_CONTIGUOUS_KV_BYTES.get(0)
    if floor is not None:
        heads_dim = 2 * 8 * 4  # the tiny model's heads x head dim, float32
        share = floor[0] / (2 * REAL_TOKENS * REAL_STRIDE)
        da._ROCM_CONTIGUOUS_KV_BYTES[None] = (
            int(share * 2 * tokens * heads_dim),
            heads_dim * floor[1] // REAL_STRIDE,
        )


@pytest.mark.parametrize("arch, dense", [("gfx1200", True), ("gfx1201", True), ("gfx1030", False)])
def test_the_full_size_steps_of_a_clip_read_dense_keys_and_values(
    monkeypatch,
    saved,  # noqa: F811
    backends,
    arch,
    dense,
):
    import numpy as np

    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1")
    backend = ltx._backend(monkeypatch, [])
    seen = _calls(monkeypatch)
    _solo(backend, "a cat on a sofa", 11, "stock")
    tokens = max(n for n, _k, _v in seen)
    full = LAYERS * FULL_SIZE_STEPS
    assert [c for c in seen if c[0] == tokens] == [(tokens, False, False)] * full
    half = [c for c in seen if c[0] < tokens]
    seen.clear()

    _use_card(monkeypatch, backend._state.pipe, arch, tokens)
    _solo(backend, "a cat on a sofa", 11, arch)
    assert [c for c in seen if c[0] == tokens] == [(tokens, dense, dense)] * full
    assert [c for c in seen if c[0] < tokens] == half
    (video, sound), (video_2, sound_2) = _clip(saved, "stock"), _clip(saved, arch)
    assert np.array_equal(video, video_2) and np.array_equal(sound, sound_2)


@pytest.mark.parametrize(
    "tokens, heads, copied",
    [
        (REAL_TOKENS, 32, True),
        (REAL_TOKENS // 4, 32, False),
        (16 * 16 * 24, 32, True),
        (4301, 32, True),
        (4096, 32, False),
        (15431, 56, False),
        (4608, 24, False),
    ],
    ids = [
        "LTX-2.5 1280x704 full size",
        "LTX-2.5 1280x704 half size",
        "LTX-2.5 768x512 full size",
        "Qwen-Image-2.1 1024x1024",
        "64 MiB",
        "MiniMax-H3 video",
        "FLUX.3 klein 1024x1024",
    ],
)
def test_the_real_sizes_on_an_rx_9060_xt(monkeypatch, backends, tokens, heads, copied):
    monkeypatch.setattr(da, "_rocm_gfx_arch", lambda target: "gfx1200")
    assert da.install_rocm_contiguous_kv(TARGET) is True
    da._ROCM_CONTIGUOUS_KV_BYTES[None] = da._ROCM_CONTIGUOUS_KV_BYTES[0]
    # Layout: (batch, tokens, heads, dim).
    k = torch.empty(1, tokens, heads, 128, dtype = torch.bfloat16, device = "meta")
    assert da._rocm_contiguous_kv_wanted(k, k) is copied
