# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One-row LTX decode keeps the same decoder calls and accumulation order."""

from types import SimpleNamespace

import pytest

from core.inference import video_ltx2_vae_tiles as vt

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "width,tw,frames,budgeted",
    [
        (40, 24, 25, True),
        (40, 19, 17, True),
        (40, 16, 17, True),
        (40, 24, 9, True),
        (40, 24, 17, False),
        (41, 16, 17, True),  # five tiles would retain too many columns
    ],
)
@torch.no_grad()
def test_deferred_columns(monkeypatch, dtype, width, tw, frames, budgeted):
    z = torch.randn(2, 3, frames, 6, width, generator = torch.Generator().manual_seed(171))
    calls, slabs = [], []

    def decode(part, temb, causal):
        calls.append((part.storage_offset(), temb, causal))
        # Edge values differ between tiles, as in a real decoder.
        return (part + part[..., :1]).to(dtype).contiguous(memory_format = torch.channels_last_3d)

    vae = SimpleNamespace(decoder = decode, spatial_compression_ratio = 1)
    monkeypatch.setenv(vt.DEFER_COLUMNS_ENV, "0")
    ref = vt._decode_tiles(vae, z, 5, False, 6, tw, budgeted)
    expected = calls.copy()
    calls.clear()
    original = torch.zeros_like

    def spy(tensor, **kwargs):
        result = original(tensor, **kwargs)
        if result.ndim == 5:
            slabs.append(result.shape[2])
        return result

    monkeypatch.setattr(torch, "zeros_like", spy)
    monkeypatch.setenv(vt.DEFER_COLUMNS_ENV, "1")
    got = vt._decode_tiles(vae, z, 5, False, 6, tw, budgeted)
    assert calls == expected
    assert got.is_contiguous() and got.dtype == dtype
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    if budgeted and frames >= 17 and dtype != torch.float32 and width == 40:
        assert sum(slabs) == frames and max(slabs) <= frames // 12
    else:
        assert not slabs
