# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The SDXL latent cache opens and resizes each photo once, however many crops it plans."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from core.training import diffusion_lora_trainer as sdxl
from core.training.diffusion_train_common import DiffusionLoraConfig, _plan_cache_variants


class _PixelVae:
    """Its latents are the pixels, so any change of a crop shows."""

    def encode(self, pixels):
        return SimpleNamespace(latent_dist = SimpleNamespace(mean = pixels, std = pixels * 0.5))


def _pictures(folder):
    rng = np.random.default_rng(0)

    def noise(h, w, c):
        return rng.integers(0, 256, (h, w, c) if c > 1 else (h, w), dtype = np.uint8)

    exif = Image.Exif()
    exif[0x0112] = 6
    items = {
        "wide.png": (Image.fromarray(noise(70, 111, 3)), {}),
        "tall.jpg": (Image.fromarray(noise(131, 77, 3)), {}),
        "rotated.jpg": (Image.fromarray(noise(80, 120, 3)), {"exif": exif}),
        "alpha.png": (Image.fromarray(noise(90, 91, 4), "RGBA"), {}),
        "grey.png": (Image.fromarray(noise(65, 200, 1)), {}),
        "palette.png": (Image.fromarray(noise(100, 73, 3)).quantize(16), {}),
        "small.png": (Image.fromarray(noise(20, 31, 3)), {}),
        "exact.png": (Image.fromarray(noise(64, 64, 3)), {}),
    }
    for name, (img, kw) in items.items():
        img.save(folder / name, **kw)
    return [str(folder / name) for name in items]


def _cfg(folder, **kw):
    base = dict(
        base_model = "stabilityai/stable-diffusion-xl-base-1.0",
        data_dir = str(folder),
        output_dir = str(folder / "out"),
        resolution = 64,
    )
    return DiffusionLoraConfig(**{**base, **kw})


def _build(
    paths,
    cfg,
    canvases = None,
    should_stop = lambda: False,
):
    return sdxl._build_sdxl_latent_cache(
        _PixelVae(), 0.5, paths, cfg, "cpu", torch.float32, None, should_stop, canvases = canvases
    )


def _count_opens(monkeypatch):
    opened = []
    real = Image.open
    monkeypatch.setattr(Image, "open", lambda p, *a, **k: opened.append(str(p)) or real(p, *a, **k))
    return opened


def test_each_photo_is_opened_once(monkeypatch, tmp_path):
    paths = _pictures(tmp_path)
    cfg = _cfg(tmp_path, cache_variants = 4)
    opened = _count_opens(monkeypatch)
    cache = _build(paths, cfg)
    assert [len(v) for v in cache] == [4] * len(paths)
    assert opened == paths


@pytest.mark.parametrize("center_crop", [False, True])
@pytest.mark.parametrize("random_flip", [False, True])
@pytest.mark.parametrize("bucketed", [False, True])
def test_the_cache_equals_one_decode_per_crop(tmp_path, center_crop, random_flip, bucketed):
    paths = _pictures(tmp_path)
    cfg = _cfg(tmp_path, cache_variants = 4, center_crop = center_crop, random_flip = random_flip)
    canvases = [((96, 48), (48, 96), (64, 64))[i % 3] for i in range(len(paths))]
    canvases = canvases if bucketed else None
    cache = _build(paths, cfg, canvases)
    plan = _plan_cache_variants(len(paths), 4, center_crop, random_flip, cfg.seed)
    assert [len(v) for v in cache] == [len(v) for v in plan]
    for i, path in enumerate(paths):
        canvas = canvases[i] if bucketed else 64
        for (a, b, time_ids), (left, top, flip) in zip(cache[i], plan[i]):
            pixels, ids = sdxl._load_image_tensor_planned(
                path, canvas, center_crop, left, top, flip
            )
            assert time_ids == ids
            assert torch.equal(a, pixels.unsqueeze(0) * 0.5)
            assert torch.equal(b, pixels.unsqueeze(0) * 0.5 * 0.5)


def test_a_broken_photo_stops_at_its_own_turn(tmp_path):
    paths = _pictures(tmp_path)
    (tmp_path / "broken.jpg").write_bytes(b"not a picture")
    paths.insert(2, str(tmp_path / "broken.jpg"))
    turns = []
    with pytest.raises(OSError, match = "broken.jpg"):
        _build(paths, _cfg(tmp_path), should_stop = lambda: turns.append(1) and False)
    assert len(turns) == 2
