# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The memory check before a render prices a ControlNet at what its forward adds to the steps, not at a second picture,
so a request that fits is not refused."""

from __future__ import annotations

import dataclasses
import types

import pytest

import core.inference.diffusion_memory as dm
from core.inference import diffusion as diff
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_memory import DeviceMemory

from .test_diffusion_backend import _load_into, fake_runtime  # noqa: F401
from .test_diffusion_qwen_edit_multi_image import _png

# The configs of Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro and InstantX/Qwen-Image-ControlNet-Union.
FLUX = dict(num_layers = 5, num_single_layers = 10, num_attention_heads = 24, attention_head_dim = 128)
QWEN = dict(num_layers = 5, num_attention_heads = 24, attention_head_dim = 128)
SDXL = dict(layers_per_block = 2, num_attention_heads = None, attention_head_dim = [5, 10, 20])
# RTX 4060 Ti 16 GB with the FLUX.1 dev Q4 GGUF: what the check read before a 1024x1024 picture.
FREE, TOTAL = 9_759, 16_380
WINDOW = 1_944


class _Vae:
    """What the check reads of the real VAE: 256 px tiles, tiling and slicing."""

    tile_sample_min_height = tile_sample_min_width = 256
    use_tiling = use_slicing = False

    def enable_tiling(self, *args, **kwargs):
        self.use_tiling = True

    def disable_tiling(self):
        self.use_tiling = False

    def enable_slicing(self):
        self.use_slicing = True

    def disable_slicing(self):
        self.use_slicing = False


def _pipe(config, itemsize = 2):
    dtype = types.SimpleNamespace(itemsize = itemsize)
    return types.SimpleNamespace(
        controlnet = types.SimpleNamespace(config = types.SimpleNamespace(**config), dtype = dtype)
    )


def _check(
    free = FREE,
    family = "flux.1",
    calibrated = True,
    **kw,
):
    kw = {"width": 1024, "height": 1024, "controlnet": True, **kw}
    return dm.image_activation_verdict(
        device_memory = DeviceMemory("cuda", "cuda", "discrete_vram", free, TOTAL),
        family = family,
        vae_tile_side = 256,
        vae_sliced = True,
        calibrated_placement = calibrated,
        **kw,
    )


@pytest.fixture
def on_card(fake_runtime, tmp_path, monkeypatch):  # noqa: F811
    """A loaded Qwen-Image GGUF whose placement was sized to the card, and a ControlNet that streams."""
    (tmp_path / "model.gguf").write_bytes(b"x")
    backend = DiffusionBackend()
    _load_into(backend, tmp_path, base_repo = "Qwen/Qwen-Image", family_override = "qwen-image")
    backend._state = state = dataclasses.replace(backend._state, calibrated_placement = True)
    snapshot = lambda *a, **k: DeviceMemory("cuda", "cuda", "discrete_vram", FREE, TOTAL)  # noqa: E731
    for name in (
        "settled_snapshot_device_memory",
        "snapshot_device_memory",
        "reclaimable_snapshot_device_memory",
    ):
        monkeypatch.setattr(diff, name, snapshot)
    monkeypatch.setattr(diff, "_quadratic_attention", lambda *a, **k: False)
    monkeypatch.setattr(diff, "_controlnet_window_mib", lambda pipe: WINDOW)
    state.pipe.vae = _Vae()
    state.pipe.controlnet = _pipe(QWEN).controlnet

    def controlled(*a, **k):
        backend._cn_streams = True
        return state.pipe

    monkeypatch.setattr(backend, "_controlnet_pipe", controlled)
    return backend


def _generate(backend, side, **kwargs):
    return backend.generate(
        prompt = "a house",
        width = side,
        height = side,
        steps = 2,
        seed = 1,
        controlnet = ("qwen-union", _png(), "passthrough", 1.0, 0.0, 1.0),
        **kwargs,
    )


def test_a_controlnet_picture_that_fits_is_rendered(on_card):
    assert _generate(on_card, 1024)["images"]


def test_a_controlnet_picture_that_does_not_fit_is_still_refused(on_card):
    with pytest.raises(dm.ImageActivationShortfallError, match = "with ControlNet"):
        _generate(on_card, 2048)


def test_a_windows_controlnet_batch_is_priced_again_for_one_picture(on_card, monkeypatch):
    monkeypatch.setattr(diff, "_activation_guard_batch", lambda chunks: max(map(len, chunks)))
    priced = []
    check = diff.raise_on_image_activation_shortfall
    monkeypatch.setattr(
        diff,
        "raise_on_image_activation_shortfall",
        lambda **kw: priced.append((kw["batch_size"], kw["controlnet_mib"])) or check(**kw),
    )
    out = _generate(on_card, 1024, batch_size = 4)
    assert len(out["images"]) == 4 and out["seeds"] == [1, 2, 3, 4]
    assert priced == [(1, dm.controlnet_denoise_mib(_pipe(QWEN), 1024, 1024, 1) + WINDOW)]


@pytest.mark.parametrize("streams, quadratic", [(True, False), (False, False), (True, True)])
def test_the_request_price(streams, quadratic, monkeypatch):
    monkeypatch.setattr(diff, "_controlnet_window_mib", lambda pipe: WINDOW)
    price = diff._controlnet_request_mib(
        _pipe(FLUX), 1024, 1024, 1, streams = streams, quadratic = quadratic
    )
    own = dm.controlnet_denoise_mib(_pipe(FLUX), 1024, 1024, 1)
    # attention that needs memory by the square of the sequence keeps the whole-picture price
    assert price == (None if quadratic else own + (WINDOW if streams else 0))


def test_the_price_follows_blocks_size_batch_and_dtype():
    price = lambda config, side = 1024, batch = 1, itemsize = 2: dm.controlnet_denoise_mib(  # noqa: E731
        _pipe(config, itemsize), side, side, batch
    )
    # two copies of 15 (5) block outputs of (4096 + 512) tokens x 3072 x 2 bytes, and a fifth more
    assert price(FLUX) == 972 and price(QWEN) == 324
    assert price(FLUX, 768) < price(FLUX) < price(FLUX, 1536)
    assert price(FLUX, batch = 2) == pytest.approx(2 * price(FLUX), abs = 1)
    assert price(FLUX, itemsize = 4) == pytest.approx(2 * price(FLUX), abs = 1)
    assert price(SDXL) is None
    assert dm.controlnet_denoise_mib(object(), 1024, 1024, 1) is None


@pytest.mark.parametrize("config, family", [(FLUX, "flux.1"), (QWEN, "qwen-image")])
def test_the_check_charges_the_steps_and_not_a_second_picture(config, family):
    need = dm.controlnet_denoise_mib(_pipe(config), 1024, 1024, 1) + WINDOW
    plain = _check(family = family, controlnet = False)
    flat = _check(family = family)
    priced = _check(family = family, controlnet_mib = need)
    assert flat.action == dm.ACTIVATION_REFUSE and priced.action != dm.ACTIVATION_REFUSE
    assert priced.tiled_needed_mib == dm.DENOISE_MIB_PER_MEGAPIXEL + need
    assert plain.needed_mib == priced.needed_mib < flat.needed_mib
    # the budget still holds: one MiB less than the need is refused
    short = FREE - (priced.budget_mib - priced.tiled_needed_mib - dm.DEFAULT_BASE_OVERHEAD_MIB)
    assert _check(free = short, family = family, controlnet_mib = need).action != dm.ACTIVATION_REFUSE
    refused = _check(free = short - 1, family = family, controlnet_mib = need)
    assert refused.action == dm.ACTIVATION_REFUSE and "with ControlNet" in refused.message


@pytest.mark.parametrize("side, measured", [(1024, 2_718), (768, 2_631)])
def test_the_price_covers_the_measured_steps(side, measured):
    """RTX 4060 Ti, FLUX.1 dev Q4 GGUF with the streamed union ControlNet: peak above the weights before the decode."""
    need = dm.controlnet_denoise_mib(_pipe(FLUX), side, side, 1) + WINDOW
    priced = _check(width = side, height = side, controlnet_mib = need).tiled_needed_mib
    assert measured * 1.1 < priced < measured * 1.6


@pytest.mark.parametrize("free", [3_000, 6_000, FREE, 15_000])
@pytest.mark.parametrize("side", [768, 1024, 2048])
def test_sdxl_and_placements_not_sized_to_the_card_keep_their_price(free, side):
    kw = dict(free = free, width = side, height = side)
    sdxl = "sdxl stabilityai/stable-diffusion-xl-base-1.0"
    assert _check(family = sdxl, controlnet_mib = 5_000, **kw) == _check(family = sdxl, **kw)
    assert _check(calibrated = False, controlnet_mib = 5_000, **kw) == _check(calibrated = False, **kw)
    assert _check(controlnet = False, controlnet_mib = 5_000, **kw) == _check(controlnet = False, **kw)


def test_an_8_gb_card_is_still_refused_at_1024():
    need = dm.controlnet_denoise_mib(_pipe(FLUX), 1024, 1024, 1) + WINDOW
    card = DeviceMemory("cuda", "cuda", "discrete_vram", 7_900, 8_188)
    kw = dict(width = 1024, height = 1024, vae_tile_side = 256, vae_sliced = True)
    verdict = dm.image_activation_verdict(
        device_memory = card,
        family = "flux.1",
        calibrated_placement = True,
        controlnet = True,
        controlnet_mib = need,
        **kw,
    )
    assert verdict.action == dm.ACTIVATION_REFUSE
