# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import io
import struct

import pytest

from core.inference.diffusion_conditioning import LocalizedEdit, decode_condition_images
from core.inference.diffusion_families import detect_family

Image = pytest.importorskip("PIL.Image")
RAW = (85, 170, 120)
SRGB = (40, 172, 115)


@pytest.fixture()
def profiles(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CONDITION_ICC", raising = False)
    cms = pytest.importorskip("PIL.ImageCms")
    # Same transfer curves as sRGB, Display P3 colorants in D50 XYZ (s15Fixed16).
    srgb = cms.ImageCmsProfile(cms.createProfile("sRGB")).tobytes()
    p3 = bytearray(srgb)
    xyz = {
        b"rXYZ": (33759, 15807, -69),
        b"gXYZ": (19135, 45367, 2745),
        b"bXYZ": (10296, 4363, 51385),
    }
    for i in range(struct.unpack_from(">I", p3, 128)[0]):
        tag, offset, _ = struct.unpack_from(">4sII", p3, 132 + 12 * i)
        if tag in xyz:
            struct.pack_into(">iii", p3, offset + 8, *xyz[tag])
    return bytes(p3), srgb


def _upload(profile, color = RAW):
    buf = io.BytesIO()
    image = Image.new("RGBA" if len(color) == 4 else "RGB", (320, 192), color)
    image.save(buf, "PNG", icc_profile = profile)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize("name", ["flux.3-klein", "minimax-h3-image", "qwen-image-2.1"])
def test_edit_inputs_match_preview(name, profiles, monkeypatch):
    p3, srgb = profiles
    fam = detect_family("", override = name)
    tagged = _upload(p3)
    source, ref = decode_condition_images(fam, tagged, [tagged])
    for image in (source, ref):
        assert image.getpixel((32, 32))[:3] == pytest.approx(SRGB, abs = 1)
    for profile in (None, srgb, b"invalid"):
        assert decode_condition_images(fam, _upload(profile), [])[0].getpixel((0, 0))[:3] == RAW
    monkeypatch.setenv("UNSLOTH_CONDITION_ICC", "0")
    assert decode_condition_images(fam, tagged, [])[0].getpixel((0, 0))[:3] == RAW


def test_qwen_alpha_and_mask_survive(profiles):
    p3, _ = profiles
    fam = detect_family("", override = "qwen-image-2.1")
    layer = LocalizedEdit("mask", _upload(p3, (128, 128, 128)))
    source, mask = decode_condition_images(fam, _upload(p3, (*RAW, 97)), [], layer)
    assert source.getpixel((0, 0))[3] == 97
    assert mask.getpixel((0, 0)) == (255, 255, 255)
    assert source.getpixel((0, 0))[:3] == pytest.approx(SRGB, abs = 1)


def test_h3_reference_and_keyframe_match_preview(profiles):
    from core.inference.diffusion import decode_b64_image_sized
    from core.inference.video import VideoBackend
    from core.inference.video_families import detect_video_family

    fam = detect_video_family("", override = "minimax-h3")
    upload = _upload(profiles[0])
    stored, size = decode_b64_image_sized(upload)
    for pool in (None, [(upload, size, stored)]):
        refs = VideoBackend._resolve_references(
            fam, "ref2va", "diffusers", [upload], None, None, None, 768, 448, decoded_images = pool
        )
        assert refs.images[0].getpixel((32, 32)) == pytest.approx(SRGB, abs = 1)
        assert stored.getpixel((32, 32)) == RAW
    first, last, *_ = VideoBackend._resolve_keyframes(fam, "fl2va", upload, upload, 768, 448)
    for image in (first, last):
        assert image.getpixel((32, 32)) == pytest.approx(SRGB, abs = 1)


@pytest.mark.parametrize("enhancer", ["flux", "h3"])
def test_default_prompt_references_match_srgb(profiles, monkeypatch, enhancer):
    if enhancer == "flux":
        from core.inference import flux3_prompt_upsampler as module
    else:
        pytest.importorskip("torch")
        from core.inference import h3_image_prompt_enhancer as module
        monkeypatch.setattr(module, "REFERENCE_MEGAPIXELS", 320 * 192 / 1024**2)
    # Compare after the actual JPEG or PNG round trip.
    for alpha in ((), (143,)):
        tagged = module.prepare_references([_upload(profiles[0], RAW + alpha)])[0]
        control = module.prepare_references([_upload(None, SRGB + alpha)])[0]
        with Image.open(io.BytesIO(tagged)) as got, Image.open(io.BytesIO(control)) as expected:
            assert got.getpixel((32, 32)) == pytest.approx(expected.getpixel((32, 32)), abs = 2)
