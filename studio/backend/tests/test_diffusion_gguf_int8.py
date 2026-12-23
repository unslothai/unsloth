# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which GGUF image models Auto runs through the INT8 kernels."""

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_gguf_int8 as gi8
import core.inference.diffusion_transformer_quant as tq
from core.inference.diffusion_families import _FAMILIES, family_gguf_loadable

FAMILY = "flux.3-klein"
_BY_NAME = {fam.name: fam for fam in _FAMILIES}


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(gi8.GGUF_INT8_ENV, raising = False)
    monkeypatch.delenv(tq.INT8_CONVROT_ENV, raising = False)


def _target(**kwargs):
    base = {"device": "cuda", "backend": "cuda", "dtype": torch.bfloat16}
    return types.SimpleNamespace(**{**base, **kwargs})


@pytest.mark.parametrize(
    "gguf_name, taken",
    [
        ("m-Q4_K_M.gguf", True),
        ("m-UD-Q4_K_XL.gguf", True),
        ("m-Q3_K_M.gguf", True),
        ("m-UD-Q2_K_XL.gguf", True),
        ("m-Q5_K_M.gguf", False),
        ("m-Q6_K.gguf", False),
        ("m-Q8_0.gguf", False),
        ("m-BF16.gguf", False),
        ("m.gguf", False),
    ],
)
def test_only_four_bits_and_narrower(gguf_name, taken):
    fam = _BY_NAME[FAMILY]
    assert gi8.takes(fam, _target(), gguf_name, None) is taken


def test_only_a_family_with_compared_pictures_leaves_the_stored_path():
    name, loadable = "m-Q4_K_M.gguf", [f for f in _FAMILIES if family_gguf_loadable(f)]
    taken = {f.name for f in loadable if gi8.takes(f, _target(), name, f.base_repo)}
    assert taken == {"flux.3-klein", "z-image"}


@pytest.mark.parametrize(
    "base, taken",
    [
        ("Tongyi-MAI/Z-Image-Turbo", True),
        ("unsloth/Z-Image-Turbo", True),
        ("Tongyi-MAI/Z-Image", False),
        ("unsloth/Z-Image-GGUF", False),
    ],
)
def test_z_image_leaves_the_stored_path_as_turbo_only(base, taken):
    assert gi8.takes(_BY_NAME["z-image"], _target(), "m-Q4_K_M.gguf", base) is taken


def test_every_other_card_format_and_family_keeps_the_gguf(monkeypatch):
    name, fam = "m-Q4_K_M.gguf", _BY_NAME[FAMILY]
    assert gi8.takes(fam, _target(), name, None)
    assert not gi8.takes(fam, _target(backend = "rocm"), name, None)
    assert not gi8.takes(fam, _target(device = "mps"), name, None)
    assert not gi8.takes(fam, _target(dtype = torch.float16), name, None)
    assert not gi8.takes(_BY_NAME["sdxl"], _target(), name, None)
    monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
    assert not gi8.takes(fam, _target(), name, None)
