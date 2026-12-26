# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    assert taken == {
        "flux.3-klein",
        "flux.3-klein-base",
        "flux.2-klein",
        "qwen-image-2.1",
        "z-image",
        "qwen-image",
        "qwen-image-edit",  # its base is Edit 2511
        "flux.1-kontext",  # flux.1 is asked by its default base here, schnell
    }


@pytest.mark.parametrize(
    "family, base, gguf_name, taken",
    [
        ("flux.2-klein", "black-forest-labs/FLUX.2-klein-4B", "flux-2-klein-4b-Q4_K_M.gguf", True),
        ("flux.2-klein", None, "flux-2-klein-4b-Q4_K_M.gguf", True),
        ("flux.2-klein", "black-forest-labs/FLUX.2-klein-9B", "m-Q4_K_M.gguf", True),
        # the download plan asks before the base is known
        ("flux.2-klein", None, "flux-2-klein-9b-Q4_K_M.gguf", True),
        ("flux.2-klein", None, "flux-2-klein-base-9b-Q4_K_M.gguf", True),
        # the KV model takes the 9B's text encoder and VAE; only its name tells it apart
        (
            "flux.2-klein",
            "black-forest-labs/FLUX.2-klein-9B",
            "flux-2-klein-9b-kv-Q4_K_M.gguf",
            False,
        ),
        ("flux.2-klein", "black-forest-labs/FLUX.2-klein-9b-kv", "m-Q4_K_M.gguf", False),
        ("flux.2-klein", "/models/FLUX.2-klein-base-4B", "m-Q4_K_M.gguf", True),
        ("flux.2-klein", "black-forest-labs/FLUX.2-klein-base-9B", "m-Q4_K_M.gguf", True),
        ("flux.1", "black-forest-labs/FLUX.1-schnell", "flux1-schnell-Q4_K_M.gguf", False),
        ("flux.1", "black-forest-labs/FLUX.1-schnell", "m-Q4_K_M.gguf", False),
        ("flux.1", "black-forest-labs/FLUX.1-dev", "flux1-schnell-Q4_K_M.gguf", False),
        ("flux.1", None, "FLUX.1_schnell-Q4_K_M.gguf", False),
        # the default base of a dev file whose model card cannot be read
        ("flux.1", "black-forest-labs/FLUX.1-schnell", "flux1-dev-Q4_K_M.gguf", True),
        ("flux.1", "unsloth/FLUX.1-schnell", "flux1-dev-Q4_K_M.gguf", True),
        ("flux.1", "black-forest-labs/FLUX.1-schnell", "flux1-krea-dev-Q4_K_M.gguf", False),
        ("flux.1", "black-forest-labs/FLUX.1-dev", "flux1-dev-Q4_K_M.gguf", True),
        ("flux.1-kontext", "black-forest-labs/FLUX.1-Kontext-dev", "m-Q4_K_M.gguf", True),
        # FLUX.1-Krea-dev is a member of flux.1; either name is enough, whatever the other one says
        ("flux.1", "black-forest-labs/FLUX.1-Krea-dev", "m-Q4_K_M.gguf", False),
        ("flux.1", "black-forest-labs/FLUX.1-dev", "flux1-krea-dev-Q4_K_M.gguf", False),
        ("flux.1", None, "FLUX.1_Krea_dev-Q4_K_M.gguf", False),
        # a parent folder does not name the model
        ("flux.1", "/home/krea/models/FLUX.1-dev", "flux1-dev-Q4_K_M.gguf", True),
        ("qwen-image-2.1", "Qwen/Qwen-Image-2.1", "m-Q4_K_M.gguf", True),
        ("qwen-image-2.1", "Qwen/Qwen-Image-2.1-Turbo", "m-Q4_K_M.gguf", True),
    ],
)
def test_a_family_member_without_compared_pictures_runs_as_stored(family, base, gguf_name, taken):
    assert gi8.takes(_BY_NAME[family], _target(), gguf_name, base) is taken


@pytest.mark.parametrize(
    "gguf_name, repo, own_base, taken",
    [
        ("m-Q4_K_M.gguf", "x/FLUX.2-klein-9B-GGUF", None, True),
        ("m-Q4_K_M.gguf", "x/FLUX.2_klein_9b_KV-GGUF", None, False),
        ("m-Q4_K_M.gguf", "x/some-files", "black-forest-labs/FLUX.2-klein-9b-kv", False),
        ("klein-9b-kv-Q4_K_M.gguf", "x/some-files", None, False),
    ],
)
def test_klein_9b_kv_beside_the_stock_9b_base_runs_as_stored(gguf_name, repo, own_base, taken):
    fam, base = _BY_NAME["flux.2-klein"], "black-forest-labs/FLUX.2-klein-9B"
    assert gi8.takes(fam, _target(), gguf_name, base, repo, own_base) is taken


@pytest.mark.parametrize(
    "family, base, repo, own_base",
    [
        ("flux.1", "black-forest-labs/FLUX.1-dev", "QuantStack/FLUX.1-Krea-dev-GGUF", None),
        ("flux.1", "black-forest-labs/FLUX.1-dev", "x/f", "black-forest-labs/FLUX.1-Krea-dev"),
        ("flux.1", "black-forest-labs/FLUX.1-dev", "city96/FLUX.1-schnell-gguf", None),
        ("qwen-image", "Qwen/Qwen-Image", "x/Qwen-Image-Flash-GGUF", None),
    ],
)
def test_a_member_named_by_its_repo_alone_runs_as_stored(family, base, repo, own_base):
    takes = lambda *names: gi8.takes(_BY_NAME[family], _target(), "m-Q4_K_M.gguf", base, *names)  # noqa: E731
    assert takes("x/f", None) and not takes(repo, own_base)


@pytest.mark.parametrize(
    "base",
    [
        "Tongyi-MAI/Z-Image-Turbo",
        "unsloth/Z-Image-Turbo",
        "Tongyi-MAI/Z-Image",
        "unsloth/Z-Image-GGUF",
    ],
)
def test_z_image_turbo_and_base_leave_the_stored_path(base):
    assert gi8.takes(_BY_NAME["z-image"], _target(), "m-Q4_K_M.gguf", base)


def test_every_other_card_format_and_family_keeps_the_gguf(monkeypatch):
    name, fam = "m-Q4_K_M.gguf", _BY_NAME[FAMILY]
    assert gi8.takes(fam, _target(), name, None)
    assert not gi8.takes(fam, _target(backend = "rocm"), name, None)
    assert not gi8.takes(fam, _target(device = "mps"), name, None)
    assert not gi8.takes(fam, _target(dtype = torch.float16), name, None)
    assert not gi8.takes(_BY_NAME["sdxl"], _target(), name, None)
    monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
    assert not gi8.takes(fam, _target(), name, None)
