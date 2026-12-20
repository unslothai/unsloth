# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native (sd.cpp) Chroma: T5-XXL alone through --t5xxl, the FLUX.1 VAE, real CFG."""

from __future__ import annotations

import pytest

from core.inference.diffusion_families import (
    detect_family_for_pick,
    family_sd_cpp_supported,
    sd_cpp_text_encoders_for,
)
from core.inference.sd_cpp_args import text_encoder_flags_for_family
from core.inference.sd_cpp_backend import (
    SdCppDiffusionBackend,
    _map_guidance,
    _negative_prompt_guidance_threshold,
)

from .test_sd_cpp_backend import _FakeEngine

_VAE = ("black-forest-labs/FLUX.1-schnell", "ae.safetensors")
# FLUX.1-schnell's T5-XXL: byte-identical to Chroma1-HD's text_encoder, and fetched through the unsloth mirror.
_TE = (
    ("black-forest-labs/FLUX.1-schnell", "text_encoder_2/model.safetensors.index.json", "t5xxl"),
    (
        "black-forest-labs/FLUX.1-schnell",
        "text_encoder_2/model-00001-of-00002.safetensors",
        "t5xxl_shard",
    ),
    (
        "black-forest-labs/FLUX.1-schnell",
        "text_encoder_2/model-00002-of-00002.safetensors",
        "t5xxl_shard",
    ),
)
_GGUFS = (
    ("silveroxides/Chroma-GGUF", "Chroma1-HD/Chroma1-HD-Q8_0.gguf"),
    ("silveroxides/Chroma-GGUF", "Chroma1-HD/Chroma1-HD-Q4_K_M.gguf"),
)


@pytest.mark.parametrize("repo, gguf", _GGUFS)
def test_the_gguf_maps_to_its_native_assets(repo, gguf):
    fam = detect_family_for_pick(repo, gguf, None)
    assert fam is not None and fam.name == "chroma"
    assert family_sd_cpp_supported(fam)
    assert fam.sd_cpp_vae == _VAE
    assert fam.sd_cpp_scheduler == "beta"
    assert sd_cpp_text_encoders_for(fam, repo, gguf) == _TE
    # no CLIP-L: Chroma conditions on T5-XXL only
    assert text_encoder_flags_for_family("chroma") == ("--t5xxl",)
    specs = SdCppDiffusionBackend(engine = _FakeEngine())._asset_specs(repo, gguf, fam)
    assert (*_VAE, "vae") in specs
    for te in _TE:
        assert te in specs


def test_chroma_runs_real_cfg():
    fam = detect_family_for_pick(
        "silveroxides/Chroma-GGUF", "Chroma1-HD/Chroma1-HD-Q8_0.gguf", None
    )
    # not guidance-distilled: guidance is the CFG scale, and a negative prompt needs cfg > 1
    assert _map_guidance(fam, 4.0) == (4.0, None)
    assert _map_guidance(fam, None) == (1.0, None)
    assert _negative_prompt_guidance_threshold(fam) == 1.0
