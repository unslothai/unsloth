# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Several picked cards are one multi-GPU selection, not one card picked by free VRAM; the API says which splits keep
one-card bits and how to opt out of the others."""

from core.inference import diffusion_multigpu, diffusion_sequence_parallel
from models.inference import DiffusionLoadRequest, VideoLoadRequest


def _desc(model):
    return model.model_fields["gpu_ids"].description


def test_gpu_ids_descriptions_match_multigpu_placement():
    for model in (DiffusionLoadRequest, VideoLoadRequest):
        text = _desc(model)
        assert "Neither engine shards" not in text and "resolves to" not in text
        assert "most free VRAM is primary" in text
        assert "bit for bit" in text and "may differ" in text
        assert f"{diffusion_multigpu.BATCH_SPLIT_ENV}=0" in text
        # Wan video has a checked token-split plan too
        assert f"{diffusion_sequence_parallel.SP_ENV}=0" in text


def test_image_gpu_ids_description_names_unet_opt_out():
    assert f"{diffusion_multigpu.UNET_CFG_PARALLEL_ENV}=0" in _desc(DiffusionLoadRequest)
