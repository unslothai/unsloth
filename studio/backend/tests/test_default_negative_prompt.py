# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which checkpoint gets which default negative prompt; what a request does with it is tested per engine."""

import pytest

from core.inference import diffusion_families as images
from core.inference import video_families as videos


@pytest.mark.parametrize(
    "family, name, start",
    [
        ("qwen-image", "qwen-image-2512-Q4_K_M.gguf", "低分辨率，低画质"),
        ("qwen-image", "Qwen/Qwen-Image-2512", "低分辨率，低画质"),
        ("qwen-image", "Qwen/Qwen-Image", None),
        ("qwen-image-2.1", "Qwen/Qwen-Image-2.1", None),
        ("qwen-image-edit", "Qwen/Qwen-Image-Edit-2511", None),
        ("z-image", "Tongyi-MAI/Z-Image", None),
        ("krea-2", "krea/Krea-2-Raw", None),
        ("flux.3-klein-base", "black-forest-labs/flux-3-image-klein-base", None),
        ("chroma", "lodestones/Chroma1-HD", "This low quality greyscale"),
        ("lumina-2", "Alpha-VLLM/Lumina-Image-2.0", "blurry ugly bad"),
        ("hidream-i1", "HiDream-ai/HiDream-I1-Full", "bad ugly jpeg artifacts"),
        (
            "hunyuanimage-2.1",
            "hunyuanvideo-community/HunyuanImage-2.1-Diffusers",
            "low quality, bad",
        ),
        ("hunyuanimage-2.1", "hunyuanimage2.1-distilled-Q4_K_M.gguf", None),
        ("sdxl", "stabilityai/stable-diffusion-xl-base-1.0", "text, watermark"),
        (images.MOSS_IMAGE_FAMILY_NAME, "OpenMOSS-Team/MOSS-Image-SFT", "nsfw, worst quality"),
        (images.ANIMA_FAMILY_NAME, "anima-base-v1.0.safetensors", "worst quality, low quality"),
        (images.ANIMA_FAMILY_NAME, "anima-aesthetic-v1.0.safetensors", None),
    ],
)
def test_the_image_models_text(family, name, start):
    text = images.default_negative_prompt_for(images.detect_family("", family), name)
    assert (text or "")[: len(start or "")] == (start or "") and bool(text) is bool(start)


@pytest.mark.parametrize(
    "family, name, start",
    [
        ("ltx-2", "Lightricks/LTX-2", "blurry, low quality, still frame"),
        ("ltx-2", "ltx-2.3-22b-dev-Q4_K_M.gguf", "has_subtitles, has_blurbox"),
        ("ltx-2.5", "Lightricks/LTX-2.5-Diffusers", "has_subtitles, has_blurbox"),
        ("wan2.2-ti2v-5b", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "色调艳丽"),
        ("wan2.1-t2v-1.3b", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "色调艳丽"),
        ("wan2.1-t2v-14b", "Wan-AI/Wan2.1-T2V-14B-Diffusers", "色调艳丽"),
        ("wan2.2-t2v-a14b", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "色调艳丽"),
        ("hunyuanvideo-1.5", "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v", None),
        ("cosmos3-nano", "nvidia/Cosmos3-Nano", None),
        ("minimax-h3", "MiniMaxAI/MiniMax-H3", None),
    ],
)
def test_the_video_models_text(family, name, start):
    text = videos.default_negative_prompt_for(videos.detect_video_family("", family), name)
    assert (text or "")[: len(start or "")] == (start or "") and bool(text) is bool(start)
