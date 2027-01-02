# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch-free helpers. A GGUF holds only the transformer, so DiffusionFamily names the base repo."""

from __future__ import annotations

import importlib.util
import json
import contextlib
import contextvars
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Sequence, Union
from utils.paths.path_utils import is_appledouble_metadata

from .diffusion_flow_shift import flux_mu_shift
from .fast_model_names import FULL_LENGTH_STEPS, fast_name_steps
from .family_name_match import (
    model_identity,
    name_key_in,
    normalize_family_name,
    token_in_name,
    token_length,
)
from .diffusion_nvfp4_flag import nvfp4_blocked
from .family_profile import AutoPrefer, ConvRotSpec, FamilyProfile


# The route matches these messages exactly for a 409, so both engines must raise them verbatim.
DIFFUSION_NOT_LOADED_MSG = "No diffusion model is loaded."
DIFFUSION_CANCELLED_MSG = "Diffusion generation was cancelled."


@dataclass(frozen = True)
class LoadIdentity:
    """repo_id alone is not enough: base_repo and family_override can change under one path."""

    repo_id: str
    base_repo: str
    family: str


def load_identity(repo_id, base_repo, family) -> LoadIdentity:
    return LoadIdentity(str(repo_id or ""), str(base_repo or ""), str(family or ""))


def normalize_load_lora_specs(loras) -> tuple[tuple[str, float], ...]:
    specs = []
    for entry in loras or ():
        try:
            lora_id, weight = entry
            weight = float(weight)
        except Exception:  # noqa: BLE001 - an unrecognised entry names no adapter
            continue
        if lora_id and weight:
            specs.append((str(lora_id), weight))
    return tuple(specs)


def format_load_lora_specs(specs) -> list[dict]:
    return [{"id": lora_id, "weight": weight} for (lora_id, weight) in specs or ()]


def load_lora_signature(specs) -> tuple:
    out = []
    for spec in specs or ():
        try:
            out.append((str(spec["id"]), float(spec["weight"])))
        except Exception:  # noqa: BLE001 - a malformed row names no adapter
            continue
    return tuple(out)


# Another quant of the same repo is the same LoadIdentity, so the queue pins the file too.
_pinned_checkpoint: contextvars.ContextVar = contextvars.ContextVar(
    "pinned_checkpoint", default = None
)


@contextlib.contextmanager
def pin_checkpoint(filename):
    token = _pinned_checkpoint.set((filename,))
    try:
        yield
    finally:
        _pinned_checkpoint.reset(token)


def require_pinned_checkpoint(loaded_id: LoadIdentity, loaded_filename) -> None:
    """Call under the same lock as the expected_load check."""
    pin = _pinned_checkpoint.get()
    if pin is not None and pin[0] != loaded_filename:
        raise DiffusionModelReplacedError(loaded_id, loaded_id)


class DiffusionModelReplacedError(RuntimeError):
    def __init__(self, expected: LoadIdentity, actual: LoadIdentity):
        super().__init__(
            f"The image model was replaced while this request waited "
            f"(expected {expected.repo_id!r}, loaded {actual.repo_id!r}); "
            "retry with fresh parameters."
        )
        self.expected = expected
        self.actual = actual


@dataclass(frozen = True)
class DiffusionFamily:
    name: str
    pipeline_class: str
    transformer_class: str
    base_repo: str
    cfg_kwarg: str = "guidance_scale"
    uses_negative_prompt: bool = True
    # (id substring, text) overrides; first match wins, None = none.
    default_negative_prompt: Optional[str] = None
    default_negative_prompt_variants: tuple[tuple[str, Optional[str]], ...] = field(
        default_factory = tuple
    )
    default_negative_prompt_workflows: tuple[str, ...] = ("txt2img",)
    uses_guidance: bool = True
    prompt_hint: Optional[str] = None
    denoiser_attr: str = "transformer"
    single_file_is_pipeline: bool = False
    pipeline_only: bool = False
    gguf_loadable: bool = True
    native_transformer_files_only: bool = False
    catalog_gguf_repo: Optional[str] = None
    pipeline_cuda_only: bool = False
    single_file_loadable: bool = True
    img2img_pipeline_class: Optional[str] = None
    inpaint_pipeline_class: Optional[str] = None
    redraws_itself: bool = False
    controlnet_pipeline_class: Optional[str] = None
    controlnet_model_class: Optional[str] = None
    # False for FLUX.2, which scales >1MP inputs to ~1MP, so it cannot drive outpaint.
    inpaint_preserves_size: bool = True
    edit: bool = False
    reference: bool = False
    # Never infer from reference: a reference family is not necessarily trained to edit.
    unified_edit: bool = False
    reference_edit: bool = False
    edit_output_size: bool = False
    # Trained for edits that put the source's own pixels back wherever nothing changed.
    restores_unchanged_areas: bool = False
    layer_count: int = 0
    layer_resolution: int = 640
    # Includes the init image; overflow is refused, never sliced.
    max_condition_images: int = 4
    condition_image_mode: str = "RGB"
    dimension_multiple: int = 16
    max_output_side: int = 2048
    max_output_pixels: int = 2048 * 2048
    reference_resolutions: tuple[int, ...] = field(default_factory = tuple)
    edit_output_resolution: Optional[int] = None
    comfy_flow_shift: Optional[float] = None
    comfy_flow_shift_variants: tuple[tuple[str, Optional[float]], ...] = field(
        default_factory = tuple
    )
    scheduler_overrides: tuple[tuple[str, Any], ...] = field(default_factory = tuple)
    comfy_shift_node: Optional[str] = None
    comfy_shift_node_variants: tuple[tuple[str, Optional[str]], ...] = field(default_factory = tuple)
    textual_inversion: Optional[str] = None
    transformer_config_variants: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = field(
        default_factory = tuple
    )
    max_condition_images_variants: tuple[tuple[str, int], ...] = field(default_factory = tuple)
    pipeline_class_variants: tuple[tuple[str, str], ...] = field(default_factory = tuple)
    # Same config, different weights: a GGUF of one variant must never get another's base transformer.
    checkpoint_variants: tuple[str, ...] = field(default_factory = tuple)
    condition_pixel_weight: float = 1.0
    reference_area: int = 0
    aliases: tuple[str, ...] = field(default_factory = tuple)
    fp16_incompatible: bool = False
    fp16_guard: Optional[str] = None
    supports_torch_compile: bool = True
    batched_forward: Optional[bool] = None
    # cudnn.benchmark picks VAE convolutions by timing, so one seed decodes differently per process.
    cudnn_benchmark: bool = False
    filter_reduction_configs: bool = False
    te_fp32_compute: bool = False
    # Encoder hidden sizes measured safe to hold as fp16 weights between fp32 kernels.
    te_fp16_weights: tuple[int, ...] = ()
    filter_reduction_configs_archs: tuple[Union[tuple[int, int], str], ...] = field(
        default_factory = tuple
    )
    prequant_repos: tuple[tuple[str, str], ...] = field(default_factory = tuple)
    prequant_variant_repos: tuple[tuple[str, str, str], ...] = field(default_factory = tuple)
    # Lowercased bases with different weights never inherit prequant_repos; variant rows still win.
    prequant_excluded_bases: tuple[str, ...] = field(default_factory = tuple)
    named_variant_bases: tuple[str, ...] = field(default_factory = tuple)
    # Preferred filenames; the derived name stays as fallback so older builds keep their artifact.
    prequant_filenames: tuple[tuple[str, ...], ...] = field(default_factory = tuple)
    # Layerwise-fp8 only; optional 4th element is the component name the hosted file was built as.
    te_prequant_repos: tuple[tuple[str, ...], ...] = field(default_factory = tuple)
    # Variant-base rows (FLUX.2 klein 9B): such a load resolves only these.
    te_prequant_variant_repos: tuple[tuple[str, str, str, str], ...] = field(default_factory = tuple)
    # Scheme for an UNSET text-encoder request, set only once measured; None keeps the released bf16 encoder.
    te_quant_auto: Optional[str] = None
    sd_cpp_vae: Optional[tuple[str, str]] = None
    hosted_bf16_vae: tuple[tuple[str, str, str], ...] = field(default_factory = tuple)
    sd_cpp_vae_format: Optional[str] = None
    # Apple Silicon only; set only for VAEs measured there.
    sd_cpp_metal_vae_conv_direct: bool = False
    sd_cpp_text_encoders: tuple[tuple[str, str, str], ...] = field(default_factory = tuple)
    sd_cpp_tokenizer: Optional[tuple[str, str]] = None
    mlx_model_config: Optional[str] = None
    mlx_model_config_by_base: tuple[tuple[str, str], ...] = field(default_factory = tuple)
    mlx_fp16_configs: tuple[str, ...] = field(default_factory = tuple)
    mlx_min_dense_bits: tuple[tuple[str, int], ...] = field(default_factory = tuple)
    sd_cpp_sampling_method: Optional[str] = None
    sd_cpp_flow_shift: Optional[float] = None
    sd_cpp_scheduler: Optional[str] = None
    sd_cpp_rng: Optional[str] = None
    # (id substring, shift) overrides under sd_cpp_scheduler; first match wins, None = sd.cpp's.
    sd_cpp_flow_shift_variants: tuple[tuple[str, Optional[float]], ...] = field(
        default_factory = tuple
    )
    # Literal in sd.cpp binaries that can run this family; release tags cannot tell.
    sd_cpp_arch_marker: Optional[str] = None
    # The arch marker proves text-to-image only; this literal marks a build that can EDIT.
    sd_cpp_edit_marker: Optional[str] = None
    sd_cpp_reference: bool = False
    sd_cpp_init_image: bool = False
    trainable: bool = False
    train_base_repos: tuple[str, ...] = field(default_factory = tuple)
    deploy_base_repo: Optional[str] = None
    deploy_base_repos: tuple[tuple[str, str], ...] = field(default_factory = tuple)
    label: Optional[str] = None
    profile: FamilyProfile = field(default_factory = FamilyProfile)

    def deploy_base_for(self, trained_base: str) -> str:
        key = canonical_base(trained_base).lower()
        for training_repo, inference_repo in self.deploy_base_repos:
            if canonical_base(training_repo).lower() == key:
                return inference_repo
        return self.deploy_base_repo or trained_base


# Near-tied norm-reduction configs make one seed render differently per process. (8, 6): RTX 30.
_REDUCTION_RACE_ARCHS: tuple[tuple[int, int], ...] = ((8, 0), (8, 6), (8, 9), (12, 0))
# FLUX.1 also races on (10, 0) archs, so one seed can denoise into different latents per process.
_FLUX1_REDUCTION_RACE_ARCHS: tuple[tuple[int, int], ...] = _REDUCTION_RACE_ARCHS + ((10, 0),)
_QWEN_REDUCTION_RACE_ARCHS: tuple[tuple[int, int], ...] = _REDUCTION_RACE_ARCHS + ((10, 0),)

# Prompt tokens can be under _int_mm's floor of 16, where compiled int8 raises. Baked into int8 artifacts.
_QWENIMAGE_INT8_EXCLUDES = (
    "txt_in",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "txt_mlp",
)
# Row-padded to 32; quantised by STREAMED qwen-image t2i int8 builds only.
_QWENIMAGE_TEXT_STREAM_INT8 = (
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "txt_mlp",
)
# Streamed-only int8 weight-only; W8A8 would also round the timestep row per row.
_QWENIMAGE_MOD_WEIGHT_ONLY = ("img_mod", "txt_mod")
# Denied even on explicit request: mxfp8 damages images, nvfp4 is unusable.
_QWENIMAGE_SCHEME_DENY = frozenset({"mxfp8", "nvfp4"})
_QWENIMAGE21_RDNA_AUTO_W8A8 = "compiled int8 W8A8 measured 83.3 vs 95.1 s/image against compiled bf16 on gfx1151 (25 steps), LPIPS 0.020"
_QWENIMAGE_RDNA_AUTO_W8A8 = (
    "compiled int8 W8A8 measured 133.1 vs 141.2 s/image against compiled bf16 on gfx1151 (20 steps CFG 4), "
    "LPIPS 0.014"
)
_FLUX3_KLEIN_RDNA_EXPLICIT_W8A8 = (
    "compiled int8 W8A8 with one shared act quant per block measured 1.365 vs 1.418 s/step against compiled "
    "weight-only int8 on gfx1151 (1024^2, 16 steps), LPIPS 0.012 vs bf16"
)
_FLUX3_KLEIN_BASE_RDNA_EXPLICIT_W8A8 = (
    "compiled int8 W8A8 with one shared act quant per block, as FLUX.3 Klein: weight-only int8 measured slower than "
    "bf16 on gfx1151"
)
_KREA2_RDNA_EXPLICIT_W8A8 = (
    "compiled int8 W8A8 measured 52.1 -> 32.9 s/image (Windows) and 51.1 -> 34.9 (Linux) against compiled "
    "weight-only int8 on gfx1151 (1024^2, 8 steps), LPIPS vs bf16 no worse"
)
_KREA2_RDNA_AUTO_W8A8 = (
    "compiled int8 W8A8 measured 33.1 vs 38.6 s/image (Linux) and 31.7 vs 39.5 (Windows) against compiled bf16 on "
    "gfx1151 (1024^2, 8 steps), build served from the resident cache after the first load"
)
_ZIMAGE_RDNA_EXPLICIT_W8A8 = (
    "compiled int8 W8A8 ConvRot g256 (hosted file) measured 19.9 -> 18.0 s/image (Windows) and 19.5 -> 17.1 "
    "(Linux) against compiled weight-only int8 on gfx1151 (1024^2, 8 steps)"
)
# gfx1151 only; auto reads the hosted file like an explicit int8 pick.
_ZIMAGE_RDNA_AUTO_W8A8 = (
    "compiled int8 W8A8 ConvRot g256 (hosted file) measured 16.97 vs 17.30 s/image (Linux) and 17.91 vs 18.61 "
    "(Windows) against compiled bf16 on gfx1151 (1024^2, 8 steps), peak VRAM 6-10 GiB lower"
)
_FLUX3_KLEIN_RDNA_AUTO_W8A8 = (
    "compiled int8 W8A8 with one shared act quant per block measured 52.3 vs 57.5 s/image (Linux) and 52.3 vs 57.8 "
    "(Windows) against compiled bf16 on gfx1151 (1024^2 edit, 16 steps)"
)
_FLUX3_FP16_INCOMPATIBLE = (
    os.environ.get("UNSLOTH_STUDIO_FLUX3_FP16") or ""
).strip().lower() not in (
    "1",
    "on",
    "true",
    "yes",
)
_FLUX3_FP16_GUARD = (
    None
    if (os.environ.get("UNSLOTH_STUDIO_FLUX3_FP16_GUARD") or "").strip().lower()
    in ("0", "off", "false", "no")
    else "rescale_residual"
)
_FLUX3_QUANT_KEEP = (
    "modulation",
    "timestep_embed",
    "norm_out",
    "txt_mode_blocks",
    "context_embedder",
)
_QWENIMAGE_TRAIN_SCHEME_DENY = frozenset({"fp8"})
# int8 keep-bf16 schedule is (skip_first, skip_last).
_QWENIMAGE_TE_INT8_SKIP = (6, 6)
_GATED_AUTO_PREFER = AutoPrefer(
    floor = (10, 0), schemes = ("int8", "fp8", "nvfp4", "mxfp8"), gated = True
)
_LUMINA2_BF16_WHEN_RESIDENT = (
    "INT8 is no faster than compiled bf16 on a card that holds bf16 and changes image detail"
)
_HIDREAM_BF16_WHEN_RESIDENT = (
    "INT8 is barely faster than compiled bf16 on a card that holds bf16 and changes image detail"
)
_IDEOGRAM46_QUANT_KEEP = (
    "llm_cond_proj",
    "input_proj",
    "ref_latent_proj",
    "adaln_proj",
    "t_embedding",
    "final_layer",
)
# Not SMALL_DIT_BF16_WHEN_RESIDENT: that reason also compiles from render 1; Anima's compile stays deferred.
ANIMA_BF16_WHEN_RESIDENT = (
    "INT8 is unmeasured on Anima; it stays bf16 while it fits, as it did before its blocks compiled"
)
# Unused: kept for a family failing both speed and LPIPS bars.
SMALL_DIT_BF16_WHEN_RESIDENT = (
    "a small denoiser stays bf16 while it fits (INT8 / FP8 change image detail: FP8 LPIPS 0.065 on FLUX.2-klein-4B, "
    "0.103 on Z-Image-Turbo)"
)
_FLUX2_KLEIN_TURING_AUTO_INT8 = (
    "T4: 9.71 -> 8.42 s/image against fp16 (1.15x), same placement and 13.4 GB peak, LPIPS 0.049"
)
_ZIMAGE_TURING_AUTO_INT8 = "T4: 29.4 -> 24.5 s/image against the streamed fp16 build (1.20x); resident int8 at 15.1 GB peak, LPIPS 0.076"
# Eager on T4 is no faster for Z-Image-Turbo, FLUX.2 klein 4B and FLUX.3 klein.
_QWENIMAGE21_TURING_EAGER = (
    "T4: 79 -> 69 s/image, first image 105 -> 99 s, peak 7.7 -> 5.8 GB, LPIPS 0.036 -> 0.026"
)
_FLUX3_KLEIN_TURING_AUTO_INT8 = (
    "T4: 42.6 -> 37.7 s/image against the fp16 build (1.13x), partly offloaded -> resident at 13.6 GB peak, "
    "LPIPS 0.011 (4 prompts)"
)
_QWENIMAGE21_TURING_AUTO_INT8 = (
    "T4: 126 -> 86 s/image against the streamed fp16 build (1.47x), LPIPS 0.025 to its images (12 prompts, same "
    "starting noise)"
)
_QWENIMAGE21_TURBO_TURING_AUTO_INT8 = (
    "T4: 34.2 -> 25.5 s/image against fp16 (1.34x, 3.71 -> 2.67 s/step), same partial offload and 11.8 GB torch "
    "peak, LPIPS 0.048 (4 prompts)"
)
_FLUX3_KLEIN_BASE_TURING_AUTO_INT8 = (
    "T4: 270.9 -> 224.4 s/image against the streamed fp16 build (1.21x); resident int8 at 12.0 GB peak (LPIPS 0.023 "
    "on an RTX PRO 6000)"
)
_SMALL_DIT_LARGE_BASES = frozenset(
    {
        "black-forest-labs/flux.2-klein-9b",
        "black-forest-labs/flux.2-klein-base-9b",
        "black-forest-labs/flux.2-klein-9b-kv",
    }
)


def small_dit_rule_excludes(base_repo: Optional[str]) -> bool:
    return canonical_base(base_repo).lower() in _SMALL_DIT_LARGE_BASES


# *_shard files are fetched but never passed to sd-cli.
_FLUX1_SD_CPP_TEXT_ENCODERS: tuple[tuple[str, str, str], ...] = (
    ("black-forest-labs/FLUX.1-schnell", "text_encoder/model.safetensors", "clip_l"),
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
_FLUX3_SD_CPP_TEXT_ENCODERS = (
    (
        "unsloth/Qwen3-VL-4B-Instruct-GGUF",
        "Qwen3-VL-4B-Instruct-Q8_0.gguf",
        "llm",
    ),
)
# In sd.cpp since master-968 (leejet/stable-diffusion.cpp#2143) and master-721 (leejet/stable-diffusion.cpp#1705).
_FLUX3_SD_CPP_ARCH_MARKER = "Flux.3 Image Klein"
_KREA2_SD_CPP_ARCH_MARKER = "Krea2"


MOSS_IMAGE_FAMILY_NAME = "moss-image"
MINIMAX_H3_IMAGE_FAMILY_NAME = "minimax-h3-image"
IDEOGRAM46_FAMILY_NAME = "ideogram-4.6"
ANIMA_FAMILY_NAME = "anima"
ANIMA_TURBO_KEY = "anima-turbo"
_MOSS_IMAGE_QUANT_KEEP: tuple[str, ...] = ("text_embedder", "time_embedding", "modulation")
_MOSS_IMAGE_RDNA_AUTO_W8A8 = "compiled int8 W8A8 ConvRot g256 (hosted file) against compiled bf16 on gfx1151 (1024^2, 25 steps)"
_MOSS_IMAGE_CONVROT_SUFFIXES = (
    "proj.q",
    "proj.k",
    "proj.v",
    "proj.o",
    "proj.ffn_up_gate",
    "proj.ffn_down",
)

_FLUX2_KLEIN_FP8_KEEP = ("modulation", "timestep_embed", "norm_out", "context_embedder")
_FLUX2_KLEIN_CONVROT_SUFFIXES = (
    "context_embedder",
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "ff.linear_in",
    "ff.linear_out",
    "ff_context.linear_in",
    "ff_context.linear_out",
    "attn.to_qkv_mlp_proj",
    "attn.to_out",
)
_KREA2_CONVROT_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_gate",
    "attn.to_out.0",
    "ff.gate",
    "ff.up",
    "ff.down",
)
_FLUX3_CONVROT_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.linear_in",
    "ff.linear_out",
)

_QWEN_2512_NEGATIVE_PROMPT = "低分辨率，低画质，肢体畸形，手指畸形，画面过饱和，蜡像感，人脸无细节，过度光滑，画面具有AI感。构图混乱。文字模糊，扭曲"
_CHROMA_NEGATIVE_PROMPT = (
    "This low quality greyscale unfinished sketch is inaccurate and flawed. The image is very blurred and lacks "
    "detail with excessive chromatic aberrations and artifacts. The image is overly saturated with excessive bloom. "
    "It has a toony aesthetic with bold outlines and flat colors."
)
_ANIMA_NEGATIVE_PROMPT = (
    "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"
)
_HUNYUANIMAGE_NEGATIVE_PROMPT = (
    "low quality, bad anatomy, extra digits, missing digits, extra limbs, missing limbs"
)
_MOSS_NEGATIVE_PROMPT = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"

_FAMILIES: tuple[DiffusionFamily, ...] = (
    DiffusionFamily(
        name = "flux.1",
        comfy_shift_node = "flux",
        comfy_shift_node_variants = tuple(
            (f"{prefix}-{model}", node)
            for model, node in (("schnell", "sd3"), ("krea-dev", "flux"), ("dev", "flux"))
            for prefix in ("flux.1", "flux1", "flux-1", "flux")
        ),
        label = "FLUX.1-dev",
        profile = FamilyProfile(
            auto_prefer = _GATED_AUTO_PREFER,
            # Only schnell has a hosted rotated int8; group 0 keeps plain int8 at load.
            int8_convrot = ConvRotSpec(
                group = 0,
                suffixes = (),
                filename = "FLUX.1-schnell-INT8-ConvRot.safetensors",
                repo = "unsloth/FLUX.1-schnell-FP8",
                default_on = True,
            ),
            preview_factors = "flux1",
            auto_static_skip = (
                ("black-forest-labs/flux.1-krea-dev", (("default", 2), ("max", 3), ("steps", 28))),
                ("black-forest-labs/flux.1-dev", (("max", 3), ("steps", 28))),
            ),
        ),
        checkpoint_variants = ("flux1-schnell", "flux1-krea-dev", "flux1-dev"),
        # Only schnell lacks guidance_in; the wrong base config drops or misses it.
        transformer_config_variants = tuple(
            (f"{prefix}-{model}", (("guidance_embeds", guided),))
            for model, guided in (("schnell", False), ("krea-dev", True), ("dev", True))
            for prefix in ("flux.1", "flux1", "flux-1", "flux")
        ),
        filter_reduction_configs_archs = _FLUX1_REDUCTION_RACE_ARCHS + ("gfx1151",),
        cudnn_benchmark = False,
        pipeline_class = "FluxPipeline",
        uses_negative_prompt = False,
        transformer_class = "FluxTransformer2DModel",
        base_repo = "black-forest-labs/FLUX.1-schnell",
        # schnell must be listed first: a dev GGUF may resolve to its base.
        comfy_flow_shift_variants = tuple(
            (f"{prefix}-{model}", shift)
            for model, shift in (
                ("schnell", None),
                ("krea-dev", flux_mu_shift(1.15)),
                ("dev", flux_mu_shift(1.15)),
            )
            for prefix in ("flux.1", "flux1", "flux-1", "flux")
        ),
        prequant_repos = (
            ("int8", "unsloth/FLUX.1-schnell-FP8"),
            ("fp8", "unsloth/FLUX.1-schnell-FP8"),
        ),
        prequant_variant_repos = (
            ("black-forest-labs/flux.1-dev", "int8", "unsloth/FLUX.1-dev-FP8"),
            ("black-forest-labs/flux.1-dev", "fp8", "unsloth/FLUX.1-dev-FP8"),
            ("black-forest-labs/flux.1-krea-dev", "int8", "unsloth/FLUX.1-Krea-dev-FP8"),
            ("black-forest-labs/flux.1-krea-dev", "fp8", "unsloth/FLUX.1-Krea-dev-FP8"),
            # schnell only: dev and Krea-dev would download this file just to have it refused.
            ("black-forest-labs/flux.1-schnell", "nvfp4", "unsloth/FLUX.1-schnell-NVFP4"),
        ),
        te_prequant_repos = (("fp8", "text_encoder_2", "unsloth/FLUX.1-schnell-FP8"),),
        # T5-XXL stays bf16; int8 ConvRot is an explicit pick.
        aliases = ("flux1", "flux-1"),
        trainable = True,
        train_base_repos = ("black-forest-labs/FLUX.1-dev",),
        img2img_pipeline_class = "FluxImg2ImgPipeline",
        inpaint_pipeline_class = "FluxInpaintPipeline",
        controlnet_pipeline_class = "FluxControlNetPipeline",
        controlnet_model_class = "FluxControlNetModel",
        sd_cpp_vae = ("black-forest-labs/FLUX.1-schnell", "ae.safetensors"),
        sd_cpp_metal_vae_conv_direct = True,
        sd_cpp_text_encoders = _FLUX1_SD_CPP_TEXT_ENCODERS,
        # dev rows stop a dev GGUF matching a schnell id later in the list.
        sd_cpp_scheduler = "simple",
        sd_cpp_flow_shift_variants = tuple(
            (f"{prefix}-{model}", shift)
            for model, shift in (("schnell", 0.0), ("krea-dev", None), ("dev", None))
            for prefix in ("flux.1", "flux1", "flux-1", "flux")
        ),
    ),
    # Must precede a generic flux match.
    DiffusionFamily(
        name = "flux.2-klein",
        comfy_shift_node = "flux",
        label = "FLUX.2 Klein",
        profile = FamilyProfile(
            turing_auto_int8 = _FLUX2_KLEIN_TURING_AUTO_INT8,
            fp8_exclude_tokens = _FLUX2_KLEIN_FP8_KEEP,
            int8_convrot = ConvRotSpec(
                group = 256,
                suffixes = _FLUX2_KLEIN_CONVROT_SUFFIXES,
                filename = "FLUX.2-klein-4B-INT8-ConvRot.safetensors",
                repo = "unsloth/FLUX.2-klein-4B-FP8",
                default_on = True,
                hosted_plain = True,
            ),
            # 4B only (3 x 2560); the 9B is not measured.
            int8_float_input = (("context_embedder", 7680),),
            preview_factors = "flux2",
            # KV is no base or variant here, but quantised files tag it as base.
            trusted_repos = ("black-forest-labs/flux.2-klein-9b-kv",),
            auto_static_skip = (
                (
                    "black-forest-labs/flux.2-klein-base-4b",
                    (("default", 2), ("max", 3), ("steps", 50)),
                ),
            ),
        ),
        pipeline_class = "Flux2KleinPipeline",
        filter_reduction_configs = True,
        # Qwen3 hidden states carry huge outlier channels, so a bf16 encode shifts the render.
        te_fp32_compute = True,
        te_fp16_weights = (2560,),
        cudnn_benchmark = False,
        uses_negative_prompt = False,
        transformer_class = "Flux2Transformer2DModel",
        base_repo = "black-forest-labs/FLUX.2-klein-4B",
        prequant_repos = (
            ("int8", "unsloth/FLUX.2-klein-4B-FP8"),
            ("fp8", "unsloth/FLUX.2-klein-4B-FP8"),
        ),
        # Stock Qwen3-4B fp8 is the int8 ConvRot encoder's fallback.
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/FLUX.2-klein-4B-FP8"),),
        te_prequant_variant_repos = (
            (
                "black-forest-labs/FLUX.2-klein-9B",
                "fp8",
                "text_encoder",
                "unsloth/FLUX.2-klein-9B-FP8",
            ),
        ),
        # Distilled 4B amplifies int8 ConvRot encoder error, so there is no te_quant_auto.
        aliases = ("flux2-klein",),
        # A local ComfyUI file has no card tag; without these a 9B pick gets the 4B base.
        named_variant_bases = (
            "black-forest-labs/FLUX.2-klein-9B",
            "black-forest-labs/FLUX.2-klein-base-9B",
            "black-forest-labs/FLUX.2-klein-base-4B",
        ),
        # The 9B KV caches reference tokens, so it needs its own pipeline.
        pipeline_class_variants = (("klein9bkv", "Flux2KleinKVPipeline"),),
        trainable = True,
        train_base_repos = (
            "black-forest-labs/FLUX.2-klein-base-4B",
            "black-forest-labs/FLUX.2-klein-base-9B",
        ),
        deploy_base_repos = (
            (
                "black-forest-labs/FLUX.2-klein-base-4B",
                "black-forest-labs/FLUX.2-klein-4B",
            ),
            (
                "black-forest-labs/FLUX.2-klein-base-9B",
                "black-forest-labs/FLUX.2-klein-9B",
            ),
        ),
        reference = True,
        reference_area = 1024 * 1024,
        condition_pixel_weight = 0.135,
        inpaint_pipeline_class = "Flux2KleinInpaintPipeline",
        inpaint_preserves_size = False,
        sd_cpp_vae = ("black-forest-labs/FLUX.2-dev", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_vae_format = "flux2",
        sd_cpp_metal_vae_conv_direct = True,
        sd_cpp_text_encoders = (("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf", "llm"),),
    ),
    DiffusionFamily(
        name = "flux.3-klein-base",
        comfy_shift_node = "flux",
        fp16_incompatible = _FLUX3_FP16_INCOMPATIBLE,
        fp16_guard = _FLUX3_FP16_GUARD,
        label = "FLUX.3 Klein Base",
        profile = FamilyProfile(
            turing_auto_int8 = _FLUX3_KLEIN_BASE_TURING_AUTO_INT8,
            rdna_explicit_w8a8 = _FLUX3_KLEIN_BASE_RDNA_EXPLICIT_W8A8,
            int8_convrot = ConvRotSpec(group = 256, suffixes = _FLUX3_CONVROT_SUFFIXES, default_on = True),
            # These layers stay dense; quantised, mxfp8/nvfp4 crash at the first step on the stride-0 temb.expand.
            quant_exclude_tokens = _FLUX3_QUANT_KEEP,
            scheme_deny = frozenset({"nvfp4"}),
            preview_factors = "flux2",
        ),
        pipeline_class = "Flux3ModularPipeline",
        filter_reduction_configs = True,
        cudnn_benchmark = False,
        prequant_repos = (
            ("int8", "unsloth/flux-3-image-klein-base-FP8"),
            ("fp8", "unsloth/flux-3-image-klein-base-FP8"),
        ),
        transformer_class = "Flux3Transformer2DModel",
        # Qwen3-VL-4B fp8 is the int8 ConvRot encoder's fallback.
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/flux-3-image-klein-base-FP8"),),
        # int8 ConvRot encoder, as BFL's ComfyUI templates load it.
        te_quant_auto = "int8",
        base_repo = "black-forest-labs/flux-3-image-klein-base",
        aliases = ("flux-3-image-klein-base", "flux3-image-klein-base", "flux3-klein-base"),
        batched_forward = True,
        reference = True,
        reference_edit = True,
        redraws_itself = True,
        max_condition_images = 10,
        dimension_multiple = 16,
        condition_pixel_weight = 0.11,
        sd_cpp_vae = (
            "unsloth/flux-3-image-klein-base-FP8",
            "vae/diffusion_pytorch_model.safetensors",
        ),
        sd_cpp_metal_vae_conv_direct = True,
        sd_cpp_text_encoders = _FLUX3_SD_CPP_TEXT_ENCODERS,
        sd_cpp_sampling_method = "euler",
        # BFL's reference shift; sd.cpp's built-in FLUX.3 default is still 6.93.
        sd_cpp_flow_shift = 16.0,
        sd_cpp_arch_marker = _FLUX3_SD_CPP_ARCH_MARKER,
        sd_cpp_reference = True,
        trainable = True,
        train_base_repos = ("black-forest-labs/flux-3-image-klein-base",),
        deploy_base_repos = (
            ("black-forest-labs/flux-3-image-klein-base", "black-forest-labs/flux-3-image-klein"),
        ),
    ),
    DiffusionFamily(
        name = "flux.3-klein",
        comfy_shift_node = "flux",
        fp16_incompatible = _FLUX3_FP16_INCOMPATIBLE,
        fp16_guard = _FLUX3_FP16_GUARD,
        label = "FLUX.3 Klein",
        profile = FamilyProfile(
            turing_auto_int8 = _FLUX3_KLEIN_TURING_AUTO_INT8,
            rdna_explicit_w8a8 = _FLUX3_KLEIN_RDNA_EXPLICIT_W8A8,
            rdna_auto_w8a8 = _FLUX3_KLEIN_RDNA_AUTO_W8A8,
            int8_convrot = ConvRotSpec(
                group = 256,
                suffixes = _FLUX3_CONVROT_SUFFIXES,
                filename = "flux-3-image-klein-INT8-ConvRot.safetensors",
                repo = "unsloth/flux-3-image-klein-FP8",
                default_on = True,
                hosted_plain = True,
            ),
            quant_exclude_tokens = _FLUX3_QUANT_KEEP,
            scheme_deny = frozenset({"nvfp4"}),
            preview_factors = "flux2",
        ),
        pipeline_class = "Flux3DistilledModularPipeline",
        filter_reduction_configs = True,
        cudnn_benchmark = False,
        prequant_repos = (
            ("int8", "unsloth/flux-3-image-klein-FP8"),
            ("fp8", "unsloth/flux-3-image-klein-FP8"),
        ),
        uses_negative_prompt = False,
        uses_guidance = False,
        transformer_class = "Flux3Transformer2DModel",
        # Qwen3-VL-4B fp8 is the int8 ConvRot encoder's fallback.
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/flux-3-image-klein-FP8"),),
        # int8 ConvRot default, as BFL's ComfyUI templates use.
        te_quant_auto = "int8",
        # Applies only with a bf16 encoder (text_encoder_quant none).
        te_fp32_compute = True,
        base_repo = "black-forest-labs/flux-3-image-klein",
        aliases = ("flux-3-image-klein", "flux3-image-klein", "flux3-klein"),
        batched_forward = True,
        reference = True,
        reference_edit = True,
        redraws_itself = True,
        max_condition_images = 10,
        dimension_multiple = 16,
        condition_pixel_weight = 0.11,
        sd_cpp_vae = ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_metal_vae_conv_direct = True,
        sd_cpp_text_encoders = _FLUX3_SD_CPP_TEXT_ENCODERS,
        sd_cpp_sampling_method = "euler",
        sd_cpp_flow_shift = 16.0,
        sd_cpp_arch_marker = _FLUX3_SD_CPP_ARCH_MARKER,
        sd_cpp_init_image = True,
        sd_cpp_reference = True,
    ),
    # FLUX.2-dev: gated base, text-to-image only.
    DiffusionFamily(
        name = "flux.2-dev",
        comfy_shift_node = "flux",
        label = "FLUX.2-dev",
        profile = FamilyProfile(te_int8_skip = (3, 0), preview_factors = "flux2"),
        pipeline_class = "Flux2Pipeline",
        cudnn_benchmark = False,
        uses_negative_prompt = False,
        transformer_class = "Flux2Transformer2DModel",
        base_repo = "black-forest-labs/FLUX.2-dev",
        prequant_repos = (
            ("int8", "unsloth/FLUX.2-dev-FP8"),
            ("fp8", "unsloth/FLUX.2-dev-FP8"),
        ),
        # Mistral-Small-24B conditioner (~24.7 GB in fp8, ~48 GB in bf16).
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/FLUX.2-dev-FP8"),),
        # int8 ConvRot is closer to bf16 than fp8.
        te_quant_auto = "int8",
        aliases = ("flux2-dev", "flux2dev"),
        trainable = True,
        train_base_repos = ("black-forest-labs/FLUX.2-dev",),
        sd_cpp_vae = ("black-forest-labs/FLUX.2-dev", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_vae_format = "flux2",
        sd_cpp_metal_vae_conv_direct = True,
        # Q8_0 GGUF: sd.cpp's Mistral path expects llama.cpp's interleaved RoPE row order.
        sd_cpp_text_encoders = (
            (
                "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
                "Mistral-Small-3.2-24B-Instruct-2506-Q8_0.gguf",
                "llm",
            ),
        ),
    ),
    DiffusionFamily(
        # Listed before flux.1 so detect_family prefers it.
        name = "flux.1-kontext",
        comfy_shift_node = "flux",
        profile = FamilyProfile(preview_factors = "flux1"),
        filter_reduction_configs_archs = _FLUX1_REDUCTION_RACE_ARCHS,
        cudnn_benchmark = False,
        comfy_flow_shift = flux_mu_shift(1.15),
        pipeline_class = "FluxKontextPipeline",
        uses_negative_prompt = False,
        prompt_hint = (
            'Write the change you want as an instruction, such as "make the sky orange", not a'
            " description of the whole picture."
        ),
        transformer_class = "FluxTransformer2DModel",
        base_repo = "black-forest-labs/FLUX.1-Kontext-dev",
        te_prequant_repos = (("fp8", "text_encoder_2", "unsloth/FLUX.1-schnell-FP8"),),
        # fp8 matches ComfyUI's Kontext template; int8 ConvRot is closer to bf16.
        te_quant_auto = "fp8",
        aliases = ("flux.1-kontext-dev", "flux1-kontext", "flux-kontext", "kontext"),
        edit = True,
        edit_output_size = True,
        max_condition_images = 1,
        # Measured on a Radeon 8060S: 0.03 at 2048x1536, 0.08 at 1920x1088.
        condition_pixel_weight = 0.08,
        sd_cpp_vae = ("black-forest-labs/FLUX.1-schnell", "ae.safetensors"),
        sd_cpp_metal_vae_conv_direct = True,
        sd_cpp_text_encoders = _FLUX1_SD_CPP_TEXT_ENCODERS,
        sd_cpp_scheduler = "simple",
    ),
    DiffusionFamily(
        # Listed before qwen-image so detect_family prefers it.
        name = "qwen-image-edit",
        comfy_shift_node = "sd3",
        profile = FamilyProfile(
            int8_exclude_tokens = _QWENIMAGE_INT8_EXCLUDES,
            scheme_deny = _QWENIMAGE_SCHEME_DENY,
            train_scheme_deny = _QWENIMAGE_TRAIN_SCHEME_DENY,
            te_int8_skip = _QWENIMAGE_TE_INT8_SKIP,
            preview_factors = "qwen_image",
        ),
        filter_reduction_configs_archs = _QWEN_REDUCTION_RACE_ARCHS,
        cudnn_benchmark = False,
        comfy_flow_shift = 3.1,
        comfy_flow_shift_variants = (
            ("qwen-image-edit-2511", 3.1),
            ("qwen-image-edit-2509", 3.0),
            ("qwen-image-edit", 3.0),
        ),
        # Only the 2511 config sets zero_cond_t; 2509 and original Edit render oversaturated with it.
        transformer_config_variants = (
            ("qwen-image-edit-2511", ()),
            ("qwen-image-edit-2509", (("zero_cond_t", False),)),
            ("qwen-image-edit", (("zero_cond_t", False),)),
        ),
        pipeline_class = "QwenImageEditPlusPipeline",
        transformer_class = "QwenImageTransformer2DModel",
        base_repo = "Qwen/Qwen-Image-Edit-2511",
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Qwen-Image-FP8"),),
        # int8 ConvRot default: layerwise fp8 is marginal vs bf16.
        te_quant_auto = "int8",
        cfg_kwarg = "true_cfg_scale",
        aliases = (
            "qwen-image-edit-2511",
            "qwen-image-edit-2509",
            "qwen-image-edit",
            "qwen_image_edit",
            "qwenimageedit",
        ),
        edit = True,
        # QwenImageEditPlusPipeline renders at calculate_dimensions(1024 * 1024) on a 32 px grid.
        edit_output_size = True,
        dimension_multiple = 32,
        max_condition_images = 3,
        # The original Qwen-Image-Edit was trained on the source alone.
        max_condition_images_variants = (
            ("qwen-image-edit-2511", 3),
            ("qwen-image-edit-2509", 3),
            ("qwen-image-edit", 1),
        ),
        condition_pixel_weight = 0.19,
        prompt_hint = (
            "Write the change you want as an instruction, not a description of the whole picture."
            " With several input images, refer to them as Image 1, Image 2 and so on."
        ),
        fp16_incompatible = True,
        # The mmproj is needed: a GGUF encoder has no vision weights.
        sd_cpp_vae = ("Qwen/Qwen-Image", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_text_encoders = (
            (
                "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
                "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                "qwen2vl",
            ),
            ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf", "llm_vision"),
        ),
        sd_cpp_sampling_method = "euler",
        sd_cpp_flow_shift = 3.0,
        sd_cpp_scheduler = "simple",
    ),
    DiffusionFamily(
        # Listed before qwen-image so the name outranks it.
        name = "qwen-image-layered",
        comfy_shift_node = "sd3",
        profile = FamilyProfile(
            int8_exclude_tokens = _QWENIMAGE_INT8_EXCLUDES,
            scheme_deny = _QWENIMAGE_SCHEME_DENY,
            te_int8_skip = _QWENIMAGE_TE_INT8_SKIP,
        ),
        filter_reduction_configs_archs = _QWEN_REDUCTION_RACE_ARCHS,
        cudnn_benchmark = False,
        comfy_flow_shift = 1.0,
        layer_count = 2,
        layer_resolution = 640,
        pipeline_class = "QwenImageLayeredPipeline",
        transformer_class = "QwenImageTransformer2DModel",
        base_repo = "Qwen/Qwen-Image-Layered",
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Qwen-Image-FP8"),),
        te_quant_auto = "fp8",
        cfg_kwarg = "true_cfg_scale",
        aliases = ("qwen_image_layered", "qwenimagelayered"),
        edit = True,
        max_condition_images = 1,
        condition_image_mode = "RGBA",
        fp16_incompatible = True,
        # Layers need this 4-channel VAE; the RGB one cannot decode them.
        sd_cpp_vae = ("Qwen/Qwen-Image-Layered", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_text_encoders = (
            (
                "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
                "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                "qwen2vl",
            ),
        ),
        sd_cpp_sampling_method = "euler",
        sd_cpp_flow_shift = 1.0,
        sd_cpp_scheduler = "simple",
        sd_cpp_arch_marker = "qwen_image_layers",
    ),
    DiffusionFamily(
        name = "qwen-image",
        default_negative_prompt_variants = (("qwen-image-2512", _QWEN_2512_NEGATIVE_PROMPT),),
        default_negative_prompt_workflows = ("txt2img", "controlnet"),
        comfy_shift_node = "sd3",
        label = "Qwen-Image",
        profile = FamilyProfile(
            int8_exclude_tokens = _QWENIMAGE_INT8_EXCLUDES,
            int8_runtime_quant_tokens = _QWENIMAGE_TEXT_STREAM_INT8,
            int8_streamed_weight_only_tokens = _QWENIMAGE_MOD_WEIGHT_ONLY,
            int8_ram_copies_mib = 6480,
            scheme_deny = _QWENIMAGE_SCHEME_DENY,
            train_scheme_deny = _QWENIMAGE_TRAIN_SCHEME_DENY,
            auto_prefer = _GATED_AUTO_PREFER,
            te_int8_skip = _QWENIMAGE_TE_INT8_SKIP,
            preview_factors = "qwen_image",
            auto_static_skip = (("qwen/qwen-image", (("default", 2), ("max", 3), ("steps", 20))),),
            rdna_auto_w8a8 = _QWENIMAGE_RDNA_AUTO_W8A8,
        ),
        filter_reduction_configs_archs = _QWEN_REDUCTION_RACE_ARCHS + ("gfx1151",),
        comfy_flow_shift = 3.1,
        # Qwen-Image-Flash was distilled on its shipped static shift-3 grid.
        comfy_flow_shift_variants = (("qwen-image-flash", None),),
        pipeline_class = "QwenImagePipeline",
        transformer_class = "QwenImageTransformer2DModel",
        base_repo = "Qwen/Qwen-Image",
        prequant_repos = (
            ("int8", "unsloth/Qwen-Image-FP8"),
            ("fp8", "unsloth/Qwen-Image-FP8"),
        ),
        # Without these, a 2512 pick plans the Qwen-Image artifact, refused only after the shards are dropped.
        prequant_variant_repos = (
            ("qwen/qwen-image-2512", "int8", "unsloth/Qwen-Image-2512-FP8"),
            ("qwen/qwen-image-2512", "fp8", "unsloth/Qwen-Image-2512-FP8"),
            ("qwen/qwen-image-2512", "nvfp4", "unsloth/Qwen-Image-2512-NVFP4"),
        ),
        # Distilled student: the base's artifacts hold the teacher's weights.
        prequant_excluded_bases = ("nvidia/qwen-image-flash",),
        named_variant_bases = ("nvidia/Qwen-Image-Flash",),
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Qwen-Image-FP8"),),
        # int8 ConvRot default: layerwise fp8 drifts too far from bf16.
        te_quant_auto = "int8",
        cfg_kwarg = "true_cfg_scale",
        aliases = ("qwen_image", "qwenimage"),
        fp16_incompatible = True,
        cudnn_benchmark = False,
        trainable = True,
        train_base_repos = ("unsloth/Qwen-Image-2512-unsloth-bnb-4bit", "Qwen/Qwen-Image"),
        img2img_pipeline_class = "QwenImageImg2ImgPipeline",
        inpaint_pipeline_class = "QwenImageInpaintPipeline",
        controlnet_pipeline_class = "QwenImageControlNetPipeline",
        controlnet_model_class = "QwenImageControlNetModel",
        sd_cpp_vae = ("Qwen/Qwen-Image", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_text_encoders = (
            (
                "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
                "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                "qwen2vl",
            ),
        ),
        sd_cpp_sampling_method = "euler",
        sd_cpp_flow_shift = 3.0,
        sd_cpp_scheduler = "simple",
    ),
    DiffusionFamily(
        name = "qwen-image-2.1",
        comfy_shift_node = "flux",
        label = "Qwen-Image-2.1",
        batched_forward = True,
        profile = FamilyProfile(
            int8_exclude_tokens = ("txt_in",),
            fp8_weight_only_tokens = ("modulation", "norm_out", "time_text_embed"),
            rdna_auto_w8a8 = _QWENIMAGE21_RDNA_AUTO_W8A8,
            int8_convrot = ConvRotSpec(
                group = 256,
                suffixes = (
                    "attn.to_q",
                    "attn.to_k",
                    "attn.to_v",
                    "attn.to_out.0",
                    "img_mlp.gate_layer",
                    "img_mlp.proj",
                    "img_mlp.out",
                ),
                filename = "Qwen-Image-2.1-INT8-ConvRot.safetensors",
                repo = "unsloth/Qwen-Image-2.1-FP8",
                variant_repos = ("unsloth/Qwen-Image-2.1-Turbo-FP8",),
                default_on = True,
            ),
            auto_prefer = _GATED_AUTO_PREFER,
            turing_int8_auto_eager = (("Qwen/Qwen-Image-2.1", _QWENIMAGE21_TURING_EAGER),),
            turing_auto_int8_variants = (
                ("Qwen/Qwen-Image-2.1", _QWENIMAGE21_TURING_AUTO_INT8),
                ("Qwen/Qwen-Image-2.1-Turbo", _QWENIMAGE21_TURBO_TURING_AUTO_INT8),
            ),
            preview_factors = "qwen_image_21",
            auto_static_skip = (
                ("qwen/qwen-image-2.1", (("default", 3), ("max", 3), ("steps", 25))),
            ),
        ),
        comfy_flow_shift = flux_mu_shift(0.69),
        pipeline_class = "QwenImage21Pipeline",
        filter_reduction_configs = True,
        transformer_class = "QwenImage21Transformer2DModel",
        base_repo = "Qwen/Qwen-Image-2.1",
        prequant_repos = (
            ("int8", "unsloth/Qwen-Image-2.1-FP8"),
            ("fp8", "unsloth/Qwen-Image-2.1-FP8"),
            ("nvfp4", "unsloth/Qwen-Image-2.1-NVFP4"),
        ),
        prequant_variant_repos = (
            ("qwen/qwen-image-2.1-turbo", "int8", "unsloth/Qwen-Image-2.1-Turbo-FP8"),
            ("qwen/qwen-image-2.1-turbo", "fp8", "unsloth/Qwen-Image-2.1-Turbo-FP8"),
        ),
        prequant_excluded_bases = ("qwen/qwen-image-2.1-turbo",),
        named_variant_bases = ("Qwen/Qwen-Image-2.1-Turbo",),
        prequant_filenames = (
            ("fp8", "Qwen-Image-2.1-FP8.safetensors"),
            ("int8", "Qwen-Image-2.1-INT8.safetensors"),
        ),
        # fp8 is the int8 ConvRot encoder's fallback.
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Qwen-Image-2.1-FP8"),),
        # int8 ConvRot default: fp8 misspells rendered text.
        te_quant_auto = "int8",
        te_fp32_compute = True,
        cfg_kwarg = "true_cfg_scale",
        reference = True,
        unified_edit = True,
        max_condition_images = 10,
        condition_image_mode = "RGBA",
        dimension_multiple = 32,
        max_output_side = 2752,
        max_output_pixels = 2400 * 1792,
        reference_resolutions = (512, 1024, 2048),
        # 1024-area edits were over-sharpened on upstream bf16 (earlier look); native Q4_K_M followed at 512 and 1024. PyTorch not re-measured.
        edit_output_resolution = 2048,
        condition_pixel_weight = 0.32,
        aliases = ("qwen_image_21", "qwenimage21", "qwen-image-21"),
        prompt_hint = (
            "Describe the image, or give an edit instruction over the input images and refer to them"
            ' as Image 1, Image 2. For a transparent background, start with "This is an RGBA image'
            ' with transparency."'
        ),
        # 2.1 has its own VAE class: the qwen-image or Wan 2.2 file decodes to noise.
        sd_cpp_vae = ("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"),
        sd_cpp_metal_vae_conv_direct = True,
        hosted_bf16_vae = (
            (
                "Qwen/Qwen-Image-2.1",
                "unsloth/Qwen-Image-2.1-FP8",
                "vae/qwen_image_2.1_vae_bf16.safetensors",
            ),
        ),
        # Qwen3-VL needs --llm: --qwen2vl adds unwanted preprocessing.
        sd_cpp_text_encoders = (
            (
                "unsloth/Qwen3-VL-8B-Instruct-GGUF",
                "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
                "llm",
            ),
            ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "mmproj-F16.gguf", "llm_vision"),
        ),
        sd_cpp_sampling_method = "euler",
        # No flow shift: it would override sd.cpp's resolution-dependent schedule.
        sd_cpp_arch_marker = "qwen_image_2_1",
        sd_cpp_edit_marker = "Qwen Image 2.1 editing requires Qwen3-VL vision weights",
        trainable = True,
        train_base_repos = ("Qwen/Qwen-Image-2.1",),
        deploy_base_repos = (("Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo"),),
    ),
    DiffusionFamily(
        name = "z-image",
        comfy_shift_node = "sd3",
        label = "Z-Image",
        profile = FamilyProfile(
            int8_convrot = ConvRotSpec(
                group = 256,
                suffixes = (
                    "attention.to_q",
                    "attention.to_k",
                    "attention.to_v",
                    "attention.to_out.0",
                    "feed_forward.w1",
                    "feed_forward.w2",
                    "feed_forward.w3",
                    "cap_embedder.1",
                ),
                filename = "Z-Image-Turbo-INT8-ConvRot.safetensors",
                repo = "unsloth/Z-Image-Turbo-FP8",
                default_on = True,
            ),
            auto_prefer = _GATED_AUTO_PREFER,
            turing_auto_int8 = _ZIMAGE_TURING_AUTO_INT8,
            rdna_explicit_w8a8 = _ZIMAGE_RDNA_EXPLICIT_W8A8,
            rdna_auto_w8a8 = _ZIMAGE_RDNA_AUTO_W8A8,
            preview_factors = "zimage",
        ),
        filter_reduction_configs_archs = _REDUCTION_RACE_ARCHS + ((10, 0), "gfx1151", "gfx1200"),
        cudnn_benchmark = False,
        comfy_flow_shift = 3.0,
        pipeline_class = "ZImagePipeline",
        transformer_class = "ZImageTransformer2DModel",
        base_repo = "Tongyi-MAI/Z-Image-Turbo",
        prequant_repos = (
            ("int8", "unsloth/Z-Image-Turbo-FP8"),
            ("fp8", "unsloth/Z-Image-Turbo-FP8"),
            ("nvfp4", "unsloth/Z-Image-Turbo-NVFP4"),
        ),
        prequant_excluded_bases = ("tongyi-mai/z-image",),
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Z-Image-Turbo-FP8"),),
        te_fp32_compute = True,
        te_fp16_weights = (2560,),
        aliases = ("zimage", "z_image"),
        trainable = True,
        train_base_repos = (
            "unsloth/Z-Image-Turbo-unsloth-bnb-4bit",
            "Tongyi-MAI/Z-Image-Turbo",
            "Tongyi-MAI/Z-Image",
        ),
        img2img_pipeline_class = "ZImageImg2ImgPipeline",
        inpaint_pipeline_class = "ZImageInpaintPipeline",
        fp16_incompatible = True,
        fp16_guard = "rescale_post_norm",
        mlx_model_config = "z-image-turbo",
        mlx_model_config_by_base = (("Tongyi-MAI/Z-Image", "z-image"),),
        # The undistilled base overflows MLX float16 on M1 / M2 (NaN, black image).
        mlx_fp16_configs = ("z-image-turbo",),
        # The base at 4-bit gives far too large velocity (uniform cyan grid).
        mlx_min_dense_bits = (("z-image", 8),),
        sd_cpp_vae = ("black-forest-labs/FLUX.1-schnell", "ae.safetensors"),
        sd_cpp_metal_vae_conv_direct = True,
        # Stock Qwen3-4B works: Z-Image's encoder differs only in the last layer's MLP, which no route reads.
        sd_cpp_text_encoders = (("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf", "llm"),),
        sd_cpp_scheduler = "simple",
    ),
    DiffusionFamily(
        name = "krea-2",
        comfy_shift_node = "flux",
        label = "Krea 2",
        profile = FamilyProfile(
            rdna_explicit_w8a8 = _KREA2_RDNA_EXPLICIT_W8A8,
            rdna_auto_w8a8 = _KREA2_RDNA_AUTO_W8A8,
            int8_rotate_hosted = _KREA2_CONVROT_SUFFIXES,
            int8_hosted_weight_only = ("text_fusion.", "txt_in."),
        ),
        pipeline_class = "Krea2Pipeline",
        filter_reduction_configs = True,
        cudnn_benchmark = False,
        transformer_class = "Krea2Transformer2DModel",
        base_repo = "krea/Krea-2-Turbo",
        prequant_repos = (
            ("int8", "unsloth/Krea-2-Turbo-FP8"),
            ("fp8", "unsloth/Krea-2-Turbo-FP8"),
        ),
        prequant_excluded_bases = ("krea/krea-2-raw",),
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Krea-2-Turbo-FP8"),),
        # int8 ConvRot default: layerwise fp8 drifts more from bf16.
        te_quant_auto = "int8",
        aliases = ("krea2",),
        trainable = True,
        train_base_repos = ("krea/Krea-2-Raw", "krea/Krea-2-Turbo"),
        deploy_base_repo = "krea/Krea-2-Turbo",
        fp16_incompatible = True,
        # Raw and Turbo share the VAE; the text encoder is stock Qwen3-VL-4B.
        sd_cpp_vae = ("unsloth/Krea-2-Turbo", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_text_encoders = _FLUX3_SD_CPP_TEXT_ENCODERS,
        sd_cpp_sampling_method = "euler",
        sd_cpp_scheduler = "simple",
        sd_cpp_arch_marker = _KREA2_SD_CPP_ARCH_MARKER,
    ),
    # HiDream-I1 repos lack text_encoder_4, loaded from the unsloth mirror.
    DiffusionFamily(
        name = "lumina-2",
        default_negative_prompt = "blurry ugly bad",
        comfy_shift_node = "sd3",
        profile = FamilyProfile(auto_bf16_when_resident = _LUMINA2_BF16_WHEN_RESIDENT),
        pipeline_class = "Lumina2Pipeline",
        transformer_class = "Lumina2Transformer2DModel",
        base_repo = "Alpha-VLLM/Lumina-Image-2.0",
        prequant_repos = (
            ("int8", "unsloth/Lumina-Image-2.0-FP8"),
            ("fp8", "unsloth/Lumina-Image-2.0-FP8"),
        ),
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Lumina-Image-2.0-FP8"),),
        # Gemma-2-2B stays bf16 by default; int8 ConvRot and layerwise fp8 are explicit picks.
        aliases = ("lumina-image-2.0", "lumina-image-2", "lumina2"),
        fp16_incompatible = True,
    ),
    DiffusionFamily(
        name = "chroma",
        default_negative_prompt = _CHROMA_NEGATIVE_PROMPT,
        comfy_shift_node = "sd3",
        label = "Chroma",
        # auto never quantizes bf16 / GGUF weights.
        profile = FamilyProfile(
            scheme_deny = frozenset({"nvfp4", "mxfp8"}),
            auto_scheme_skip = frozenset({"fp8", "int8"}),
        ),
        pipeline_class = "ChromaPipeline",
        transformer_class = "ChromaTransformer2DModel",
        base_repo = "lodestones/Chroma1-HD",
        comfy_flow_shift = 1.0,
        scheduler_overrides = (("use_beta_sigmas", True),),
        aliases = ("chroma1", "chroma1-hd", "chroma-hd"),
        fp16_incompatible = True,
    ),
    DiffusionFamily(
        name = ANIMA_FAMILY_NAME,
        default_negative_prompt = _ANIMA_NEGATIVE_PROMPT,
        default_negative_prompt_workflows = ("txt2img", "inpaint", "controlnet"),
        # Its card says to leave the score tags out, and names no other text.
        default_negative_prompt_variants = (("aesthetic", None),),
        label = "Anima",
        pipeline_class = "AnimaModularPipeline",
        transformer_class = "CosmosTransformer3DModel",
        base_repo = "circlestone-labs/Anima-Base-v1.0-Diffusers",
        aliases = ("anima-base", "anima-2.9b"),
        profile = FamilyProfile(auto_bf16_when_resident = ANIMA_BF16_WHEN_RESIDENT),
        gguf_loadable = False,
        fp16_incompatible = True,
    ),
    DiffusionFamily(
        name = "hunyuanimage-2.1",
        default_negative_prompt = _HUNYUANIMAGE_NEGATIVE_PROMPT,
        default_negative_prompt_variants = (("distilled", None),),
        comfy_shift_node = "sd3",
        profile = FamilyProfile(
            auto_static_skip = (
                ("hunyuanvideo-community/hunyuanimage-2.1-diffusers", (("max", 2), ("steps", 50))),
            ),
        ),
        prequant_repos = (
            ("int8", "unsloth/HunyuanImage-2.1-FP8"),
            ("fp8", "unsloth/HunyuanImage-2.1-FP8"),
        ),
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Qwen-Image-FP8"),),
        # int8 ConvRot default: layerwise fp8 drifts further from bf16.
        te_quant_auto = "int8",
        pipeline_class = "HunyuanImagePipeline",
        transformer_class = "HunyuanImageTransformer2DModel",
        base_repo = "hunyuanvideo-community/HunyuanImage-2.1-Diffusers",
        cfg_kwarg = "distilled_guidance_scale",
        aliases = ("hunyuanimage-2.1-diffusers", "hunyuanimage2.1"),
        fp16_incompatible = True,
        cudnn_benchmark = True,
        filter_reduction_configs_archs = ((8, 9),),
        transformer_config_variants = (
            ("distilled", (("guidance_embeds", True), ("use_meanflow", True))),
            ("hunyuanimage", ()),
        ),
        comfy_flow_shift_variants = (("distilled", 4.0),),
    ),
    DiffusionFamily(
        name = "hidream-i1",
        default_negative_prompt = "bad ugly jpeg artifacts",
        comfy_shift_node = "sd3",
        profile = FamilyProfile(
            auto_bf16_when_resident = _HIDREAM_BF16_WHEN_RESIDENT,
            trusted_repos = ("hidream-ai/hidream-i1-dev", "hidream-ai/hidream-i1-fast"),
        ),
        prequant_repos = (
            ("int8", "unsloth/HiDream-I1-Full-FP8"),
            ("fp8", "unsloth/HiDream-I1-Full-FP8"),
        ),
        # Dev and Fast are distillations; base_model_id refuses Full's artifact too late.
        prequant_excluded_bases = ("hidream-ai/hidream-i1-dev", "hidream-ai/hidream-i1-fast"),
        # The generic TE pass stops at text_encoder_3; TE4 engages via hidream_te4_kwargs.
        te_prequant_repos = (
            ("fp8", "text_encoder_4", "unsloth/HiDream-I1-Full-FP8"),
            ("fp8", "text_encoder_3", "unsloth/FLUX.1-schnell-FP8", "text_encoder_2"),
        ),
        # No te_quant_auto: int8 ConvRot and layerwise fp8 drift too far from bf16.
        pipeline_class = "HiDreamImagePipeline",
        transformer_class = "HiDreamImageTransformer2DModel",
        base_repo = "HiDream-ai/HiDream-I1-Full",
        aliases = ("hidream", "hidream-i1-full", "hidream-i1-dev", "hidream-i1-fast"),
        fp16_incompatible = True,
    ),
    DiffusionFamily(
        name = "ideogram-4",
        profile = FamilyProfile(
            trusted_repos = ("ideogram-ai/ideogram-4-nf4", "ideogram-ai/ideogram-4-nf4-diffusers"),
        ),
        pipeline_class = "Ideogram4Pipeline",
        uses_negative_prompt = False,
        prompt_hint = (
            "Ideogram 4 was trained on JSON captions; plain prompts often return a 'blocked by safety filter'"
            " image. Put lettering in a caption element of type text."
        ),
        transformer_class = "Ideogram4Transformer2DModel",
        base_repo = "ideogram-ai/ideogram-4-fp8",
        # Layerwise fp8; int8 ConvRot is in diffusion_te_prequant.TE_INT8_CONVROT_FILES.
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/ideogram-4-FP8"),),
        # No te_quant_auto: int8 ConvRot and layerwise fp8 cost too much quality.
        aliases = ("ideogram4", "ideogram-v4", "ideogram"),
        # Two DiTs assembled per-component, so no transformer-only single-file / GGUF load.
        pipeline_only = True,
    ),
    DiffusionFamily(
        name = IDEOGRAM46_FAMILY_NAME,
        label = "Ideogram 4.6",
        profile = FamilyProfile(
            quant_exclude_tokens = _IDEOGRAM46_QUANT_KEEP,
            trusted_repos = ("ideogram-ai/ideogram-4.6-dev-fp8", "ideogram-ai/ideogram-4.6-dev-nf4"),
        ),
        pipeline_class = "Ideogram46Pipeline",
        transformer_class = "Ideogram46Transformer2DModel",
        base_repo = "ideogram-ai/Ideogram-4.6-dev",
        te_prequant_repos = (("fp8", "text_encoder", "unsloth/Qwen-Image-2.1-FP8"),),
        te_prequant_variant_repos = (
            ("ideogram-ai/ideogram-4.6-dev-fp8", "fp8", "text_encoder", "unsloth/ideogram-4-FP8"),
        ),
        prompt_hint = (
            "Ideogram 4.6 follows long, descriptive prompts, and text in quotes renders as lettering. For edits,"
            " describe the one change and refer to inputs as image 1, image 2."
        ),
        # With no size given, the output takes the first reference's size.
        reference = True,
        reference_edit = True,
        restores_unchanged_areas = True,
        max_condition_images = 20,
        # References cost one token per 32 x 32 px, output one per 16 x 16, hence a quarter.
        condition_pixel_weight = 0.25,
        dimension_multiple = 16,
        max_output_side = 6272,
        max_output_pixels = 4096 * 4096,
        aliases = ("ideogram-4.6", "ideogram4.6", "ideogram-v4.6", "ideogram-4.6-dev"),
        pipeline_cuda_only = True,
    ),
    # The encoder needs transformers >= 5.3.
    DiffusionFamily(
        name = MOSS_IMAGE_FAMILY_NAME,
        default_negative_prompt = _MOSS_NEGATIVE_PROMPT,
        default_negative_prompt_workflows = ("txt2img", "edit", "controlnet"),
        label = "MOSS-Image",
        comfy_shift_node = "sd3",
        profile = FamilyProfile(
            quant_exclude_tokens = _MOSS_IMAGE_QUANT_KEEP,
            int8_convrot = ConvRotSpec(
                group = 256,
                suffixes = _MOSS_IMAGE_CONVROT_SUFFIXES,
                filename = "MOSS-Image-SFT-INT8-ConvRot.safetensors",
                repo = "unsloth/MOSS-Image-SFT-FP8",
                variant_repos = ("unsloth/MOSS-Image-Base-FP8",),
                default_on = True,
            ),
            quant_names = ("moss-image-base",),
            rdna_auto_w8a8 = _MOSS_IMAGE_RDNA_AUTO_W8A8,
            # fp8 is less accurate than int8 ConvRot: explicit picks only.
            auto_scheme_skip = frozenset({"fp8", "mxfp8"}),
            train_scheme_deny = frozenset({"fp8", "mxfp8"}),
            scheme_deny = frozenset({"nvfp4"}),
            preview_factors = "flux2",
            compile_from_render_one = (
                "the eager port is host-bound: 1024 px bf16 eager 14.5 s vs compiled 8.0 s per image on an RTX PRO "
                "6000, 27.5 s vs 12.9 s on an A100, so bf16 compiles from render 1 like the INT8 default"
            ),
        ),
        pipeline_class = "MOSSImagePipeline",
        transformer_class = "MOSSImageTransformer",
        base_repo = "OpenMOSS-Team/MOSS-Image-SFT",
        named_variant_bases = ("OpenMOSS-Team/MOSS-Image-Base",),
        prequant_repos = (
            ("int8", "unsloth/MOSS-Image-SFT-FP8"),
            ("fp8", "unsloth/MOSS-Image-SFT-FP8"),
        ),
        prequant_filenames = (
            ("int8", "MOSS-Image-SFT-INT8.safetensors"),
            ("fp8", "MOSS-Image-SFT-FP8.safetensors"),
        ),
        prequant_variant_repos = (
            ("openmoss-team/moss-image-base", "int8", "unsloth/MOSS-Image-Base-FP8"),
            ("openmoss-team/moss-image-base", "fp8", "unsloth/MOSS-Image-Base-FP8"),
        ),
        # Other schemes on Base quantise Base's own weights, never SFT's file.
        prequant_excluded_bases = ("openmoss-team/moss-image-base",),
        # Without the hosted int8 ConvRot file, auto keeps bf16.
        te_quant_auto = "int8",
        aliases = ("moss-image-sft", "moss-image-base", "mossimage", "moss_image", "kromoss"),
        prompt_hint = (
            "MOSS-Image reads plain captions, tag lists or JSON layouts; raise CFG (3 to 6) for short prompts."
        ),
        dimension_multiple = 16,
        fp16_incompatible = True,
        # cudnn.benchmark uses far more memory in the fp32 VAE decode.
        cudnn_benchmark = False,
        te_fp32_compute = True,
        native_transformer_files_only = True,
        sd_cpp_vae = ("unsloth/MOSS-Image-SFT-FP8", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_text_encoders = (("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q8_0.gguf", "llm"),),
        sd_cpp_tokenizer = ("unsloth/MOSS-Image-SFT-FP8", "tokenizer/tokenizer.json"),
        sd_cpp_arch_marker = "MOSS-Image",
        sd_cpp_scheduler = "simple",
        trainable = True,
        train_base_repos = ("OpenMOSS-Team/MOSS-Image-SFT", "OpenMOSS-Team/MOSS-Image-Base"),
    ),
    # diffusers has no MiniMax-H3-Image class, so diffusion_minimax_h3_image loads the model.
    DiffusionFamily(
        name = MINIMAX_H3_IMAGE_FAMILY_NAME,
        label = "MiniMax-H3-Image",
        pipeline_class = "MiniMaxH3ImagePipeline",
        transformer_class = "MiniMaxH3ImageTransformer2DModel",
        base_repo = "MiniMaxAI/MiniMax-H3-Image",
        aliases = ("minimax_h3_image", "minimaxh3image", "h3-image", "h3_image"),
        uses_negative_prompt = False,
        uses_guidance = False,
        reference = True,
        reference_edit = True,
        max_condition_images = 16,
        dimension_multiple = 32,
        max_output_side = 6272,
        max_output_pixels = 20 * 1024 * 1024,
        prompt_hint = (
            "MiniMax-H3-Image follows long, complete descriptions of the whole image. For edits, refer to the inputs"
            " as <Picture 1>, <Picture 2> and say what to keep and what to change."
        ),
        native_transformer_files_only = True,
        catalog_gguf_repo = "unsloth/MiniMax-H3-Image-GGUF",
        pipeline_cuda_only = True,
        single_file_loadable = False,
        supports_torch_compile = False,
        # No te_quant_auto: the in-tree loader picks the hosted int8 Qwen3-VL when the encoder is unset.
        prequant_repos = (
            ("int8", "unsloth/MiniMax-H3-Image-FP8"),
            ("fp8", "unsloth/MiniMax-H3-Image-FP8"),
        ),
        prequant_filenames = (
            ("int8", "MiniMax-H3-Image-INT8-ConvRot.safetensors"),
            ("fp8", "MiniMax-H3-Image-FP8.safetensors"),
        ),
        sd_cpp_vae = ("MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors"),
        sd_cpp_text_encoders = (
            ("unsloth/MiniMax-H3-GGUF", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "llm"),
        ),
        # sd.cpp builds before #2324 cannot load the checkpoint.
        sd_cpp_arch_marker = "MiniMax-H3-Image",
        sd_cpp_reference = True,
        # No scheduler or sigmas: sd.cpp's own schedule is the PDD grid the heads were distilled on.
        sd_cpp_sampling_method = "euler",
        sd_cpp_rng = "cpu",
        trainable = True,
        train_base_repos = ("MiniMaxAI/MiniMax-H3-Image",),
        profile = FamilyProfile(train_scheme_deny = frozenset({"nf4", "fp8", "mxfp8"})),
    ),
    DiffusionFamily(
        name = "sdxl",
        default_negative_prompt = "text, watermark",
        textual_inversion = "sdxl",
        label = "SDXL",
        profile = FamilyProfile(
            preview_factors = "sdxl",
            auto_static_skip = (
                ("stabilityai/stable-diffusion-xl-base-1.0", (("max", 2), ("steps", 25))),
            ),
        ),
        # Slightly slower, but compiled-UNet renders then match across servers.
        cudnn_benchmark = False,
        pipeline_class = "StableDiffusionXLPipeline",
        transformer_class = "UNet2DConditionModel",
        base_repo = "stabilityai/stable-diffusion-xl-base-1.0",
        aliases = ("stable-diffusion-xl", "sd-xl", "sd_xl", "sdxl-turbo", "sdxl-base"),
        denoiser_attr = "unet",
        single_file_is_pipeline = True,
        img2img_pipeline_class = "StableDiffusionXLImg2ImgPipeline",
        inpaint_pipeline_class = "StableDiffusionXLInpaintPipeline",
        controlnet_pipeline_class = "StableDiffusionXLControlNetPipeline",
        controlnet_model_class = "ControlNetModel",
        trainable = True,
        train_base_repos = (
            "stabilityai/stable-diffusion-xl-base-1.0",
            "stabilityai/sdxl-turbo",
        ),
    ),
)


def trainable_family_names() -> tuple[str, ...]:
    return tuple(fam.name for fam in _FAMILIES if fam.trainable)


IDEOGRAM4_FAMILY_NAME = "ideogram-4"
IDEOGRAM_VERSIONS = frozenset({IDEOGRAM4_FAMILY_NAME, IDEOGRAM46_FAMILY_NAME})

LUMINA2_FAMILY_NAME = "lumina-2"


# Empty this once the family is there: nothing else names the model.
P_H3_IMAGE_NAMES: tuple[str, ...] = ("p-h3-image", "p-image-oss")
_P_H3_IMAGE_REASON = (
    "P-H3-Image (also P-Image-OSS) is an image model built on MiniMax-H3 with a text encoder and an image "
    "decoder of its own, which Unsloth does not support yet."
)
_EXCLUDED_MODELS: tuple[tuple[str, str], ...] = (
    (
        # Scoped to "-3" so a HunyuanImage 2.x is not excluded.
        "hunyuanimage-3",
        "HunyuanImage-3.0 has no diffusers pipeline (it is an 80B autoregressive MoE "
        "that requires trust_remote_code), so Unsloth does not support it.",
    ),
)


def _excluded_reason_for_needle(needle: str) -> Optional[str]:
    for token, reason in _EXCLUDED_MODELS:
        if _token_in_needle(token, needle):
            return reason
    for token in P_H3_IMAGE_NAMES:
        if _token_in_needle(token, needle):
            return _P_H3_IMAGE_REASON
    return None


def excluded_model_reason(repo_id: str) -> Optional[str]:
    return _excluded_reason_for_needle(model_identity(repo_id).lower())


# "layered" rejects a layered checkpoint only for families without a layered entry of their own.
_EDIT_KEYWORDS = ("edit", "kontext", "inpaint", "layered")
# flux-3-image-klein-pup is a prompt-upsampler LLM, not an image checkpoint.
_NON_IMAGE_SIBLING_KEYWORDS: dict[str, tuple[str, ...]] = {
    "flux.3-klein": ("pup",),
    "flux.3-klein-base": ("pup",),
}


def _token_in_needle(token: str, needle: str) -> bool:
    return token_in_name(token, needle)


def _best_family_match(needle: str) -> Optional[DiffusionFamily]:
    best: Optional[tuple[DiffusionFamily, int]] = None
    for fam in _FAMILIES:
        for token in (fam.name, *fam.aliases):
            if _token_in_needle(token, needle) and (best is None or token_length(token) > best[1]):
                best = (fam, token_length(token))
    return best[0] if best else None


def detect_family(repo_id: str, override: Optional[str] = None) -> Optional[DiffusionFamily]:
    if override:
        key = override.strip().lower()
        for fam in _FAMILIES:
            if key == fam.name or key in fam.aliases:
                return fam
        norm = normalize_family_name(key)
        for fam in _FAMILIES:
            if any(normalize_family_name(t) == norm for t in (fam.name, *fam.aliases)):
                return fam
        return None
    memo = _detect_family_memo()
    try:
        return memo[repo_id]
    except (KeyError, TypeError):
        pass
    match = _detect_family_by_name(repo_id)
    try:
        if len(memo) >= _DETECT_FAMILY_MEMO_MAX:
            memo.clear()
        memo[repo_id] = match
    except TypeError:
        pass
    return match


_DETECT_FAMILY_MEMO_MAX = 8192
_detect_family_memo_state: tuple[object, dict] = ((), {})


def _detect_family_memo() -> dict:
    global _detect_family_memo_state
    state, memo = _detect_family_memo_state
    if not (
        isinstance(state, tuple)
        and len(state) == 2
        and state[0] is _FAMILIES
        and state[1] is P_H3_IMAGE_NAMES
    ):
        memo = {}
        _detect_family_memo_state = ((_FAMILIES, P_H3_IMAGE_NAMES), memo)
    return memo


def _detect_family_by_name(repo_id: str) -> Optional[DiffusionFamily]:
    needle = model_identity(repo_id).lower()
    if _excluded_reason_for_needle(needle):
        return None
    match = _best_family_match(needle)
    if match is not None:
        # Last path component only, so a parent folder named edit does not reject a file.
        basename = re.split(r"[/\\]+", needle)[-1]
        matched_tokens = (match.name, *match.aliases)
        if any(
            _token_in_needle(kw, basename) and not any(kw in tok for tok in matched_tokens)
            for kw in _EDIT_KEYWORDS
        ):
            return None
        if any(
            _token_in_needle(kw, basename) for kw in _NON_IMAGE_SIBLING_KEYWORDS.get(match.name, ())
        ):
            return None
        return match
    return None


def supported_family_names() -> tuple[str, ...]:
    return tuple(fam.name for fam in _FAMILIES)


def detect_family_by_pipeline_class(class_name: Optional[str]) -> Optional[DiffusionFamily]:
    key = (class_name or "").strip()
    if not key:
        return None
    for fam in _FAMILIES:
        if fam.pipeline_class and fam.pipeline_class == key:
            return fam
    return None


def pipeline_class_from_index(path: Optional[str]) -> Optional[str]:
    root = Path(path or "")
    if not str(root):
        return None
    for name in ("model_index.json", "modular_model_index.json"):
        try:
            index = root / name
            if not index.is_file() or index.stat().st_size > 1_000_000:
                continue
            payload = json.loads(index.read_text(encoding = "utf-8-sig"))
        except (OSError, ValueError, RecursionError):
            continue
        if isinstance(payload, dict):
            value = payload.get("_class_name")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def detect_family_by_pipeline_index(path: Optional[str]) -> Optional[DiffusionFamily]:
    name = pipeline_class_from_index(path)
    fam = detect_family_by_pipeline_class(name) or _family_of_pipeline_variant(name)
    if fam is None or _index_family_ruled_out(fam, path):
        return None
    return fam


def _family_of_pipeline_variant(name: Optional[str]) -> Optional[DiffusionFamily]:
    for fam in _FAMILIES:
        if name and name in (row[1] for row in fam.pipeline_class_variants):
            return replace(fam, pipeline_class = name, inpaint_pipeline_class = None)
    return None


def _index_family_ruled_out(fam: DiffusionFamily, path: Optional[str]) -> bool:
    basename = re.split(r"[/\\]+", str(path).lower())[-1]
    matched_tokens = (fam.name, *fam.aliases)
    return any(
        _token_in_needle(kw, basename) and not any(kw in tok for tok in matched_tokens)
        for kw in _EDIT_KEYWORDS
    )


def pipeline_index_contradicts_name(path: Optional[str]) -> bool:
    fam = detect_family_by_pipeline_class(pipeline_class_from_index(path))
    return fam is not None and _index_family_ruled_out(fam, path)


def detect_family_for_pick(
    repo_id: str,
    gguf_filename: Optional[str] = None,
    override: Optional[str] = None,
) -> Optional[DiffusionFamily]:
    fam = None
    if not override:
        fam = detect_family_by_pipeline_index(repo_id)
        if fam is not None and gguf_filename:
            # The file has a denoiser of its own: the folder's class says nothing about it.
            fam = detect_family_by_pipeline_class(fam.pipeline_class)
        if fam is None and pipeline_index_contradicts_name(repo_id):
            return None
    if fam is None:
        fam = detect_family(repo_id, override)
    if fam is None and gguf_filename and not override:
        fam = detect_family(f"{repo_id}/{gguf_filename}", override)
    if fam is None and not override:
        fam = _family_from_hub_evidence(repo_id, gguf_filename)
    fam = _ideogram_version(fam, repo_id, gguf_filename, bool(override))
    if not override:
        fam = _family_from_content(fam, repo_id, gguf_filename)
    return fam


def _ideogram_version(
    fam: Optional[DiffusionFamily],
    repo_id: str,
    filename: Optional[str],
    requested: bool = False,
) -> Optional[DiffusionFamily]:
    if fam is None or not filename or fam.name not in IDEOGRAM_VERSIONS:
        return fam
    from .diffusion_content import inspect_checkpoint, local_pick_file
    from .diffusion_hub_evidence import cached_family

    path = local_pick_file(repo_id, filename)
    name = inspect_checkpoint(path).family if path else cached_family(repo_id, filename)
    if name not in IDEOGRAM_VERSIONS:
        if requested:
            return fam
        named = detect_family(re.split(r"[/\\]+", str(filename))[-1])
        # "ideogram" alone in a file name also reads as 4, so only 4.6 outranks the repository's name.
        name = IDEOGRAM46_FAMILY_NAME if named and named.name == IDEOGRAM46_FAMILY_NAME else None
    return detect_family("", override = name) if name else fam


def _family_from_hub_evidence(
    repo_id: str, gguf_filename: Optional[str]
) -> Optional[DiffusionFamily]:
    """Header-based family for a single-file pick no name matches; variant/excluded picks get none. No network."""
    needles = [repo_id] + ([f"{repo_id}/{gguf_filename}"] if gguf_filename else [])
    if any(_best_family_match(model_identity(n).lower()) is not None for n in needles):
        return None
    segments = [seg for n in needles for seg in re.split(r"[/\\]+", n.lower()) if seg]
    if any(_token_in_needle(kw, seg) for kw in _EDIT_KEYWORDS for seg in segments):
        return None
    if any(excluded_model_reason(n) for n in needles):
        return None
    from .diffusion_hub_evidence import cached_family

    name = cached_family(repo_id, gguf_filename)
    return detect_family("", override = name) if name else None


def _names_another_model(needles: Sequence[str]) -> bool:
    """A video model or one Unsloth excludes: neither is in this module's image families."""
    from .video_families import detect_video_family
    return any(excluded_model_reason(n) or detect_video_family(n) is not None for n in needles)


def _family_from_content(
    fam: Optional[DiffusionFamily], repo_id: str, gguf_filename: Optional[str]
) -> Optional[DiffusionFamily]:
    from .diffusion_content import local_pick_file, resolve_family_with_content
    from .diffusion_own_files import own_prequant_file
    from utils.models.gguf_metadata import is_tokenized_llama_gguf

    path = local_pick_file(repo_id, gguf_filename)
    if not path or (fam is None and is_tokenized_llama_gguf(path)):
        return fam
    needles = [repo_id] + ([f"{repo_id}/{gguf_filename}"] if gguf_filename else [])
    vetoed = fam is None and any(
        _best_family_match(model_identity(n).lower()) is not None for n in needles
    )
    if fam is None and not vetoed:
        fam = _family_from_gguf_arch(path)
    name, refused = resolve_family_with_content(fam.name if fam else None, path, "image", vetoed)
    if name is None:
        if refused or vetoed or _names_another_model(needles):
            return None
        own = own_prequant_file(repo_id, gguf_filename)
        return detect_family(own.base) if own is not None else None
    if fam is not None and fam.name == name:
        return fam
    return detect_family("", override = name)


def _family_from_gguf_arch(path: str) -> Optional[DiffusionFamily]:
    if not path.lower().endswith(".gguf"):
        return None
    try:
        from utils.gguf_archs import FAMILY_NAMING_DIFFUSION_GGUF_ARCHS
        from utils.models.gguf_metadata import read_gguf_architecture
        arch = (read_gguf_architecture(path) or "").strip().lower()
    except Exception:  # noqa: BLE001 -- an unreadable header leaves the name verdict alone
        return None
    if arch not in FAMILY_NAMING_DIFFUSION_GGUF_ARCHS:
        return None
    return detect_family("", override = arch)


def resolve_base_repo(fam: DiffusionFamily, base_repo: Optional[str]) -> str:
    base = (base_repo or "").strip()
    return base or fam.base_repo


# Swapped at fetch sites only, never in resolve_base_repo. A mirror must be a complete copy.
_GATED_MIRROR_PAIRS: tuple[tuple[str, str], ...] = (
    ("black-forest-labs/FLUX.1-dev", "unsloth/FLUX.1-dev"),
    ("black-forest-labs/FLUX.1-schnell", "unsloth/FLUX.1-schnell"),
    ("black-forest-labs/FLUX.1-Kontext-dev", "unsloth/FLUX.1-Kontext-dev"),
    ("black-forest-labs/FLUX.1-Krea-dev", "unsloth/FLUX.1-Krea-dev"),
    ("black-forest-labs/FLUX.2-dev", "unsloth/FLUX.2-dev"),
    ("black-forest-labs/FLUX.2-klein-9B", "unsloth/FLUX.2-klein-9B"),
    ("black-forest-labs/FLUX.2-klein-base-9B", "unsloth/FLUX.2-klein-base-9B"),
    ("black-forest-labs/flux-3-image-klein", "unsloth/flux-3-image-klein-FP8"),
    ("black-forest-labs/flux-3-image-klein-base", "unsloth/flux-3-image-klein-base-FP8"),
    ("krea/Krea-2-Turbo", "unsloth/Krea-2-Turbo"),
    ("krea/Krea-2-Raw", "unsloth/Krea-2-Raw"),
    ("ideogram-ai/ideogram-4-fp8", "unsloth/ideogram-4-fp8"),
    ("ideogram-ai/ideogram-4-nf4", "unsloth/ideogram-4-nf4"),
    ("ideogram-ai/ideogram-4-nf4-diffusers", "unsloth/ideogram-4-nf4-diffusers"),
)

_UNGATED_MIRROR_PAIRS: tuple[tuple[str, str], ...] = (
    ("Qwen/Qwen-Image-2512", "unsloth/Qwen-Image-2512"),
    ("Qwen/Qwen-Image-2.1", "unsloth/Qwen-Image-2.1"),
    ("Qwen/Qwen-Image", "unsloth/Qwen-Image"),
    ("Qwen/Qwen-Image-Edit-2511", "unsloth/Qwen-Image-Edit-2511"),
    ("Qwen/Qwen-Image-2.1-Turbo", "unsloth/Qwen-Image-2.1-Turbo-FP8"),
    ("Qwen/Qwen-Image-Edit", "unsloth/Qwen-Image-Edit-GGUF"),
    ("Qwen/Qwen-Image-Edit-2509", "unsloth/Qwen-Image-Edit-2509-GGUF"),
    ("Qwen/Qwen-Image-Layered", "unsloth/Qwen-Image-Layered-GGUF"),
    ("OpenMOSS-Team/MOSS-Image-SFT", "unsloth/MOSS-Image-SFT-FP8"),
    ("OpenMOSS-Team/MOSS-Image-Base", "unsloth/MOSS-Image-Base-FP8"),
    ("black-forest-labs/FLUX.2-klein-4B", "unsloth/FLUX.2-klein-4B"),
    # Lookup is by exact id, so every variant needs its own row.
    ("black-forest-labs/FLUX.2-klein-base-4B", "unsloth/FLUX.2-klein-base-4B"),
    ("Tongyi-MAI/Z-Image-Turbo", "unsloth/Z-Image-Turbo"),
    ("Tongyi-MAI/Z-Image", "unsloth/Z-Image-GGUF"),
    ("Alpha-VLLM/Lumina-Image-2.0", "unsloth/Lumina-Image-2.0"),
    ("HiDream-ai/HiDream-I1-Full", "unsloth/HiDream-I1-Full"),
    ("HiDream-ai/HiDream-I1-Dev", "unsloth/HiDream-I1-Dev"),
    ("HiDream-ai/HiDream-I1-Fast", "unsloth/HiDream-I1-Fast"),
    ("stabilityai/stable-diffusion-xl-base-1.0", "unsloth/stable-diffusion-xl-base-1.0"),
    ("stabilityai/sdxl-turbo", "unsloth/sdxl-turbo"),
)
_MIRROR_PAIRS: tuple[tuple[str, str], ...] = _GATED_MIRROR_PAIRS + _UNGATED_MIRROR_PAIRS

# HunyuanVideo-1.5 is absent on purpose: its licence excludes the EU, UK and South Korea.
_VIDEO_GATED_MIRROR_PAIRS: tuple[tuple[str, str], ...] = (
    ("Lightricks/LTX-2.5-Diffusers", "unsloth/LTX-2.5-FP8"),
    ("Lightricks/LTX-2.5", "unsloth/LTX-2.5-GGUF"),
)
_VIDEO_UNGATED_MIRROR_PAIRS: tuple[tuple[str, str], ...] = (
    ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "unsloth/Wan2.2-TI2V-5B-FP8"),
    ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", "unsloth/Wan2.2-T2V-A14B-FP8"),
    ("Lightricks/LTX-2", "unsloth/LTX-2-FP8"),
    ("Lightricks/LTX-2.3", "unsloth/LTX-2.3-FP8"),
    ("MiniMaxAI/MiniMax-H3", "unsloth/MiniMax-H3"),
)
_VIDEO_MIRROR_PAIRS: tuple[tuple[str, str], ...] = (
    _VIDEO_GATED_MIRROR_PAIRS + _VIDEO_UNGATED_MIRROR_PAIRS
)

# Listed by hand, not by suffix: unsloth/ideogram-4-fp8 is a plain full mirror and must canonicalise.
_ARTIFACT_MIRRORS: frozenset[str] = frozenset(
    {
        "unsloth/z-image-gguf",
        "unsloth/qwen-image-2.1-turbo-fp8",
        "unsloth/qwen-image-edit-gguf",
        "unsloth/qwen-image-edit-2509-gguf",
        "unsloth/qwen-image-layered-gguf",
        "unsloth/moss-image-sft-fp8",
        "unsloth/moss-image-base-fp8",
    }
)
_ALL_MIRROR_PAIRS: tuple[tuple[str, str], ...] = _MIRROR_PAIRS + _VIDEO_MIRROR_PAIRS
_GATED_MIRRORS: dict[str, str] = {u.lower(): m for u, m in _ALL_MIRROR_PAIRS}
_MIRROR_UPSTREAM: dict[str, str] = {m.lower(): u for u, m in _ALL_MIRROR_PAIRS}
_GATED_UPSTREAMS: frozenset[str] = frozenset(
    u.lower() for u, _m in _GATED_MIRROR_PAIRS + _VIDEO_GATED_MIRROR_PAIRS
)

_RETIRED_FULL_COPIES: dict[str, str] = {
    "unsloth/flux-3-image-klein": "black-forest-labs/flux-3-image-klein",
    "unsloth/flux-3-image-klein-base": "black-forest-labs/flux-3-image-klein-base",
}


_RETIRED_COPY_SNAPSHOT = re.compile(
    r"(?:^|[\\/])models--unsloth--(flux-3-image-klein(?:-base)?)[\\/]snapshots[\\/][^\\/]+[\\/]?$",
    re.IGNORECASE,
)


def retired_full_copy_base(repo_id: Optional[str]) -> Optional[str]:
    key = (repo_id or "").strip()
    base = _RETIRED_FULL_COPIES.get(key.lower())
    if base is None:
        snapshot = _RETIRED_COPY_SNAPSHOT.search(key)
        base = (
            _RETIRED_FULL_COPIES.get(f"unsloth/{snapshot.group(1).lower()}") if snapshot else None
        )
    return base


def retired_copy_loads_from_disk(source: Optional[str], *, companion: bool = False) -> bool:
    """A companion base's single file supplies the transformer, so that folder needs only its config."""
    key = (source or "").strip()
    if not key or retired_full_copy_base(key) is None and not _is_local_path(key):
        return False
    try:
        if _is_local_path(key):
            root: Optional[Path] = Path(key).expanduser()
        else:
            from utils.hf_cache_settings import active_hf_hub_cache

            repo = Path(active_hf_hub_cache()) / f"models--{key.replace('/', '--')}"
            commit = (repo / "refs" / "main").read_text(encoding = "utf-8")
            root = repo / "snapshots" / commit if commit else None
        if root is None or not root.is_dir():
            return False
        from .diffusion_flux3 import FLUX3_COMPONENT_FOLDERS, FLUX3_INDEX

        return local_pipeline_components_are_complete(
            root,
            FLUX3_INDEX,
            excluded_components = ("transformer",) if companion else (),
            fixed_component_folders = FLUX3_COMPONENT_FOLDERS,
        )
    except (OSError, UnicodeDecodeError):
        return False


_PINNED_REVISIONS: "contextvars.ContextVar[Optional[dict[str, str]]]" = contextvars.ContextVar(
    "unsloth_pinned_repo_revisions", default = None
)


def _pins() -> "contextvars.ContextVar[Optional[dict[str, str]]]":
    return _PINNED_REVISIONS


class pinned_repo_revision:
    def __init__(self, repo: Optional[str], revision: Optional[str]):
        self._key = (
            (repo or "").strip().lower() if repo and revision and not _is_local_path(repo) else ""
        )
        self._revision = revision
        self._token = None

    def __enter__(self) -> "pinned_repo_revision":
        if self._key:
            var = _pins()
            self._token = var.set({**(var.get() or {}), self._key: str(self._revision)})
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._token is not None:
            _pins().reset(self._token)
            self._token = None


def pinned_revision_kwargs(repo: Any) -> dict[str, str]:
    if not isinstance(repo, str) or not repo:
        return {}
    revision = (_pins().get() or {}).get(repo.strip().lower())
    return {"revision": revision} if revision else {}


def mirror_repo(repo_id: Optional[str]) -> Optional[str]:
    return _GATED_MIRRORS.get((repo_id or "").strip().lower())


def mirror_hosts_artifacts(repo_id: Optional[str]) -> bool:
    return (repo_id or "").strip().lower() in _ARTIFACT_MIRRORS


def upstream_is_gated(repo_id: Optional[str]) -> bool:
    return (repo_id or "").strip().lower() in _GATED_UPSTREAMS


def named_variant_base(fam: "DiffusionFamily", *names: Optional[str]) -> Optional[str]:
    def fold(text: Optional[str]) -> str:
        return "".join(c for c in (text or "").lower() if c.isalnum())

    variants = [
        (b, fold(b.rsplit("/", 1)[-1])) for b in getattr(fam, "named_variant_bases", ()) or ()
    ]
    plain = fold((getattr(fam, "base_repo", "") or "").rsplit("/", 1)[-1])
    for name in reversed([n for n in names if n]):
        identity = fold(model_identity(name))
        hits = [b for b, key in variants if key and key in identity]
        if hits:
            return max(hits, key = len)
        if plain and plain in identity:
            return None
    return None


# Every component but the denoiser is byte-identical to the mapped base's, which has an ungated mirror.
_COMPANION_BASES: dict[str, str] = {
    "black-forest-labs/flux.2-klein-9b-kv": "black-forest-labs/FLUX.2-klein-9B",
}


def companion_base(base: Optional[str]) -> Optional[str]:
    return _COMPANION_BASES.get((base or "").strip().lower(), base)


def canonical_base(repo_id: Optional[str]) -> str:
    """Base-keyed tables hold upstream ids; an unmapped mirror id makes the _FLUX2_BASE_INNER_DIM guard fail open."""
    base = (repo_id or "").strip()
    return _MIRROR_UPSTREAM.get(base.lower(), base)


def pinned_copy_of(path: Optional[str], repo_id: Optional[str]) -> Optional[str]:
    from .model_ids import hf_cache_repo_id

    held = hf_cache_repo_id(path)
    same = held and canonical_base(held).lower() == canonical_base(repo_id).lower()
    return path if same else None


_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".ckpt", ".gguf"})


def _cached_revisions(root: Path, repo_id: str) -> list[Path]:
    """Without refs/main every snapshot counts, since a commit-pinned download leaves no ref."""
    try:
        repo = root / f"models--{repo_id.replace('/', '--')}"
        ref = repo / "refs" / "main"
        revs = (
            [repo / "snapshots" / ref.read_text(encoding = "utf-8").strip()]
            if ref.is_file()
            else sorted((repo / "snapshots").iterdir())
        )
        return [rev for rev in revs if rev.is_dir()]
    except Exception:  # noqa: BLE001 -- an unreadable/absent cache just means "not cached"
        return []


def _root_revision_coverage(root: Path, repo_id: str, wanted: Sequence[str]) -> set[frozenset[str]]:
    covers: set[frozenset[str]] = {frozenset()}
    for rev in _cached_revisions(root, repo_id):
        covers.add(frozenset(name for name in wanted if (rev / name).exists()))
    return covers


def _root_holds_upstream(root: Path, repo_id: str, wanted: Sequence[str]) -> bool:
    try:
        for rev in _cached_revisions(root, repo_id):
            if wanted:
                if all((rev / name).exists() for name in wanted):
                    return True
            elif any(
                p.suffix.lower() in _WEIGHT_SUFFIXES
                and p.is_file()
                and not is_appledouble_metadata(p)
                for p in rev.rglob("*")
            ):
                return True
        return False
    except Exception:  # noqa: BLE001 -- an unreadable/absent cache just means "not cached"
        return False


def _upstream_is_cached(
    repo_id: str,
    files: Optional[Sequence[str]] = None,
    *,
    other_root: bool = False,
) -> bool:
    """Within a root, one revision must hold all files, else a stray config pins the load to the gated upstream."""
    try:
        from utils.hf_cache_settings import active_hf_hub_cache

        roots = [Path(active_hf_hub_cache())]
        if other_root:
            from huggingface_hub import constants
            fallback = Path(constants.HF_HUB_CACHE)
            if fallback != roots[0]:
                roots.append(fallback)
        wanted = tuple(files or ())
        if wanted and len(roots) > 1:
            reachable = {frozenset()}
            for root in roots:
                covers = _root_revision_coverage(root, repo_id, wanted)
                reachable = {have | cover for have in reachable for cover in covers}
            return any(set(wanted) <= have for have in reachable)
        return any(_root_holds_upstream(root, repo_id, wanted) for root in roots)
    except Exception:  # noqa: BLE001 -- an unreadable/absent cache just means "not cached"
        return False


def cache_holds_files(repo_id: str, files: Sequence[str]) -> bool:
    return bool(files) and _upstream_is_cached(repo_id, tuple(files))


_SD_CPP_LEGACY_SOURCES: dict[str, str] = {}


def legacy_source_repo(repo_id: Optional[str]) -> Optional[str]:
    return _SD_CPP_LEGACY_SOURCES.get((repo_id or "").strip().lower())


def prefer_cached_legacy_source(repo_id: str, files: Optional[Sequence[str]] = None) -> str:
    legacy = _SD_CPP_LEGACY_SOURCES.get((repo_id or "").strip().lower())
    if not legacy:
        return repo_id
    return legacy if _upstream_is_cached(legacy, files, other_root = True) else repo_id


def _is_local_path(base: str) -> bool:
    try:
        return Path(base or "").expanduser().exists()
    except OSError:
        return False


def prefer_ungated_mirror(
    base: str,
    hf_token: Optional[str] = None,
    *,
    files: Optional[Sequence[str]] = None,
    other_root: bool = False,
) -> str:
    """Swap to the identical ungated mirror at fetch time only (no network); off under UNSLOTH_DIFFUSION_NO_MIRROR."""
    del hf_token  # noqa: F841 -- signature stability only
    if os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip():
        # An artifact repo's GGUF / FP8 checkpoint does not exist under the upstream id.
        if _is_local_path(base) or mirror_hosts_artifacts(base):
            return base
        return canonical_base(base)
    mirror = mirror_repo(base)
    if not mirror:
        return base
    if _is_local_path(base):
        return base
    cached = (
        _upstream_is_cached(base, files, other_root = True)
        if other_root
        else _upstream_is_cached(base, files)
    )
    return base if cached else mirror


_GENERATION_DEFAULTS: tuple[tuple[str, int, float], ...] = (
    ("z-image-turbo", 8, 0.0),
    # FLUX.1 Krea dev is not a Krea 2: must precede the generic "krea" key.
    ("flux.1-krea", 20, 3.5),
    ("krea-2-raw", 52, 3.5),
    ("krea-2-base", 52, 3.5),
    ("krea2-raw", 52, 3.5),
    ("krea2-base", 52, 3.5),
    # flux1-krea goes before "krea", the no-CFG row for distilled Krea 2 Turbo and other non-Raw krea ids.
    ("flux1-krea", 20, 3.5),
    ("flux-krea", 20, 3.5),
    ("krea", 8, 0.0),
    ("flux.1-schnell", 4, 0.0),
    ("flux1-schnell", 4, 0.0),
    ("kontext", 20, 2.5),  # editing: before the generic flux.1
    ("flux.1", 20, 3.5),
    ("flux1", 20, 3.5),
    # FLUX.3 Image Klein follows BFL's reference; diffusers and ComfyUI still say base CFG 3.5.
    ("flux.3-klein-base", 50, 4.0),
    ("flux-3-image-klein-base", 50, 4.0),
    ("flux3-image-klein-base", 50, 4.0),
    ("flux3-klein-base", 50, 4.0),
    ("flux.3-klein", 16, 1.0),
    ("flux-3-image-klein", 16, 1.0),
    ("flux3-image-klein", 16, 1.0),
    ("flux3-klein", 16, 1.0),
    # Must precede the generic distilled key.
    ("flux.2-klein-base", 20, 5.0),
    ("flux.2-klein", 4, 1.0),
    ("flux.2-dev", 20, 4.0),
    # Must precede the generic qwen-image key, Turbo before 2.1.
    ("qwen-image-2.1-turbo", 8, 1.0),
    ("qwen-image-21-turbo", 8, 1.0),
    ("qwenimage21-turbo", 8, 1.0),
    ("qwenimage21turbo", 8, 1.0),
    ("qwen-image-2.1", 25, 1.0),
    ("qwen-image-21", 25, 1.0),
    ("qwen_image_21", 25, 1.0),
    ("qwenimage21", 25, 1.0),
    ("qwen-image-layered", 20, 2.5),
    ("qwen_image_layered", 20, 2.5),
    ("qwenimagelayered", 20, 2.5),
    ("qwen-image-edit-2509", 20, 4.0),
    ("qwen-image-edit", 40, 4.0),
    ("qwen-image-2512", 50, 4.0),
    ("qwen-image-flash", 4, 1.0),
    ("qwen-image", 20, 4.0),
    # diffusers Z-Image g = ComfyUI cfg - 1 (pos + g * (pos - neg)).
    ("z-image", 25, 3.0),
    ("lumina", 50, 4.0),
    # From the tencent/HunyuanImage-2.1 README.
    ("hunyuanimage-2.1-distilled", 8, 3.25),
    ("hunyuanimage2.1-distilled", 8, 3.25),
    ("hunyuanimage", 50, 3.5),
    ("hidream-i1-dev", 28, 0.0),
    ("hidream-i1-fast", 16, 0.0),
    ("hidream", 50, 5.0),
    # Must precede the Ideogram 4 key.
    ("ideogram-4.6", 12, 1.0),
    ("ideogram4.6", 12, 1.0),
    ("ideogram", 20, 7.0),
    ("minimax-h3-image", 6, 1.0),
    ("minimax_h3_image", 6, 1.0),
    ("minimaxh3image", 6, 1.0),
    ("h3-image", 6, 1.0),
    ("moss-image", 25, 2.5),
    ("moss_image", 25, 2.5),
    ("mossimage", 25, 2.5),
    ("kromoss", 25, 2.5),
    ("sdxl-turbo", 1, 0.0),
    ("sd_xl_turbo", 1, 0.0),
    ("stable-diffusion-xl", 25, 7.0),
    ("sdxl", 25, 7.0),
    ("sd_xl_base", 25, 7.0),
    # Must precede the base repo key.
    (ANIMA_TURBO_KEY, 10, 1.0),
    # Keyed by base repo: a bare "anima" would match Animagine XL (SDXL) files.
    ("circlestone-labs/anima", 30, 4.0),
    ("chroma1-hd-flash", 16, 1.0),
    ("chroma1-flash", 16, 1.0),
    ("chroma-flash", 16, 1.0),
    ("chroma", 26, 3.5),
)
_GENERATION_DEFAULT_FALLBACK = (9, 0.0)
_NATIVE_SIZES: tuple[tuple[str, int, int], ...] = (
    ("minimax-h3-image", 2048, 2048),
    ("sdxl-turbo", 512, 512),
    ("sd_xl_turbo", 512, 512),
)
# These embed guidance rather than run CFG, so a fast build keeps the row's value.
_EMBEDDED_GUIDANCE_KEYS = ("flux.1", "flux1", "kontext", "flux.2-dev", "hunyuanimage")
_CFG_OFF_AT_ZERO_KEYS = ("z-image", "krea", "sdxl", "sd_xl", "stable-diffusion-xl", "hidream")


def _first_variant(rows: Any, identifiers: tuple[Optional[str], ...]) -> Optional[tuple]:
    for identifier in identifiers:
        needle = model_identity(identifier).lower().replace("_", "-")
        for row in rows or ():
            if row[0] in needle:
                return row
    return None


def family_pipeline_class(fam: Any, *identifiers: Optional[str]) -> Optional[str]:
    default = getattr(fam, "pipeline_class", None)
    rows = getattr(fam, "pipeline_class_variants", ()) or ()
    if not rows:
        return default
    for identifier in identifiers:
        needle = "".join(c for c in model_identity(identifier).lower() if c.isalnum())
        for key, pipeline_class in rows:
            if key and key in needle:
                return pipeline_class
    return default


def family_for_checkpoint(fam: Any, *identifiers: Optional[str]) -> Any:
    row = _first_variant(getattr(fam, "max_condition_images_variants", ()), identifiers)
    if row is None or row[1] == getattr(fam, "max_condition_images", None):
        return fam
    return replace(fam, max_condition_images = row[1])


def default_negative_prompt_for(fam: Any, *identifiers: Optional[str]) -> Optional[str]:
    row = _first_variant(getattr(fam, "default_negative_prompt_variants", ()), identifiers)
    return row[1] if row else getattr(fam, "default_negative_prompt", None)


def comfy_flow_shift_for(fam: Any, *identifiers: Optional[str]) -> Optional[float]:
    row = _first_variant(getattr(fam, "comfy_flow_shift_variants", ()), identifiers)
    return row[1] if row else getattr(fam, "comfy_flow_shift", None)


def sd_cpp_flow_shift_for(fam: Any, *identifiers: Optional[str]) -> Optional[float]:
    row = _first_variant(getattr(fam, "sd_cpp_flow_shift_variants", ()), identifiers)
    return row[1] if row else getattr(fam, "sd_cpp_flow_shift", None)


# FLUX.3 single files/GGUFs borrow the other variant's config, so set flow_map: a mismatch breaks the load.
_FLUX3_FLOW_MAP = {"flux.3-klein": True, "flux.3-klein-base": False}


def comfy_shift_node_for(fam: Any, *identifiers: Optional[str]) -> Optional[str]:
    row = _first_variant(getattr(fam, "comfy_shift_node_variants", ()), identifiers)
    return row[1] if row else getattr(fam, "comfy_shift_node", None)


def transformer_config_overrides_for(fam: Any, *identifiers: Optional[str]) -> dict[str, Any]:
    row = _first_variant(getattr(fam, "transformer_config_variants", ()), identifiers)
    overrides = dict(row[1]) if row else {}
    flow_map = _FLUX3_FLOW_MAP.get(getattr(fam, "name", None))
    if flow_map is not None:
        overrides["flow_map"] = flow_map
    return overrides


def _first_checkpoint_variant(
    keys: tuple[str, ...], identifiers: tuple[Optional[str], ...]
) -> Optional[str]:
    for identifier in identifiers:
        needle = re.sub(r"(?<=[a-z])-(?=\d)", "", normalize_family_name(model_identity(identifier)))
        for key in keys:
            if key in needle:
                return key
    return None


def transformer_variant_differs_from_base(
    fam: Any, base: Optional[str], *identifiers: Optional[str]
) -> bool:
    """A checkpoint with its own pipeline class must never be replaced by the base's DiT."""
    from .diffusion_file_recipe import sibling_companions

    if sibling_companions(fam, base, *identifiers) is not None:
        return True
    if getattr(fam, "pipeline_class_variants", ()) and family_pipeline_class(
        fam, *identifiers
    ) != family_pipeline_class(fam, base):
        return True
    keys = getattr(fam, "checkpoint_variants", ())
    if keys:
        base_key = _first_checkpoint_variant(keys, (base,))
        return base_key is not None and _first_checkpoint_variant(keys, identifiers) not in (
            None,
            base_key,
        )
    rows = getattr(fam, "transformer_config_variants", ())
    base_row = _first_variant(rows, (base,))
    return base_row is not None and _first_variant(rows, identifiers) not in (None, base_row)


@lru_cache(maxsize = 1)
def _row_families() -> dict[str, str]:
    named = {key: detect_family(key) for key, _steps, _guidance in _GENERATION_DEFAULTS}
    found = {key: fam.name for key, fam in named.items() if fam is not None}
    found.update({"flux-krea": "flux.1", "qwenimage21turbo": "qwen-image-2.1"})
    for fam in _FAMILIES:
        row = _generation_defaults_row(fam.name)
        if row is not None:
            found.setdefault(row[0], fam.name)
    return found


@lru_cache(maxsize = 512)
def _generation_defaults_row(
    *identifiers: Optional[str], family: Optional[str] = None
) -> Optional[tuple[str, int, float]]:
    for identifier in identifiers:
        needle = model_identity(identifier).lower()
        for row in _GENERATION_DEFAULTS:
            if name_key_in(row[0], needle) and (
                family is None or _row_families().get(row[0], family) == family
            ):
                return row
    return None


def names_another_family(family: Optional[str], *identifiers: Optional[str]) -> bool:
    row = _generation_defaults_row(*identifiers)
    return row is not None and family is not None and _row_families().get(row[0], family) != family


def fast_guidance(row: tuple[str, int, float]) -> Optional[float]:
    key, steps, guidance = row
    if steps < FULL_LENGTH_STEPS:
        return None
    if key.startswith(_EMBEDDED_GUIDANCE_KEYS):
        return guidance
    return 0.0 if key.startswith(_CFG_OFF_AT_ZERO_KEYS) else 1.0


@lru_cache(maxsize = 1)
def unlisted_families() -> tuple[str, ...]:
    """Families no row names: a bare "anima" row would match Animagine XL."""
    return tuple(fam.name for fam in _FAMILIES if _generation_defaults_row(fam.name) is None)


def _names_model(segment: str) -> bool:
    return _generation_defaults_row(segment) is not None or any(
        token_in_name(name, segment) for name in unlisted_families()
    )


_RECIPE_KEYS = frozenset(row[0] for row in _GENERATION_DEFAULTS)


@lru_cache(maxsize = 512)
def _fast_steps(identifiers: tuple[Optional[str], ...]) -> Optional[int]:
    names = tuple(name for name in identifiers if name and name.lower() not in _RECIPE_KEYS)
    return fast_name_steps("image", names, _names_model)


def fast_build_steps(
    *identifiers: Optional[str],
    family: Optional[str] = None,
    loaded: Any = None,
) -> Optional[int]:
    row = recipe_of_loaded_model(loaded, *identifiers, family = family) or _generation_defaults_row(
        *identifiers, family = family
    )
    if row is not None and fast_guidance(row) is None:
        return None
    return _fast_steps(identifiers)


def named_generation_params(
    *identifiers: Optional[str], family: Optional[str] = None
) -> Optional[tuple[int, float]]:
    row = _generation_defaults_row(*identifiers, family = family)
    if row is None:
        return None
    guidance = fast_guidance(row)
    steps = None if guidance is None else _fast_steps(identifiers)
    return (row[1], row[2]) if steps is None else (steps, guidance)


def anima_turbo_named(filename: Optional[str], repo_id: Optional[str] = None) -> bool:
    """Anima loads only: a file name saying Anima or Turbo decides (Turbo repos can hold base files), else the repo."""
    name = PurePosixPath((filename or "").replace("\\", "/")).name.lower()
    if "turbo" in name or "anima" in name:
        return "turbo" in name
    return "turbo" in model_identity(repo_id).lower()


_KREA2_RAW_KEYS = frozenset({"krea-2-raw", "krea-2-base", "krea2-raw", "krea2-base"})


def krea2_raw_checkpoint(*identifiers: Optional[str]) -> bool:
    row = _generation_defaults_row(*identifiers)
    return row is not None and row[0] in _KREA2_RAW_KEYS


def krea2_sd_cpp_flow_shift(width: int, height: int) -> float:
    """Raw computes mu from packed latent tokens; sd.cpp's FLUX denoiser takes the shift as mu itself."""
    tokens = (int(height) // 16) * (int(width) // 16)
    slope = (1.15 - 0.5) / (6400 - 256)
    return tokens * slope + (0.5 - slope * 256)


def default_generation_params(
    *identifiers: Optional[str],
    family: Optional[str] = None,
    loaded: Any = None,
) -> tuple[int, float]:
    return generation_params_with_grid(None, *identifiers, family = family, loaded = loaded)


def recipe_of_loaded_model(
    loaded: Any,
    *identifiers: Optional[str],
    family: Optional[str] = None,
) -> Optional[tuple[str, int, float]]:
    own = _generation_defaults_row(loaded.repo) if loaded is not None else None
    named = _generation_defaults_row(*identifiers, family = family) if own is not None else None
    if named is None:
        return own
    plain = _generation_defaults_row(family)
    return own if loaded.sure and plain is not None and named[1:] == plain[1:] else None


def generation_params_with_grid(
    grid: Optional[tuple[float, ...]],
    *identifiers: Optional[str],
    family: Optional[str] = None,
    loaded: Any = None,
) -> tuple[int, float]:
    own = recipe_of_loaded_model(loaded, *identifiers, family = family)
    named = named_generation_params(*identifiers, family = family) if own is None else None
    if named is not None:
        return named
    steps, guidance = _GENERATION_DEFAULT_FALLBACK if own is None else own[1:]
    fast = len(grid) if grid else _fast_steps(identifiers)
    if fast and own is not None:
        distilled = fast_guidance(own)
        guidance = guidance if distilled is None else distilled
    return fast or steps, guidance


def family_prequant_repo(
    fam: DiffusionFamily,
    scheme: str,
    base_repo: Optional[str] = None,
) -> Optional[str]:
    if nvfp4_blocked(scheme):
        return None
    base = canonical_base(base_repo).lower()
    named = named_variant_base(fam, base_repo) if base else None
    if named and named.lower() != base:
        if (
            base.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            != named.lower().rsplit("/", 1)[-1]
        ):
            return None
        base = named.lower()
    if base:
        from .diffusion_own_weights import keeps_own_weights

        if keeps_own_weights(base_repo, named or getattr(fam, "base_repo", None)):
            return None
        for entry_base, entry_scheme, repo_id in fam.prequant_variant_repos:
            if entry_base == base and entry_scheme == scheme:
                return repo_id
        # A named variant has weights of its own: the family's file is never right for it.
        if named or base in (getattr(fam, "prequant_excluded_bases", ()) or ()):
            return None
    for entry_scheme, repo_id in fam.prequant_repos:
        if entry_scheme == scheme:
            return repo_id
    return None


def family_prequant_filename(
    fam: DiffusionFamily,
    scheme: str,
    task: Optional[str] = None,
) -> Optional[str]:
    wanted = (task or "").strip().lower()
    agnostic: Optional[str] = None
    for entry in getattr(fam, "prequant_filenames", ()) or ():
        if not isinstance(entry, (tuple, list)):
            continue
        if len(entry) == 2:
            entry_scheme, filename = entry
            if entry_scheme == scheme and agnostic is None and filename:
                agnostic = filename
        elif len(entry) == 3:
            entry_scheme, entry_task, filename = entry
            if (
                wanted
                and entry_scheme == scheme
                and (entry_task or "").strip().lower() == wanted
                and filename
            ):
                return filename
    return agnostic


_DIFFUSERS_DROPPED_PY39 = "0.37.0"
_DIFFUSERS_DROPPED_PY310 = "0.42.0"
_MAX_PIPELINE_MANIFEST_BYTES = 1 << 20

_PIPELINE_MIN_DIFFUSERS: dict[str, str] = {
    "MiniMaxH3Transformer3DModel": "0.40.0",
    "Flux2Pipeline": "0.36.0",
    "ZImagePipeline": "0.36.0",
    "ZImageImg2ImgPipeline": "0.36.0",
    "HunyuanImagePipeline": "0.36.0",
    "HunyuanVideo15Pipeline": "0.36.0",
    "QwenImageControlNetPipeline": "0.36.0",
    "QwenImageEditPlusPipeline": "0.36.0",
    "Flux2KleinPipeline": "0.37.0",
    "Flux2KleinKVPipeline": "0.38.0",
    "ZImageInpaintPipeline": "0.37.0",
    "LTX2Pipeline": "0.37.0",
    "QwenImageLayeredPipeline": "0.37.0",
    "Flux2KleinInpaintPipeline": "0.38.0",
    "Ideogram4Pipeline": "0.39.0",
    "QwenImage21Pipeline": "0.41.0",
    # 0.40.0 resolves a group-offloaded transformer's device as the CPU.
    "Cosmos3OmniPipeline": "0.41.0",
    # huggingface/diffusers#15046
    "Flux3ModularPipeline": "0.42.0",
    "Flux3DistilledModularPipeline": "0.42.0",
    "Krea2Pipeline": "0.39.0",
    "AnimaModularPipeline": "0.39.0",
    "QwenImagePipeline": "0.35.0",
    "QwenImageImg2ImgPipeline": "0.35.0",
    "QwenImageInpaintPipeline": "0.35.0",
    "FluxKontextPipeline": "0.35.0",
    "HiDreamImagePipeline": "0.34.0",
    "ChromaPipeline": "0.34.0",
    "WanPipeline": "0.33.0",
    "Lumina2Pipeline": "0.33.0",
    "FluxPipeline": "0.30.0",
    "FluxImg2ImgPipeline": "0.30.0",
    "FluxInpaintPipeline": "0.30.0",
}


def _version_tuple(v: str) -> tuple[int, ...]:
    out: list[int] = []
    for part in str(v).split("."):
        if not part.isdigit():
            break
        out.append(int(part))
    return tuple(out)


def pipeline_class_requirement(pipeline_class: str) -> tuple[Optional[str], bool]:
    minimum = _PIPELINE_MIN_DIFFUSERS.get(pipeline_class)
    if minimum is None:
        return None, False
    return minimum, _version_tuple(minimum) >= _version_tuple(_DIFFUSERS_DROPPED_PY39)


def _json_dict(path: Path, max_bytes: int = _MAX_PIPELINE_MANIFEST_BYTES) -> Optional[dict]:
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        # PowerShell writes JSON with a UTF-8 BOM.
        payload = json.loads(path.read_text(encoding = "utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    return payload if isinstance(payload, dict) else None


# The pipeline takes no vision_encoder, and Studio passes sound_tokenizer=None.
COSMOS3_UNUSED_COMPONENTS = frozenset({"sound_tokenizer", "vision_encoder"})
_CALLER_SUPPLIED_COMPONENTS = {"HiDreamImagePipeline": frozenset({"text_encoder_4", "tokenizer_4"})}
_UNLOADED_COMPONENTS = {
    "Cosmos3OmniPipeline": COSMOS3_UNUSED_COMPONENTS,
    "Cosmos3OmniDiffusersPipeline": COSMOS3_UNUSED_COMPONENTS,
    # LTX-2 has no use for it; LTX-2.5 loads it apart from the pipeline.
    "LTX2Pipeline": frozenset({"latent_upsampler"}),
}
_IN_TREE_PORT_LIBRARIES = {
    ("pipeline_moss_image", "MOSSImageTransformer"): "diffusers",
    ("pipeline_moss_image", "MOSSImageScheduler"): "diffusers",
    ("ltx2", "LTX2TextConnectors"): "diffusers",
    ("ltx2", "LTX2Vocoder"): "diffusers",
    ("ltx2", "LTX2VocoderWithBWE"): "diffusers",
}
# The load uses variant=None, which cannot open *.fp16.safetensors.
_LOCAL_PIPELINE_WEIGHT_FORMATS = (
    (("diffusion_pytorch_model", "model"), "safetensors"),
    (("diffusion_pytorch_model", "pytorch_model"), "bin"),
)
_MAX_PIPELINE_WEIGHT_INDEX_BYTES = 64 * 1024 * 1024
_LOCAL_PIPELINE_METADATA_CONFIGS = (
    (("tokenizer",), ("tokenizer_config.json",)),
    (("scheduler",), ("scheduler_config.json",)),
    (("guider", "guidance"), ("guider_config.json",)),
    (("featureextractor", "imageprocessor"), ("preprocessor_config.json",)),
    (("processor",), ("processor_config.json", "preprocessor_config.json")),
)
_SELF_CONTAINED_TOKENIZER_ASSETS = (
    "tokenizer.json",
    "vocab.txt",
    "spiece.model",
    "tokenizer.model",
    "sentencepiece.bpe.model",
)


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _safe_relative_parts(text: str) -> Optional[tuple[str, ...]]:
    # Backslashes and drive prefixes would escape on Windows.
    relative = PurePosixPath(text)
    if "\\" in text or ":" in text or relative.is_absolute() or ".." in relative.parts:
        return None
    return relative.parts


def _local_weights_are_complete(
    component: Path,
    library_name: str,
    accept_twin: bool = True,
) -> bool:
    # The first format with any weights decides: a leftover .bin index cannot veto safetensors.
    for stems, ext in _LOCAL_PIPELINE_WEIGHT_FORMATS:
        # Transformers never reads diffusion_pytorch_model*.
        if library_name == "transformers":
            stems = tuple(s for s in stems if s != "diffusion_pytorch_model")
            if any(_nonempty_file(component / f"{s}.{ext}") for s in stems):
                return True
        index = next(
            (p for s in stems if (p := component / f"{s}.{ext}.index.json").exists()), None
        )
        if index is not None:
            weight_map = (_json_dict(index, _MAX_PIPELINE_WEIGHT_INDEX_BYTES) or {}).get(
                "weight_map"
            )
            shards = (
                {str(v) for v in weight_map.values() if v} if isinstance(weight_map, dict) else ()
            )
            parts = [_safe_relative_parts(shard) for shard in shards]
            return bool(parts) and all(
                p is not None and _nonempty_file(component.joinpath(*p)) for p in parts
            )
        sizes = [w.stat().st_size for s in stems if (w := component / f"{s}.{ext}").is_file()]
        if sizes:
            return any(sizes)
    return accept_twin and any(
        _nonempty_file(component / f"{s}.fp16.safetensors")
        for s in ("diffusion_pytorch_model", "model")
        if library_name != "transformers" or s != "diffusion_pytorch_model"
    )


def _local_pipeline_component_is_complete(
    component: Path,
    library_name: str,
    class_name: str,
    config_only_model_components: bool,
    accept_twin: bool = True,
) -> bool:
    if not component.is_dir():
        return False
    library_name = _IN_TREE_PORT_LIBRARIES.get((library_name, class_name), library_name)
    if library_name not in {"diffusers", "transformers"}:
        return any(_nonempty_file(child) for child in component.iterdir())
    identity = class_name.replace("_", "").lower()
    for tokens, config_names in _LOCAL_PIPELINE_METADATA_CONFIGS:
        if not any(token in identity for token in tokens):
            continue
        # A diffusers *Tokenizer class is a model with weights.
        if tokens[0] == "tokenizer" and library_name == "diffusers":
            continue
        if not any(
            _json_dict(component / name, _MAX_PIPELINE_WEIGHT_INDEX_BYTES) is not None
            for name in config_names
        ):
            return False
        if tokens[0] not in ("tokenizer", "processor") or "byt5tokenizer" in identity:
            return True
        return any(_nonempty_file(component / a) for a in _SELF_CONTAINED_TOKENIZER_ASSETS) or all(
            _nonempty_file(component / a) for a in ("vocab.json", "merges.txt")
        )
    return _json_dict(component / "config.json") is not None and (
        config_only_model_components
        or _local_weights_are_complete(component, library_name, accept_twin)
    )


def _names_a_share(spec: Sequence[Any]) -> bool:
    from utils.datasets.remote_images import is_network_share, private_sources_allowed

    source = spec[2] if len(spec) >= 3 and isinstance(spec[2], dict) else {}
    repos = (source.get("pretrained_model_name_or_path"), source.get("repo"))
    return (
        any(isinstance(repo, str) and is_network_share(repo.strip()) for repo in repos)
        and not private_sources_allowed()
    )


def local_pipeline_components_are_complete(
    root: Path | str,
    filename: str,
    *,
    excluded_components: Sequence[str] = (),
    config_only_model_components: bool = False,
    fixed_component_folders: Optional[Mapping[str, tuple[str, str, str]]] = None,
) -> bool:
    if filename not in {"model_index.json", "modular_model_index.json"}:
        return False
    base = Path(root).expanduser()
    payload = _json_dict(base / filename) or {}
    class_name = payload.get("_class_name")
    if not isinstance(class_name, str) or not class_name.strip():
        return False
    if fixed_component_folders is not None:
        try:
            return bool(fixed_component_folders) and all(
                _local_pipeline_component_is_complete(
                    base / folder,
                    library,
                    cls,
                    config_only_model_components or name in excluded_components,
                    accept_twin = False,
                )
                for name, (folder, library, cls) in fixed_component_folders.items()
            )
        except OSError:
            return False
    caller_supplied = _CALLER_SUPPLIED_COMPONENTS.get(class_name, frozenset())
    unloaded = _UNLOADED_COMPONENTS.get(class_name, frozenset())
    declared = False
    twin_only = False
    try:
        for name, spec in payload.items():
            if name.startswith("_") or not isinstance(spec, (list, tuple)):
                continue
            if name in {"", ".."} or "\\" in name or Path(name).name != name:
                return False
            if _names_a_share(spec):
                return False
            if len(spec) < 2 or not (isinstance(spec[0], str) and isinstance(spec[1], str)):
                continue
            if (
                name in excluded_components
                or name in unloaded
                or (name in caller_supplied and not (base / name).exists())
            ):
                continue
            declared = True
            component = base / name
            source = spec[2] if filename == "modular_model_index.json" and len(spec) >= 3 else None
            source = source if isinstance(source, dict) else {}
            repo = source.get("pretrained_model_name_or_path") or source.get("repo")
            if isinstance(repo, str) and repo.strip():
                repo = repo.strip()
                subfolder = source.get("subfolder")
                parts = (
                    _safe_relative_parts((subfolder or "").strip())
                    if subfolder is None or isinstance(subfolder, str)
                    else None
                )
                if parts is None:
                    return False
                rooted = Path(repo).expanduser()
                rooted = rooted if rooted.is_absolute() else base / rooted
                if not rooted.exists():
                    if repo.startswith(("/", "\\", "~", ".")) or "\\" in repo or ":" in repo:
                        return False
                    continue
                component = rooted.joinpath(*parts)
            if not _local_pipeline_component_is_complete(
                component, spec[0], spec[1], config_only_model_components
            ):
                return False
            if not config_only_model_components and _twin_only_component(component):
                twin_only = True
    except OSError:
        return False
    if declared and twin_only:
        # The loader reads .fp16 files pipeline-wide or not at all.
        from .diffusion_fp16_variant import local_fp16_variant
        return (
            local_fp16_variant(str(base), load_dtype = None, supplied = tuple(excluded_components))
            is not None
        )
    return declared


def _twin_only_component(component: Path) -> bool:
    from .diffusion_fp16_variant import is_default_weight, is_fp16_twin
    try:
        names = [entry.name for entry in component.iterdir() if entry.is_file()]
    except OSError:
        return False
    return any(is_fp16_twin(n) for n in names) and not any(is_default_weight(n) for n in names)


_UNRELEASED_MIN_DIFFUSERS: frozenset = frozenset()
# Must match the installer's DIFFUSERS_MAIN_MIN_PYTHON.
_DIFFUSERS_MAIN_MIN_PYTHON = (3, 11)

# Main builds carry these classes under a version that reads as an older release.
_PIPELINE_PROBE_FILES: dict[str, str] = {
    "Flux3ModularPipeline": "modular_pipelines/flux3/modular_pipeline.py",
    "Flux3DistilledModularPipeline": "modular_pipelines/flux3/modular_pipeline.py",
    "AnimaModularPipeline": "modular_pipelines/anima/modular_pipeline.py",
}


# (diffusers VAE module, transformers floor, family label)
_IN_TREE_PIPELINES: dict[str, tuple[str, str, str]] = {
    "MOSSImagePipeline": ("models/autoencoders/autoencoder_kl_flux2.py", "5.3.0", "MOSS-Image"),
    "MiniMaxH3ImagePipeline": ("models/attention_dispatch.py", "4.57.0", "MiniMax-H3-Image"),
    # Vendored copy of huggingface/diffusers#15555; drop once diffusers-pin.txt has Ideogram46Pipeline.
    "Ideogram46Pipeline": ("models/autoencoders/autoencoder_kl_flux2.py", "4.57.0", "Ideogram 4.6"),
}


def in_tree_pipeline(pipeline_class: Optional[str]) -> bool:
    return str(pipeline_class or "") in _IN_TREE_PIPELINES


def _installed_transformers_version() -> Optional[str]:
    try:
        from importlib.metadata import version
        installed = version("transformers")
    except Exception:  # noqa: BLE001 - not installed / unreadable metadata
        return None
    return installed.strip() if isinstance(installed, str) and installed.strip() else None


def in_tree_pipeline_refusal(pipeline_class: str, family_name: str) -> Optional[str]:
    vae_file, min_transformers, label = _IN_TREE_PIPELINES[pipeline_class]
    installed = _installed_transformers_version()
    if installed is None:
        return f"'{family_name}' ({label}) needs transformers >= {min_transformers}, which is not installed."
    if not _installed_at_least(installed, min_transformers):
        encoder = (
            "Qwen3.5 text encoder (transformers.Qwen3_5Model)"
            if pipeline_class == "MOSSImagePipeline"
            else "Qwen3-VL text encoder (transformers.Qwen3VLModel)"
            if pipeline_class == "Ideogram46Pipeline"
            else "Qwen3-VL text encoder (transformers.Qwen3VLForConditionalGeneration)"
        )
        return (
            f"'{family_name}' ({label}) needs transformers >= {min_transformers} for its {encoder}, but this "
            f"environment has transformers {installed}. Update Unsloth Studio "
            f"(or run: pip install -U 'transformers>={min_transformers}') and restart it."
        )
    if pipeline_class == "Ideogram46Pipeline":
        import sys

        # The vendored source evaluates PEP 604 annotations at import.
        if sys.version_info < (3, 10):
            return f"'{family_name}' ({label}) needs Python 3.10 or newer. Update Unsloth Studio and restart it."
    if pipeline_class == "MiniMaxH3ImagePipeline":
        import sys

        if sys.version_info < (3, 10):
            return f"'{family_name}' ({label}) needs Python 3.10 or newer. Update Unsloth Studio and restart it."
        if _diffusers_package_has_file(vae_file) is False:
            return (
                f"'{family_name}' ({label}) needs a diffusers with the attention dispatcher (0.35 or newer). "
                f"{DIFFUSERS_UPDATE_REMEDY}"
            )
        return None
    if _diffusers_package_has_file(vae_file) is False:
        return (
            f"'{family_name}' ({label}) needs a diffusers with the FLUX.2 VAE (AutoencoderKLFlux2). "
            f"{DIFFUSERS_UPDATE_REMEDY}"
        )
    return None


def _diffusers_package_has_file(relative: str) -> Optional[bool]:
    try:
        import importlib.util

        module = sys.modules.get("diffusers")
        spec = getattr(module, "__spec__", None) if module is not None else None
        if spec is None:
            spec = importlib.util.find_spec("diffusers")
        locations = list(getattr(spec, "submodule_search_locations", None) or ())
    except Exception:  # noqa: BLE001 -- an unlocatable package answers nothing
        return None
    if not locations:
        return None
    return any((Path(location) / relative).is_file() for location in locations)


def diffusers_model_source(class_name: str) -> Optional[str]:
    """The model's source without the slow diffusers import. Empty: no such model here; None: ask the class itself."""
    if "diffusers" in sys.modules:
        return None
    try:
        for location in importlib.util.find_spec("diffusers").submodule_search_locations:
            exported = (Path(location) / "__init__.py").read_text(encoding = "utf-8")
            if class_name not in exported:
                return "" if "_import_structure" in exported else None
            models = Path(location) / "models"
            table = (models / "__init__.py").read_text(encoding = "utf-8")
            for module, names in re.findall(
                r'_import_structure\["([\w.]+)"\][^\[\n]*\[([^\]]*)\]', table
            ):
                if f'"{class_name}"' in names:
                    source = (models / f"{module.replace('.', '/')}.py").read_text(encoding = "utf-8")
                    return source if f"class {class_name}(" in source else None
    except Exception:  # noqa: BLE001 -- the caller imports diffusers instead
        pass
    return None


_DIFFUSERS_MAIN_PIN = Path(__file__).resolve().parents[2] / "requirements" / "diffusers-main.txt"
_DIFFUSERS_MAIN_COMMIT_RE = re.compile(
    r"github\.com/(?P<repo>[^/\s]+/[^/@\s]+?)(?:\.git)?@(?P<commit>[0-9a-fA-F]{40})\b"
)


DIFFUSERS_UPDATE_REMEDY = (
    "Update Unsloth to install it (in the desktop app: Settings, Check for updates; from a "
    "terminal: unsloth studio update), then restart Unsloth."
)
DIFFUSERS_MAIN_RESTART_REMEDY = (
    "Restart Unsloth: on start it installs this pinned build by itself when it can reach "
    "github.com. If that still fails, update Unsloth (in the desktop app: Settings, Check for "
    "updates)."
)


def _diffusers_main_archive_remedy() -> str:
    generic = (
        f"{DIFFUSERS_MAIN_RESTART_REMEDY} On a pip or server install, re-run the Unsloth installer "
        "(leaving UNSLOTH_DIFFUSERS_MAIN unset), which installs it from a zip archive when git is "
        "missing."
    )
    try:
        text = _DIFFUSERS_MAIN_PIN.read_text(encoding = "utf-8-sig")
    except (OSError, ValueError):
        return generic
    for line in text.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        found = _DIFFUSERS_MAIN_COMMIT_RE.search(stripped)
        if found is None:
            continue
        url = (
            f"https://github.com/{found.group('repo')}/archive/"
            f"{found.group('commit').lower()}.zip"
        )
        return (
            f"{generic} To install it by hand from a terminal with no git at all: "
            f'pip install "diffusers @ {url}"'
        )
    return generic


def _too_old_message(pipeline_class: str, family_name: str, installed: str) -> str:
    minimum, needs_py310 = pipeline_class_requirement(pipeline_class)
    if minimum is None:
        return (
            f"'{family_name}' needs a newer diffusers ({pipeline_class}); this environment has "
            f"diffusers {installed}. {DIFFUSERS_UPDATE_REMEDY} On a plain pip install: "
            "pip install -U diffusers."
        )
    if minimum in _UNRELEASED_MIN_DIFFUSERS and sys.version_info[:2] < _DIFFUSERS_MAIN_MIN_PYTHON:
        return (
            f"'{family_name}' needs diffusers >= {minimum} ({pipeline_class}), which has not been "
            f"released yet; this environment has diffusers {installed}. Unsloth installs a pinned "
            "build of diffusers main for this, and that build needs Python 3.11 or newer; this "
            f"is Python {sys.version_info[0]}.{sys.version_info[1]}. Reinstall Unsloth on Python "
            "3.11+, or wait for the diffusers release that includes it."
        )
    if minimum in _UNRELEASED_MIN_DIFFUSERS:
        remedy = _diffusers_main_archive_remedy()
        return (
            f"'{family_name}' needs diffusers >= {minimum} ({pipeline_class}), which has not been "
            f"released yet; this environment has diffusers {installed}. Unsloth installs a pinned "
            "build of diffusers main for this and that build is not here, which almost always "
            "means the install had no working git (check with: git --version) or could not reach "
            f"github.com. {remedy}"
        )
    if _version_tuple(minimum) >= _version_tuple(_DIFFUSERS_DROPPED_PY310):
        if sys.version_info[:2] < (3, 11):
            return (
                f"'{family_name}' needs diffusers >= {minimum} ({pipeline_class}); this "
                f"environment has diffusers {installed}. That release needs Python 3.11 or newer "
                f"and this is Python {sys.version_info[0]}.{sys.version_info[1]}, so updating "
                "Unsloth cannot install it here. Reinstall Unsloth on Python 3.11+."
            )
        return (
            f"'{family_name}' needs diffusers >= {minimum} ({pipeline_class}); this environment "
            f"has diffusers {installed}. {DIFFUSERS_UPDATE_REMEDY} On a plain pip install: "
            f"pip install -U 'diffusers>={minimum}' (that release needs Python >= 3.11)."
        )
    remedy = (
        f"{DIFFUSERS_UPDATE_REMEDY} On a plain pip install: pip install -U 'diffusers>={minimum}'."
    )
    if needs_py310:
        remedy += (
            f" diffusers dropped Python 3.9 in {_DIFFUSERS_DROPPED_PY39}, so that release needs "
            f"Python >= 3.10 too."
        )
    return (
        f"'{family_name}' needs diffusers >= {minimum} ({pipeline_class}); this environment has "
        f"diffusers {installed}. {remedy}"
    )


def _dummy_required_backends(cls: object) -> tuple[str, ...]:
    if not str(getattr(cls, "__module__", "")).startswith("diffusers.utils.dummy"):
        return ()
    backends = getattr(cls, "_backends", None) or ()
    return tuple(str(b) for b in backends)


def assert_pipeline_class_available(
    pipeline_class: str,
    family_name: str,
    *,
    strict: bool = False,
) -> None:
    try:
        from loggers import get_logger
        from utils.lean_media_imports import install_lean_media_imports
        from utils.torch_warmup import close_dynamo_import_window

        # A load asks this before hand_media_imports_to_load runs.
        install_lean_media_imports()
        close_dynamo_import_window(get_logger(__name__))
    except Exception:  # noqa: BLE001, S110 - optimisation only, and this module has no logger
        pass

    if in_tree_pipeline(pipeline_class):
        reason = in_tree_pipeline_refusal(pipeline_class, family_name)
        if reason is not None:
            raise ValueError(reason)
        return
    try:
        # diffusers' LTX-2 modules import a transformers class the pinned transformers lacks.
        from .ltx2_import_compat import ensure_ltx2_pipelines_importable, is_ltx2_pipeline_class

        if is_ltx2_pipeline_class(pipeline_class):
            ensure_ltx2_pipelines_importable()
        import diffusers

        present = hasattr(diffusers, pipeline_class)
        dummy_backends = _dummy_required_backends(getattr(diffusers, pipeline_class, None))
    except Exception as exc:  # noqa: BLE001 -- see below: this check must never raise anything but its own ValueError
        # The default stays silent so sd.cpp works without diffusers.
        if strict:
            raise ValueError(
                f"'{family_name}' needs diffusers ({pipeline_class}), which this environment "
                f"cannot import: {exc}. {DIFFUSERS_UPDATE_REMEDY} On a plain pip install, repair it "
                "with: pip install -U diffusers."
            ) from None
        return

    if present and dummy_backends:
        # Strict refuses: the trainer child would fail only after the GPU residents are gone.
        if not strict:
            return
        raise ValueError(
            f"'{family_name}' needs diffusers ({pipeline_class}), but this diffusers exports it as "
            f"a placeholder, which it does when a backend it requires is unavailable. That class "
            f"requires: {', '.join(dummy_backends)}. Check which of those this environment is "
            f"missing and install it."
        )

    installed = getattr(diffusers, "__version__", None)
    if present and not _present_class_below_floor(pipeline_class, installed):
        return
    raise ValueError(_too_old_message(pipeline_class, family_name, str(installed or "unknown")))


def _module_namespace_is_unreadable(module: Any) -> bool:
    if hasattr(type(module), "__getattr__"):
        return True
    if callable(getattr(module, "__getattr__", None)):
        return True
    return bool(getattr(getattr(module, "__spec__", None), "_initializing", False))


def _installed_diffusers_version() -> Optional[str]:
    module = sys.modules.get("diffusers")
    if module is not None:
        try:
            installed = getattr(module, "__version__", None)
        except Exception:  # noqa: BLE001 -- a module that raises on __version__ just falls through
            installed = None
        if isinstance(installed, str) and installed.strip():
            return installed.strip()
    try:
        from importlib.metadata import version
        installed = version("diffusers")
    except Exception:  # noqa: BLE001 -- not installed / unreadable metadata: caller fails open
        return None
    return installed.strip() if isinstance(installed, str) and installed.strip() else None


def _installed_at_least(installed: str, minimum: str) -> bool:
    """Compare release numbers only: +dfsg and .dev0 builds still have the pipeline class; unreadable versions pass."""
    try:
        from packaging.version import Version
        return Version(Version(installed).base_version) >= Version(minimum)
    except Exception:  # noqa: BLE001 -- an unparseable version must not hide a model
        return True


def _present_class_below_floor(pipeline_class: str, installed: Any) -> bool:
    minimum = _PIPELINE_MIN_DIFFUSERS.get(pipeline_class)
    if (
        minimum is None
        or minimum in _UNRELEASED_MIN_DIFFUSERS
        or pipeline_class in _PIPELINE_PROBE_FILES
        or not isinstance(installed, str)
        or not installed.strip()
    ):
        return False
    return not _installed_at_least(installed.strip(), minimum)


def family_probe_class(fam: Any) -> str:
    """ModularPipeline is generic, so probe the transformer class; listing and both training gates must share this."""
    name = str(getattr(fam, "pipeline_class", "") or "")
    if name == "ModularPipeline":
        return str(getattr(fam, "transformer_class", None) or name)
    return name


def pipeline_device_refused(fam: Optional[DiffusionFamily], device: Optional[str]) -> bool:
    if fam is None or not getattr(fam, "pipeline_cuda_only", False) or not device:
        return False
    kind = str(device).split(":")[0].strip().lower()
    return kind != "cuda" and os.environ.get("UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE", "").strip() != "1"


def family_pipeline_available(fam: Optional[DiffusionFamily]) -> bool:
    """Checks version metadata, as probing lazy attributes imports pipeline deps. Fails open."""
    if fam is None:
        return False
    name = family_probe_class(fam)
    if not name:
        return True
    if in_tree_pipeline(name):
        return in_tree_pipeline_refusal(name, getattr(fam, "name", name)) is None
    probe_file = _PIPELINE_PROBE_FILES.get(name)
    if probe_file is not None:
        has_file = _diffusers_package_has_file(probe_file)
        if has_file is not None:
            return has_file
    if "diffusers" in sys.modules:
        module = sys.modules["diffusers"]
        if module is None:
            return True
        if not _module_namespace_is_unreadable(module):
            try:
                if not hasattr(module, name):
                    return False
                installed = getattr(module, "__version__", None)
            except Exception:  # noqa: BLE001 -- a probe failure must not hide a model
                return True
            return not _present_class_below_floor(name, installed)
    minimum, _needs_py310 = pipeline_class_requirement(name)
    if minimum is None:
        return True
    installed = _installed_diffusers_version()
    if installed is None:
        return True
    return _installed_at_least(installed, minimum)


def _family_override_resolved(family_override: Optional[str], fam) -> tuple:
    reason = "detected from the model" if family_override is None else "requested"
    return (family_override, fam.name, reason)


def family_selectable(fam) -> bool:
    """Import-free: a status poll importing diffusers raced the loader's own import."""
    module = sys.modules.get("diffusers", False)
    if module is False:
        try:
            module = importlib.util.find_spec("diffusers")
        except (ImportError, ValueError):
            module = None
    return module is not None and family_pipeline_available(fam)


def modular_image_family_names(names: Iterable[str]) -> tuple[str, ...]:
    by_name = {f.name: f for f in _FAMILIES}
    return tuple(
        n
        for n in names
        if str(getattr(by_name.get(n), "pipeline_class", "")).endswith("ModularPipeline")
    )


def pipeline_available_family_names() -> tuple[str, ...]:
    return tuple(fam.name for fam in _FAMILIES if family_selectable(fam))


def family_gguf_loadable(fam: DiffusionFamily) -> bool:
    return not fam.single_file_is_pipeline and not fam.pipeline_only and fam.gguf_loadable


def family_mlx_supported(fam: Optional[DiffusionFamily]) -> bool:
    return fam is not None and bool(getattr(fam, "mlx_model_config", None))


def mlx_model_config_for(fam: DiffusionFamily, base_repo: Optional[str]) -> Optional[str]:
    if not family_mlx_supported(fam):
        return None
    key = (base_repo or "").strip().lower()
    for base, name in getattr(fam, "mlx_model_config_by_base", ()) or ():
        if key == base.lower():
            return name
    return fam.mlx_model_config


def family_sd_cpp_supported(fam: DiffusionFamily) -> bool:
    return bool(fam.sd_cpp_vae and fam.sd_cpp_text_encoders)


# Klein 9B needs Qwen3-8B (a mismatch fails deep in sd-cli); BF16 matches the released bf16 encoder.
_FLUX2_KLEIN_9B_SD_CPP_TEXT_ENCODERS = (("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-BF16.gguf", "llm"),)

SD_CPP_TEXT_ENCODER_QUANT_ENV = "UNSLOTH_SD_CPP_TEXT_ENCODER_QUANT"
_SD_CPP_TEXT_ENCODER_QUANTS = {"bf16": "BF16", "q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}
_SD_CPP_LLM_GGUF_QUANT_RE = re.compile(r"-(BF16|F16|Q8_0|Q4_K_M)\.gguf$")
_SD_CPP_REQUANTABLE_TE_REPOS = frozenset(
    {
        "unsloth/qwen3-4b-gguf",
        "unsloth/qwen3-8b-gguf",
        "unsloth/mistral-small-3.2-24b-instruct-2506-gguf",
    }
)


def sd_cpp_text_encoder_quant() -> Optional[str]:
    tag = _picked_text_encoder_quant()
    if tag is None:
        from .diffusion_memory import small_windows_radeon_pc
        if small_windows_radeon_pc():
            return "Q4_K_M"
    return tag


def _picked_text_encoder_quant() -> Optional[str]:
    raw = (os.environ.get(SD_CPP_TEXT_ENCODER_QUANT_ENV) or "").strip().lower()
    return _SD_CPP_TEXT_ENCODER_QUANTS.get(raw)


# 9B's 16-bit encoder (15.3 GiB) never stays in these Macs' GPU memory; 4B keeps BF16 (Q8_0 changes its pictures more).
_SMALL_MAC_MIB = 34 * 1024
# Nor in the RAM of a PC with 16 GB, where the engine reads it from the disk for every new prompt.
_SMALL_PC_MIB = 18 * 1024


def _small_computer_text_encoder_quant(encoders: tuple[tuple[str, str, str], ...]) -> Optional[str]:
    if encoders is not _FLUX2_KLEIN_9B_SD_CPP_TEXT_ENCODERS:
        return None
    from .diffusion_small_host import host_ram_mib
    from .sd_cpp_args import apple_silicon_machine

    total, _free = host_ram_mib()
    if total is None or total > (_SMALL_MAC_MIB if apple_silicon_machine() else _SMALL_PC_MIB):
        return None
    # A computer that already has only the complete 16-bit file keeps it: no download, same pictures for the same seed.
    from .diffusion import DiffusionBackend

    repo, large, _kind = encoders[0]
    small = _with_text_encoder_quant(encoders, "Q8_0")[0][1]
    on_disk = DiffusionBackend._hub_file_is_loadable
    return None if on_disk(repo, large) and not on_disk(repo, small) else "Q8_0"


_QWEN21_TE_REPO = "unsloth/Qwen3-VL-8B-Instruct-GGUF"
_QWEN21_SMALL_TE = "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"
_QWEN21_TE_BY_TAG = {
    "BF16": "Qwen3-VL-8B-Instruct-BF16.gguf",
    "Q8_0": "Qwen3-VL-8B-Instruct-Q8_0.gguf",
    "Q4_K_M": _QWEN21_SMALL_TE,
}
# Below these RAM sizes the 8-bit encoder (+3.3 GiB) shrinks decode tiles; without NVIDIA, weights and decode share RAM.
_QWEN21_LARGE_TE_RAM_MIB = 31 * 1024
_QWEN21_LARGE_TE_SHARED_RAM_MIB = 60 * 1024
_QWEN21_HALF_MODEL_EXTRA_MIB = 12 * 1024
# A card this size fits a Q5-or-smaller model beside the 4-bit encoder, not the 8-bit one.
_QWEN21_SMALL_TE_CARD_GIB = (30, 38)
_QWEN21_LARGE_QUANTS = frozenset({"F16", "FP16", "BF16", "F32"})


def _cuda_mask_hides_all(mask: Optional[str]) -> bool:
    if mask is None:
        return False
    seen: set[int] = set()
    for raw in mask.split(","):
        token = raw.strip()
        if not token:
            return not seen
        if token.upper().startswith(("GPU-", "MIG-")):
            return False
        if not re.fullmatch(r"[+-]?\d+", token):
            return not seen
        gpu_id = int(token)
        if gpu_id < 0:
            return not seen
        if gpu_id in seen:
            return True
        seen.add(gpu_id)
    return not seen


def _nvidia_cards_gib() -> list[float]:
    import platform

    if _cuda_mask_hides_all(
        os.environ.get("CUDA_VISIBLE_DEVICES")
    ) or platform.machine().lower() in (
        "arm64",
        "aarch64",
    ):
        return []
    try:
        from .sd_cpp_backend import _card_lookup_inventory
        devices = (_card_lookup_inventory() or {}).get("devices") or ()
    except Exception:  # noqa: BLE001
        return []
    cards: list[float] = []
    for device in devices:
        if not isinstance(device, dict) or device.get("vendor") != "nvidia":
            continue
        if device.get("shared_memory_host_backed_gb"):
            return []
        try:
            gib = float(device.get("memory_total_gb"))
        except (TypeError, ValueError):
            return []
        if not (math.isfinite(gib) and gib > 0):
            return []
        cards.append(gib)
    return cards


def _qwen21_holds_large_text_encoder(gguf_filename: Optional[str]) -> bool:
    from .diffusion_small_host import host_ram_mib
    from .sd_cpp_args import apple_silicon_machine

    total, _free = host_ram_mib()
    if total is None:
        return False
    found = re.search(r"(?:^|[-_.])(Q\d|B?FP?16|F32)", gguf_filename or "", re.IGNORECASE)
    quant = found.group(1).upper() if found else ""
    extra = _QWEN21_HALF_MODEL_EXTRA_MIB if quant in _QWEN21_LARGE_QUANTS else 0
    if apple_silicon_machine():
        return total > _SMALL_MAC_MIB + extra
    cards = _nvidia_cards_gib()
    if not cards:
        return total >= _QWEN21_LARGE_TE_SHARED_RAM_MIB + extra
    low, high = _QWEN21_SMALL_TE_CARD_GIB
    if quant not in ("Q6", "Q8", *_QWEN21_LARGE_QUANTS) and any(low <= gib < high for gib in cards):
        return False
    return total >= _QWEN21_LARGE_TE_RAM_MIB + extra


def _qwen21_text_encoder(gguf_filename: Optional[str] = None) -> str:
    tag = _picked_text_encoder_quant()
    if tag is not None:
        return _QWEN21_TE_BY_TAG[tag]
    if not _qwen21_holds_large_text_encoder(gguf_filename):
        return _QWEN21_SMALL_TE
    # Keep the cached 4-bit file: no download, and the same seed keeps its picture.
    from .diffusion import DiffusionBackend

    large, on_disk = _QWEN21_TE_BY_TAG["Q8_0"], DiffusionBackend._hub_file_is_loadable
    if on_disk(_QWEN21_TE_REPO, _QWEN21_SMALL_TE) and not on_disk(_QWEN21_TE_REPO, large):
        return _QWEN21_SMALL_TE
    return large


def _with_text_encoder_quant(
    encoders: tuple[tuple[str, str, str], ...], tag: Optional[str]
) -> tuple[tuple[str, str, str], ...]:
    if not tag:
        return encoders
    out = []
    for repo, filename, kind in encoders:
        if kind == "llm" and repo.lower() in _SD_CPP_REQUANTABLE_TE_REPOS:
            filename = _SD_CPP_LLM_GGUF_QUANT_RE.sub(f"-{tag}.gguf", filename)
        out.append((repo, filename, kind))
    return tuple(out)


_SD_CPP_TEXT_ENCODER_CACHED_ORDER = ("BF16", "Q8_0", "Q4_K_M")


def sd_cpp_text_encoder_cached_alternatives(repo: str, filename: str, kind: str) -> tuple[str, ...]:
    """Cached Q8_0 / Q4_K_M from older builds also serve cache-only loads, unless the TE quant env var is set."""
    if _picked_text_encoder_quant() is not None:
        return ()
    if kind == "llm" and str(repo).lower() == _QWEN21_TE_REPO.lower():
        if filename == _QWEN21_SMALL_TE:
            return (_QWEN21_TE_BY_TAG["Q8_0"], _QWEN21_TE_BY_TAG["BF16"])
        return tuple(name for name in _QWEN21_TE_BY_TAG.values() if name != filename)
    if kind != "llm" or str(repo).lower() not in _SD_CPP_REQUANTABLE_TE_REPOS:
        return ()
    match = _SD_CPP_LLM_GGUF_QUANT_RE.search(filename)
    if match is None:
        return ()
    order = _SD_CPP_TEXT_ENCODER_CACHED_ORDER
    if sd_cpp_text_encoder_quant() is not None:
        # BF16 does not fit a small Windows PC; without PyTorch it loaded there from the disk, so it stays the last.
        from .diffusion_memory import vulkan_radeon_chip_dedicated_mib
        order = order[1:] + (order[:1] if vulkan_radeon_chip_dedicated_mib() is not None else ())
    return tuple(
        _SD_CPP_LLM_GGUF_QUANT_RE.sub(f"-{tag}.gguf", filename)
        for tag in order
        if tag != match.group(1)
    )


# Retired sd-cli repos: never fetched again, but upgraded installs may hold them, so they stay companion-only.
_RETIRED_SD_CPP_COMPANION_REPOS: frozenset[str] = frozenset(
    {
        "unsloth/flux-text-encoders",
        "unsloth/qwen-image-comfyui",
        "unsloth/flux.2-vae",
        "unsloth/flux.2-dev-comfyui",
        "unsloth/z-image-turbo-comfyui",
        "unsloth/flux.2-klein-9b-comfyui",
    }
)


# Repacks behind retired copies: only drops stale links, never companions (some also ship denoisers).
_RETIRED_SD_CPP_LEGACY_SOURCES: frozenset[str] = frozenset(
    {
        "comfyanonymous/flux_text_encoders",
        "comfy-org/qwen-image_comfyui",
        "comfy-org/flux2-dev",
        "comfy-org/z_image_turbo",
        "comfy-org/vae-text-encorder-for-flux-klein-9b",
    }
)


def retired_companion_link_ids() -> frozenset[str]:
    return _RETIRED_SD_CPP_COMPANION_REPOS | _RETIRED_SD_CPP_LEGACY_SOURCES


def sd_cpp_companion_only_repo_ids() -> frozenset[str]:
    companions: set[str] = set()
    loadable: set[str] = set()
    for fam in _FAMILIES:
        if fam.sd_cpp_vae:
            companions.add(fam.sd_cpp_vae[0])
        companions.update(repo for repo, _f, _k in fam.sd_cpp_text_encoders)
        loadable.add(fam.base_repo)
        loadable.update(fam.train_base_repos)
        if fam.deploy_base_repo:
            loadable.add(fam.deploy_base_repo)
        loadable.update(repo for _scheme, repo in fam.prequant_repos)
        loadable.update(repo for _base, _scheme, repo in fam.prequant_variant_repos)
        loadable.update(row[2] for row in fam.te_prequant_repos)
        loadable.update(row[3] for row in fam.te_prequant_variant_repos)
    companions.update(repo for repo, _f, _k in _FLUX2_KLEIN_9B_SD_CPP_TEXT_ENCODERS)
    from .video_families import _FAMILIES as _VIDEO_FAMILIES

    for vfam in _VIDEO_FAMILIES:
        loadable.add(vfam.base_repo)
        if vfam.gguf_repo:
            loadable.add(vfam.gguf_repo)
    loadable_lower = {r.strip().lower() for r in loadable if r}
    loadable.update(m for u, m in _ALL_MIRROR_PAIRS if u.strip().lower() in loadable_lower)
    return (
        frozenset(r.strip().lower() for r in companions - loadable if r)
        | _RETIRED_SD_CPP_COMPANION_REPOS
    )


def prequant_only_repo_ids() -> frozenset[str]:
    hosted: set[str] = set()
    bases: set[str] = set()
    for fam in _FAMILIES:
        hosted.update(repo for _scheme, repo in fam.prequant_repos)
        hosted.update(repo for _base, _scheme, repo in fam.prequant_variant_repos)
        hosted.update(row[2] for row in fam.te_prequant_repos)
        hosted.update(row[3] for row in fam.te_prequant_variant_repos)
        bases.add(fam.base_repo)
        bases.update(fam.train_base_repos)
        if fam.deploy_base_repo:
            bases.add(fam.deploy_base_repo)
    bases.update(rid for pair in _MIRROR_PAIRS for rid in pair if not mirror_hosts_artifacts(rid))
    lowered = {b.strip().lower() for b in bases if b}
    return (
        frozenset(r.strip().lower() for r in hosted if r and r.strip().lower() not in lowered)
        | _ARTIFACT_MIRRORS
    )


def prequant_repo_role(
    fam: DiffusionFamily, repo_id: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    key = (repo_id or "").strip().lower()
    known = {
        b.lower(): b
        for b in (fam.base_repo, *fam.train_base_repos, fam.deploy_base_repo or "")
        if b
    }
    bases: list[str] = []
    schemes: list[str] = []
    for entry_base, scheme, repo in fam.prequant_variant_repos:
        if repo.strip().lower() == key:
            bases.append(known.get(entry_base.lower(), entry_base))
            schemes.append(scheme)
    for scheme, repo in fam.prequant_repos:
        if repo.strip().lower() == key:
            bases.append(fam.base_repo)
            schemes.append(scheme)
    te = sorted({row[0] for row in fam.te_prequant_repos if row[2].strip().lower() == key})
    te_variant = [row for row in fam.te_prequant_variant_repos if row[3].strip().lower() == key]
    te = sorted({*te, *(row[1] for row in te_variant)})
    if te_variant and not bases:
        bases.extend(known.get(row[0].lower(), row[0]) for row in te_variant)
    if te and not bases:
        bases.append(fam.base_repo)
    return tuple(dict.fromkeys(bases)), tuple(sorted(set(schemes))), tuple(te)


def fp8_repo_model(repo_id: Optional[str]) -> Optional[str]:
    key = (repo_id or "").strip()
    if not key.lower().endswith("-fp8") or key.lower() not in prequant_only_repo_ids():
        return None
    fam = None if _is_local_path(key) else detect_family(key)
    if fam is None:
        return None
    bases = prequant_repo_role(fam, key)[0]
    if len(bases) != 1:
        return None
    # The family rows are lower case; a second spelling would be a second folder in the Hub cache.
    return next((u for u, _m in _MIRROR_PAIRS if u.lower() == bases[0].lower()), bases[0])


def sd_cpp_text_encoder_candidates(fam: DiffusionFamily) -> tuple[tuple[str, str, str], ...]:
    sets = [fam.sd_cpp_text_encoders]
    if fam.name == "flux.2-klein":
        sets.append(_FLUX2_KLEIN_9B_SD_CPP_TEXT_ENCODERS)
    sets = [
        _with_text_encoder_quant(group or (), tag)
        for group in sets
        for tag in (None, *_SD_CPP_TEXT_ENCODER_QUANTS.values())
    ]
    if fam.name == "qwen-image-2.1":
        sets += [((_QWEN21_TE_REPO, name, "llm"),) for name in _QWEN21_TE_BY_TAG.values()]
    return tuple(dict.fromkeys(entry for group in sets for entry in group or ()))


def sd_cpp_text_encoders_for(
    fam: DiffusionFamily,
    repo_id: Optional[str] = None,
    gguf_filename: Optional[str] = None,
    inner_dim: Optional[int] = None,
) -> tuple[tuple[str, str, str], ...]:
    encoders = fam.sd_cpp_text_encoders
    if fam.name == "qwen-image-2.1":
        name = _qwen21_text_encoder(gguf_filename)
        return tuple((repo, name if kind == "llm" else file, kind) for repo, file, kind in encoders)
    if fam.name == "flux.2-klein" and inner_dim != _FLUX2_KLEIN_4B_INNER_DIM:
        identity = f"{model_identity(repo_id)}/{gguf_filename or ''}".lower()
        # Match the size token alone: klein-BASE-9B is 9B too.
        if (
            inner_dim == _FLUX2_KLEIN_9B_INNER_DIM
            or _token_in_needle("9b", identity)
            or "klein9b" in identity
        ):
            encoders = _FLUX2_KLEIN_9B_SD_CPP_TEXT_ENCODERS
    return _with_text_encoder_quant(
        encoders, sd_cpp_text_encoder_quant() or _small_computer_text_encoder_quant(encoders)
    )


_FLUX2_PROBE_TENSOR = "double_stream_modulation_img.lin.weight"
_FLUX2_INNER_DIMS = {
    3072: "FLUX.2-klein-4B / klein-base-4B",
    4096: "FLUX.2-klein-9B / klein-base-9B",
    6144: "FLUX.2-dev",
}
_FLUX2_KLEIN_4B_INNER_DIM = 3072
_FLUX2_KLEIN_9B_INNER_DIM = 4096
_FLUX2_BASE_INNER_DIM = {
    "black-forest-labs/flux.2-klein-4b": 3072,
    "black-forest-labs/flux.2-klein-base-4b": 3072,
    "black-forest-labs/flux.2-klein-9b": 4096,
    "black-forest-labs/flux.2-klein-base-9b": 4096,
    "black-forest-labs/flux.2-klein-9b-kv": 4096,
    "black-forest-labs/flux.2-dev": 6144,
}


class _HeaderTensor(NamedTuple):
    name: str
    shape: Sequence[int]


def flux2_base_inner_dim(base_repo: Optional[str]) -> Optional[int]:
    return _FLUX2_BASE_INNER_DIM.get(canonical_base(base_repo or "").lower())


def _flux2_inner_dim_from_tensors(tensors) -> Optional[int]:
    for t in tensors:
        if t.name == _FLUX2_PROBE_TENSOR or t.name.endswith("." + _FLUX2_PROBE_TENSOR):
            # GGUF stores dims reversed.
            dim = int(t.shape[0]) if len(t.shape) else 0
            return dim if dim > 0 else None
    return None


def gguf_flux2_inner_dim(path) -> Optional[int]:
    try:
        from gguf import GGUFReader
        return _flux2_inner_dim_from_tensors(GGUFReader(str(path)).tensors)
    except Exception:
        return None


def gguf_flux2_inner_dim_from_header(header: bytes) -> Optional[int]:
    tensors = _gguf_header_tensors(header)
    return None if tensors is None else _flux2_inner_dim_from_tensors(tensors)


def gguf_tensor_names_from_header(header: bytes) -> Optional[list[str]]:
    tensors = _gguf_header_tensors(header)
    return None if tensors is None else [str(t.name) for t in tensors]


def _gguf_header_tensors(header: bytes) -> Optional[list]:
    if not header:
        return None
    tmp_path = None
    reader = None
    try:
        import numpy as np
        from gguf import GGUFReader

        from utils.gguf_dims import drop_padded_dims

        class _HeaderOnlyGGUFReader(GGUFReader):  # type: ignore[misc, valid-type]
            def _get(
                self,
                offset,
                dtype,
                count = 1,
                override_order = None,
            ):
                itemsize = int(np.empty([], dtype = dtype).itemsize)
                if int(offset) < 0 or int(offset) + itemsize * int(count) > len(self.data):
                    raise ValueError("GGUF header is truncated")
                return super()._get(offset, dtype, count, override_order)

            def _build_tensors(self, start_offs, fields):
                # The base class builds a view over every tensor's data, which a prefix lacks.
                shapes = drop_padded_dims([field.parts[3] for field in fields])
                self.tensors = [_HeaderTensor(f.name, shape) for f, shape in zip(fields, shapes)]

        fd, tmp_path = tempfile.mkstemp(suffix = ".gguf-header")
        with os.fdopen(fd, "wb") as fh:
            fh.write(header)
        reader = _HeaderOnlyGGUFReader(tmp_path)
        if reader.data_offset > len(header) + min(int(reader.alignment), 4096):
            return None
        return list(reader.tensors)
    except Exception:  # noqa: BLE001 - an unreadable header is not a verdict
        return None
    finally:
        # Drop the mmap before unlinking: Windows refuses to delete a mapped file.
        del reader
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def flux2_mismatch_reason(
    gguf_name: str, base_repo: str, got: Optional[int], want: Optional[int]
) -> Optional[str]:
    if want is None or got is None or want == got:
        return None
    return (
        f"'{gguf_name}' is a "
        f"{_FLUX2_INNER_DIMS.get(got, f'FLUX.2 variant with inner_dim {got}')} "
        f"checkpoint, but it is being loaded against '{base_repo}', which is "
        f"{_FLUX2_INNER_DIMS.get(want, f'inner_dim {want}')}. Pass base_repo for the matching "
        f"variant, or pick the GGUF that matches the selected model."
    )


def assert_flux2_gguf_matches_base(fam, base_repo: str, gguf_path) -> None:
    if gguf_path is None or not str(getattr(fam, "name", "")).startswith("flux.2"):
        return
    want = flux2_base_inner_dim(base_repo)
    if want is None:
        return
    reason = flux2_mismatch_reason(
        Path(str(gguf_path)).name, base_repo, gguf_flux2_inner_dim(gguf_path), want
    )
    if reason is not None:
        raise ValueError(reason)


_FLUX3_FLOW_MAP_KEYS = ("ref_time_in.", "target_timestep_embedder.")


def _checkpoint_tensor_names(path) -> Optional[list[str]]:
    try:
        name = str(path)
        if name.lower().endswith(".gguf"):
            from gguf import GGUFReader
            return [t.name for t in GGUFReader(name, "r").tensors]
        from .prequant_safetensors import open_tensors

        with open_tensors(name) as handle:
            return list(handle.keys())
    except Exception:  # noqa: BLE001 -- fail open: the loader reports its own error
        return None


def flux3_comfy_declared(names: Optional[list[str]], metadata: Optional[dict]) -> bool:
    """Must match what diffusion_comfy_quant.scan_comfy_quant reads as a declaration."""
    if any(str(n).endswith(".comfy_quant") for n in names or ()):
        return True
    return isinstance(metadata, dict) and bool(metadata.get("_quantization_metadata"))


def _checkpoint_comfy_declared(path) -> bool:
    name = str(path)
    if not name.lower().endswith(".safetensors"):
        return False
    try:
        from .prequant_safetensors import open_tensors
        with open_tensors(name) as handle:
            return flux3_comfy_declared(list(handle.keys()), handle.metadata())
    except Exception:  # noqa: BLE001 -- fail open: the loader reports its own error
        return False


def flux3_variant_mismatch_reason(
    family_name: str,
    filename: str,
    names: Optional[list[str]],
    comfy_declared: bool = False,
) -> Optional[str]:
    """Why a FLUX.3 file cannot run, or None; variants share shapes, so a mix-up renders garbage."""
    if not names or family_name not in ("flux.3-klein", "flux.3-klein-base"):
        return None
    stripped = [n.split("model.diffusion_model.", 1)[-1] for n in names]
    bfl_native = any(n.startswith(("emb_in.", "txt_in.")) for n in stripped)
    if (
        bfl_native
        and not comfy_declared
        and any(n.endswith((".weight_scale", ".weight_scale_2", ".input_scale")) for n in stripped)
    ):
        # The ComfyUI loader would misdecode BFL's row-major NVFP4 scales.
        return (
            f"'{filename}' is one of BFL's quantized FLUX.3 packages (variants/fp8r or variants/nvfp4), whose scale "
            "layout Unsloth does not load. Load the bf16 checkpoint and pick a transformer precision instead."
        )
    flow_map = any(n.startswith(_FLUX3_FLOW_MAP_KEYS) for n in stripped)
    if flow_map and family_name == "flux.3-klein-base":
        return (
            f"'{filename}' is the distilled FLUX.3 Klein checkpoint (it has the flow-map target-time embedder), "
            "but it was loaded as flux.3-klein-base. Load it with family flux.3-klein."
        )
    if not flow_map and family_name == "flux.3-klein":
        return (
            f"'{filename}' is the FLUX.3 Klein base checkpoint (no flow-map target-time embedder), but it was "
            "loaded as the distilled flux.3-klein. Load it with family flux.3-klein-base."
        )
    return None


def assert_flux3_checkpoint_matches_family(fam, checkpoint_path) -> None:
    name = str(getattr(fam, "name", ""))
    if checkpoint_path is None or not name.startswith("flux.3"):
        return
    reason = flux3_variant_mismatch_reason(
        name,
        Path(str(checkpoint_path)).name,
        _checkpoint_tensor_names(checkpoint_path),
        comfy_declared = _checkpoint_comfy_declared(checkpoint_path),
    )
    if reason is not None:
        raise ValueError(reason)


def resolve_local_gguf_child(repo_root: Path, gguf_filename: str) -> Path:
    if (
        Path(gguf_filename).is_absolute()
        or PurePosixPath(gguf_filename).is_absolute()
        or gguf_filename.startswith(("/", "\\"))
        or "\\" in gguf_filename
    ):
        raise ValueError("gguf_filename must be a relative path inside the repo.")
    rel = PurePosixPath(gguf_filename)
    if any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError("gguf_filename must not contain '', '.', or '..' segments.")
    # Lexical guards miss a symlink escape.
    repo_real = repo_root.resolve()
    child = repo_root.joinpath(*rel.parts).resolve()
    if child != repo_real and repo_real not in child.parents:
        raise ValueError("gguf_filename must resolve to a file inside the repo.")
    if not child.is_file():
        raise FileNotFoundError(f"'{gguf_filename}' is not a file under {repo_root}.")
    return child
