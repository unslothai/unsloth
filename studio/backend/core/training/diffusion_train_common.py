# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import json
import math
import os
import sys
import random
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional

from core._torchao_stub import (
    alias_torchao_fqn_to_config,
    hide_xformers_built_for_another_torch,
    install_torchao_windows_rocm_stub,
    install_xformers_windows_rocm_stub,
    is_stubbed,
    torch_is_rocm,
)
from core.inference.diffusion_families import _FAMILIES as _IMAGE_REGISTRY
from core.inference.diffusion_families import (
    detect_family,
    detect_family_for_pick,
    supported_family_names,
    trainable_family_names,
)
from core.inference.diffusion_torchao_patches import install_torchao_int_mm_patch
from core.inference.video_families import _FAMILIES as _VIDEO_REGISTRY
from core.inference.video_families import detect_video_family, supported_video_family_names
from utils.bnb_stand_in import install_bnb_stand_in
from utils.paths.path_utils import drop_appledouble_metadata, is_appledouble_metadata

from core.training.diffusion_caption_files import (
    caption_sidecar_index,
    find_caption_sidecar,
    metadata_caption_files,
)
from core.training.diffusion_samples import SAMPLE_FAMILIES, validate_sample_settings

# The trainers run in a spawned child, so the inference-side install does not carry over.
install_xformers_windows_rocm_stub()
hide_xformers_built_for_another_torch()
install_torchao_windows_rocm_stub()
alias_torchao_fqn_to_config()
install_torchao_int_mm_patch()
# Windows: the nf4 base and a resumed 8-bit optimizer without the bitsandbytes package.
install_bnb_stand_in()

DEFAULT_LORA_TARGETS: tuple[str, ...] = ("to_k", "to_q", "to_v", "to_out.0")

# piecewise_constant is excluded: it needs a step_rules string the trainers never pass.
_LR_SCHEDULERS: frozenset[str] = frozenset(
    {
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
    }
)

# fp32 RoPE/embedder overflow fp16 here. Keep in sync with the DiT trainer's specs.
_FORCE_BF16_FAMILIES: frozenset[str] = frozenset(
    {
        "qwen-image",
        "qwen-image-2.1",
        "z-image",
        "krea-2",
        "moss-image",
        "flux.2-klein",
        "flux.2-dev",
        "flux.3-klein-base",
        "ltx-2",
        "ltx-2.5",
        "wan2.2-ti2v-5b",
        "minimax-h3",
        "minimax-h3-image",
    }
)

# Every name here must resolve through get_trainer.
TRAINABLE_VIDEO_FAMILIES: frozenset[str] = frozenset(f.name for f in _VIDEO_REGISTRY if f.trainable)

# flow_shift defaults to auto for these families to reproduce inference sigmas.
AUTO_FLOW_SHIFT_FAMILIES: frozenset[str] = frozenset(
    {"qwen-image", "qwen-image-2.1", "ltx-2", "ltx-2.5", "minimax-h3"}
)

# A training resolution off the VAE's spatial compression grid silently changes the latent geometry.
_VIDEO_RESOLUTION_MULTIPLE = 32
_IMAGE_RESOLUTION_MULTIPLE: dict[str, int] = {
    "qwen-image-2.1": 32,
    "flux.3-klein-base": 16,
    "moss-image": 16,
}

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
# diffusers' canonical single-file LoRA name, so load_lora_weights(dir) finds it.
DEFAULT_LORA_FILENAME = "pytorch_lora_weights.safetensors"

_NON_TRAINABLE_RESIDUAL_TOKENS = frozenset({"sd3", "pixart", "sana", "lumina", "cogview"})
_NON_TRAINABLE_RESIDUAL_PHRASES = ("stable-diffusion-3", "hunyuan-dit")

EventCb = Callable[[dict[str, Any]], None]
# Falsy = keep going; truthy = stop (a dict with save=False cancels without saving a partial adapter).
StopCb = Callable[[], Any]


def _all_trainable_family_names() -> tuple[str, ...]:
    video = tuple(n for n in supported_video_family_names() if n in TRAINABLE_VIDEO_FAMILIES)
    return tuple(trainable_family_names()) + video


def _trainable_family_spec(name: str) -> Any:
    """detect_family alone misses video families."""
    from core.inference.diffusion_families import detect_family

    key = str(name or "").strip().lower()
    fam = detect_family("", override = key)
    if fam is not None:
        return fam
    return detect_video_family("", override = key)


def _refuse_untrainable_video_family(name: str) -> None:
    """Untrainable video families would otherwise fall through to the SDXL trainer."""
    trainable = ", ".join(sorted(TRAINABLE_VIDEO_FAMILIES))
    raise ValueError(
        f"'{name}' is a video model Unsloth can't train yet. Video LoRA training currently "
        f"supports: {trainable}. {_trainable_hint()}"
    )


def _component_only_repos() -> dict[str, tuple[str, str, str]]:
    """Repos that hold only a component; a registered base never appears."""
    from core.inference.diffusion_families import detect_family
    from core.inference.video_families import detect_video_family

    image_families = [detect_family("", override = n) for n in supported_family_names()]
    video_families = [detect_video_family("", override = n) for n in supported_video_family_names()]
    components: dict[str, tuple[str, str, str]] = {}
    bases: set[str] = set()
    for fam, is_video in [(f, False) for f in image_families] + [(f, True) for f in video_families]:
        if fam is None:
            continue
        for attr in ("base_repo", "deploy_base_repo"):
            repo = getattr(fam, attr, None)
            if repo:
                bases.add(str(repo).strip().lower())
        bases.update(str(r).strip().lower() for r in getattr(fam, "train_base_repos", ()) if r)
        # Image repos are full pipelines (bases); video repos are pre-quantized denoisers (components).
        for table in ("prequant_repos", "prequant_variant_repos"):
            for row in getattr(fam, table, ()) or ():
                if not row:
                    continue
                repo = str(row[-1]).strip().lower()
                if is_video:
                    components.setdefault(repo, (fam.name, "transformer", str(fam.base_repo)))
                else:
                    bases.add(repo)
        for row in getattr(fam, "te_prequant_repos", ()):
            components.setdefault(
                str(row[2]).strip().lower(), (fam.name, str(row[1]), str(fam.base_repo))
            )
        for row in getattr(fam, "te_prequant_variant_repos", ()):
            components.setdefault(str(row[3]).strip().lower(), (fam.name, str(row[2]), str(row[0])))
    return {repo: hit for repo, hit in components.items() if repo not in bases}


def _refuse_component_only_repo(base_model: str) -> None:
    """Runs in the preflight, before GPU residents are freed."""
    hit = _component_only_repos().get(str(base_model or "").strip().lower())
    if hit is None:
        return
    family, component, base_repo = hit
    raise ValueError(
        f"'{base_model}' is the pre-cast {component} checkpoint for the '{family}' family, not a "
        f"full model: it ships no model_index.json and no pipeline, so it cannot be a training "
        f"base. Train from '{base_repo}' instead."
    )


def _trainable_hint() -> str:
    names = ", ".join(_all_trainable_family_names()) or "sdxl"
    return (
        f"Trainable families right now: {names} "
        f"(for example the SDXL base stabilityai/stable-diffusion-xl-base-1.0). "
        f"Other families can load LoRAs but not train them yet."
    )


def _assert_family_pipeline_available(fam: Any) -> None:
    """Probe family_probe_class: fam.pipeline_class is generic on modular families."""
    from core.inference.diffusion_families import (
        assert_pipeline_class_available,
        family_probe_class,
    )
    assert_pipeline_class_available(family_probe_class(fam), fam.name)


def training_pipeline_import_error(resolved_family: str) -> Optional[str]:
    """Strict, unlike inference: the child shares this interpreter, so a failed import is final."""
    from core.inference.diffusion_families import (
        assert_pipeline_class_available,
        family_probe_class,
    )

    fam = _trainable_family_spec(resolved_family)
    if fam is None:
        return None
    try:
        assert_pipeline_class_available(family_probe_class(fam), fam.name, strict = True)
    except ValueError as e:
        return str(e)
    return None


def resolve_trainable_family(base_model: str, model_family: Optional[str] = None) -> str:
    family = _resolve_trainable_family(base_model, model_family)
    from core.inference.video_families import (
        assert_local_pipeline_family,
        assert_ltx_pick_supported,
    )

    assert_ltx_pick_supported(family, base_model)
    # "ltx-2" must not train a local LTX-2.5 pipeline, nor vice versa.
    assert_local_pipeline_family(base_model, family)
    return family


def _resolve_trainable_family(base_model: str, model_family: Optional[str] = None) -> str:
    """Raises before anything is downloaded; an unclassifiable name falls through to the SDXL trainer."""
    name = str(base_model or "").strip().lower()
    local = Path(base_model).expanduser() if base_model else None
    is_local_diffusers = bool(
        local
        and (
            (local / "model_index.json").is_file() or (local / "modular_model_index.json").is_file()
        )
    )
    if name.endswith(".gguf") or ("gguf" in name and not is_local_diffusers):
        raise ValueError(
            f"'{base_model}' is a GGUF checkpoint/repo, which can't be a training base "
            f"(training needs the full diffusers model). {_trainable_hint()}"
        )
    # Must precede every family branch, including an explicit model_family override.
    _refuse_component_only_repo(base_model)
    # The family is trainable, but the loader cannot open this repo.
    _refuse_ltx23_training_base(base_model)
    if model_family and str(model_family).strip():
        key = str(model_family).strip().lower()
        fam = detect_family("", override = key)
        if fam is None:
            vid = detect_video_family("", override = key)
            if vid is not None:
                if vid.name not in TRAINABLE_VIDEO_FAMILIES:
                    _refuse_untrainable_video_family(vid.name)
                _assert_family_pipeline_available(vid)
                return vid.name
            known = ", ".join(supported_family_names() + supported_video_family_names())
            raise ValueError(f"Unknown model_family {model_family!r}. Known families: {known}.")
        if not fam.trainable:
            raise ValueError(f"'{fam.name}' models can't be trained yet. {_trainable_hint()}")
        _assert_family_pipeline_available(fam)
        return fam.name

    fam = detect_family_for_pick(base_model)
    if fam is not None:
        if not fam.trainable:
            raise ValueError(
                f"'{base_model}' looks like a {fam.name} model, which isn't trainable yet. "
                f"{_trainable_hint()}"
            )
        _assert_family_pipeline_available(fam)
        return fam.name

    # Checked after the image families so an image repo they claim keeps its route.
    vid = detect_video_family(base_model)
    if vid is None and is_local_diffusers:
        from core.inference.video_families import local_cosmos3_pipeline_family
        from core.inference.video_families import local_ltx_pipeline_family

        local_family = local_cosmos3_pipeline_family(base_model) or local_ltx_pipeline_family(
            base_model
        )
        vid = detect_video_family("", override = local_family) if local_family else None
    if vid is not None:
        if vid.name not in TRAINABLE_VIDEO_FAMILIES:
            _refuse_untrainable_video_family(vid.name)
        _assert_family_pipeline_available(vid)
        return vid.name

    condensed = re.sub(r"[^a-z0-9]+", "-", name)
    hit = next(
        (p for p in _NON_TRAINABLE_RESIDUAL_PHRASES if p in condensed),
        None,
    ) or next(
        (t for t in condensed.split("-") if t in _NON_TRAINABLE_RESIDUAL_TOKENS),
        None,
    )
    if hit:
        raise ValueError(
            f"'{base_model}' looks like a {hit} model, which isn't trainable. {_trainable_hint()}"
        )
    return "sdxl"


def repo_is_prequantized(base_model: str) -> bool:
    """Name heuristic: a prequantized repo serves nf4 only."""
    name = str(base_model or "").lower()
    return "bnb-4bit" in name or "-4bit" in name or "int4" in name or "nf4" in name


def _module_is_torchao_stub(module: Any) -> bool:
    """find_spec alone cannot tell the Windows-ROCm torchao stub from the real package."""
    if module is None:
        return False
    sentinel = getattr(module, "_unsloth_stub", None)
    if sentinel is None:
        return False
    try:
        from core._torchao_stub import _STUB_SENTINEL
    except Exception:  # noqa: BLE001 -- stub module absent -> nothing to compare against
        return False
    return sentinel is _STUB_SENTINEL


def has_functional_torchao() -> bool:
    """Needs a functional import: the ROCm stub passes find_spec yet quantizes nothing. Never raises."""
    try:
        import importlib

        quant = importlib.import_module("torchao.quantization")
        if _module_is_torchao_stub(quant):
            return False
        return hasattr(quant, "Int8WeightOnlyConfig") and hasattr(quant, "quantize_")
    except Exception:  # noqa: BLE001 -- torchao absent / broken build -> treat as unavailable
        return False


def mxfp8_training_offered(capability: tuple) -> bool:
    """Datacenter Blackwell only: on sm120 mxfp8 trails fp8; an explicit request still runs on sm100+."""
    major = int(capability[0]) if capability else 0
    return major == 10


def train_precision_modes() -> tuple[list[str], str]:
    """(modes, recommended pick); dense modes need bf16 compute, so a non-bf16 GPU gets nf4 only."""
    modes = ["nf4"]
    recommended = "nf4"
    try:
        import torch
        if flow_bf16_trainable():
            modes.append("bf16")
            # ROCm capability values are gfx versions, not the NVIDIA SM levels checked below.
            rocm = torch_is_rocm()
            torchao_ok = has_functional_torchao() and not rocm
            if torchao_ok:
                modes.append("int8")
            major, minor = torch.cuda.get_device_capability()
            if not rocm and (major, minor) >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
                modes.append("fp8")
            if torchao_ok and mxfp8_training_offered((major, minor)):
                modes.append("mxfp8")
            modes.append("auto")
            recommended = "auto"
    except Exception:  # noqa: BLE001 -- no torch / probe failure -> nf4 only
        pass
    return modes, recommended


def get_trainer(family: str) -> Callable[..., str]:
    """Imported lazily to avoid heavy imports and import cycles."""
    key = (family or "sdxl").strip().lower()
    if key == "sdxl":
        from core.training.diffusion_lora_trainer import run_diffusion_lora_training
        return run_diffusion_lora_training
    if key in _DIT_TRAIN_FAMILIES:
        from core.training.training import is_apple_silicon_training_platform

        if is_apple_silicon_training_platform() and key in MPS_TRAINABLE_FAMILIES:
            from core.training.diffusion_mps_trainer import run_krea2_mps_lora_training
            return run_krea2_mps_lora_training
        from core.training.diffusion_dit_trainer import run_dit_lora_training

        return run_dit_lora_training
    # MiniMax-H3 denoises video and audio jointly, so it fits no _FamilySpec seam.
    if key == "minimax-h3":
        from core.training.diffusion_h3_trainer import run_h3_lora_training
        return run_h3_lora_training
    if key == "minimax-h3-image":
        from core.training.diffusion_h3_image_trainer import run_h3_image_lora_training
        return run_h3_image_lora_training
    raise ValueError(f"No trainer is registered for family {family!r}.")


# Train UI starting points, not hard limits; absent families use DiffusionLoraConfig defaults.
FAMILY_TRAIN_DEFAULTS: dict[str, dict[str, Any]] = {
    "sdxl": {"lora_rank": 16, "learning_rate": 1e-4, "resolution": 1024},
    # Plain "constant" ignores lr_warmup_steps, so warmup defaults must use a warmup-capable scheduler.
    "flux.1": {
        "lora_rank": 16,
        "learning_rate": 1e-4,
        "resolution": 512,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    "qwen-image": {
        "lora_rank": 16,
        "learning_rate": 5e-5,
        "resolution": 512,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    "qwen-image-2.1": {
        "lora_rank": 16,
        "learning_rate": 1e-4,
        "resolution": 768,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    "z-image": {"lora_rank": 16, "learning_rate": 1e-4, "resolution": 768},
    # The Krea 2 authors' DreamBooth defaults.
    "krea-2": {"lora_rank": 32, "learning_rate": 3e-4, "resolution": 512},
    # Published MOSS LoRA recipe: rank 32 / lr 1e-4 at 512, rank 16 at 1024.
    "moss-image": {
        "lora_rank": 32,
        "learning_rate": 1e-4,
        "resolution": 768,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    # Upstream FLUX.2 DreamBooth rank and lr; uniform timestep draws need a warmup ramp.
    "flux.2-klein": {
        "lora_rank": 16,
        "learning_rate": 1e-4,
        "resolution": 512,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    "flux.2-dev": {
        "lora_rank": 16,
        "learning_rate": 1e-4,
        "resolution": 512,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    # A sweep found rank 16 or lr 2e-4 drift unrelated prompts more.
    "flux.3-klein-base": {
        "lora_rank": 32,
        "learning_rate": 1e-4,
        "resolution": 768,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    # Resolution must be a multiple of 32 (LTX-2 VAE spatial compression).
    "ltx-2": {
        "lora_rank": 32,
        "learning_rate": 1e-4,
        "resolution": 512,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    "ltx-2.5": {
        "lora_rank": 32,
        "learning_rate": 1e-4,
        "resolution": 512,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    # DiffSynth-Studio's Wan recipe; 704 is TI2V-5B's native short edge.
    "wan2.2-ti2v-5b": {
        "lora_rank": 32,
        "learning_rate": 1e-4,
        "resolution": 704,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
    },
    # Short-edge resolution (768 native); rank 16 not 32 since the adapter also serves audio.
    "minimax-h3": {
        "lora_rank": 16,
        "learning_rate": 1e-4,
        "resolution": 768,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
        "train_batch_size": 1,
    },
    # resolution is the canvas area expressed as a square's side.
    "minimax-h3-image": {
        "lora_rank": 32,
        "learning_rate": 5e-5,
        "resolution": 1024,
        "train_steps": 150,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 20,
        "train_batch_size": 1,
    },
}


def train_defaults(family: str) -> dict[str, Any]:
    return dict(FAMILY_TRAIN_DEFAULTS.get((family or "").strip().lower(), {}))


# Step counts are paired with the dataset size so the UI can scale them to the user's set.
FAMILY_STEP_GUIDANCE: dict[str, dict[str, Any]] = {
    "minimax-h3-image": {"steps": 150, "items": 18, "batch_size": 1},
}


def step_guidance(family: str) -> Optional[dict[str, Any]]:
    found = FAMILY_STEP_GUIDANCE.get((family or "").strip().lower())
    return dict(found) if found else None


_FAMILY_LABELS = {fam.name: fam.label for fam in (*_IMAGE_REGISTRY, *_VIDEO_REGISTRY) if fam.label}
# params is the transformer size.
_FAMILY_TRAIN_SPECS: dict[str, dict[str, Any]] = {
    "sdxl": {"params": "", "qlora_vram_gb": 12, "gated": False, "note": "The lightest option."},
    "flux.1": {"params": "12B", "qlora_vram_gb": 16, "gated": True, "note": ""},
    "qwen-image": {
        "params": "20B",
        "qlora_vram_gb": 24,
        "gated": False,
        "note": "The heaviest option.",
    },
    # The Qwen3-VL-8B encoder caches the captions and is freed before the DiT loads.
    "qwen-image-2.1": {
        "params": "7B",
        "qlora_vram_gb": 20,
        "gated": False,
        "note": "Trains on Qwen-Image-2.1, runs on 2.1 or Turbo.",
    },
    "z-image": {"params": "6B", "qlora_vram_gb": 12, "gated": False, "note": ""},
    "krea-2": {
        "params": "12B",
        "qlora_vram_gb": 18,
        "gated": False,
        "note": "Trains on Krea-2-Raw, runs on Turbo.",
    },
    "moss-image": {
        "params": "5B",
        "qlora_vram_gb": 18,
        "gated": False,
        "note": "Trains on SFT or Base; the adapter runs on both.",
    },
    "flux.2-klein": {"params": "4B", "qlora_vram_gb": 10, "gated": False, "note": ""},
    "flux.2-dev": {"params": "32B", "qlora_vram_gb": 28, "gated": True, "note": ""},
    "flux.3-klein-base": {
        "params": "5.6B",
        "qlora_vram_gb": 12,
        "gated": False,
        "note": "Trains on FLUX.3 Klein Base, runs on Klein or Base.",
    },
    # qlora_vram_gb includes the resident Gemma3-12B conditioner.
    "ltx-2": {
        "params": "19B",
        "qlora_vram_gb": 36,
        "gated": False,
        "note": "Video: trains a style LoRA on still images. Trained on stills it learns the look, not motion.",
    },
    "ltx-2.5": {
        "params": "22B",
        "qlora_vram_gb": 24,
        "gated": False,
        "note": "Video: trains a style LoRA on still images, so it learns the look, not motion; runs on the Video "
        "page's distilled model.",
    },
    # The peak comes from the one-time UMT5-XXL encode.
    "wan2.2-ti2v-5b": {
        "params": "5B",
        "qlora_vram_gb": 12,
        "gated": False,
        "note": "Video: trains a style LoRA on still images. Trained on stills it learns the look, not motion.",
    },
    # 72 GB cards run out of memory with Qwen3-VL resident.
    "minimax-h3": {
        "params": "31B",
        "qlora_vram_gb": 80,
        "gated": False,
        "note": "Video with sound: trains on clips that have a soundtrack.",
    },
    "minimax-h3-image": {
        "params": "33B",
        "qlora_vram_gb": 32,
        "gated": False,
        "note": "bf16 base on 80 GB cards, int8 below; the LoRA is merged in when the model loads.",
    },
}
# Keys are canonical upstream ids; family_train_infos adds mirror aliases the client overlays.
_BASE_TRAIN_SPECS: dict[str, dict[str, Any]] = {
    "black-forest-labs/flux.2-klein-base-9b": {
        "params": "9B",
        # The bf16 text encoder alone is 16.4 GB.
        "qlora_vram_gb": 18,
    },
}
_GATED_NOTE = "Gated: needs its license and your HF token."


def _mps_family_vram_note(name: str) -> str:
    spec = _FAMILY_TRAIN_SPECS.get(name) or {}
    head = f"{spec['params']}, dense bf16 base." if spec.get("params") else "Dense bf16 base."
    tail = [t for t in (spec.get("note"),) if t]
    return " ".join(
        [
            f"{head} ~30 GB peak unified memory (512px, grad checkpointing); "
            "no 4-bit (nf4) training on MPS.",
            *tail,
        ]
    )


def _family_vram_note(name: str, overrides: Optional[dict[str, Any]] = None) -> str:
    """For clients that predate the chip fields."""
    spec = _FAMILY_TRAIN_SPECS.get(name)
    if not spec:
        return ""
    spec = {**spec, **(overrides or {})}
    gb = spec["qlora_vram_gb"]
    head = f"{spec['params']}, QLoRA by default (~{gb} GB+)." if spec["params"] else f"~{gb} GB+."
    tail = [t for t in (_GATED_NOTE if spec["gated"] else "", spec["note"]) if t]
    return " ".join([head, *tail])


# Flow-matching DiT families need bf16 on CUDA.
_DIT_TRAIN_FAMILIES = frozenset(
    {
        "flux.1",
        "qwen-image",
        "qwen-image-2.1",
        "z-image",
        "krea-2",
        "moss-image",
        "flux.2-klein",
        "flux.2-dev",
        "flux.3-klein-base",
        "ltx-2",
        "ltx-2.5",
        "wan2.2-ti2v-5b",
    }
)
# Kept separate so the DiT-specific levers (compile, the shared sigma table) do not follow.
_FLOW_TRAIN_FAMILIES = _DIT_TRAIN_FAMILIES | {"minimax-h3", "minimax-h3-image"}
# DiT families with a validated Apple Silicon (torch/MPS) trainer; dropping a
# family here disables its MPS path.
MPS_TRAINABLE_FAMILIES = frozenset({"krea-2"})


def _apple_mps_train_host() -> bool:
    """Server-safe Apple Silicon + MPS check: platform and backend availability only.

    No dtype probes here: they initialise MPS in the server process (the rule at
    diffusion_device.diffusion_target_is_cpu). bf16 kernel probes belong to the
    start-route preflight and the trainer child, which already run torch ops.
    """
    from core.training.training import is_apple_silicon_training_platform

    if not is_apple_silicon_training_platform():
        return False
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001 -- no torch / probe failure -> not an MPS host
        return False


def _mps_trainable(resolved_family: str) -> bool:
    """An Apple Silicon host whose MPS backend can serve an allowlisted family."""
    if (resolved_family or "").strip().lower() not in MPS_TRAINABLE_FAMILIES:
        return False
    return _apple_mps_train_host()


def effective_mixed_precision(cfg: Any) -> str:
    """Precision the trainer actually runs in; checkpoints record it."""
    import torch  # noqa: PLC0415 -- keep the import list light for the training subprocess

    requested = str(getattr(cfg, "mixed_precision", "") or "")
    if str(getattr(cfg, "resolved_family", "") or "").strip().lower() in _FLOW_TRAIN_FAMILIES:
        # Record the device-resolved precision, not the request, or identical resumes mismatch.
        device = resolve_train_device()
        if device == "cuda" and dit_fp16_fallback(getattr(cfg, "resolved_family", "")):
            return "fp16"
        return "bf16" if device in ("cuda", "xpu") else "no"
    if not torch.cuda.is_available():
        return "no"
    if requested == "bf16" and not native_bf16_supported():
        return "fp16"
    return requested


def native_bf16_supported() -> bool:
    """NVIDIA needs compute capability >= 8: torch counts emulated bf16 on older cards."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        from core.inference.rocm_bf16 import is_rocm_torch, rocm_bf16_supported

        if is_rocm_torch(torch):
            return rocm_bf16_supported(torch)
        return torch.cuda.get_device_capability()[0] >= 8
    except Exception:  # noqa: BLE001 -- no torch / probe failure -> treat as unsupported
        return False


def flow_bf16_trainable() -> bool:
    """ROCm without native bf16 stays admitted via slow fp32 emulation unless UNSLOTH_STUDIO_ROCM_BF16=0."""
    if native_bf16_supported():
        return True
    try:
        import torch
        from core.inference.rocm_bf16 import rocm_bf16_forced_off

        if rocm_bf16_forced_off():
            return False
        return bool(
            torch.cuda.is_available() and torch_is_rocm() and torch.cuda.is_bf16_supported()
        )
    except Exception:  # noqa: BLE001 -- no torch / probe failure -> treat as unsupported
        return False


# DiT families with a validated fp16 path on CUDA cards without bf16.
DIT_FP16_TRAIN_FAMILIES: frozenset[str] = frozenset({"flux.2-klein", "z-image", "wan2.2-ti2v-5b"})
# "0" disables the fallback; "force" uses it on bf16 cards too (parity checks only).
DIT_FP16_ENV = "UNSLOTH_STUDIO_DIT_FP16"


def dit_fp16_fallback(resolved_family: str) -> bool:
    if (resolved_family or "").strip().lower() not in DIT_FP16_TRAIN_FAMILIES:
        return False
    mode = os.environ.get(DIT_FP16_ENV, "").strip().lower()
    if mode in ("0", "off", "false", "no"):
        return False
    try:
        import torch

        if not torch.cuda.is_available() or torch_is_rocm():
            return False
        if mode == "force":
            return True
        return not flow_bf16_trainable()
    except Exception:  # noqa: BLE001 -- probe failure -> the old (refusing) behaviour
        return False


# Z-Image fails the checkpoint recompute check under compile; Wan2.2 TI2V-5B is unmeasured.
DIT_FP16_COMPILE_FAMILIES: frozenset[str] = frozenset({"flux.2-klein"})
DIT_FP16_COMPILE_ENV = "UNSLOTH_STUDIO_DIT_FP16_COMPILE"
DIT_FP16_COMPILE_MIN_CAPABILITY = (7, 5)


def _triton_has_nvidia_backend() -> bool:
    try:
        import triton  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    if not callable(getattr(triton, "jit", None)):
        return False
    try:
        from triton.backends import backends  # noqa: PLC0415
    except Exception:  # noqa: BLE001 -- older Triton has no registry
        return True
    return "nvidia" in backends


def dit_fp16_compile_ok(resolved_family: str) -> bool:
    if (resolved_family or "").strip().lower() not in DIT_FP16_COMPILE_FAMILIES:
        return False
    if os.environ.get(DIT_FP16_COMPILE_ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        import torch

        if not torch.cuda.is_available() or torch_is_rocm():
            return False
        if tuple(torch.cuda.get_device_capability())[:2] < DIT_FP16_COMPILE_MIN_CAPABILITY:
            return False
        # On Windows a missing compiler kills step 1 despite suppress_errors.
        from core.inference.diffusion_speed import torch_compile_runtime_available

        if not torch_compile_runtime_available():
            return False
        return sys.platform != "win32" or _triton_has_nvidia_backend()
    except Exception:  # noqa: BLE001 -- an unanswerable probe keeps the eager path
        return False


def dit_fp16_dense_reason(mode: str) -> str:
    return (
        f"base_precision={mode!r} trains in bf16 compute, which this GPU does not have; on this GPU the "
        "DiT trainer runs fp16 on the nf4 base. Use base_precision='nf4' or 'auto'."
    )


def resolve_train_device() -> str:
    import torch  # noqa: PLC0415 -- keep the import list light for the training subprocess

    def _probe(module) -> bool:
        try:
            fn = getattr(module, "is_available", None)
            return bool(fn()) if callable(fn) else False
        except Exception:  # noqa: BLE001 -- probe failure -> this accelerator is not usable
            return False

    if _probe(getattr(torch, "cuda", None)):
        return "cuda"
    if _probe(getattr(torch, "xpu", None)):
        return "xpu"
    return "cpu"


def xpu_native_bf16_probe() -> Optional[bool]:
    """None means unknown, never False, which would refuse hosts; the default call says True for every XPU."""
    import torch  # noqa: PLC0415

    fn = getattr(getattr(torch, "xpu", None), "is_bf16_supported", None)
    if not callable(fn):
        return None
    try:
        return bool(fn(including_emulation = False)) or _xpu_is_known_bf16_part(torch)
    except TypeError:
        # Older torch has no including_emulation parameter.
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001 -- unprobeable
            return None
    except Exception:  # noqa: BLE001 -- unprobeable
        return None


def _xpu_is_known_bf16_part(torch) -> bool:
    """Without intel-ocloc the strict bf16 probe is False on every XPU, so read the PCI id."""
    try:
        props = torch.xpu.get_device_properties()
        device_id = getattr(props, "device_id", None)
        if isinstance(device_id, int) and device_id > 0:
            from utils.hardware.hardware import _is_intel_xpu_pci_id
            return _is_intel_xpu_pci_id(device_id)
        # Older torch has no device_id.
        return bool(re.search(r"\bArc\b|Data Center GPU", str(getattr(props, "name", "") or "")))
    except Exception:  # noqa: BLE001 -- unprobeable keeps the strict answer
        return False


def native_bf16_supported_xpu() -> bool:
    """For the trainer child: an unprobeable capability is a refusal."""
    return xpu_native_bf16_probe() is True


def bf16_unsupported_reason(resolved_family: str) -> Optional[str]:
    """Lets the start route fail before evicting resident models."""
    if (resolved_family or "").strip().lower() not in _FLOW_TRAIN_FAMILIES:
        return None
    try:
        import torch

        if _mps_trainable(resolved_family):
            # Apple Silicon trains a dense bf16 base on MPS; the CUDA capability
            # checks below do not apply. The fp32-fallback RAM floor is the
            # preflight's job (it mirrors the trainer's own refusals).
            return None
        if torch.cuda.is_available() and not flow_bf16_trainable():
            if dit_fp16_fallback(resolved_family):
                return None
            return (
                "This trainer requires a bfloat16-capable GPU (Ampere or newer); this CUDA "
                "device does not support bf16. Train the DiT families on a newer GPU."
            )
        # An unprobeable XPU (None) is left to the child.
        if resolve_train_device() == "xpu" and xpu_native_bf16_probe() is False:
            return (
                "This trainer requires a bfloat16-capable GPU; this XPU device does not "
                "support bf16 natively. Train the DiT families on a newer GPU."
            )
    except Exception:  # noqa: BLE001 -- torch probe failure must not block a start
        return None
    return None


def dit_accelerator_missing_reason(resolved_family: str) -> Optional[str]:
    """nf4 is no CPU fallback: the bitsandbytes quantizer needs the model on CUDA or XPU."""
    if (resolved_family or "").strip().lower() not in _FLOW_TRAIN_FAMILIES:
        return None
    try:
        import torch

        def probe(owner: Any) -> bool:
            try:
                fn = getattr(owner, "is_available", None)
                return bool(fn()) if callable(fn) else False
            except Exception:  # noqa: BLE001
                return False

        if _mps_trainable(resolved_family):
            # The MPS trainer path is exempt from the CUDA/ROCm/XPU requirement.
            return None
        key = (resolved_family or "").strip().lower()
        if key in MPS_TRAINABLE_FAMILIES:
            from core.training.training import is_apple_silicon_training_platform
            if is_apple_silicon_training_platform():
                return (
                    "Krea 2 LoRA training on Apple Silicon needs a working MPS backend; this "
                    "PyTorch build reports none. Use a CUDA GPU, or a newer torch build."
                )
        if probe(torch.cuda) or probe(getattr(torch, "xpu", None)):
            return None
    except Exception:  # noqa: BLE001 -- probe failure must not block a start
        return None
    return (
        "Training the DiT families needs an NVIDIA, AMD or Intel GPU: even the 4-bit (nf4) base "
        "load requires CUDA, ROCm or XPU, and this host has none (Apple Silicon included). Train "
        "SDXL here, or use a GPU machine."
    )


def bitsandbytes_optimizer_supported() -> bool:
    """On Intel XPU bitsandbytes 8-bit optimizers construct fine but assert at step()."""
    try:
        from utils.hardware import DeviceType, get_device
        return get_device() != DeviceType.XPU
    except Exception:  # noqa: BLE001 -- a probe failure must not block a start
        return True


def _is_bnb_8bit_optimizer_key(name: Optional[str]) -> bool:
    return isinstance(name, str) and name.startswith("bitsandbytes.") and "8bit" in name


def recorded_optimizer_class(cfg: Any, identity: Any) -> Optional[str]:
    """Never raises: restore_resume_state reports the errors."""
    if not getattr(cfg, "resume_from_checkpoint", None):
        return None
    try:
        from core.training.diffusion_checkpoint import preflight_resume, read_checkpoint
        path, _step = preflight_resume(
            cfg.resume_from_checkpoint, identity = identity, target_steps = cfg.train_steps
        )
        value = (read_checkpoint(path) or {}).get("optimizer_class")
    except Exception:  # noqa: BLE001
        return None
    return value if isinstance(value, str) else None


def resume_steps_left(cfg: Any, identity: Any) -> int:
    if not getattr(cfg, "resume_from_checkpoint", None):
        return cfg.train_steps
    try:
        from core.training.diffusion_checkpoint import preflight_resume
        _path, step = preflight_resume(
            cfg.resume_from_checkpoint, identity = identity, target_steps = cfg.train_steps
        )
    except Exception:  # noqa: BLE001 -- restore_resume_state reports the real problem
        return cfg.train_steps
    return max(0, cfg.train_steps - int(step))


class TrainingPeakMemory:
    """Training-only peak: call pause before a preview round and resume after it."""

    def __init__(self, device: str):
        self.device = device
        self.banked = 0.0
        reset_training_peak_memory(device)

    def pause(self) -> None:
        self.banked = max(self.banked, training_peak_memory_gb(self.device))

    def resume(self) -> None:
        reset_training_peak_memory(self.device)

    def gb(self) -> float:
        return max(self.banked, training_peak_memory_gb(self.device))


def _accelerator_memory_module(device: str) -> Any:
    import torch

    module = getattr(torch, device, None) if device in ("cuda", "xpu") else None
    if module is None or not hasattr(module, "max_memory_allocated"):
        return None
    return module


def reset_training_peak_memory(device: str) -> None:
    """The load and encode peak is higher and is not the training cost."""
    module = _accelerator_memory_module(device)
    if module is not None:
        try:
            if device == "cuda":
                # The run record's process peak must survive this reset.
                from utils.process_memory_peaks import bank_gpu_peaks
                bank_gpu_peaks()
            module.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001 -- reporting only
            pass


def training_peak_memory_gb(device: str) -> float:
    """0.0 means unmeasured."""
    module = _accelerator_memory_module(device)
    if module is None:
        return 0.0
    try:
        return round(module.max_memory_allocated() / 1e9, 2)
    except Exception:  # noqa: BLE001 -- reporting only
        return 0.0


GC_MODE_ENV = "UNSLOTH_DIFFUSION_GC_MODE"
GC_EVERY_N_ENV = "UNSLOTH_DIFFUSION_GC_EVERY_N"


def enable_diffusion_gradient_checkpointing(model: Any, mode: Optional[str] = None) -> str:
    """plain checkpoints every block, partial every Nth block."""
    mode = (mode or os.environ.get(GC_MODE_ENV, "") or "plain").strip().lower()
    every_n = 1
    if mode == "partial":
        try:
            every_n = max(2, int(os.environ.get(GC_EVERY_N_ENV, "") or 2))
        except ValueError:
            every_n = 2
    try:
        from unsloth_zoo.block_checkpointing import enable_block_gradient_checkpointing
    except ImportError:
        import functools

        import torch.utils.checkpoint as _ckpt

        model.enable_gradient_checkpointing(
            gradient_checkpointing_func = functools.partial(_ckpt.checkpoint, use_reentrant = False)
        )
        return "plain"
    enable_block_gradient_checkpointing(model, every_n_blocks = every_n)
    return "partial" if every_n > 1 else "plain"


def make_lora_optimizer(
    params: list,
    lr: float,
    resume_optimizer_class: Optional[str] = None,
) -> Any:
    """AdamW8bit is used only to resume its own bundle: its step() syncs per parameter."""
    import torch

    if os.environ.get("UNSLOTH_DIFFUSION_FP32_OPTIM", "") in ("1", "true"):
        return torch.optim.AdamW(params, lr = lr)
    if _is_bnb_8bit_optimizer_key(resume_optimizer_class) and bitsandbytes_optimizer_supported():
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr = lr)
        except Exception:  # noqa: BLE001 -- restore_resume_state then names the mismatch
            pass
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(params, lr = lr, fused = True)
        except Exception:  # noqa: BLE001 -- fused unsupported on this build/device
            pass
    return torch.optim.AdamW(params, lr = lr)


def _mps_preflight_reason(fam: str, mode: str, cfg: Any) -> Optional[str]:
    """Mirrors run_krea2_mps_lora_training's own refusals; keep both in sync."""
    from core.training.diffusion_mps_trainer import (
        _MPS_FP32_RAM_FLOOR_BYTES,
        _MPS_RAM_FLOOR_BYTES,
        _QUANT_BASE_PRECISIONS,
    )

    if mode in _QUANT_BASE_PRECISIONS:
        return (
            f"base_precision={mode!r} needs an NVIDIA/AMD/Intel GPU with bitsandbytes or torchao; "
            "Apple Silicon trains a dense bf16 base. Use base_precision='bf16'."
        )
    if str(getattr(cfg, "mixed_precision", "") or "").strip().lower() == "fp16":
        return (
            "Krea 2 LoRA training on Apple Silicon requires bf16: fp16 overflows its fp32 RoPE / "
            "embedder internals. Set mixed precision to bf16."
        )
    try:
        import torch

        from core.inference.diffusion_device import _mps_supports_bfloat16, _total_ram_bytes

        total = _total_ram_bytes()
        bf16_ok = _mps_supports_bfloat16(torch)
    except Exception:  # noqa: BLE001 -- probe failure: the trainer child refuses with its own checks
        return None
    if bf16_ok:
        if total is not None and total < _MPS_RAM_FLOOR_BYTES:
            return (
                "Krea 2 LoRA training on Apple Silicon peaks around 30 GB of unified memory "
                "(bf16 base + activations at 512px); this Mac has "
                f"{total // 2**30} GB. Use a machine with more RAM."
            )
    elif total is None or total < _MPS_FP32_RAM_FLOOR_BYTES:
        return (
            "This Mac's MPS backend does not support bfloat16, and the fp32 training fallback "
            f"needs {_MPS_FP32_RAM_FLOOR_BYTES // 2**30} GB of RAM "
            f"({'unknown' if total is None else str(total // 2**30) + ' GB'} detected)."
        )
    return None


def training_precision_preflight_error(
    resolved_family: str,
    base_precision: str,
    cfg: Any = None,
) -> Optional[str]:
    """Runs before eviction; every gate mirrors one in _resolve_base_precision, so keep them in sync."""
    reason = bf16_unsupported_reason(resolved_family)
    if reason:
        return reason
    reason = dit_accelerator_missing_reason(resolved_family)
    if reason:
        return reason
    fam = (resolved_family or "").strip().lower()
    mode = (base_precision or "").strip().lower()
    if _mps_trainable(fam):
        # The MPS trainer has its own gates (quantized bases, fp16, RAM floors);
        # the CUDA/torchao checks below do not apply on Apple Silicon.
        return _mps_preflight_reason(fam, mode, cfg)
    # The W8A8 int8 base computes in fp16 too, so it is allowed on cards without bf16.
    from core.training.diffusion_block_swap import int8_w8a8_for_run

    w8a8 = mode == "int8" and int8_w8a8_for_run(cfg)
    if mode in ("bf16", "int8", "fp8", "mxfp8") and not w8a8 and dit_fp16_fallback(fam):
        return dit_fp16_dense_reason(mode)
    if w8a8 and dit_fp16_fallback(fam):
        try:
            import torch
            cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001 -- probe failure: leave it to the trainer's own check
            cap = None
        try:
            name = torch.cuda.get_device_name() if cap is not None else None
        except Exception:  # noqa: BLE001 -- no name: the capability check decides
            name = None
        if cap is not None and tuple(cap) < (7, 5):
            return (
                f"int8 W8A8 needs int8 tensor cores (compute capability 7.5+), this GPU is "
                f"sm{cap[0]}{cap[1]}; use base_precision='nf4' or 'auto'."
            )
        from core.inference.diffusion_vae_finite import lacks_tensor_cores

        if cap is not None and lacks_tensor_cores(name, cap):
            # GTX 16xx is sm75 without tensor cores.
            return (
                f"int8 W8A8 needs int8 tensor cores, which {name} (sm{cap[0]}{cap[1]}) does not have; use "
                "base_precision='nf4' or 'auto'."
            )
    if fam in _FLOW_TRAIN_FAMILIES and mode in ("bf16", "int8", "fp8", "mxfp8"):
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except Exception:  # noqa: BLE001 -- no torch / probe failure -> treat as no CUDA
            has_cuda = False
        if not has_cuda:
            return (
                f"base_precision={mode!r} needs a CUDA GPU; this host has none. "
                "Use base_precision='nf4' or 'auto'."
            )
        from core.training.diffusion_block_swap import rocm_w8a8_train_opt_in

        # Only the DiT trainer builds the W8A8 base; H3's int8 is torchao weight-only.
        rocm_w8a8 = (
            torch_is_rocm() and fam in _DIT_TRAIN_FAMILIES and rocm_w8a8_train_opt_in(mode, cfg)
        )
        if mode in ("int8", "fp8", "mxfp8") and torch_is_rocm() and not rocm_w8a8:
            return (
                f"base_precision={mode!r} is a torchao NVIDIA tensor-core path (int8 sm_80+, fp8 "
                "sm_89+, mxfp8 sm_100+) and this is a ROCm/AMD GPU. Use 'nf4', 'bf16', or 'auto'."
            )
        # The fp16 path's W8A8 base runs torch._int_mm and never falls back to torchao.
        if (
            mode == "int8"
            and not (w8a8 and dit_fp16_fallback(fam))
            and not rocm_w8a8
            and not has_functional_torchao()
        ):
            return (
                "base_precision='int8' needs a functional torchao install; this host's torchao is "
                "missing or the non-functional Windows-ROCm stub. Use 'nf4', 'bf16', or 'auto'."
            )
        # Not has_functional_torchao(): that probes int8's symbols.
        if mode in ("fp8", "mxfp8") and is_stubbed("torchao"):
            return (
                f"base_precision={mode!r} is not available on this host: torchao is the "
                "non-functional Windows-ROCm stub. Use 'nf4', 'bf16', or 'auto'."
            )
        if mode == "fp8":
            try:
                import torch
                fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
            except Exception:  # noqa: BLE001 -- probe failure -> treat as unsupported, fail fast
                fp8_ok = False
            if not fp8_ok:
                return (
                    "base_precision='fp8' needs an Ada, Hopper or Blackwell (sm89+) GPU; this GPU is "
                    "older. Use base_precision='bf16', 'int8', 'nf4', or 'auto'."
                )
        if mode == "mxfp8":
            try:
                import torch
                blackwell = torch.cuda.get_device_capability() >= (10, 0)
            except Exception:  # noqa: BLE001 -- probe failure -> treat as unsupported, fail fast
                blackwell = False
            if not blackwell:
                return (
                    "base_precision='mxfp8' needs a Blackwell (sm100+) GPU; this GPU is older. "
                    "Use base_precision='bf16', 'int8', 'nf4', or 'auto'."
                )
    return None


def _training_fetch_repo(base: str, token: Optional[str] = None) -> str:
    from core.inference.diffusion_families import (
        _is_local_path,
        mirror_repo,
        prefer_ungated_mirror,
        upstream_is_gated,
    )

    fetched = prefer_ungated_mirror(base, token)
    # Anonymous training ignores partial caches of gated upstreams.
    if (
        not token
        and upstream_is_gated(base)
        and not _is_local_path(base)
        and not os.environ.get("UNSLOTH_DIFFUSION_NO_MIRROR", "").strip()
    ):
        fetched = mirror_repo(base) or fetched
    return fetched


def _training_mirror_access_specs(repo: str, note: str = "") -> dict[str, dict[str, Any]]:
    from core.inference.diffusion_families import mirror_repo, upstream_is_gated

    mirror = mirror_repo(repo)
    if not mirror or not upstream_is_gated(repo):
        return {}
    facts = {}
    for shown in (repo, mirror):
        fetched = _training_fetch_repo(shown)
        gated = upstream_is_gated(fetched)
        explanation = (
            f"Downloads from {fetched}. The original model license still applies."
            if not gated
            else ""
        )
        facts[shown] = {
            "gated": gated,
            "note": " ".join(part for part in (note, explanation) if part),
        }
    return facts


def family_train_infos() -> list[dict[str, Any]]:
    """Drops a family whose pipeline class is missing, since start refuses it."""
    from core.inference.diffusion_families import (
        family_pipeline_available,
        mirror_hosts_artifacts,
        mirror_repo,
    )
    from core.inference.diffusion_transformer_quant import _family_train_denied

    dit_modes, dit_recommended = train_precision_modes()
    rocm_dit_int8 = False
    if "bf16" in dit_modes and "int8" not in dit_modes:
        try:
            from core.training.diffusion_block_swap import rocm_w8a8_train_opt_in
            rocm_dit_int8 = torch_is_rocm() and rocm_w8a8_train_opt_in("int8")
        except Exception:  # noqa: BLE001
            rocm_dit_int8 = False
    infos: list[dict[str, Any]] = []
    for name in _all_trainable_family_names():
        fam = _trainable_family_spec(name)
        if fam is None or not family_pipeline_available(fam):
            continue
        # A video family has no train_base_repos, so its base repo is the training base.
        repos = list(getattr(fam, "train_base_repos", ()) or ()) or [fam.base_repo]
        # Not _DIT_TRAIN_FAMILIES: H3 also supports base_precision.
        is_dit = name in _FLOW_TRAIN_FAMILIES
        dit_block = (
            bf16_unsupported_reason(name) or dit_accelerator_missing_reason(name)
            if is_dit
            else None
        )
        # On Apple Silicon the MPS trainer serves allowlisted families with a dense
        # bf16 base; the compile and block-swap levers below are CUDA DiT trainer features.
        apple_mps = is_dit and name in MPS_TRAINABLE_FAMILIES and _apple_mps_train_host()
        # H3 compiles under the auto rule without a panel control.
        supports_compile = (
            bool(not dit_block and not apple_mps)
            and name in _DIT_TRAIN_FAMILIES
            and (not dit_fp16_fallback(name) or dit_fp16_compile_ok(name))
        )
        if not is_dit or dit_block:
            fam_modes: list[str] = []
        elif apple_mps:
            fam_modes = ["bf16"]
        else:
            modes = list(dit_modes)
            if rocm_dit_int8 and name in _DIT_TRAIN_FAMILIES:
                modes.insert(modes.index("bf16") + 1, "int8")
            fam_modes = [m for m in modes if not _family_train_denied(name, m)]
        spec = _FAMILY_TRAIN_SPECS.get(name, {})
        deploy_bases: dict[str, str] = {}
        base_specs: dict[str, dict[str, Any]] = {}
        for repo in repos:
            base_spec = _BASE_TRAIN_SPECS.get(str(repo).strip().lower())
            if not base_spec:
                continue
            base_specs[repo] = dict(base_spec)
            repo_mirror = mirror_repo(repo)
            if repo_mirror:
                base_specs[repo_mirror] = dict(base_spec)
        for repo in repos:
            for shown, access in _training_mirror_access_specs(
                repo, str(spec.get("note", ""))
            ).items():
                base_specs[shown] = {**base_specs.get(shown, {}), **access}
        default_facts = base_specs.get(repos[0], {})
        for training_repo, inference_repo in getattr(fam, "deploy_base_repos", ()):
            deploy_bases[training_repo] = inference_repo
            # Return the inference mirror so Deploy stays ungated.
            training_mirror = mirror_repo(training_repo)
            if training_mirror:
                inference_mirror = mirror_repo(inference_repo)
                # An artifact mirror is a prequant repo, not a pipeline pick.
                if inference_mirror and mirror_hosts_artifacts(inference_mirror):
                    inference_mirror = None
                deploy_bases[training_mirror] = inference_mirror or inference_repo
        infos.append(
            {
                "name": name,
                "label": _FAMILY_LABELS.get(name, name),
                "default_base": repos[0],
                "base_repos": repos,
                "defaults": train_defaults(name),
                "step_guidance": step_guidance(name),
                "vram_note": dit_block
                or (
                    _mps_family_vram_note(name)
                    if apple_mps
                    else _family_vram_note(name, default_facts)
                ),
                # With a dit_block, vram_note carries the reason.
                "params": "" if dit_block else spec.get("params", ""),
                "qlora_vram_gb": None if dit_block else spec.get("qlora_vram_gb"),
                "gated": False
                if dit_block
                else bool(default_facts.get("gated", spec.get("gated", False))),
                "note": "" if dit_block else default_facts.get("note", spec.get("note", "")),
                "precision_modes": fam_modes,
                "recommended_precision": "nf4"
                if (not is_dit or dit_block)
                else ("bf16" if apple_mps else dit_recommended),
                "supports_compile": supports_compile or name == "sdxl",
                # Only the CUDA DiT trainer streams a bf16 base's blocks from host RAM.
                "supports_block_swap": bool(
                    name in _DIT_TRAIN_FAMILIES
                    and not apple_mps
                    and "bf16" in fam_modes
                    and not dit_fp16_fallback(name)
                ),
                "supports_checkpoints": name not in CHECKPOINTLESS_FAMILIES,
                "supports_samples": name in SAMPLE_FAMILIES,
                "supports_bucketing": name not in UNBUCKETED_FAMILIES,
                # The images loader refuses video bases, so the panel offers no Deploy to Create.
                "is_video": name in TRAINABLE_VIDEO_FAMILIES,
                "max_train_batch_size": 1 if name in SINGLE_SEQUENCE_FAMILIES else None,
                # Krea trains on Raw but previews adapters on Turbo.
                "deploy_base": getattr(fam, "deploy_base_repo", None),
                "deploy_bases": deploy_bases,
                "lora_families": lora_run_families(name),
                "base_specs": {} if dit_block else base_specs,
            }
        )
    return infos


@dataclass
class DiffusionLoraConfig:
    base_model: str
    data_dir: str
    output_dir: str
    # Required when the dataset has no captions.jsonl or sidecars.
    instance_prompt: Optional[str] = None
    resolution: int = 1024
    train_steps: int = 500
    # Above 0 it overrides train_steps with this many full passes.
    num_epochs: int = 0
    learning_rate: float = 1e-4
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    lora_rank: int = 16
    lora_alpha: Optional[int] = None
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGETS
    seed: int = 42
    mixed_precision: str = "bf16"
    snr_gamma: Optional[float] = 5.0
    gradient_checkpointing: bool = True
    max_grad_norm: float = 1.0
    lr_scheduler: str = "constant"
    lr_warmup_steps: int = 0
    center_crop: bool = False
    # Flipping mirrors text, logos and one-sided features.
    random_flip: bool = False
    bucketing: Optional[bool] = None
    caption_column: str = "text"
    adapter_name: str = "default"
    hf_token: Optional[str] = None
    # Set by normalized(): byte-identical mirror to load; base_model stays canonical for resume.
    fetch_base_model: Optional[str] = None
    # Crop and flip draws are frozen per image; VAE sampling noise stays per step.
    cache_latents: bool = True
    cache_variants: int = 4
    # None or blank uses the default cache directory; "off" disables it.
    cond_cache_dir: Optional[str] = None
    # DiT only: 0.0 disables; otherwise a warmup-ramped EMA adapter is exported under ema/.
    ema_decay: float = 0.0
    # off, on, or auto (auto compiles only dense, non-bitsandbytes bases).
    compile_transformer: str = "auto"
    # Also turns on cudnn autotuning; disable for strict bit-reproducibility.
    enable_tf32: bool = True
    # Anything but nf4 needs a dense base repo.
    base_precision: str = "nf4"
    # bf16 only: auto, off or N blocks streamed from host RAM; blank takes UNSLOTH_DIT_BLOCK_SWAP.
    block_swap: str = ""
    # Data-parallel on CUDA for DiT families; train_batch_size is per GPU.
    num_gpus: int = 1
    # None uses the model's own schedule, or auto for AUTO_FLOW_SHIFT_FAMILIES.
    flow_shift: Optional[Any] = None
    # Per-sample chance of training on an empty prompt.
    cfg_dropout: float = 0.0
    # none is unweighted MSE; bell is a Gaussian over timesteps normalized to mean 1.
    weighting_scheme: str = "none"
    # In optimizer steps.
    log_every: int = 1
    # 0 writes no periodic checkpoints; stop-and-save still writes one.
    save_steps: int = 0
    # 0 keeps every checkpoint.
    save_total_limit: int = 2
    # 0 disables; not part of the resume identity.
    sample_every: int = 0
    # Empty uses the instance prompt, else the first caption.
    sample_prompts: tuple[str, ...] = ()
    # The run's output_dir or one of its checkpoint-<N> directories.
    resume_from_checkpoint: Optional[str] = None
    model_family: Optional[str] = None
    resolved_family: str = "sdxl"

    def normalized(self) -> "DiffusionLoraConfig":
        resolved_family = resolve_trainable_family(self.base_model, self.model_family)
        if self.train_steps < 1:
            raise ValueError("train_steps must be >= 1")
        if not 0 <= int(self.num_epochs) <= 1000:
            raise ValueError("num_epochs must be between 0 and 1000 (0 uses train_steps)")
        if self.train_batch_size < 1:
            raise ValueError("train_batch_size must be >= 1")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        try:
            num_gpus = int(self.num_gpus if self.num_gpus is not None else 1)
        except (TypeError, ValueError):
            raise ValueError("num_gpus must be a whole number >= 1") from None
        if not 1 <= num_gpus <= 64:
            raise ValueError("num_gpus must be between 1 and 64")
        if self.lora_rank < 1:
            raise ValueError("lora_rank must be >= 1")
        if self.lora_alpha is not None and self.lora_alpha < 1:
            raise ValueError(
                "lora_alpha must be >= 1 (a zero/negative alpha scales the adapter to nothing)"
            )
        if self.resolution < 64 or self.resolution % 8 != 0:
            raise ValueError("resolution must be a multiple of 8 and >= 64")
        if (
            resolved_family in TRAINABLE_VIDEO_FAMILIES
            and self.resolution % _VIDEO_RESOLUTION_MULTIPLE != 0
        ):
            raise ValueError(
                f"'{resolved_family}' trains at a resolution that is a multiple of "
                f"{_VIDEO_RESOLUTION_MULTIPLE} (its VAE compresses space by that factor); "
                f"got {self.resolution}."
            )
        # Qwen-Image-2.1 needs 32: 16x latents and image slots of 2x2 latent tokens.
        multiple = _IMAGE_RESOLUTION_MULTIPLE.get(resolved_family)
        if multiple and self.resolution % multiple != 0:
            raise ValueError(
                f"'{resolved_family}' trains at a resolution that is a multiple of {multiple}; "
                f"got {self.resolution}."
            )
        if self.mixed_precision not in ("bf16", "fp16", "no"):
            raise ValueError("mixed_precision must be one of bf16 / fp16 / no")
        # torch.manual_seed accepts only int64/uint64 values.
        if not -(2**63) <= int(self.seed) <= 2**64 - 1:
            raise ValueError("seed must fit in torch's 64-bit range")
        if self.mixed_precision == "fp16" and resolved_family in _FORCE_BF16_FAMILIES:
            raise ValueError(
                f"'{resolved_family}' LoRA training requires bf16: fp16 overflows its fp32 "
                f"RoPE / embedder internals. Set mixed precision to bf16."
            )
        if str(self.lr_scheduler) not in _LR_SCHEDULERS:
            raise ValueError(
                f"lr_scheduler must be one of {', '.join(sorted(_LR_SCHEDULERS))}; "
                f"got {self.lr_scheduler!r}"
            )
        # Do not rewrite lr_scheduler: it is checkpoint identity, and a rewrite makes legacy warmup runs unresumable.
        try:
            lr_warmup_steps = int(self.lr_warmup_steps or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"lr_warmup_steps must be a whole number, got {self.lr_warmup_steps!r}"
            ) from exc
        if lr_warmup_steps < 0:
            raise ValueError("lr_warmup_steps must be >= 0")
        if not 1 <= int(self.cache_variants) <= 16:
            raise ValueError("cache_variants must be between 1 and 16")
        try:
            save_steps = int(self.save_steps or 0)
            save_total_limit = int(self.save_total_limit or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"save_steps / save_total_limit must be whole numbers, got "
                f"{self.save_steps!r} / {self.save_total_limit!r}"
            ) from exc
        if save_steps < 0:
            raise ValueError("save_steps must be >= 0 (0 disables periodic checkpoints)")
        if save_total_limit < 0:
            raise ValueError("save_total_limit must be >= 0 (0 keeps every checkpoint)")
        # A blank resume path means "fresh run", not the outputs root.
        resume_from_checkpoint = (
            str(self.resume_from_checkpoint).strip()
            if self.resume_from_checkpoint is not None
            else ""
        ) or None
        if resolved_family in CHECKPOINTLESS_FAMILIES:
            if resume_from_checkpoint:
                raise ValueError(
                    f"resume_from_checkpoint is not supported for {resolved_family}: its trainer "
                    f"writes no checkpoint bundle, so there is nothing to continue from and the "
                    f"run would silently start over and overwrite its output. Start a fresh run."
                )
            if save_steps:
                raise ValueError(
                    f"save_steps is not supported for {resolved_family}: its trainer writes no "
                    f"checkpoint bundle. Leave it at 0; the adapter is still saved at the end."
                )
        try:
            ema_decay = float(self.ema_decay or 0.0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ema_decay must be a number, got {self.ema_decay!r}") from exc
        # decay = 1.0 would freeze the shadow forever.
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1); 0 disables the EMA adapter")
        sample_every, sample_prompts = validate_sample_settings(
            self.sample_every, self.sample_prompts, resolved_family
        )
        # Blank means the default persistent cache, never cwd.
        cond_cache_dir = (
            str(self.cond_cache_dir).strip() if self.cond_cache_dir is not None else ""
        ) or None
        from core.training.diffusion_train_extras import cond_cache_is_off

        if cond_cache_dir is not None and cond_cache_is_off(cond_cache_dir):
            cond_cache_dir = "off"
        compile_transformer = str(self.compile_transformer or "auto").strip().lower()
        if compile_transformer not in ("off", "on", "auto"):
            raise ValueError("compile_transformer must be one of off / on / auto")
        base_precision = str(self.base_precision or "nf4").strip().lower()
        if base_precision not in ("nf4", "bf16", "int8", "fp8", "mxfp8", "auto"):
            raise ValueError("base_precision must be one of nf4 / bf16 / int8 / fp8 / mxfp8 / auto")
        if resolved_family != "sdxl" and base_precision in ("bf16", "int8", "fp8", "mxfp8"):
            if repo_is_prequantized(self.base_model):
                raise ValueError(
                    f"base_precision={base_precision!r} needs a dense base repo, but "
                    f"'{self.base_model}' is already bitsandbytes-quantized. Pick the "
                    f"family's dense (bf16) base repo for this mode, or use nf4/auto."
                )
            if self.mixed_precision != "bf16":
                raise ValueError(
                    f"base_precision={base_precision!r} trains in bf16 compute; set "
                    f"mixed_precision to bf16."
                )
            if resolved_family == "minimax-h3" and base_precision in ("fp8", "mxfp8"):
                raise ValueError(
                    f"base_precision={base_precision!r} is not supported for minimax-h3: its "
                    f"packed sequence mixes video, audio and text through one set of linears, "
                    f"so the activation range fp8 was measured against does not apply. Use "
                    f"'nf4', 'int8', 'bf16', or 'auto'."
                )
            # Use the stricter _family_train_denied, not _family_denied (render-only schemes).
            from core.inference.diffusion_transformer_quant import _family_train_denied

            if _family_train_denied(resolved_family, base_precision):
                raise ValueError(
                    f"base_precision={base_precision!r} is not validated for training "
                    f"{resolved_family}. Use 'nf4', 'int8', 'bf16', or 'auto'."
                )
        flow_shift = self.flow_shift
        if flow_shift is None and resolved_family in AUTO_FLOW_SHIFT_FAMILIES:
            flow_shift = "auto"
        if isinstance(flow_shift, str):
            flow_shift = flow_shift.strip().lower()
            if flow_shift != "auto":
                try:
                    flow_shift = float(flow_shift)
                except ValueError as exc:
                    raise ValueError(
                        f"flow_shift must be a positive number or 'auto', got {self.flow_shift!r}"
                    ) from exc
        if flow_shift is not None and not isinstance(flow_shift, str):
            flow_shift = float(flow_shift)
            # JSON accepts 1e309 (inf), which would poison every sampled sigma.
            if not math.isfinite(flow_shift) or flow_shift <= 0:
                raise ValueError(
                    "flow_shift must be a finite number > 0 (1.0 disables the shift), or 'auto'"
                )
        try:
            cfg_dropout = float(self.cfg_dropout or 0.0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cfg_dropout must be a number, got {self.cfg_dropout!r}") from exc
        if not 0.0 <= cfg_dropout <= 1.0:
            raise ValueError("cfg_dropout must be between 0 and 1")
        weighting_scheme = str(self.weighting_scheme or "none").strip().lower()
        if weighting_scheme not in ("none", "bell"):
            raise ValueError("weighting_scheme must be one of none / bell")
        if self.snr_gamma is not None and float(self.snr_gamma) <= 0:
            raise ValueError("snr_gamma must be > 0, or null to disable min-SNR weighting")
        # learning_rate can arrive as a string from the Unsloth config path.
        try:
            learning_rate = float(self.learning_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"learning_rate must be a number, got {self.learning_rate!r}") from exc
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        alpha = self.lora_alpha if self.lora_alpha is not None else self.lora_rank
        targets = tuple(self.lora_target_modules) or DEFAULT_LORA_TARGETS
        # Resume with unset targets keeps the recorded ones, so changing a family default never strands old runs.
        if resume_from_checkpoint and resolved_family != "sdxl" and targets == DEFAULT_LORA_TARGETS:
            from core.training.diffusion_checkpoint import recorded_resume_targets
            targets = recorded_resume_targets(resume_from_checkpoint) or targets
        # A blank Hub token must load anonymously, not as an explicit empty credential.
        token = self.hf_token.strip() if isinstance(self.hf_token, str) else self.hf_token
        if resolved_family == "sdxl":
            fetch_base_model = self.base_model
        else:
            fetch_base_model = _training_fetch_repo(self.base_model, token or None)
        # Blank caption_column means "text", matching the start route's fingerprint.
        caption_column = str(self.caption_column or "").strip() or "text"
        bucketing = None if self.bucketing is None else _coerce_bool(self.bucketing)
        if resolved_family in UNBUCKETED_FAMILIES:
            bucketing = False
        elif bucketing is None and not resume_from_checkpoint:
            bucketing = True
        return replace(
            self,
            learning_rate = learning_rate,
            lr_warmup_steps = lr_warmup_steps,
            lora_alpha = alpha,
            lora_target_modules = targets,
            max_grad_norm = float(self.max_grad_norm),
            hf_token = token or None,
            fetch_base_model = fetch_base_model,
            caption_column = caption_column,
            num_epochs = int(self.num_epochs),
            cache_variants = int(self.cache_variants),
            num_gpus = num_gpus,
            bucketing = bucketing,
            save_steps = save_steps,
            save_total_limit = save_total_limit,
            sample_every = sample_every,
            sample_prompts = sample_prompts,
            resume_from_checkpoint = resume_from_checkpoint,
            cond_cache_dir = cond_cache_dir,
            ema_decay = ema_decay,
            compile_transformer = compile_transformer,
            base_precision = base_precision,
            flow_shift = flow_shift,
            cfg_dropout = cfg_dropout,
            weighting_scheme = weighting_scheme,
            resolved_family = resolved_family,
        )


def resolve_train_steps(
    cfg: "DiffusionLoraConfig",
    n_images: int,
    image_paths: Optional[list[str]] = None,
) -> int:
    """An epoch is counted in optimizer steps; each bucket pads its own last batch."""
    if cfg.num_epochs > 0:
        batch = max(1, cfg.train_batch_size)
        batches = math.ceil(n_images / batch)
        canvases = plan_image_canvases(cfg, image_paths)[0] if image_paths is not None else None
        if canvases is not None:
            batches = sum(math.ceil(len(g) / batch) for g in bucket_groups(canvases).values())
        steps_per_epoch = max(1, math.ceil(batches / max(1, cfg.gradient_accumulation_steps)))
        return min(100000, cfg.num_epochs * steps_per_epoch)
    return cfg.train_steps


class PermutationBatchSampler:
    """Visits every index once per cycle; reshuffles from the run's rng to stay seed-deterministic."""

    def __init__(self, n: int, rng: random.Random) -> None:
        if n <= 0:
            raise ValueError("PermutationBatchSampler needs at least one item")
        self._n = n
        self._rng = rng
        self._order: list[int] = []
        self._pos = 0

    def _reshuffle(self) -> None:
        self._order = list(range(self._n))
        self._rng.shuffle(self._order)
        self._pos = 0

    def next_batch(self, k: int) -> list[int]:
        out: list[int] = []
        while len(out) < k:
            if self._pos >= len(self._order):
                self._reshuffle()
            take = min(k - len(out), len(self._order) - self._pos)
            out.extend(self._order[self._pos : self._pos + take])
            self._pos += take
        return out

    def state_dict(self) -> dict[str, Any]:
        """Stores the cycle order too: the rng alone cannot reproduce a cycle in progress."""
        return {"n": self._n, "order": list(self._order), "pos": int(self._pos)}

    def load_state_dict(self, state: Optional[dict[str, Any]]) -> bool:
        """False for a different dataset size: ignoring that would silently reorder and skip images."""
        if not isinstance(state, dict) or int(state.get("n") or 0) != self._n:
            return False
        order = state.get("order")
        if not isinstance(order, (list, tuple)):
            return False
        try:
            restored = [int(i) for i in order]
        except (TypeError, ValueError):
            return False
        if restored and sorted(restored) != list(range(self._n)):
            return False
        self._order = restored
        try:
            pos = int(state.get("pos") or 0)
        except (TypeError, ValueError):
            return False
        # Clamping an out-of-range position would re-serve images or end the cycle early.
        if not 0 <= pos <= len(self._order):
            return False
        self._pos = pos
        return True


def discover_image_caption_pairs(
    data_dir: str | os.PathLike[str],
    *,
    instance_prompt: Optional[str] = None,
    caption_column: str = "text",
    verify_images: bool = False,
) -> list[tuple[str, str]]:
    """Caption priority must match routes.training._image_record."""
    root = Path(data_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"data_dir is not a directory: {data_dir}")

    images = drop_appledouble_metadata(
        sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
    )

    meta_caption: dict[str, str] = {}
    for meta_path in metadata_caption_files(root):
        # Not splitlines(): JSON may keep U+2028, U+2029 and U+0085 raw inside a string.
        try:
            meta_lines = meta_path.read_text(encoding = "utf-8").split("\n")
        except (OSError, UnicodeError):
            continue
        for line in meta_lines:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(row, dict):
                continue
            key = row.get("file_name") or row.get("image") or row.get("file")
            value = row.get(caption_column)
            if key and value is not None:
                meta_caption[str(key)] = str(value)

    sidecars = caption_sidecar_index(root)
    pairs: list[tuple[str, str]] = []
    for img in images:
        caption: Optional[str] = None
        sidecar_present = False
        # An EMPTY sidecar is a tombstone: suppresses the metadata caption.
        sidecar = find_caption_sidecar(img, sidecars)
        if sidecar is not None:
            sidecar_present = True
            try:
                caption = sidecar.read_text(encoding = "utf-8").strip()
            except (OSError, UnicodeError):
                caption = ""
        if not sidecar_present:
            caption = meta_caption.get(img.name) or meta_caption.get(
                img.relative_to(root).as_posix()
            )
        if not caption and instance_prompt:
            caption = instance_prompt
        if caption:
            if verify_images:
                # Reject a corrupt image before the start route frees GPU models.
                try:
                    from PIL import Image
                    with Image.open(img) as _probe:
                        _probe.verify()
                except Exception as e:  # noqa: BLE001 -- corrupt/zero-byte/truncated file
                    raise ValueError(
                        f"Image cannot be decoded: {img.name} ({e}). Remove or replace the "
                        f"corrupt or zero-byte file before training."
                    ) from e
            pairs.append((str(img), caption))

    if not pairs:
        raise ValueError(
            "No captioned images found. Provide a metadata.jsonl / captions.jsonl, per-image "
            ".txt captions, or an instance prompt."
        )
    return pairs


# Shared config has save_steps/resume_from_checkpoint; loops without them must raise, not ignore.
CHECKPOINTLESS_FAMILIES: frozenset[str] = frozenset({"minimax-h3", "minimax-h3-image"})
UNBUCKETED_FAMILIES: frozenset[str] = frozenset({"minimax-h3", "minimax-h3-image"})

# Batch is pure replication: layout, rotary grid and timesteps come from one clip and its caption.
SINGLE_SEQUENCE_FAMILIES: frozenset[str] = frozenset({"minimax-h3", "minimax-h3-image"})

# Families loaded via ModularPipeline; the trainer and start route must share this set.
MODULAR_BASE_FAMILIES: frozenset[str] = frozenset({"minimax-h3", "flux.3-klein-base"})

# 16x VAE compression times a 2x patch.
_H3_CANVAS_MULTIPLE = 32


def h3_train_unsupported_reason(cfg: Any) -> Optional[str]:
    """Refusal text or None; config-only, so it can run before eviction."""
    family = (getattr(cfg, "resolved_family", "") or "").strip().lower()
    if family == "minimax-h3-image":
        return h3_image_train_unsupported_reason(cfg)
    if family != "minimax-h3":
        return None
    if cfg.mixed_precision != "bf16":
        return (
            "MiniMax-H3 LoRA training requires bf16: its checkpoint keeps the patch "
            "projections, the timestep MLP and the output heads in fp32 and fp16 overflows "
            "them. The loop hard-codes the bf16 weight dtype and autocast either way, so any "
            "other setting would be recorded and then not run. Set mixed precision to bf16."
        )
    if cfg.resolution % _H3_CANVAS_MULTIPLE:
        return (
            f"MiniMax-H3 trains on a canvas whose edges are multiples of {_H3_CANVAS_MULTIPLE} "
            f"(a 16x VAE compression and a 2x patch); got resolution {cfg.resolution}."
        )
    if float(getattr(cfg, "cfg_dropout", 0.0) or 0.0) > 0:
        return (
            "MiniMax-H3 is guidance-distilled: it has no unconditional branch and no negative "
            "prompt, so a classifier-free-guidance dropout trains a path the sampler never "
            "takes. Set cfg_dropout to 0."
        )
    if str(getattr(cfg, "weighting_scheme", "none") or "none") != "none":
        return (
            "MiniMax-H3 has no timestep-weighted loss yet: its two schedules put video and "
            "audio at different sigmas in the same step, so a single weight over 'the' "
            "timestep is ambiguous. Use weighting_scheme='none'."
        )
    # Different caption lengths mean different layouts; no mask to pad with.
    if cfg.train_batch_size != 1:
        return (
            "MiniMax-H3 trains at batch size 1: one forward covers one packed sequence, whose "
            "row layout is set by the clip's own geometry and its caption's length. Use "
            "gradient_accumulation_steps to raise the effective batch."
        )
    return None


def h3_image_train_unsupported_reason(cfg: Any) -> Optional[str]:
    if cfg.mixed_precision != "bf16":
        return (
            "MiniMax-H3-Image LoRA training requires bf16: the checkpoint keeps its patch projection and output heads "
            "in fp32 and the block stack in bf16. Set mixed precision to bf16."
        )
    if cfg.resolution % _H3_CANVAS_MULTIPLE:
        return (
            f"MiniMax-H3-Image trains on canvases whose edges are multiples of {_H3_CANVAS_MULTIPLE} (a 16x VAE and "
            f"a 2x patch); got resolution {cfg.resolution}."
        )
    if float(getattr(cfg, "cfg_dropout", 0.0) or 0.0) > 0:
        return (
            "MiniMax-H3-Image is guidance-distilled: it has no unconditional branch and no negative prompt, so a "
            "classifier-free-guidance dropout trains a path the sampler never takes. Set cfg_dropout to 0."
        )
    if str(getattr(cfg, "weighting_scheme", "none") or "none") != "none":
        return (
            "MiniMax-H3-Image trains on its 6 distilled sampler steps with equal weight; a timestep weighting "
            "scheme does not apply. Use weighting_scheme='none'."
        )
    if cfg.train_batch_size != 1:
        return (
            "MiniMax-H3-Image trains at batch size 1: one forward covers one packed [text | image] sequence whose "
            "length is set by the picture's canvas and its caption. Use gradient_accumulation_steps to raise the "
            "effective batch."
        )
    if str(getattr(cfg, "base_precision", "") or "").strip().lower() in ("fp8", "mxfp8"):
        return (
            f"base_precision={cfg.base_precision!r} is not supported for MiniMax-H3-Image training: the frozen base "
            "trains as bf16 or int8. Use 'bf16', 'int8' or 'auto'."
        )
    return None


# Normalised, not refused: several are request defaults, so refusing would 422 untouched requests.
_H3_FIXED_RECIPE: dict[str, Any] = {
    "center_crop": True,
    "random_flip": False,
    "snr_gamma": None,
    "cache_latents": True,
    "cache_variants": 1,
    "bucketing": False,
}


def train_recipe_overrides(cfg: Any) -> dict[str, Any]:
    """Shared by the trainer child and the parent's run record, so the record matches what ran."""
    family = (getattr(cfg, "resolved_family", "") or "").strip().lower()
    if family == "minimax-h3":
        return dict(_H3_FIXED_RECIPE)
    if family == "minimax-h3-image":
        # nf4 (the config default) has no H3-Image path, so it runs as auto.
        out = {
            "center_crop": True,
            "random_flip": False,
            "snr_gamma": None,
            "cache_latents": True,
            "cache_variants": 1,
            "bucketing": False,
        }
        if str(getattr(cfg, "base_precision", "") or "nf4").strip().lower() == "nf4":
            out["base_precision"] = "auto"
        return out
    # Min-SNR is an SDXL (epsilon-prediction) weighting; the flow-matching loops never read it.
    if family and family != "sdxl":
        return {"snr_gamma": None}
    return {}


# LTX-2 is deliberately absent: it trains a style LoRA from still images.
CLIP_TRAINED_FAMILIES: frozenset[str] = frozenset({"minimax-h3"})


def discover_training_pairs(
    resolved_family: str,
    data_dir: str | os.PathLike[str],
    *,
    instance_prompt: Optional[str] = None,
    caption_column: str = "text",
    verify_images: bool = False,
) -> list[tuple[str, str]]:
    if str(resolved_family or "").strip().lower() in CLIP_TRAINED_FAMILIES:
        from core.training.diffusion_h3_clips import discover_clip_caption_pairs
        return discover_clip_caption_pairs(
            data_dir, instance_prompt = instance_prompt, caption_column = caption_column
        )
    return discover_image_caption_pairs(
        data_dir,
        instance_prompt = instance_prompt,
        caption_column = caption_column,
        verify_images = verify_images,
    )


def training_fetch_repo(cfg: Any) -> Optional[str]:
    family = (getattr(cfg, "resolved_family", None) or "sdxl").strip().lower()
    if family in _DIT_TRAIN_FAMILIES:
        return getattr(cfg, "fetch_base_model", None) or cfg.base_model
    return cfg.base_model


def _emit(on_event: Optional[EventCb], type_: str, **kw: Any) -> None:
    if on_event is not None:
        on_event({"type": type_, "ts": time.time(), **kw})


def _plan_cache_variants(
    num_images: int,
    cache_variants: int,
    center_crop: bool,
    random_flip: bool,
    seed: int,
    crop_room: Optional[list[tuple[int, int]]] = None,
) -> list[list[tuple[float, float, bool]]]:
    """Crop/flip plan for the latent cache: (u_left, u_top, flip) per variant, from its own rng stream."""
    crop_rng = random.Random(seed)
    plan: list[list[tuple[float, float, bool]]] = []
    for i in range(max(0, num_images)):
        variants: list[tuple[float, float, bool]] = []
        for _ in range(max(1, cache_variants)):
            u_left, u_top = crop_rng.random(), crop_rng.random()
            flip = bool(random_flip and crop_rng.random() < 0.5)
            if crop_room is not None:
                u_left = u_left if crop_room[i][0] > 0 else 0.5
                u_top = u_top if crop_room[i][1] > 0 else 0.5
            if center_crop:
                u_left = u_top = 0.5  # loader ignores the fractions for a center crop
            key = (u_left, u_top, flip)
            if key not in variants:
                variants.append(key)
        plan.append(variants)
    return plan


def resolve_bucketing(cfg: "DiffusionLoraConfig") -> "DiffusionLoraConfig":
    """On a resume, an unset bucketing takes the bundle's recorded value."""
    if cfg.bucketing is not None:
        return cfg
    if not cfg.resume_from_checkpoint:
        return replace(cfg, bucketing = cfg.resolved_family not in UNBUCKETED_FAMILIES)
    from core.training.diffusion_checkpoint import recorded_bucketing

    return replace(cfg, bucketing = recorded_bucketing(cfg.resume_from_checkpoint))


def plan_image_canvases(
    cfg: "DiffusionLoraConfig", image_paths: list[str]
) -> tuple[Optional[list[tuple[int, int]]], Optional[list[tuple[int, int]]]]:
    """Per-image (w, h) canvas and (x, y) crop slack, or (None, None) when unbucketed."""
    if not cfg.bucketing:
        return None, None
    from core.training.diffusion_train_extras import (
        bucket_resolutions,
        cover_resize_dims,
        nearest_bucket,
        oriented_image_size,
    )

    choices = bucket_resolutions(cfg.resolution)
    canvases, room = [], []
    for path in image_paths:
        w0, h0 = oriented_image_size(path)
        bw, bh = nearest_bucket(w0, h0, choices)
        rw, rh = cover_resize_dims(w0, h0, bw, bh)
        canvases.append((bw, bh))
        room.append((rw - bw, rh - bh))
    # All-square datasets keep the unbucketed sampler and cache keys, so existing caches stay warm.
    if all(c == (cfg.resolution, cfg.resolution) for c in canvases):
        return None, None
    return canvases, room


def bucket_groups(canvases: list[tuple[int, int]]) -> dict[tuple[int, int], list[int]]:
    groups: dict[tuple[int, int], list[int]] = {}
    for i, shape in enumerate(canvases):
        groups.setdefault(shape, []).append(i)
    return groups


# Fp32 posteriors per image and variant can exhaust pinned RAM.
_LATENT_CACHE_BUDGET_BYTES = 4 * 1024**3

# Cache builders return this when over budget, so the VAE stays resident; None is a stop.
LATENT_CACHE_OVER_BUDGET: Any = object()


def _latent_cache_forced() -> bool:
    """Forces the latent cache on, bypassing the size gate."""
    return os.environ.get("UNSLOTH_DIFFUSION_FORCE_LATENT_CACHE", "") in ("1", "true")


def _latent_cache_over_budget(
    per_variant_bytes: int,
    total_variants: int,
    budget_bytes: Optional[int] = None,
) -> bool:
    if budget_bytes is None:
        budget_bytes = _LATENT_CACHE_BUDGET_BYTES
    return per_variant_bytes * max(0, total_variants) > budget_bytes


# Cards where cuDNN SDPA fwd+bwd was as close to fp32 as flash / mem-eff at DiT training shapes.
_MASKED_CUDNN_CAPS = frozenset({(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)})
_MASKED_CUDNN_MIN_TORCH = (2, 10)
_MASKED_CUDNN_CAP_MIN_TORCH = {(8, 6): (2, 14), (9, 0): (2, 14)}


def _masked_cudnn_priority(torch, device: Any = None) -> Optional[list]:
    """Flash takes no mask, so masked calls would fall to mem-eff, which is slower than cuDNN on these cards."""
    if os.environ.get("UNSLOTH_DIFFUSION_TRAIN_CUDNN_SDPA", "").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return None
    get = getattr(torch._C, "_get_sdp_priority_order", None)
    if get is None or not hasattr(torch._C, "_set_sdp_priority_order"):
        return None
    try:
        major_minor = tuple(int(x) for x in str(torch.__version__).split("+")[0].split(".")[:2])
        if major_minor < _MASKED_CUDNN_MIN_TORCH:
            return None
        if not torch.cuda.is_available():
            return None
        # the training card, not whichever card is current
        dev = torch.device(device) if device is not None else None
        index = dev.index if dev is not None and dev.type == "cuda" else None
        cap = tuple(torch.cuda.get_device_capability(index))
        if cap not in _MASKED_CUDNN_CAPS:
            return None
        if major_minor < _MASKED_CUDNN_CAP_MIN_TORCH.get(cap, _MASKED_CUDNN_MIN_TORCH):
            return None
        from torch.nn.attention import SDPBackend

        want = [
            int(SDPBackend.FLASH_ATTENTION),
            int(SDPBackend.CUDNN_ATTENTION),
            int(SDPBackend.EFFICIENT_ATTENTION),
            int(SDPBackend.MATH),
        ]
        current = [int(b) for b in get()]
    except Exception:  # noqa: BLE001 -- any doubt keeps the old pin
        return None
    return want + [b for b in current if b not in want]


def _cudnn_nan_lengths(torch, device: Any = None) -> bool:
    """H100 / H200 with cuDNN < 9.26 return NaN query gradients (pytorch#196678); torch 2.15 refuses those calls itself."""
    dev = torch.device(device) if device is not None else None
    index = dev.index if dev is not None and dev.type == "cuda" else None
    if tuple(torch.cuda.get_device_capability(index)) != (9, 0):
        return False
    try:
        return int(torch.backends.cudnn.version() or 0) < 92600
    except Exception:  # noqa: BLE001 -- an unreadable version counts as old
        return True


def _avoid_cudnn_nan_lengths(torch) -> Callable:
    """Sends only the bad key lengths (64 mod 128) to the other kernels; returns the stock function."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    stock = torch.nn.functional.scaled_dot_product_attention
    others = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    @functools.wraps(stock)
    def scaled_dot_product_attention(query, key, value, *args, **kwargs):
        if query.requires_grad and torch.is_grad_enabled() and key.shape[-2] % 128 == 64:
            with sdpa_kernel(others):
                return stock(query, key, value, *args, **kwargs)
        return stock(query, key, value, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = scaled_dot_product_attention
    return stock


_SDPA_CACHE_TAG = "|unsloth_train_sdpa=flash,cudnn,efficient"


def _tag_compile_cache(torch, snap: dict) -> None:
    """Compile caches key on the graph, not SDPA priority; the tag keeps them apart."""
    cconfig = getattr(getattr(torch, "compiler", None), "config", None)
    if cconfig is None or not hasattr(cconfig, "cache_key_tag"):
        return
    prev = cconfig.cache_key_tag or ""
    snap["cache_key_tag"] = prev
    if _SDPA_CACHE_TAG not in prev:
        cconfig.cache_key_tag = prev + _SDPA_CACHE_TAG


DETERMINISTIC_ENV = "UNSLOTH_DIFFUSION_TRAIN_DETERMINISTIC"
_CUBLAS_ENV = "CUBLAS_WORKSPACE_CONFIG"
_deterministic_logged = False


def deterministic_requested() -> bool:
    raw = (os.environ.get(DETERMINISTIC_ENV) or "").strip().lower()
    return raw in ("1", "on", "true", "yes")


def _apply_deterministic(torch, snap: dict) -> None:
    """Flash attention's backward is non-deterministic without this."""
    global _deterministic_logged
    snap["deterministic"] = (
        bool(torch.are_deterministic_algorithms_enabled()),
        bool(torch.is_deterministic_algorithms_warn_only_enabled()),
    )
    # cuBLAS needs a fixed workspace for deterministic results; strict mode raises without it.
    snap["cublas_env"] = os.environ.get(_CUBLAS_ENV)
    if snap["cublas_env"] is None:
        os.environ[_CUBLAS_ENV] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    if not _deterministic_logged:
        _deterministic_logged = True
        import logging
        logging.getLogger(__name__).warning(
            "%s=1: deterministic training (strict torch.use_deterministic_algorithms, %s=%s). Same-seed runs "
            "give bitwise identical LoRA weights; about 20%% slower per step (FLUX.2-klein 4B fp8 on L4: "
            "0.50 vs 0.41 s/step).",
            DETERMINISTIC_ENV,
            _CUBLAS_ENV,
            os.environ[_CUBLAS_ENV],
        )


def _restore_deterministic(torch, snap: dict) -> None:
    if "deterministic" not in snap:
        return
    enabled, warn_only = snap["deterministic"]
    torch.use_deterministic_algorithms(enabled, warn_only = warn_only)
    if snap.get("cublas_env") is None:
        os.environ.pop(_CUBLAS_ENV, None)


def _apply_perf_flags(
    cfg: "DiffusionLoraConfig",
    device: str,
    cudnn_benchmark: bool = False,
) -> dict:
    """cudnn autotune is for the SDXL U-Net only: it doubles peak VRAM and gains nothing for DiT."""
    from core.inference.diffusion_speed import snapshot_backend_flags

    snap: dict[str, Any] = {"flags": snapshot_backend_flags(), "matmul_precision": None}
    if device != "cuda":
        return snap
    try:
        import torch

        snap["matmul_precision"] = torch.get_float32_matmul_precision()
        if deterministic_requested():
            _apply_deterministic(torch, snap)
        if cfg.enable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        else:
            # Clear the flags explicitly: cudnn TF32 defaults on.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        if cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        # cuDNN SDPA training breaks on FLUX shapes (torch 2.10 + cu130, B200): keep it off except on measured cards.
        cuda_backends = getattr(torch.backends, "cuda", None)
        if cuda_backends is not None and hasattr(cuda_backends, "enable_cudnn_sdp"):
            try:
                snap["cudnn_sdp"] = bool(cuda_backends.cudnn_sdp_enabled())
            except Exception:  # noqa: BLE001 -- flag unreadable: skip the tweak entirely
                snap["cudnn_sdp"] = None
            if snap["cudnn_sdp"]:
                prio = _masked_cudnn_priority(torch, device)
                if prio is not None:
                    snap["sdp_priority"] = list(torch._C._get_sdp_priority_order())
                    if _cudnn_nan_lengths(torch, device):
                        snap["stock_sdpa"] = _avoid_cudnn_nan_lengths(torch)
                    torch._C._set_sdp_priority_order(prio)
                    _tag_compile_cache(torch, snap)
                else:
                    cuda_backends.enable_cudnn_sdp(False)
    except Exception:  # noqa: BLE001 -- perf flags are never fatal
        pass
    try:
        # gfx1151: diffusers hands SDPA strided q/k/v; contiguous copies train faster.
        from core.inference.diffusion_attention import install_rocm_contiguous_qkv_training
        snap["rocm_contiguous_qkv"] = install_rocm_contiguous_qkv_training()
    except Exception:  # noqa: BLE001 -- perf only
        pass
    return snap


def _restore_perf_flags(snap: Optional[dict]) -> None:
    """In-process callers must not inherit mutated globals."""
    if not snap:
        return
    from core.inference.diffusion_speed import restore_backend_flags

    restore_backend_flags(snap.get("flags"))
    if snap.get("rocm_contiguous_qkv"):
        try:
            from core.inference.diffusion_attention import uninstall_rocm_contiguous_qkv_training
            uninstall_rocm_contiguous_qkv_training(snap["rocm_contiguous_qkv"])
        except Exception:  # noqa: BLE001 -- best-effort restore
            pass
    try:
        import torch

        _restore_deterministic(torch, snap)
        if snap.get("matmul_precision"):
            torch.set_float32_matmul_precision(snap["matmul_precision"])
        if snap.get("sdp_priority"):
            torch._C._set_sdp_priority_order(snap["sdp_priority"])
        if snap.get("stock_sdpa") is not None:
            torch.nn.functional.scaled_dot_product_attention = snap["stock_sdpa"]
        if snap.get("cache_key_tag") is not None:
            torch.compiler.config.cache_key_tag = snap["cache_key_tag"]
        # None means the flag was unreadable at apply time and was left alone.
        cuda_backends = getattr(torch.backends, "cuda", None)
        if (
            snap.get("cudnn_sdp") is not None
            and cuda_backends is not None
            and hasattr(cuda_backends, "enable_cudnn_sdp")
        ):
            cuda_backends.enable_cudnn_sdp(bool(snap["cudnn_sdp"]))
    except Exception:  # noqa: BLE001 -- best-effort restore
        pass


# Independent of the inference allowlist. Exact lowercase; never add pickles or remote code.
_TRAIN_EXTRA_TRUSTED_REPOS = frozenset(
    {
        "black-forest-labs/flux.2-dev",
        "black-forest-labs/flux.2-klein-4b",
        "black-forest-labs/flux.2-klein-base-4b",
        "black-forest-labs/flux.2-klein-base-9b",
        "lightricks/ltx-2",
        "lightricks/ltx-2.5-diffusers",
        "minimaxai/minimax-h3",
        "wan-ai/wan2.2-ti2v-5b-diffusers",
    }
)

# Single-file checkpoints the trainer cannot load; refuse before eviction.
_LTX23_TRAIN_UNSUPPORTED = ("lightricks/ltx-2.3", "lightricks/ltx-2.3-fp8")
_LTX25_SINGLE_FILE_TRAIN_UNSUPPORTED = ("lightricks/ltx-2.5",)


def _refuse_ltx23_training_base(base_model: str) -> None:
    if str(base_model or "").strip().lower() in _LTX25_SINGLE_FILE_TRAIN_UNSUPPORTED:
        raise ValueError(
            f"'{base_model}' ships LTX-2.5 as single-file checkpoints, which cannot be a training base: the "
            f"trainer loads a diffusers pipeline. Train from 'Lightricks/LTX-2.5-Diffusers' instead."
        )
    if str(base_model or "").strip().lower() not in _LTX23_TRAIN_UNSUPPORTED:
        return
    raise ValueError(
        f"'{base_model}' ships LTX-2.3 as single-file checkpoints with no diffusers layout, so it "
        f"cannot be a training base yet: the trainer loads a base with from_pretrained, while 2.3 "
        f"has to be assembled with from_single_file plus components from the 2.0 base. Train from "
        f"'Lightricks/LTX-2' instead."
    )


# Components a local base may omit because the trainer loads them from elsewhere.
_LOCAL_BASE_EXCLUDED_COMPONENTS: dict[str, tuple[str, ...]] = {
    "minimax-h3-image": ("text_encoder",)
}


def _assert_trusted_base_model(
    base_model: str,
    *,
    allow_modular: bool = False,
    family: Optional[str] = None,
) -> None:
    """Call before from_pretrained so untrusted repos (possible pickle weights) are never fetched."""
    from core.inference.diffusion import _assert_local_base_is_pipeline, _is_trusted_diffusion_repo

    trusted = (
        _is_trusted_diffusion_repo(base_model)
        or str(base_model or "").strip().lower() in _TRAIN_EXTRA_TRUSTED_REPOS
    )
    if not trusted:
        raise ValueError(
            f"Refusing to train from untrusted base model '{base_model}'. Use a local path or "
            f"a trusted repo (an unsloth/* repo or an official base)."
        )
    # Reject a non-pipeline local dir before /diffusion/start frees the GPU models.
    try:
        _assert_local_base_is_pipeline(
            base_model,
            allow_modular = allow_modular,
            excluded_components = _LOCAL_BASE_EXCLUDED_COMPONENTS.get(
                str(family or "").strip().lower(), ()
            ),
        )
    except ValueError as e:
        shape = _single_file_shape(base_model)
        if shape is None:
            raise
        # Echo only the caller's own path; a file found inside would leak before authorization.
        what = "is a single-file checkpoint" if shape == "file" else "holds single-file checkpoints"
        raise ValueError(
            f"'{base_model}' {what}, which cannot be a training base yet: training loads the base "
            f"as a diffusers pipeline folder (one subfolder per component). Pick a base from the "
            f"list instead."
        ) from e


_SINGLE_FILE_SUFFIXES = (".safetensors", ".ckpt", ".gguf")
_LORA_WEIGHT_NAMES = ("pytorch_lora_weights.safetensors", "adapter_model.safetensors")
_NOT_A_CHECKPOINT_FOLDER = (
    "model_index.json",
    "modular_model_index.json",
    "config.json",
    "adapter_config.json",
)


def _single_file_shape(base_model: str) -> Optional[str]:
    try:
        path = Path(str(base_model or "").strip()).expanduser()
        if path.is_file():
            return "file" if _is_checkpoint_name(path) else None
        if not path.is_dir() or any((path / m).exists() for m in _NOT_A_CHECKPOINT_FOLDER):
            return None
        with os.scandir(path) as entries:
            if any(_is_checkpoint_name(Path(e.path)) and e.is_file() for e in entries):
                return "folder"
    except OSError:
        pass
    return None


def _is_checkpoint_name(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.endswith(_SINGLE_FILE_SUFFIXES)
        and name not in _LORA_WEIGHT_NAMES
        and not is_appledouble_metadata(path)
    )


def trainable_state_dict(model: Any) -> dict[str, Any]:
    """Exactly the tensors the optimizer holds moments for, not the peft export, so resume is bit-exact."""
    return {name: p.detach() for name, p in model.named_parameters() if p.requires_grad}


def load_trainable_state_dict(model: Any, state: Optional[dict[str, Any]]) -> int:
    """A partial match raises: optimizer state is keyed by index, so moved names would load silently."""
    if not state:
        return 0
    import torch

    restored = 0
    trainable: set[str] = set()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            trainable.add(name)
            saved = state.get(name)
            if saved is None:
                continue
            if tuple(saved.shape) != tuple(p.shape):
                raise ValueError(
                    f"Checkpoint tensor '{name}' has shape {tuple(saved.shape)} but this run "
                    f"expects {tuple(p.shape)}; the LoRA configuration does not match."
                )
            p.copy_(saved.to(device = p.device, dtype = p.dtype))
            restored += 1
    unsaved = sorted(trainable - set(state))
    unknown = sorted(set(state) - trainable)
    if unsaved or unknown:
        detail = []
        if unsaved:
            detail.append(f"{len(unsaved)} not in the checkpoint (e.g. {', '.join(unsaved[:3])})")
        if unknown:
            detail.append(f"{len(unknown)} not in this run (e.g. {', '.join(unknown[:3])})")
        raise ValueError(
            f"This run has {len(trainable)} trainable tensors and the checkpoint has "
            f"{len(state)}: {'; '.join(detail)}. The LoRA configuration does not match the one "
            "it was saved from."
        )
    return restored


def _json_safe_progress(progress: Optional[dict[str, Any]]) -> dict[str, Any]:
    """json.dumps emits NaN/Infinity, which strict JSON readers reject."""
    out: dict[str, Any] = {}
    for key, value in (progress or {}).items():
        if isinstance(value, float) and not math.isfinite(value):
            continue
        out[key] = value
    return out


def write_resume_checkpoint(
    cfg: DiffusionLoraConfig,
    *,
    step: int,
    model: Any,
    optimizer: Any,
    lr_scheduler: Any,
    identity: Any,
    on_event: Optional[EventCb] = None,
    ema: Any = None,
    sampler: Any = None,
    rng_streams: Optional[dict[str, Any]] = None,
    progress: Optional[dict[str, Any]] = None,
    discard_existing: bool = False,
    preexisting: Optional[Any] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Never raises; pass discard_existing on the first write so older bundles cannot outrank it."""
    from core.training.diffusion_checkpoint import capture_rng_state, save_checkpoint
    try:
        path = save_checkpoint(
            output_dir = cfg.output_dir,
            step = step,
            adapter_state = trainable_state_dict(model),
            identity = identity,
            target_steps = cfg.train_steps,
            optimizer = optimizer,
            lr_scheduler = lr_scheduler,
            ema_state = ema.state_dict() if ema is not None else None,
            ema_updates = int(getattr(ema, "updates", 0) or 0) if ema is not None else 0,
            rng = capture_rng_state(rng_streams),
            sampler_state = sampler.state_dict() if sampler is not None else None,
            progress = _json_safe_progress(progress),
            save_total_limit = int(cfg.save_total_limit or 0),
            discard_existing = discard_existing,
            # Lets a same-step shortcut skip only our own re-save, not another run's.
            source_checkpoint = getattr(cfg, "resume_from_checkpoint", None),
            # Bundles predating this run are never pruned to make room for its own.
            preexisting = preexisting,
        )
        _emit(on_event, "checkpoint_saved", checkpoint_path = path, step = step)
        return path, None
    except Exception as exc:  # noqa: BLE001 -- reported, never fatal to the run
        message = f"Could not write a resume checkpoint at step {step}: {exc}"
        _emit(on_event, "checkpoint_failed", step = step, message = message)
        return None, message


def _reapply_lr_schedule(optimizer: Any, lr_scheduler: Any) -> None:
    """Recompute lr: scheduler resume restores only the position. LambdaLR only: chainable ones would double-step."""
    try:
        import torch

        if not isinstance(lr_scheduler, torch.optim.lr_scheduler.LambdaLR):
            return
        values = [
            float(base * lmbda(lr_scheduler.last_epoch))
            for lmbda, base in zip(lr_scheduler.lr_lambdas, lr_scheduler.base_lrs)
        ]
        for group, value in zip(optimizer.param_groups, values):
            group["lr"] = value
        lr_scheduler._last_lr = values
    except Exception:  # noqa: BLE001 -- keeping the restored rate is a safe fallback
        pass


_OPTIMIZER_KERNEL_KEYS = ("fused", "foreach")


def restore_resume_state(
    cfg: DiffusionLoraConfig,
    *,
    model: Any,
    optimizer: Any,
    lr_scheduler: Any,
    identity: Any,
    on_event: Optional[EventCb] = None,
    ema: Any = None,
    sampler: Any = None,
    rng_streams: Optional[dict[str, Any]] = None,
) -> Any:
    if not cfg.resume_from_checkpoint:
        return None
    from core.training.diffusion_checkpoint import (
        ResumeError,
        load_checkpoint,
        optimizer_key,
        preflight_resume,
        restore_rng_state,
    )

    path, step = preflight_resume(
        cfg.resume_from_checkpoint, identity = identity, target_steps = cfg.train_steps
    )
    ckpt = load_checkpoint(path)
    load_trainable_state_dict(model, ckpt.tensors("adapter"))
    optimizer_state = ckpt.torch_state("optimizer")
    if optimizer_state is not None:
        # Foreign moments (AdamW8bit vs torch AdamW) load cleanly, then the first step dies on a KeyError.
        saved_optimizer = ckpt.optimizer_class
        live_optimizer = optimizer_key(optimizer)
        if not saved_optimizer:
            raise ResumeError(
                "This checkpoint does not record which optimizer wrote its state, so its "
                "moments cannot be safely restored. Resume from an earlier checkpoint, or "
                "start a new run."
            )
        if saved_optimizer != live_optimizer:
            raise ResumeError(
                f"This checkpoint's optimizer state was written by {saved_optimizer}, but this "
                f"machine builds {live_optimizer}. Install the same optimizer backend (or unset "
                f"UNSLOTH_DIFFUSION_FP32_OPTIM) to continue this run."
            )
        # Optimizer state is keyed by position, the adapter by name.
        saved_names = ckpt.optimizer_param_names
        live_names = list(trainable_state_dict(model))
        if saved_names is not None and saved_names != live_names:
            raise ResumeError(
                "This checkpoint's optimizer state was written for a different parameter order "
                "than this build produces, so its moments cannot be matched to this run's "
                "tensors. Start a new run, or resume on the version that wrote it."
            )
        # Checkpoint lr wins (HF Trainer semantics); the fused/foreach choice stays this host's.
        kernels = [
            {k: g[k] for k in _OPTIMIZER_KERNEL_KEYS if k in g} for g in optimizer.param_groups
        ]
        saved_groups = (
            optimizer_state.get("param_groups") if isinstance(optimizer_state, dict) else None
        )
        if isinstance(saved_groups, list) and len(saved_groups) == len(kernels):
            # torch places "step" by the SAVED fused flag: non-fused bundles keep it on CPU, which fused rejects.
            optimizer_state = {
                **optimizer_state,
                "param_groups": [{**g, **kept} for g, kept in zip(saved_groups, kernels)],
            }
        optimizer.load_state_dict(optimizer_state)
        for group, kept in zip(optimizer.param_groups, kernels):
            group.update(kept)
    elif optimizer is not None:
        raise ResumeError(
            "This checkpoint carries no optimizer state, so the run cannot be continued from "
            "it: the moments would restart from zero at the resumed step. Start a new run."
        )
    scheduler_state = ckpt.torch_state("scheduler")
    if scheduler_state is not None:
        lr_scheduler.load_state_dict(scheduler_state)
        _reapply_lr_schedule(optimizer, lr_scheduler)
    elif lr_scheduler is not None:
        raise ResumeError(
            "This checkpoint carries no learning-rate scheduler state, so the schedule would "
            "restart from step 0. Start a new run."
        )
    if sampler is not None and not sampler.load_state_dict(ckpt.sampler_state):
        raise ResumeError(
            "This checkpoint's dataset sampler state is missing or unreadable, so the image "
            "order cannot be continued. Start a new run."
        )
    if ema is not None:
        ema_state = ckpt.tensors("ema")
        if ema_state:
            missing = ema.missing_from(ema_state)
            if missing:
                # load_state_dict silently keeps init values for unmatched EMA entries.
                named = ", ".join(missing[:3]) + ("..." if len(missing) > 3 else "")
                raise ResumeError(
                    f"This checkpoint's EMA state is missing or mis-shaped for {len(missing)} "
                    f"of this run's adapter tensors ({named}), so the averaged weights cannot "
                    f"be continued. Resume with EMA disabled, or start a new run."
                )
            ema.load_state_dict(ema_state, updates = ckpt.ema_updates)
        else:
            # EMA was built before the adapter restore, so its shadow holds init weights.
            ema.reseed_from(model)
    restore_rng_state(ckpt.rng_json, ckpt.torch_state("rng"), rng_streams)
    _emit(
        on_event,
        "resumed",
        checkpoint_path = str(path),
        step = step,
        total_steps = cfg.train_steps,
        # Another run can overwrite the same slot, so a path alone is not lineage.
        source_created_at = ckpt.manifest.get("created_at"),
    )
    return ckpt


def _publish_to_lora_catalog(
    lora_path: str,
    cfg: DiffusionLoraConfig,
    steps: Optional[int] = None,
) -> Optional[str]:
    """The sidecar's family keeps a video adapter out of every image family's list."""
    try:
        import shutil

        from core.inference.diffusion_lora import loras_dir, sanitize_alias

        base = (
            cfg.adapter_name
            if cfg.adapter_name and cfg.adapter_name != "default"
            else Path(cfg.output_dir).name
        )
        alias = sanitize_alias(base)
        src_resolved = Path(lora_path).resolve()
        dest = loras_dir() / f"{alias}.safetensors"
        # A retrain with the same adapter name must not clobber a prior mirror.
        if dest.exists() and dest.resolve() != src_resolved:
            n = 2
            while True:
                candidate = loras_dir() / f"{alias}-{n}.safetensors"
                if not candidate.exists() or candidate.resolve() == src_resolved:
                    dest = candidate
                    break
                n += 1
        if src_resolved != dest.resolve():
            shutil.copy2(lora_path, dest)
        _write_lora_sidecar(dest.with_suffix(".json"), cfg, steps)
        return str(dest)
    except Exception:  # noqa: BLE001 -- the catalog mirror is best-effort, never fatal
        return None


def lora_run_families(family: Optional[str]) -> list[str]:
    name = str(family or "").strip()
    out = [name]
    try:
        from core.inference.diffusion_families import detect_family
        fam = detect_family("", override = name) if name else None
        for _training_repo, inference_repo in getattr(fam, "deploy_base_repos", ()) or ():
            target = detect_family(inference_repo)
            if target is not None and target.name not in out:
                out.append(target.name)
    except Exception:  # noqa: BLE001 -- the trained family alone still gates the adapter correctly
        pass
    return out


def _write_lora_sidecar(
    sidecar_path: Path,
    cfg: DiffusionLoraConfig,
    steps: Optional[int] = None,
) -> None:
    """Records the step reached, so a stopped run is not overstated."""
    meta = {
        "family": cfg.resolved_family,
        "families": lora_run_families(cfg.resolved_family),
        "base_model": cfg.base_model,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "steps": int(steps) if steps is not None else cfg.train_steps,
        "resolution": cfg.resolution,
        "trigger_prompt": cfg.instance_prompt,
        "created_at": time.time(),
        "source": "studio-trained",
        # Must match diffusion_lora.LORA_SIDECAR_KIND.
        "kind": "diffusion-lora",
    }
    sidecar_path.write_text(json.dumps(meta, indent = 2), encoding = "utf-8")


_CONFIG_ALIASES = {
    "model_name": "base_model",
    "max_steps": "train_steps",
    "num_epochs": "num_epochs",
    "batch_size": "train_batch_size",
    "lora_r": "lora_rank",
    "lr_scheduler_type": "lr_scheduler",
    "random_seed": "seed",
    "lr": "learning_rate",
}


def _coerce_gradient_checkpointing(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "none", "false", "0", "no", "off")
    return bool(value)


def _coerce_bool(value: Any) -> bool:
    """The string "false" is truthy, so an opt-out would silently no-op."""
    if isinstance(value, str):
        return value.strip().lower() not in ("", "none", "false", "0", "no", "off")
    return bool(value)


def _config_from_dict(config: dict) -> DiffusionLoraConfig:
    valid = DiffusionLoraConfig.__dataclass_fields__.keys()
    kwargs: dict[str, Any] = {}
    for src, dst in _CONFIG_ALIASES.items():
        if src in config and config[src] is not None and dst in valid:
            kwargs[dst] = config[src]
    for k, v in config.items():
        if k in valid:
            kwargs[k] = v
    # max_steps 0 means epoch mode, but normalized() rejects train_steps < 1.
    try:
        _num_epochs = int(kwargs.get("num_epochs") or 0)
    except (TypeError, ValueError):
        _num_epochs = 0
    if _num_epochs > 0 and not kwargs.get("train_steps"):
        kwargs.pop("train_steps", None)
    if kwargs.get("lora_target_modules"):
        kwargs["lora_target_modules"] = tuple(kwargs["lora_target_modules"])
    if isinstance(kwargs.get("sample_prompts"), (list, tuple)):
        kwargs["sample_prompts"] = tuple(kwargs["sample_prompts"])
    if "gradient_checkpointing" in kwargs:
        kwargs["gradient_checkpointing"] = _coerce_gradient_checkpointing(
            kwargs["gradient_checkpointing"]
        )
    if kwargs.get("bucketing") is not None:
        kwargs["bucketing"] = _coerce_bool(kwargs["bucketing"])
    for flag in ("cache_latents", "enable_tf32"):
        if flag in kwargs:
            kwargs[flag] = _coerce_bool(kwargs[flag])
    return DiffusionLoraConfig(**kwargs)
