# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
from pathlib import PurePosixPath
from typing import Any, NamedTuple, Optional

from .diffusion_families import canonical_base
from .family_name_match import model_identity


class PublishedModel(NamedTuple):
    repos: tuple[str, ...]
    name: Optional[str]
    is_distilled: Optional[bool] = None
    scheduler: Optional[tuple[str, dict[str, Any]]] = None


_QUANT_TAG = r"(?:(?:ud-)?i?q\d.*|b?f16|fp\d.*|int\d.*|nvfp4.*|mxfp\d.*)"


def _hidream_lcm(shift: float) -> tuple[str, dict[str, Any]]:
    return ("FlowMatchLCMScheduler", {"num_train_timesteps": 1000, "shift": shift})


# The schedules are the scheduler_config.json files of the published repos.
_PUBLISHED: dict[str, tuple[PublishedModel, ...]] = {
    "krea-2": (
        PublishedModel(("krea/Krea-2-Raw",), r"krea-?2-(?:raw|base)(?![a-z])", False),
        PublishedModel(("krea/Krea-2-Turbo",), r"(?<![a-z])turbo(?![a-z])", True),
    ),
    "flux.2-klein": (
        PublishedModel(
            ("black-forest-labs/FLUX.2-klein-base-4B", "black-forest-labs/FLUX.2-klein-base-9B"),
            r"klein-(?:\d+b-)?base(?![a-z])",
            False,
        ),
        PublishedModel(
            ("black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-9B"), None
        ),
    ),
    "hidream-i1": (
        PublishedModel(
            ("HiDream-ai/HiDream-I1-Full",),
            r"hidream-?i1-full(?![a-z])",
            scheduler = (
                "UniPCMultistepScheduler",
                {
                    "num_train_timesteps": 1000,
                    "prediction_type": "flow_prediction",
                    "use_flow_sigmas": True,
                    "flow_shift": 3.0,
                },
            ),
        ),
        PublishedModel(
            ("HiDream-ai/HiDream-I1-Dev",),
            r"hidream-?i1-dev(?![a-z])",
            scheduler = _hidream_lcm(6.0),
        ),
        PublishedModel(
            ("HiDream-ai/HiDream-I1-Fast",),
            r"hidream-?i1-fast(?![a-z])",
            scheduler = _hidream_lcm(3.0),
        ),
    ),
    "sdxl": (
        PublishedModel(("stabilityai/stable-diffusion-xl-base-1.0",), None),
        PublishedModel(
            ("stabilityai/sdxl-turbo",),
            r"(?<![a-z])sd-?xl-turbo(?![a-z])",
            scheduler = (
                "EulerAncestralDiscreteScheduler",
                {
                    "beta_start": 0.00085,
                    "beta_end": 0.012,
                    "beta_schedule": "scaled_linear",
                    "num_train_timesteps": 1000,
                    "prediction_type": "epsilon",
                    "steps_offset": 1,
                    "timestep_spacing": "trailing",
                },
            ),
        ),
    ),
    # Same schedule in Studio; listed so the other model's transformer never replaces the file.
    "z-image": (
        PublishedModel(("Tongyi-MAI/Z-Image",), rf"^z-image(?:-base)?(?:-{_QUANT_TAG})?$"),
        PublishedModel(("Tongyi-MAI/Z-Image-Turbo",), r"z-image-turbo(?![a-z])"),
    ),
    "qwen-image": (
        PublishedModel(("Qwen/Qwen-Image-2512",), r"qwen-image-2512(?!\d)"),
        PublishedModel(("Qwen/Qwen-Image",), rf"^qwen-image(?:-{_QUANT_TAG})?$"),
    ),
}


def _names(identifiers: tuple[Optional[str], ...]):
    for identifier in identifiers:
        text = model_identity(identifier).replace("\\", "/").rstrip("/")
        leaf = PurePosixPath(text).name
        for name in (leaf, text) if leaf != text else (text,):
            name = re.sub(r"\.(?:safetensors|gguf|sft|ckpt)$", "", name.lower())
            yield re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def named_base(filename: Optional[str]) -> bool:
    """ "Base" as a word of the file's own name; the folder says nothing."""
    leaf = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return "base" in re.split(r"[^a-z0-9]+", leaf)


def published_model(fam: Any, *identifiers: Optional[str]) -> Optional[PublishedModel]:
    rows = _PUBLISHED.get(getattr(fam, "name", None), ())
    for name in _names(identifiers) if rows else ():
        hits = [row for row in rows if row.name and re.search(row.name, name)]
        if hits:
            return hits[0] if len(hits) == 1 else None
    # someMix_Flux2Klein_v4_Base.safetensors: a fine-tune of the undistilled model.
    file = identifiers[0] if identifiers else None
    if getattr(fam, "name", None) == "flux.2-klein" and named_base(file):
        return rows[0]
    return None


def _model_of_base(fam: Any, base: Optional[str]) -> Optional[PublishedModel]:
    wanted = canonical_base(base).lower()
    for row in _PUBLISHED.get(getattr(fam, "name", None), ()):
        if wanted in (repo.lower() for repo in row.repos):
            return row
    return None


def sibling_companions(
    fam: Any, base: Optional[str], *identifiers: Optional[str]
) -> Optional[PublishedModel]:
    companions = _model_of_base(fam, base)
    own = published_model(fam, *identifiers) if companions is not None else None
    return None if own is companions else own


def apply_file_recipe(
    pipe: Any,
    fam: Any,
    base: Optional[str],
    *identifiers: Optional[str],
    logger: Any = None,
) -> bool:
    if os.environ.get("UNSLOTH_IMAGE_FILE_RECIPE") == "0":
        return False
    own = sibling_companions(fam, base, *identifiers)
    if own is None or (own.is_distilled is None and own.scheduler is None):
        return False
    if own.is_distilled is not None:
        pipe.register_to_config(is_distilled = own.is_distilled)
    if own.scheduler is not None:
        import diffusers
        name, config = own.scheduler
        pipe.scheduler = getattr(diffusers, name).from_config(config)
    if logger is not None:
        logger.info(
            "diffusion.file_recipe: the file is %s, its companions come from %s", own.repos[0], base
        )
    return True
