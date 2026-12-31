# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
from pathlib import PurePosixPath
from typing import Any, NamedTuple, Optional

from .diffusion_families import canonical_base
from .fast_model_names import FULL_LENGTH_STEPS, fast_name_steps
from .family_name_match import _CONTAINER_SEGMENT, _LOCAL_PATH, model_identity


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


def _full_noise_scheduler(pipe: Any, **overrides: Any) -> Any:
    scheduler = getattr(pipe, "scheduler", None)
    config = getattr(scheduler, "config", None) or {}
    # LCM and TCD schedulers have a grid of their own.
    if config.get("timestep_spacing") != "leading" or "original_inference_steps" in config:
        return None
    return type(scheduler).from_config(config, timestep_spacing = "trailing", **overrides)


def apply_few_step_grid(
    pipe: Any,
    fam: Any,
    steps: Optional[int],
    filename: Optional[str] = None,
    logger: Any = None,
) -> bool:
    """Distilled SDXL builds (Lightning, Turbo, Hyper, DMD) start at full noise; SDXL Base's grid starts below it, at 831 for 6 steps."""
    if getattr(fam, "name", None) != "sdxl" or steps is None:
        return False
    leaf = PurePosixPath(str(filename or "").replace("\\", "/")).stem.lower()
    # sdxl_lightning_1step_x0.safetensors predicts the picture instead of the noise.
    clean = steps == 1 and re.search(r"(?<![a-z0-9])x0(?![a-z0-9])", leaf)
    scheduler = _full_noise_scheduler(pipe, **({"prediction_type": "sample"} if clean else {}))
    if scheduler is None:
        return False
    pipe.scheduler = scheduler
    if logger is not None:
        logger.info("diffusion.file_recipe: a %d-step build, noise steps start at 999", steps)
    return True


# Makers of distilled LoRAs ask for guidance 0 to 2.
_FEW_STEP_LORA_GUIDANCE = 2.0


def few_step_lora_scheduler(pipe: Any, fam: Any, steps: int, guidance: Optional[float]) -> Any:
    """The same grid for a distilled SDXL LoRA (sdxl_lightning_4step_lora) at its few steps and low guidance; None keeps the model's own."""
    if (
        getattr(fam, "name", None) != "sdxl"
        or steps >= FULL_LENGTH_STEPS
        or (guidance or 0.0) > _FEW_STEP_LORA_GUIDANCE
    ):
        return None
    for _name, path, weight in getattr(pipe, "_unsloth_loras", ()) or ():
        path = str(path).replace("\\", "/")
        name = path if "models--" in path else PurePosixPath(path).name
        if weight and fast_name_steps("image", (name,), lambda _segment: False) is not None:
            return _full_noise_scheduler(pipe)
    return None


class LoadedModel(NamedTuple):
    """``sure``: the configs outrank a name that states only the family."""

    repo: str
    sure: bool = False


_VERSION_WORDS = frozenset(
    "base dev distilled fast flash full hd lightning raw schnell sft turbo".split()
)


def loaded_model(
    pipe: Any,
    fam: Any,
    name: Optional[str],
    is_distilled: Any = None,
) -> Optional[LoadedModel]:
    """``is_distilled`` from model_index.json. Absent (None) proves nothing: klein base and some distilled copies omit it."""
    base = getattr(fam, "base_repo", None)
    if not base:
        return None
    repo, sure = _described_by_configs(pipe, fam, is_distilled) or (base, False)
    words = _name_words(PurePosixPath(model_identity(name).replace("\\", "/").rstrip("/")).name)
    if fam.name == "flux.2-klein" and "base" in words:
        sure = True
    stated = words & _VERSION_WORDS
    return LoadedModel(repo, sure and stated <= _name_words(repo.rpartition("/")[2]))


def _described_by_configs(pipe: Any, fam: Any, is_distilled: Any) -> Optional[tuple[str, bool]]:
    def read(part: Any, key: str) -> Any:
        try:
            return getattr(part, "config", None).get(key)
        except Exception:  # noqa: BLE001
            return None

    transformer = getattr(pipe, "transformer", None)
    scheduler = getattr(pipe, "scheduler", None)
    kind = type(scheduler).__name__
    static = read(scheduler, "use_dynamic_shifting") is False and not read(
        scheduler, "use_beta_sigmas"
    )
    shift = read(scheduler, "shift")
    if fam.name in ("krea-2", "flux.2-klein"):
        raw, distilled = _PUBLISHED[fam.name]
        flag = is_distilled if isinstance(is_distilled, bool) else read(pipe, "is_distilled")
        if type(pipe).__name__ == "Flux2KleinKVPipeline":
            flag = True
        if isinstance(flag, bool):
            return (distilled if flag else raw).repos[0], is_distilled is False
    elif fam.name == "flux.1":
        # OpenFLUX.1 has schnell's config and dev's steps: a name with flux.1 in it stands.
        guided = read(transformer, "guidance_embeds")
        if isinstance(guided, bool):
            return f"black-forest-labs/FLUX.1-{'dev' if guided else 'schnell'}", False
    elif fam.name == "hunyuanimage-2.1":
        if read(transformer, "guidance_embeds") or read(transformer, "use_meanflow"):
            return "hunyuanvideo-community/HunyuanImage-2.1-Distilled-Diffusers", True
    elif fam.name == "hidream-i1":
        if kind == "FlowMatchLCMScheduler" and shift in (3.0, 6.0):
            return f"HiDream-ai/HiDream-I1-{'Fast' if shift == 3.0 else 'Dev'}", True
    elif fam.name == "z-image":
        if static and shift in (3.0, 6.0):
            return f"Tongyi-MAI/Z-Image{'-Turbo' if shift == 3.0 else ''}", True
    elif fam.name == "chroma":
        if static and shift == 1.0:
            return "lodestones/Chroma1-Flash", False
    elif fam.name == "qwen-image":
        if static and shift == 3.0:
            return "nvidia/Qwen-Image-Flash", False
    elif fam.name == "sdxl":
        turbo = _PUBLISHED["sdxl"][1]
        name, config = turbo.scheduler
        if kind == name and all(read(scheduler, key) == value for key, value in config.items()):
            return turbo.repos[0], True
    return None


# Our repos and the publisher's hold the released weights only.
_RELEASED_OWNERS = frozenset({"unsloth"})
_PACKAGING = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:[au]d[-_])?[it]?q\d+(?:[-_](?:k|xxs|xs|s|m|l|xl|nl|cr|[0-9]))*|"
    r"b?f16|f32|fp(?:4|8|16|32)|int[48]|nvfp4|mxfp4|\d+(?:\.\d+)?bpw|\d{5}-of-\d{5}"
    r")(?![a-z0-9])"
)
_NEUTRAL_WORDS = frozenset(
    # "base" is safe here: transformer_variant_differs_from_base tells a base model from its distilled one.
    "base gguf ggufs diffusion model models transformer unet dit imatrix quant quants quantized sd sdcpp cpp split comfy comfyui".split()
)
# A base with one of these in its name is not the family's plain model: the file must say it too.
_VARIANT_WORDS = frozenset("base flash hd sft turbo".split())


def _name_words(name: str) -> frozenset[str]:
    text = re.sub(r"\.(?:gguf|safetensors)$", "", (name or "").lower())
    return frozenset(re.findall(r"[a-z]+|\d+", _PACKAGING.sub(" ", text)))


def gguf_is_released_model(
    fam: Any, base: Optional[str], gguf_filename: Optional[str], *identifiers: Optional[str]
) -> bool:
    """Prebuilt files and the base repo hold the released weights, so they may stand in for a GGUF of those only.
    Model cards call fine-tunes "quantized" too: any word in a name that the release does not have counts as one."""
    base = canonical_base(base)
    if not gguf_filename or not base:
        return False
    owner, _, leaf = base.lower().rpartition("/")
    base_words = _name_words(leaf)
    spellings = [
        words - _NEUTRAL_WORDS
        for words in (base_words, *map(_name_words, (fam.name, *getattr(fam, "aliases", ()))))
    ]
    known = _NEUTRAL_WORDS.union(*spellings)

    def named(words: frozenset[str]) -> bool:
        return any(spelling and spelling <= words for spelling in spellings)

    released = False
    names = [gguf_filename.replace("\\", "/")]
    for identifier in identifiers:
        if not identifier or canonical_base(identifier) == base:
            continue
        text = model_identity(identifier)
        if _LOCAL_PATH.match(identifier) and "models--" not in identifier.lower():
            # The user's own folder names say nothing unless they name the model.
            folder = PurePosixPath(text).name
            if named(_name_words(folder)):
                names.append(folder)
            continue
        own, _, repo = text.partition("/")
        released = released or own.lower() in (_RELEASED_OWNERS | {owner})
        names.append(repo or own)
    words = [
        _name_words(part)
        for name in names
        for part in name.split("/")
        if part and not _CONTAINER_SEGMENT.match(part)
    ]
    if not (base_words & _VARIANT_WORDS) <= frozenset().union(*words):
        return False
    return released or (all(w <= known for w in words) and any(named(w) for w in words))
