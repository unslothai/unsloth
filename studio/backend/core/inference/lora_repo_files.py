# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which file of a LoRA repo to take when only the repo is named."""

from __future__ import annotations

import re
from typing import Callable, Iterable, Optional

TASK_KEYFRAMES = "fl2va"
TASK_REFERENCES = "ref2va"
_TASK_LABELS = {
    TASK_KEYFRAMES: "text or start picture",
    TASK_REFERENCES: "reference",
}
_TASK_NAMES = {
    TASK_KEYFRAMES: re.compile(r"(?<![a-z0-9])(?:flf?2va?|ti?2va?|i2va?)(?![a-z0-9])", re.I),
    TASK_REFERENCES: re.compile(r"(?<![a-z0-9])(?:ref2va?|r2va?)(?![a-z0-9])", re.I),
}
_H3_IMAGE = re.compile(r"h3[-_ ]?image(?![a-z])", re.I)

_SHARD = re.compile(r"-\d{5}-of-\d{5}\.safetensors$", re.I)
_MODEL_FOLDER = re.compile(
    r"(?:^|/)(?:(?:transformer|unet|vae|audio_vae|text_encoder|image_encoder|vision_encoder)(?:_[a-z0-9]+)?|"
    r"text_encoders|diffusion_models|checkpoints|clip|clip_vision|connectors|(?:latent_)?upscalers?|"
    r"latent_upscale_models|base_model|custom_nodes|assets)/",
    re.I,
)
_NOT_A_LORA = re.compile(
    r"upscaler|upsampler|clipproj|(?<![a-z0-9])(?:fp8|int8|int4|nvfp4|vae)(?![a-z0-9])", re.I
)

# The same adapter saved for another program, or at a lower rank.
_CONVERTED = re.compile(r"(?<![a-z0-9])(?:comfyui|comfy|native|pruned)(?![a-z0-9])", re.I)
_SMALLER = re.compile(
    r"(?<![a-z0-9])(?:lite_r\d+|resized_(?:avg_|dynamic_)?rank_\d+)(?![a-z0-9])", re.I
)
_DTYPE = re.compile(r"(?<![a-z0-9])(?:bf16|fp16|fp32|f32|f16|diffusers)(?![a-z0-9])", re.I)
_UNNAMED = frozenset({"adapter", "adapter_model", "lora", "lora_model", "pytorch_lora_weights"})
# What a maker calls unfinished; taken only when nothing else fits.
_DRAFT = re.compile(
    r"(?<![a-z0-9])(?:drafts?|tests?|experiments?|experimental|diagnostics?|previews?|wip|ignore)(?![a-z0-9])",
    re.I,
)
_MAX_LISTED = 8
_MAX_HEADERS = 12
_LORA_KEY = re.compile(r"lora[._]|lokr|loha|hada|\.diff(?:_b)?$", re.I)


def _stem(name: str) -> str:
    return name.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def lora_candidates(files: Iterable[str]) -> list[str]:
    return [
        f
        for f in files
        if f.lower().endswith(".safetensors")
        and not _SHARD.search(f)
        and not _MODEL_FOLDER.search(f)
        and not _NOT_A_LORA.search(_stem(f))
    ]


def _tasks(text: str) -> set[str]:
    return {task for task, names in _TASK_NAMES.items() if names.search(text)}


def _fits(repo_id: str, name: str, task: str) -> bool:
    repo = repo_id.rsplit("/", 1)[-1]
    stated = _tasks(name) or _tasks(repo)
    return (not stated or task in stated) and not _H3_IMAGE.search(
        name if _tasks(name) else f"{repo}/{name}"
    )


def made_for_another(repo_id: str, name: str, task: Optional[str]) -> bool:
    return bool(task) and not _fits(repo_id, name, task)


def _one_per_adapter(names: list[str]) -> list[str]:
    """Keep the makers' own file of each adapter saved more than once."""
    best: dict[str, tuple] = {}
    for name in names:
        stem = _stem(name)
        key = re.sub(r"[-_. ]+", "_", _DTYPE.sub("", _SMALLER.sub("", _CONVERTED.sub("", stem))))
        key = name.lower() if stem.lower() in _UNNAMED else key.strip("_").lower()
        rank = (
            bool(_SMALLER.search(stem)),
            bool(_CONVERTED.search(name)),
            name.count("/"),
            "32" in "".join(_DTYPE.findall(stem)),
            name,
        )
        if key not in best or rank < best[key]:
            best[key] = rank
    kept = [rank[-1] for rank in best.values()]
    unnamed = [n for n in kept if _stem(n).lower() in _UNNAMED]
    if len(unnamed) == 1 and all(_CONVERTED.search(n) for n in kept if n not in unnamed):
        return unnamed
    return sorted(kept)


def _listed(names: list[str]) -> str:
    more = len(names) - _MAX_LISTED
    return ", ".join(names[:_MAX_LISTED]) + (f" and {more} more" if more > 0 else "")


def ask_for_a_file(repo_id: str, names: list[str], why: str) -> str:
    return f"'{repo_id}' {why}. Add one of these after a colon: {_listed(names)}"


def choose_in_subfolders(repo_id: str, files: Iterable[str]) -> tuple[Optional[str], str]:
    names = _one_per_adapter([f for f in lora_candidates(files) if "/" in f])
    if len(names) == 1:
        return names[0], ""
    return None, ask_for_a_file(repo_id, names, "holds several LoRA files") if names else ""


def first_by_name(files: Iterable[str]) -> Optional[str]:
    """A repo's file as Studio has always picked it: at the root, the first that says LoRA, else the first."""
    names = sorted(f for f in files if "/" not in f)
    return next((f for f in names if "lora" in f.lower()), names[0] if names else None)


def _first_fitting(names: list[str], files: set[str]) -> str:
    def order(name: str) -> tuple:
        folder = name.rpartition("/")[0]
        # Beside a manifest stands the makers' own file.
        return bool(_DRAFT.search(name)), f"{folder}/manifest.json" not in files, "/" in name, name

    return min(names, key = order)


def _told_by_headers(
    names: list[str], task: str, read: Callable[[str], Optional[tuple[str, list[str]]]]
) -> tuple[list[str], list[str]]:
    """``(files whose header names the task, files that may still fit)``."""
    told, open_ = [], []
    for name in names:
        header = read(name)
        tasks = _tasks(header[0]) if header else set()
        if header and not any(map(_LORA_KEY.search, header[1])):
            continue
        if task in tasks:
            told.append(name)
        if not tasks or task in tasks:
            open_.append(name)
    return told, open_


def choose_for_task(
    repo_id: str,
    files: Iterable[str],
    task: str,
    read: Optional[Callable[[str], Optional[tuple[str, list[str]]]]] = None,
) -> tuple[Optional[str], str]:
    """``(file, "")``, ``(None, why)`` when the user has to choose, or ``(None, "")`` without any LoRA file.

    Saved clips and API calls name only the repo, so a repo that gave a file before never asks.
    ``read`` gives a file's header, ``(metadata text, tensor names)``; asked only when no name decides.
    """
    listed = set(files)
    weights = [f for f in listed if f.lower().endswith(".safetensors")]
    names = lora_candidates(weights) or [
        f for f in weights if "/" not in f and not _SHARD.search(f)
    ]
    if not names:
        return None, ""
    usual = first_by_name(weights)
    usual = usual if usual in names else None
    fitting = [n for n in names if _fits(repo_id, n, task)]
    if usual in fitting:
        return usual, ""
    stated = [n for n in fitting if task in _tasks(n)]
    if stated:
        return _first_fitting(stated, listed), ""
    if usual:
        return usual, ""
    kept = _one_per_adapter(fitting)
    if read and 1 < len(kept) <= _MAX_HEADERS:
        told, kept = _told_by_headers(kept, task, read)
        # One labelled file among silent ones says nothing about those.
        if told and told == kept:
            return _first_fitting(told, listed), ""
    if len(kept) == 1:
        return kept[0], ""
    label = _TASK_LABELS.get(task, task)
    why = (
        f"holds several LoRA files, and none says that it is for the loaded {label} model"
        if kept
        else f"holds no LoRA file for the loaded {label} model, only files made for another one"
    )
    return None, ask_for_a_file(repo_id, kept or _one_per_adapter(names), why)
