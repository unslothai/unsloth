# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Recipe prompts for agents: each one reads what Unsloth Studio has right now and spells out the tool calls for a whole job."""

# No ``from __future__ import annotations``: fastmcp would read the str annotation as non-str.

import asyncio
from typing import Any, Optional

from studio_mcp.tools import models, status

MAX_CHARS = 4000
# What the agent asked for is clipped so the recipe always fits.
MAX_ASK_CHARS = 800
CANDIDATES = 5
# The Audio page a film needs from each audio kind; the catalog also holds detectors and separators.
FILM_PAGES = {"audio": "music", "tts": "speak"}
# GpuDevice reports GiB; sizes and fits_now use decimal GB.
GIB_TO_GB = 1.073741824
FALLBACK = (
    "Unsloth Studio could not be read from here: call studio_status and "
    'list_models(source="catalog") first.'
)


def _gb(value: float) -> str:
    return f"{value:.1f} GB"


def _gpu_line(studio: Any) -> str:
    devices = []
    for device in studio.hardware.devices:
        if device.vram_total_gb is None or device.vram_used_gb is None:
            continue
        free = max(0.0, device.vram_total_gb - device.vram_used_gb) * GIB_TO_GB
        name = f"GPU {device.index}" if device.index is not None else "GPU"
        devices.append(f"{name} {_gb(free)} free of {_gb(device.vram_total_gb * GIB_TO_GB)}")
    if not devices:
        return "Unsloth Studio reports no GPU memory right now; check studio_status before loading."
    return "Unsloth Studio free GPU memory: " + "; ".join(devices) + "."


def _loaded_line(studio: Any) -> str:
    loaded = [model.id for model in studio.chat.loaded]
    loaded += [slot.model for slot in (studio.image, studio.video) if slot.loaded and slot.model]
    if studio.stt.model:
        loaded.append(studio.stt.model)
    if not loaded:
        return "Unsloth Studio has no model loaded."
    return "Unsloth Studio has loaded: " + ", ".join(loaded) + "."


def _catalog_line(
    kind: str,
    rows: Any,
    page: Optional[str] = None,
) -> str:
    fitting = [
        row
        for row in rows.models
        if getattr(row, "fits_now", None) is True
        and (page is None or page in (getattr(row, "audio_workflows", None) or []))
    ]
    fitting.sort(key = lambda row: getattr(row, "size_bytes", None) or 0)
    if not fitting:
        return f"- {kind}: no Unsloth Studio catalog model fits the free GPU memory now; unload a model or try a low_vram row."
    shown = []
    for row in fitting[:CANDIDATES]:
        size = getattr(row, "size_bytes", None)
        shown.append(f"{row.id} ({_gb(size / 1e9)})" if size else row.id)
    label = f"{kind} ({page})" if page else kind
    return f"- {label}: " + ", ".join(shown)


def _local_line(kind: str, rows: Any) -> str:
    # A GGUF row carries its quant or names the format; neither trains.
    trainable = [
        row for row in rows.models if not (getattr(row, "quant", None) or "gguf" in row.id.lower())
    ]
    ids = [row.id + (" (loaded)" if row.loaded else "") for row in trainable[:CANDIDATES]]
    if not ids:
        return f"- {kind}: none that can be trained is downloaded; start_training downloads a Hugging Face id."
    return f"- {kind}: " + ", ".join(ids)


async def _facts(
    kinds: tuple[str, ...],
    local: bool = False,
    pages: Optional[dict[str, str]] = None,
) -> str:
    """The GPU, loaded models and model candidates as text; never raises, so a prompt renders without HTTP."""

    async def read(kind: str) -> Any:
        if local:
            return await models.list_models(kind = kind)
        return await models.list_models(kind = kind, source = "catalog")

    results = await asyncio.gather(
        status.studio_status(), *(read(kind) for kind in kinds), return_exceptions = True
    )
    studio, listings = results[0], results[1:]
    if all(isinstance(result, BaseException) for result in results):
        return FALLBACK
    lines = (
        [FALLBACK]
        if isinstance(studio, BaseException)
        else [_gpu_line(studio), _loaded_line(studio)]
    )
    title = (
        "Downloaded models that can be trained"
        if local
        else "Catalog models that fit now, smallest first"
    )
    lines.append(f"{title} (Unsloth Studio, at most {CANDIDATES} each):")
    for kind, rows in zip(kinds, listings):
        if isinstance(rows, BaseException):
            lines.append(f'- {kind}: unknown; call list_models(kind="{kind}") yourself.')
        else:
            page = (pages or {}).get(kind)
            lines.append(_local_line(kind, rows) if local else _catalog_line(kind, rows, page))
    return "\n".join(lines)


def _clip(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_ASK_CHARS else text[:MAX_ASK_CHARS] + "…"


def _capped(text: str) -> str:
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 1] + "…"


async def make_short_film(idea: str, length_seconds: str = "20") -> str:
    """Plan and render a short film with Unsloth Studio: video shots, then music or a voice-over.

    Args:
        idea: What the film is about.
        length_seconds: The total length to aim for, in seconds.
    """
    facts = await _facts(("video", "audio", "tts"), pages = FILM_PAGES)
    length = length_seconds.strip() or "20"
    return _capped(
        f"Make a short film of about {length} seconds with Unsloth Studio.\n"
        f"Idea: {_clip(idea)}\n\n"
        f"What Unsloth Studio has now:\n{facts}\n\n"
        "Steps:\n"
        "1. Call studio_status to see the GPUs and what Unsloth Studio has loaded.\n"
        '2. Call list_models(source="catalog", kind="video") and pick a row with fits_now true, '
        "or a low_vram row on a small GPU.\n"
        '3. Call load_model(model=<id>, kind="video"); Unsloth Studio downloads it first if needed.\n'
        f"4. Write a shot list: Unsloth Studio video models make clips of a few seconds, so plan several "
        f"short shots that add up to about {length} seconds.\n"
        "5. Call generate_video once per shot with a self-contained prompt, keeping characters, style "
        "and lighting the same in every shot.\n"
        '6. Follow get_job(kind="video", id=<job id>, wait_s=50) until each shot is completed and keep its URL.\n'
        '7. Call unload_model(kind="video") before loading an audio model, so Unsloth Studio has room.\n'
        '8. For music, load a list_models(source="catalog", kind="audio", workflow="music") row and call '
        'generate_audio(workflow="music", mode="song", instrumental=true, duration_s=<length>). '
        'Not every music model makes an instrumental song: if Unsloth Studio refuses mode="song", the '
        'model makes sound effects only, so call mode="sfx" with text describing the sound or pick '
        "another row; if it says the model always sings, set instrumental=false and pass lyrics. "
        'For a voice-over, load a list_models(source="catalog", kind="tts", workflow="speak") row and '
        'call generate_audio(workflow="speak", text=<script>).\n'
        "9. Unload each model when you are done with it, then download the clips and audio from their "
        "Unsloth Studio URLs and stitch them yourself, for example with ffmpeg.\n"
    )


async def build_dataset_and_train(goal: str, base_model: str = "") -> str:
    """Build a training dataset with Unsloth Studio, fine-tune a model on it and export the result.

    Args:
        goal: What the fine-tuned model should do.
        base_model: A Hugging Face model id to start from; leave empty to pick one.
    """
    facts = await _facts(("llm",), local = True)
    base = base_model.strip()
    pick = (
        f'Start from {base}; list_models(model="{base}") returns Unsloth Studio\'s training defaults for it.'
        if base
        else "Pick a small base model: a downloaded one above, or a Hugging Face id such as unsloth/Qwen3-0.6B (never a GGUF)."
    )
    return _capped(
        "Build a dataset and fine-tune a model with Unsloth Studio.\n"
        f"Goal: {_clip(goal)}\n\n"
        f"What Unsloth Studio has now:\n{facts}\n\n"
        "Steps:\n"
        f"1. {pick}\n"
        '2. Find data with datasets(action="list"), or datasets(action="download", repo_id=<Hub id>), and '
        'check it with datasets(action="check_format", name=<dataset>).\n'
        "3. To make data instead, write a Data Recipe, check it with run_recipe(recipe=<recipe>, "
        'mode="validate"), try mode="preview", then run mode="full" and follow '
        'get_job(kind="recipe") until Unsloth Studio has saved the dataset.\n'
        '4. Name the data in the training config: "hf_dataset" for a Hub id, or "local_datasets": [<ref>] '
        'with the ref datasets(action="list") gives an uploaded dataset or a saved recipe.\n'
        "5. Check it with start_training(config=<config>, "
        "validate_only=true), which starts nothing in Unsloth Studio.\n"
        "6. Call start_training(config=<config>) and follow "
        'get_job(kind="training", wait_s=50) until Unsloth Studio reports the run finished.\n'
        "7. Find the run with list_training_runs(include_checkpoints=true).\n"
        '8. Call export_model(checkpoint=<run>, format="gguf", save_directory=<folder>) and follow '
        'get_job(kind="export") until Unsloth Studio has written it.\n'
    )


PROMPTS = (
    (make_short_film, "Make a short film"),
    (build_dataset_and_train, "Build a dataset and train"),
)

# Tools each prompt calls itself to read live facts; the prompt is hidden while any of them is off.
PROMPT_REQUIRES = {
    "make_short_film": frozenset({"studio_status", "list_models"}),
    "build_dataset_and_train": frozenset({"studio_status", "list_models"}),
}
