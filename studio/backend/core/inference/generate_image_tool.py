# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat tool: one image on the loaded image model; loads/unloads models only via the opt-in chat_media_swap"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from .diffusion_conditioning import MAX_REQUEST_SIDE, default_txt2img_size, edit_start_side
from .media_chat_tools import CANNOT_EDIT

logger = logging.getLogger(__name__)

GENERATE_IMAGE_TOOL_NAME = "generate_image"
EDIT_PICTURE_TOOL_NAME = "edit_picture"

ERR_NO_PROMPT = "Error: generate_image needs a prompt."
ERR_NOT_LOADED = "Error: no image model is loaded in Unsloth Studio. Load one on the Images page, then try again."
ERR_EDIT_ONLY = (
    "Error: the image model loaded in Unsloth Studio only edits images. "
    "Load a text-to-image model on the Images page."
)
ERR_BUSY = "Error: another image is generating in Unsloth Studio. Try again when it finishes."
ERR_STOPPED = "Error: image generation was stopped."
ERR_TIMEOUT = "Error: image generation took too long and was stopped."
ERR_OTHER_ACCOUNT = (
    "Error: another account is generating on the image model. Try again when it finishes."
)
_MAX_CONNECTED_PER_REPLY = 10
_CONNECTED_ORDER_LOCK = threading.Lock()
# Not an "Error: ..." text: the loop would tell the model to try another way.
ENOUGH_ORDERED = (
    "Paused: this reply already ordered {ordered} pictures from {model}. {made} arrived so far. "
    "Do not order another one in this reply. Tell the user how many arrived, that you stopped to limit "
    "possible charges, and that they can ask for up to {ordered} more in their next message."
)
STILL_DRAWING = (
    "The provider is still drawing this picture and charges for it either way. It is saved to the Images "
    "gallery when it arrives. Do not order it again; tell the user where to find it."
)
STOPPED_ORDERED = "Stopped. The picture was already ordered, so it is still saved to the Images gallery when it arrives."
STOPPED_ORDERED_TEMPORARY = (
    "Stopped. The picture was already ordered. This chat is temporary, so the Images gallery lists it only after "
    "the chat is saved."
)
STILL_DRAWING_TEMPORARY = (
    "The provider is still drawing this picture and charges for it either way. This chat is temporary, so the "
    "Images gallery lists the picture only after the chat is saved. Do not order it again; tell the user so."
)
ERR_NO_LOOP = "Error: Unsloth Studio could not reach its server loop to run this tool. Try again."

_DESCRIPTION = (
    "Generate one image with the image model loaded in Unsloth Studio. Write the full prompt "
    "yourself from the user's request: subject, setting, style, lighting and composition. Steps "
    "and guidance follow the loaded model's own defaults; the size defaults to {width}x{height}."
)
# Kept while the opt-in swap is off, so the tool prompt every other chat sees is unchanged.
_NO_SWAP_NOTE = " It never loads or unloads a model."
# Create image names a generator: offered, never forced.
_CREATE_IMAGE_NOTE = (
    " The user turned on Create image: call this whenever their message asks for, describes"
    " or changes an image, and answer anything else in text."
)


_CREATE_IMAGE_NOTE_BESIDE_EDIT = (
    " The user turned on Create image: call this whenever their message asks for or describes a new image,"
    " edit_picture when they want a picture changed, and answer anything else in text."
)


class _CannotEdit(ValueError):
    pass


def _create_image_note() -> str:
    return _CREATE_IMAGE_NOTE_BESIDE_EDIT if _newest_picture() else _CREATE_IMAGE_NOTE


MADE_PICTURE = re.compile(
    r"(?:Generated|Changed the picture into) a \d+x\d+ image[^\n]* saved it as ([\w.-]+\.png)\."
)


def _newest_picture() -> Optional[str]:
    from core.inference.chat_media_swap import (
        attached_pictures,
        last_made_picture,
        made_in_this_reply,
    )

    if made := made_in_this_reply.get():
        return made[-1]
    count = len(attached_pictures.get())
    return last_made_picture.get() or (f"attached-{count}" if count else None)


def _edit_image_property() -> dict:
    return {
        "type": "string",
        "description": "To change a picture already in this chat, its file name as reported when it was made; the "
        "prompt then says what to change. Omit it for a new picture.",
    }


def edit_picture_schema() -> Optional[dict]:
    """Offered to every model, which refuses if it cannot edit; ``picture`` is required, or the photo goes unnamed."""
    if _newest_picture() is None:
        return None
    return {
        "type": "function",
        "function": {
            "name": EDIT_PICTURE_TOOL_NAME,
            "description": "Change a picture of this chat, such as a photo the user attached: same subject, same "
            "framing. Use this whenever the user asks to change, restyle or fix the picture.",
            "parameters": {
                "type": "object",
                "properties": {
                    "picture": {
                        "type": "string",
                        "description": "Which picture to change: newest is the last one in this chat; attached-1 is "
                        "the user's own original photo, before any change (attached-2 the second one, and so on). "
                        "An older picture made in this chat goes by its file name.",
                    },
                    "prompt": {"type": "string", "description": "Only what to change."},
                },
                "required": ["picture", "prompt"],
            },
        },
    }


_CONNECTED_MAX_SIDE = 2048

# Even a no-limit chat gets a ceiling, so a stuck render cannot hold the turn forever.
_MAX_WAIT_S = 900.0
_STOP_WAIT_S = 30.0
_POLL_S = 0.25
_PROMPT_ECHO_CHARS = 300
_MIN_SIDE = 256
# DiffusionGenerateRequest's own ceiling.
_TRANSPORT_MAX_SIDE = MAX_REQUEST_SIDE


def _size_limits(status: dict) -> tuple[int, int, int, int]:
    """(multiple, min side, max side, max pixels) of the loaded family, as the route enforces them."""
    cond = status.get("conditioning") or {}
    multiple = max(1, int(cond.get("dimension_multiple") or 16))
    max_side = min(_TRANSPORT_MAX_SIDE, int(cond.get("max_output_side") or 2048))
    max_side = max_side // multiple * multiple
    max_pixels = int(cond.get("max_output_pixels") or 2048 * 2048)
    min_side = -(-_MIN_SIDE // multiple) * multiple
    return multiple, min_side, max_side, max_pixels


# Keep _MAX_REQUEST_LORAS equal to LoraSpec's per-request ceiling.
_MAX_REQUEST_LORAS = 8
_MAX_LISTED_LORAS = 24
_LORA_TRIGGER_CHARS = 80
_LORA_MAX_WEIGHT = 2.0
# Must mirror diffusion._apply_loras's load-time bake (skipped on a TP load, status ``tp_lora``).
_BAKING_SCHEMES = frozenset({"int8", "fp8", "nvfp4", "mxfp8"})
_MERGES_LORAS_AT_LOAD = frozenset({"minimax-h3-image"})


@dataclass(frozen = True)
class _ChatLora:
    id: str
    name: str
    weight_default: float
    trigger: str = ""


def _hub_lora_cached(entry) -> bool:
    return _hub_lora_path(entry) is not None


def _hub_lora_path(entry) -> Optional[str]:
    try:
        from huggingface_hub import try_to_load_from_cache

        from utils.hf_cache_settings import get_hf_cache_paths

        # Read per call: Settings can move the hub cache after import.
        cache_dir = str(get_hf_cache_paths().hub_cache)
        path = try_to_load_from_cache(entry.repo_id, entry.weight_name, cache_dir = cache_dir)
        return path if isinstance(path, str) else None
    except Exception:  # noqa: BLE001
        return None


def _tp_refusal(entry) -> Optional[str]:
    from core.inference.diffusion_tp2 import adapter_file_refusal
    path = entry.local_path if entry.source == "local" else _hub_lora_path(entry)
    return adapter_file_refusal(path) if path else "it is not downloaded"


def _trigger_of(entry) -> str:
    if not entry.local_path:
        return ""
    from pathlib import Path

    from core.inference import diffusion_lora

    data = diffusion_lora._sidecar_data(Path(entry.local_path)) or {}
    trigger = data.get("trigger_prompt")
    if not isinstance(trigger, str):
        return ""
    return " ".join(trigger.split())[:_LORA_TRIGGER_CHARS]


def _load_specs(status: dict, key: str) -> list[tuple[str, float]]:
    out = []
    for spec in status.get(key) or ():
        try:
            lora_id, weight = str(spec["id"]).strip(), float(spec.get("weight", 1.0))
        except Exception:  # noqa: BLE001
            continue
        if lora_id:
            out.append((lora_id, weight))
    return out


def chat_loras(status: Optional[dict]) -> list[_ChatLora]:
    if not status or not status.get("loaded") or status.get("supports_lora") is not True:
        return []
    family = str(status.get("family") or "").strip().lower()
    if not family or family in _MERGES_LORAS_AT_LOAD:
        return []
    from core.inference import diffusion_lora

    try:
        entries = diffusion_lora.list_loras(family = family)
    except Exception as exc:  # noqa: BLE001
        logger.debug("generate_image: LoRA discovery failed: %s", exc)
        entries = []
    baked = _load_specs(status, "baked_lora_specs")
    quant = str(status.get("transformer_quant") or "").strip().lower()
    tp = status.get("tp_lora") is True
    if baked or (quant in _BAKING_SCHEMES and not tp):
        known = {entry.id: entry for entry in entries}
        offered: dict[str, float] = {}
        for i, w in (*_load_specs(status, "load_lora_specs"), *baked) if baked else ():
            # It may be another account's private file.
            if i in known or (i != diffusion_lora.HIDDEN_LORA and diffusion_lora.may_use(i)):
                offered.setdefault(i, w)
        return [
            _ChatLora(i, known[i].display_name, w or 1.0, _trigger_of(known[i]))
            if i in known
            else _ChatLora(i, i, w or 1.0)
            for i, w in offered.items()
        ]
    offers = _installed_offers(entries, engine = status.get("engine"), tp = tp)
    for lora_id, weight in _load_specs(status, "load_lora_specs"):
        if lora_id in offers or not diffusion_lora.may_use(lora_id):
            continue
        offers.setdefault(lora_id, _ChatLora(lora_id, lora_id, weight or 1.0))
    return list(offers.values())


def _installed_offers(
    entries,
    *,
    engine: Optional[str],
    tp: bool = False,
) -> dict[str, _ChatLora]:
    from hub.services.models import account_access

    managed = account_access.managed_account()
    offers: dict[str, _ChatLora] = {}
    for entry in entries:
        # Pairs are video-only; step-distill needs the Images page's steps and guidance.
        if entry.weight_name_2 or entry.recommended_steps is not None:
            continue
        # diffusers and MLX refuse GGUF adapters; only sd.cpp takes them.
        if entry.fmt != "safetensors" and engine != "sd_cpp":
            continue
        if entry.source != "local" and (managed or not _hub_lora_cached(entry)):
            continue
        if tp and _tp_refusal(entry):
            continue
        offers[entry.id] = _ChatLora(
            entry.id, entry.display_name, float(entry.weight_default or 1.0), _trigger_of(entry)
        )
    return offers


_LORA_LOADS: dict[tuple, tuple[float, Optional[int]]] = {}
_LORA_LOADS_TTL_S = 300.0


def _lora_load_missing(pick, fam, offer: _ChatLora, dense: bool) -> Optional[int]:
    from core.inference import chat_media_swap, media_locality
    from core.inference.media_model_index import _hf_cache_epoch

    key = (
        pick,
        dense,
        chat_media_swap.request_image_build.get(),
        media_locality.planned_gpu_ordinal(),
        _hf_cache_epoch(),
    )
    known = _LORA_LOADS.get(key)
    if known is not None and time.monotonic() - known[0] < _LORA_LOADS_TTL_S:
        return known[1]
    loras = [{"id": offer.id, "weight": offer.weight_default}]
    missing, _build = chat_media_swap.build_on_disk(pick, loras)
    if missing is None and media_locality.offline_seed_cached(pick, fam, loras):
        missing = 0
    if missing is None:
        return None
    for old in [k for k in _LORA_LOADS if k[-1] != key[-1]]:
        _LORA_LOADS.pop(old, None)
    _LORA_LOADS[key] = (time.monotonic(), missing)
    return missing


def _loadable_offers(pick, fam, offers: list[_ChatLora]) -> tuple[list[_ChatLora], dict[str, str]]:
    from core.inference.chat_media_swap import lora_needs_download
    from core.inference.diffusion_denoiser_prequant import hosted_int8_takes_lora_files

    usable, waiting = [], {}
    part = getattr(fam, "denoiser_attr", None) or "transformer"
    for offer in offers:
        dense = not hosted_int8_takes_lora_files(
            fam, [(offer.id, offer.weight_default)], local_files_only = True
        )
        missing = _lora_load_missing(pick, fam, offer, dense)
        if missing == 0:
            usable.append(offer)
        else:
            waiting[offer.id] = lora_needs_download(pick.model_id, missing, part)
    return usable, waiting


def swap_loras(name: Optional[str]) -> list[_ChatLora]:
    return _swap_loras(name)[0]


def _swap_loras(name: Optional[str]) -> tuple[list[_ChatLora], dict]:
    if not name:
        return [], {}
    from core.inference import diffusion_lora
    from core.inference.chat_media_swap import resolve_swap_pick
    from core.inference.diffusion import resolve_model_kind
    from core.inference.media_locality import (
        denoiser_missing,
        detected_image_family,
        normalized_pick,
        predicted_engine,
    )

    try:
        entries = [
            e for e in diffusion_lora.list_loras() if e.source == "local" or _hub_lora_cached(e)
        ]
        if not entries or (pick := resolve_swap_pick(name)) is None:
            return [], {}
        pick = normalized_pick(pick)
        fam = detected_image_family(pick)
        if fam is None or fam.name in _MERGES_LORAS_AT_LOAD:
            return [], {}
        engine = predicted_engine(pick, fam, with_loras = True)
        about = {"family": fam.name}
        if reason := diffusion_lora.lora_unavailable_reason(
            engine = engine,
            family = fam.name,
            model_kind = resolve_model_kind(pick.gguf_filename, pick.model_kind),
            transformer_quant = None,
        ):
            return [], {**about, "lora_unavailable_reason": reason}
        fitting = [
            e for e in entries if not e.families or fam.name in {f.lower() for f in e.families}
        ]
        offers = list(_installed_offers(fitting, engine = engine).values())
        if offers and denoiser_missing(pick):
            offers, about["loras_waiting"] = _loadable_offers(pick, fam, offers)
        return offers, about
    except Exception as exc:  # noqa: BLE001
        logger.debug("generate_image: LoRA discovery for %s failed: %s", name, exc)
        return [], {}


def _fmt_weight(weight: float) -> str:
    return f"{weight:g}"


def _listed(offers: list[_ChatLora]) -> str:
    listed = []
    for offer in offers[:_MAX_LISTED_LORAS]:
        text = offer.id if offer.name == offer.id else f"{offer.id} ({offer.name})"
        text += f", default weight {_fmt_weight(offer.weight_default)}"
        if offer.trigger:
            text += f', trigger "{offer.trigger}" (put it in the prompt)'
        listed.append(text)
    return "Available: " + "; ".join(listed) + "."


def mcp_loras_note(offers: list[_ChatLora]) -> str:
    return " Installed LoRA adapters for its loras argument. " + _listed(offers) if offers else ""


def _loras_property(offers: list[_ChatLora]) -> dict:
    description = (
        "Optional LoRA adapters installed in Unsloth Studio for the loaded image model. Use them only when the "
        "user asks for one or its style clearly fits the request. The list replaces the adapters the model was "
        "loaded with for this image; omit it to keep those. Weight 0 to 2; 0 turns an adapter off. "
        + _listed(offers)
    )
    return {
        "type": "array",
        "maxItems": _MAX_REQUEST_LORAS,
        "description": description,
        "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "enum": [offer.id for offer in offers]},
                "weight": {"type": "number", "minimum": 0, "maximum": _LORA_MAX_WEIGHT},
            },
            "required": ["id"],
        },
    }


def _lora_selection(
    raw: Any,
    status: dict,
    available: Optional[list[_ChatLora]] = None,
) -> Optional[list[dict]]:
    if raw in (None, "", []):
        # Models often send [] for "omitted": keep the load's adapters, don't drop them.
        return None
    if not isinstance(raw, list):
        raise ValueError("loras must be a list of {id, weight} objects.")
    if len(raw) > _MAX_REQUEST_LORAS:
        raise ValueError(f"loras takes at most {_MAX_REQUEST_LORAS} adapters.")
    offers = {o.id: o for o in (chat_loras(status) if available is None else available)}
    if not offers:
        reason = str(status.get("lora_unavailable_reason") or "").strip()
        if status.get("supports_lora") is not True and reason:
            raise ValueError(f"the loaded image model cannot apply LoRAs here: {reason}")
        for item in raw:
            lora_id = item.get("id") if isinstance(item, dict) else item
            if isinstance(lora_id, str) and lora_id.strip():
                entry = _catalog_entry(lora_id.strip())
                why = _tp_unfit(lora_id.strip(), entry, status)
                if why:
                    raise ValueError(f"{why}. Omit loras.")
                if why := _installed_but_unusable(lora_id.strip(), entry, status):
                    raise ValueError(why)
        raise ValueError(
            "no LoRA is available to the chat for the loaded image model. Omit loras, or install and "
            "pick adapters on the Images page."
        )
    selection: list[dict] = []
    for item in raw:
        lora_id, weight = item, None
        if isinstance(item, dict):
            lora_id, weight = item.get("id"), item.get("weight")
        lora_id = str(lora_id).strip() if isinstance(lora_id, str) else ""
        if not lora_id:
            raise ValueError("each loras entry needs an id.")
        offer = offers.get(lora_id)
        if offer is None:
            raise ValueError(_unknown_lora(lora_id, offers, status))
        if any(spec["id"] == lora_id for spec in selection):
            raise ValueError(f"LoRA '{lora_id}' is listed more than once.")
        if weight is None:
            weight = offer.weight_default
        elif isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight != weight:
            raise ValueError(f"LoRA '{lora_id}' weight must be a number from 0 to 2.")
        selection.append({"id": lora_id, "weight": min(_LORA_MAX_WEIGHT, max(0.0, float(weight)))})
    return selection


def _catalog_entry(lora_id: str):
    try:
        from core.inference import diffusion_lora
        return next((e for e in diffusion_lora.list_loras() if e.id == lora_id), None)
    except Exception:  # noqa: BLE001
        return None


def _tp_unfit(lora_id: str, entry, status: dict) -> Optional[str]:
    family = str(status.get("family") or "").strip().lower()
    if entry is None or status.get("tp_lora") is not True:
        return None
    if entry.families and family not in entry.families:
        return None
    why = _tp_refusal(entry)
    return (
        f"LoRA '{lora_id}' cannot run on this two-card tensor-parallel load: {why}" if why else None
    )


def _installed_but_unusable(lora_id: str, entry, status: dict) -> Optional[str]:
    if waiting := (status.get("loras_waiting") or {}).get(lora_id):
        return waiting
    family = str(status.get("family") or "").strip().lower()
    if entry is None or not family or (entry.source != "local" and not _hub_lora_cached(entry)):
        return None
    if entry.families and family not in {f.lower() for f in entry.families}:
        return (
            f"LoRA '{lora_id}' is built for {', '.join(entry.families)}, not {family}. Omit loras."
        )
    quant = str(status.get("transformer_quant") or "").strip().lower()
    if status.get("supports_lora") is True and quant in _BAKING_SCHEMES:
        return (
            f"LoRA '{lora_id}' is installed, but the loaded {quant.upper()} model takes a LoRA only while it "
            "loads. Load the model with it on the Images page, or omit loras."
        )
    return None


def _unknown_lora(lora_id: str, offers: dict, status: dict) -> str:
    available = ", ".join(list(offers)[:_MAX_LISTED_LORAS])
    family = str(status.get("family") or "").strip()
    entry = _catalog_entry(lora_id)
    why = _tp_unfit(lora_id, entry, status)
    if why:
        return f"{why}. Available: {available}."
    if entry is not None and entry.families and family and family not in entry.families:
        return (
            f"LoRA '{lora_id}' is built for {', '.join(entry.families)}, not the loaded {family} "
            f"model. Available: {available}."
        )
    if why := _installed_but_unusable(lora_id, entry, status):
        return f"{why} Available: {available}."
    return f"unknown LoRA '{lora_id}'. Available: {available}."


def _default_size(status: dict) -> tuple[int, int]:
    return default_txt2img_size(status) or (1024, 1024)


def generate_image_schema(status: dict, offers: Optional[list[_ChatLora]] = None) -> dict:
    multiple, min_side, max_side, max_pixels = _size_limits(status)
    default_w, default_h = _default_size(status)
    bounds = f"{min_side} to {max_side}, a multiple of {multiple}"
    if max_pixels < max_side * max_side:
        bounds += f", at most {max_pixels:,} pixels in total"
    properties: dict[str, Any] = {
        "prompt": {"type": "string", "description": "The full image prompt."},
        "width": {
            "type": "integer",
            "description": f"Width in pixels, {bounds}. Default {default_w}.",
        },
        "height": {
            "type": "integer",
            "description": f"Height in pixels, {bounds}. Default {default_h}.",
        },
        "seed": {
            "type": "integer",
            "description": "Seed for a repeatable image. Random when omitted.",
        },
    }
    if status.get("supports_negative_prompt"):
        properties["negative_prompt"] = {
            "type": "string",
            "description": "What the image should not show. Omitted: the model's own text, if it has one. Empty: none.",
        }
    if offers is None:
        offers = chat_loras(status)
    if offers:
        properties["loras"] = _loras_property(offers)
    edits = edit_workflow(status.get("workflows")) is not None
    if edits and not _newest_picture():
        properties["edit_image"] = _edit_image_property()
    from core.inference.chat_media_swap import request_image_model, swap_enabled

    description = _DESCRIPTION.format(width = default_w, height = default_h)
    if not swap_enabled():
        description += _NO_SWAP_NOTE
    if request_image_model.get():
        description += _create_image_note()
    hint = status.get("prompt_hint")
    if hint:
        description += " " + str(hint)
    return {
        "type": "function",
        "function": {
            "name": GENERATE_IMAGE_TOOL_NAME,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": ["prompt"]},
        },
    }


def connected_image_schema(model: str, edits: bool = True) -> dict:
    side = {"type": "integer", "minimum": _MIN_SIDE, "maximum": _CONNECTED_MAX_SIDE}
    return {
        "type": "function",
        "function": {
            "name": GENERATE_IMAGE_TOOL_NAME,
            "description": (
                f"Generate one image with {model}, which the user connected. Write the full prompt yourself from "
                "the user's request: subject, setting, style, lighting and composition."
                + _create_image_note()
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "The full image prompt."},
                    "width": {**side, "description": "Width in pixels. Default 1024."},
                    "height": {**side, "description": "Height in pixels. Default 1024."},
                    **(
                        {"edit_image": _edit_image_property()}
                        if edits and not _newest_picture()
                        else {}
                    ),
                },
                "required": ["prompt"],
            },
        },
    }


_EDIT_SOURCE_MAX_SIDE = 4096
_EDIT_SOURCE_MAX_PIXELS = 120_000_000


def _within_max_side(source: str) -> str:
    import base64
    import io

    from PIL import Image

    from .image_orientation import exif_upright

    try:
        with Image.open(io.BytesIO(base64.b64decode(source.rpartition(",")[2]))) as image:
            width, height = image.size
            if max(width, height) <= _EDIT_SOURCE_MAX_SIDE:
                return source
            if width * height > _EDIT_SOURCE_MAX_PIXELS:
                raise ValueError(f"a picture of {width}x{height} pixels is too large to edit.")
            side = (_EDIT_SOURCE_MAX_SIDE, _EDIT_SOURCE_MAX_SIDE)
            image.draft("RGB", side)
            kind, profile = image.format, image.info.get("icc_profile")
            image = exif_upright(image)
            image.thumbnail(side, Image.LANCZOS)
            out = io.BytesIO()
            if kind == "JPEG":
                image.save(out, format = "JPEG", quality = 95, icc_profile = profile)
            else:
                image.save(out, format = "PNG", compress_level = 1)
    except OSError:
        # The run itself says that it cannot read the picture.
        return source
    return base64.b64encode(out.getvalue()).decode("ascii")


def _edit_fields(arguments: dict, workdir: str) -> dict[str, Any]:
    name = arguments.get("edit_image")
    if not isinstance(name, str) or not name.strip():
        return {}
    import base64

    from core.inference.chat_media_swap import attached_pictures
    from core.library import gallery_id_of_chat_copy

    pictures = attached_pictures.get()
    if match := re.fullmatch(r"attached-(\d{1,3})", name.strip().lower()):
        at = int(match[1]) - 1
        if not 0 <= at < len(pictures):
            raise ValueError(f"there is no picture named '{name.strip()}' in this chat.")
        if len(pictures[at]) > _MAX_EDIT_SOURCE_BYTES * 4 // 3:
            raise ValueError(f"'{name.strip()}' is too large to edit.")
        return {"workflow": "edit", "init_image": _within_max_side(pictures[at])}
    leaf = os.path.basename(name.strip().replace("\\", "/"))
    source = os.path.join(workdir, leaf)
    if not leaf or leaf.startswith(".") or os.path.islink(source) or not os.path.isfile(source):
        raise ValueError(f"there is no picture named '{leaf}' in this chat.")
    if os.path.getsize(source) > _MAX_EDIT_SOURCE_BYTES:
        raise ValueError(f"'{leaf}' is too large to edit.")
    with open(source, "rb") as handle:
        data = handle.read()
    fields = {"workflow": "edit", "init_image": base64.b64encode(data).decode("ascii")}
    if image_id := gallery_id_of_chat_copy(source):
        fields["source_image_id"] = image_id
    return fields


_MAX_EDIT_SOURCE_BYTES = 20 * 1024 * 1024


def edit_workflow(workflows) -> Optional[str]:
    return next((kind for kind in ("edit", "reference") if kind in (workflows or ())), None)


def _shape_of(source: str, status: dict) -> dict[str, int]:
    import base64
    import io

    from PIL import Image

    from .image_orientation import exif_upright

    try:
        with Image.open(io.BytesIO(base64.b64decode(source.rpartition(",")[2]))) as image:
            width, height = exif_upright(image).size
    except (OSError, ValueError):
        return {}
    pixels = (width * height) ** 0.5
    largest = edit_start_side(status.get("family"), status.get("device"))
    scale = min(largest, max(512, pixels)) / pixels
    width, height = _snap_size({"width": width * scale, "height": height * scale}, status)
    return {"width": width, "height": height}


def offers_txt2img(status: dict) -> bool:
    """False for an edit-only model, the same rule /v1/images/generations refuses on."""
    workflows = status.get("workflows")
    return not workflows or "txt2img" in workflows


def _snap_size(arguments: dict, status: dict) -> tuple[int, int]:
    """Width and height on the loaded family's grid and inside its bounds (the route refuses, never snaps)."""
    multiple, min_side, max_side, max_pixels = _size_limits(status)

    def snap(value: Any) -> int:
        return min(max_side, max(min_side, int(round(int(value) / multiple)) * multiple))

    default_w, default_h = _default_size(status)
    # Some models write 0 for what they leave out.
    w, h = snap(arguments.get("width") or default_w), snap(arguments.get("height") or default_h)
    while w * h > max_pixels and max(w, h) > min_side:
        if w >= h:
            w -= multiple
        else:
            h -= multiple
    return w, h


def _build_request(
    arguments: dict,
    prompt: str,
    status: dict,
    workdir: str = "",
):
    from models.inference import DiffusionGenerateRequest

    # Omitted steps and guidance stay unset so the core uses the loaded model's own defaults.
    fields: dict[str, Any] = {"prompt": prompt}
    # A model is already writing the prompt in this context, so disable prompt enhancement.
    fields["enhance_prompt"] = False
    if arguments.get("width") or arguments.get("height"):
        fields["width"], fields["height"] = _snap_size(arguments, status)
    if arguments.get("seed") not in (None, ""):
        fields["seed"] = arguments["seed"]
    negative = arguments.get("negative_prompt")
    if status.get("supports_negative_prompt") and isinstance(negative, str):
        fields["negative_prompt"] = negative.strip()
    loras = _lora_selection(arguments.get("loras"), status)
    if loras is not None:
        fields["loras"] = loras
    edit = _edit_fields(arguments, workdir)
    if edit:
        kind = edit_workflow(status.get("workflows"))
        if kind is None:
            raise _CannotEdit
        edit["workflow"] = kind
        if kind == "reference" and "width" not in fields:
            fields.update(_shape_of(edit["init_image"], status))
    fields.update(edit)
    return DiffusionGenerateRequest(**fields)


async def _generate(
    request,
    ticket,
    *,
    swap_holds_admission = False,
    pinned_resident = None,
):
    from core.inference import media_keepwarm
    from core.inference.diffusion_families import pin_checkpoint
    from core.inference.diffusion_lora import cache_only_loras
    from core.inference.generation_ticket import generation_ticket
    from core.inference.gpu_arbiter import DIFFUSION
    from routes.inference import _generate_diffusion_image_core, _note_image_account

    _note_image_account()
    # The HTTP route is counted by the keep-warm middleware; this path never goes through it.
    if not swap_holds_admission:
        await media_keepwarm.begin_request(DIFFUSION)
    try:
        with generation_ticket(ticket), cache_only_loras():
            if pinned_resident is None:
                return await _generate_diffusion_image_core(request)
            identity, filename = pinned_resident
            with pin_checkpoint(filename):
                return await _generate_diffusion_image_core(request, pinned_load = identity)
    finally:
        if not swap_holds_admission:
            media_keepwarm.end_request(DIFFUSION)


def _stop(future, ticket) -> None:
    """Never use the account-wide cancel: it could stop another chat's or the Images page's render."""
    ticket.stop()
    concurrent.futures.wait([future], timeout = _STOP_WAIT_S)
    future.cancel()


def _http_error(exc) -> str:
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG, DIFFUSION_NOT_LOADED_MSG

    detail = exc.detail
    if isinstance(detail, dict):
        if detail.get("error") == "gpu_busy":
            return ERR_OTHER_ACCOUNT
        error = detail.get("error")
        text = detail.get("message") or (error.get("message") if isinstance(error, dict) else error)
    else:
        text = detail
    text = str(text or "image generation failed.")
    if text == DIFFUSION_CANCELLED_MSG:
        return ERR_STOPPED
    if text == DIFFUSION_NOT_LOADED_MSG:
        return ERR_NOT_LOADED
    return "Error: " + text


def _save_to_workdir(image, workdir: str, account) -> dict:
    from core.inference import image_gallery
    from core.library import chat_copy_name
    from utils.account_context import run_as

    source = run_as(account, image_gallery.image_path, image.id)
    if source is None:
        raise RuntimeError("the generated image is missing from the gallery.")
    name = chat_copy_name("image", image.id)
    os.makedirs(workdir, exist_ok = True)
    target = os.path.join(workdir, name)
    shutil.copyfile(source, target)
    return {"name": name, "size": os.path.getsize(target), "gallery_image_id": image.id}


def _names_resident(selected: str, status: dict) -> bool:
    """Chat names a loaded loose file ``<repo>:<file>``, which the model index never resolves."""
    from core.inference.media_model_index import same_identity

    # only the leading side: trailing whitespace may belong to the filename
    selected = selected.lstrip()
    repo = str(status.get("repo_id") or "")
    if same_identity(selected, repo):
        return True
    filename = str(status.get("gguf_filename") or "")
    for name in (repo, status.get("display_repo_id")):
        # not stripped either: "/models " and "/models" are different folders
        name = str(name or "")
        if not name.strip():
            continue
        if not filename:
            if same_identity(selected, name):
                return True
            continue
        # filename keeps filesystem case: a repo id comparison would fold it
        cut = len(name)
        if (
            selected[cut : cut + 1] == ":"
            and same_identity(selected[:cut], name)
            and os.path.normcase(selected[cut + 1 :]) == os.path.normcase(filename)
        ):
            return True
    return False


def _gallery_refusal() -> Optional[str]:
    """Asked before a swap, which stops the chat model."""
    import asyncio

    from fastapi import HTTPException

    from routes.gallery_write import require_gallery_available

    try:
        asyncio.run(require_gallery_available("images"))
    except HTTPException as exc:
        return _http_error(exc)
    return None


def _run(arguments: dict, workdir: str, cancel_event, timeout: Optional[float]) -> str:
    import asyncio

    from core.inference.generation_ticket import GenerationTicket
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_chat_tools import (
        edits_after_swap,
        media_chat_status,
        server_loop,
    )
    from core.inference.media_keepwarm import engine_if_imported
    from utils.account_context import arun_as, current_account

    prompt = str(arguments.get("prompt") or "").strip()
    if not prompt:
        return ERR_NO_PROMPT
    account = current_account()
    loop = server_loop()
    if loop is None:
        return ERR_NO_LOOP
    if cancel_event is not None and cancel_event.is_set():
        return ERR_STOPPED
    from core.inference import chat_media_swap
    from core.inference.hosted_images import parse_generator

    request_image_model = chat_media_swap.request_image_model
    if connected := parse_generator(request_image_model.get()):
        return _run_connected(
            connected, arguments, prompt, workdir, cancel_event, timeout, account, loop
        )
    batch = chat_media_swap.picture_batch.get()
    # The image model of a swap under way looks loaded, but the swap holds its gate.
    away = batch is not None and batch.chat_is_away()
    status = None if away else media_chat_status("text-to-image")
    if status is None:
        if not chat_media_swap.swap_enabled():
            return ERR_NOT_LOADED
        if arguments.get("edit_image") and not edits_after_swap():
            return CANNOT_EDIT
        if refusal := _gallery_refusal():
            return refusal
        return _run_with_swap(arguments, prompt, workdir, cancel_event, timeout, account, loop)
    pinned_resident = None
    if selected := request_image_model.get():
        from core.inference.media_auto_switch import _resolve_pick, _retired_copy_as_base
        from core.inference.media_model_index import IMAGE_TASK, resident_is_pick
        from routes.inference import _resident_load

        pick = _resolve_pick(DIFFUSION, selected, IMAGE_TASK)
        if pick is not None:
            matches = resident_is_pick(status, selected, _retired_copy_as_base(pick))
        else:
            matches = _names_resident(selected, status)
        if not matches:
            return "Error: a different image model is loaded. Unload it before using the selected generator."
        pinned_resident = _resident_load(status)
    if not offers_txt2img(status) and not arguments.get("edit_image"):
        return ERR_EDIT_ONLY
    engine = engine_if_imported(DIFFUSION)
    progress = getattr(engine, "generate_progress", None)
    # Never queue: the engine cancel only reaches the active run, so a queued one could not stop.
    if progress is not None and progress().get("active"):
        return ERR_BUSY
    try:
        request = _build_request(arguments, prompt, status, workdir)
    except _CannotEdit:
        return CANNOT_EDIT
    except (TypeError, ValueError) as exc:
        errors = getattr(exc, "errors", None)
        message = errors()[0].get("msg") if callable(errors) and errors() else str(exc)
        return f"Error: invalid generate_image arguments: {message}"

    ticket = GenerationTicket()
    future = asyncio.run_coroutine_threadsafe(
        arun_as(account, _generate(request, ticket, pinned_resident = pinned_resident)), loop
    )
    return _await_render(
        future, lambda: _stop(future, ticket), prompt, workdir, cancel_event, timeout, account
    )


def is_studio_connection(provider_id: str) -> bool:
    from core.inference.remote_unsloth import REMOTE_UNSLOTH_PROVIDER_TYPE
    from storage import providers_db

    row = providers_db.get_provider(provider_id)
    return row is not None and row["provider_type"] == REMOTE_UNSLOTH_PROVIDER_TYPE


def connected_edit_workflow(model: str, *, studio: bool) -> Optional[str]:
    if not studio:
        return "edit"
    from core.inference.diffusion import _family_workflows
    from core.inference.diffusion_families import detect_family
    from core.inference.remote_unsloth_images import repo_of

    family = detect_family(repo_of(model))
    return "edit" if family is None else edit_workflow(_family_workflows(family))


def _run_connected(
    connected: tuple[str, str],
    arguments: dict,
    prompt: str,
    workdir: str,
    cancel_event,
    timeout: Optional[float],
    account,
    loop,
) -> str:
    import asyncio

    from models.inference import DiffusionGenerateRequest
    from routes.inference import _external_image_generation
    from utils.account_context import arun_as

    from core.inference.chat_media_swap import connected_orders
    from core.inference.temporary_media import temporary_chat

    provider_id, model = connected
    studio = is_studio_connection(provider_id)
    kind = None
    if arguments.get("edit_image"):
        kind = connected_edit_workflow(model, studio = studio)
        if kind is None:
            return CANNOT_EDIT
    paid = not studio
    ordered = connected_orders.get() if paid else None

    def side(name: str) -> int:
        value = arguments.get(name)
        value = int(value or 1024)
        return min(_CONNECTED_MAX_SIDE, max(_MIN_SIDE, round(value / 16) * 16))

    sized = arguments.get("width") or arguments.get("height")
    try:
        fields = _edit_fields(arguments, workdir)
        if fields:
            fields["workflow"] = kind
        if sized:
            fields.update(width = side("width"), height = side("height"))
        elif kind == "reference":
            fields.update(_shape_of(fields["init_image"], {}))
        request = DiffusionGenerateRequest(
            prompt = prompt, provider_id = provider_id, model = model, **fields
        )
    except (TypeError, ValueError) as exc:
        return f"Error: invalid generate_image arguments: {exc}"
    if ordered is not None:
        # Tool calls of one reply can run at the same time.
        with _CONNECTED_ORDER_LOCK:
            turn = len(ordered)
            if turn >= _MAX_CONNECTED_PER_REPLY:
                return ENOUGH_ORDERED.format(ordered = turn, made = sum(ordered), model = model)
            ordered.append(False)
    paid_for = threading.Event()
    future = asyncio.run_coroutine_threadsafe(
        arun_as(account, _external_image_generation(request, None, paid_for.set)), loop
    )
    temporary = temporary_chat.get() is not None
    text = _await_render(
        future,
        future.cancel,
        prompt,
        workdir,
        cancel_event,
        timeout,
        account,
        late = (STILL_DRAWING_TEMPORARY if temporary else STILL_DRAWING) if paid else None,
    )
    if text == ERR_STOPPED and paid_for.is_set():
        text = STOPPED_ORDERED_TEMPORARY if temporary else STOPPED_ORDERED
    if ordered is not None:
        ordered[turn] = text.startswith("Generated")
    return text


def _await_render(
    future,
    stop,
    prompt: str,
    workdir: str,
    cancel_event,
    timeout: Optional[float],
    account,
    *,
    late: Optional[str] = None,
) -> str:
    from fastapi import HTTPException

    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError

    limit = _MAX_WAIT_S if timeout is None or timeout >= 9999 else max(1.0, float(timeout))
    deadline = time.monotonic() + limit
    stopped = None
    while not future.done():
        if cancel_event is not None and cancel_event.is_set():
            stopped = ERR_STOPPED
        elif time.monotonic() >= deadline:
            if late:
                return late
            stopped = ERR_TIMEOUT
        if stopped:
            stop()
            break
        concurrent.futures.wait([future], timeout = _POLL_S)
    # A render that finished inside the stop window is still a saved image: hand it over.
    if stopped and (not future.done() or future.cancelled() or future.exception() is not None):
        return stopped
    try:
        response = future.result()
    except concurrent.futures.CancelledError:
        return ERR_STOPPED
    except GpuBusyForAnotherAccountError:
        return ERR_OTHER_ACCOUNT
    except HTTPException as exc:
        return _http_error(exc)
    return _result_text(response, prompt, workdir, account)


def _result_text(response, prompt: str, workdir: str, account) -> str:
    if not response.images:
        return "Error: the image model returned no image."
    image = response.images[0]
    saved = _save_to_workdir(image, workdir, account)
    shown = " ".join(prompt.split())[:_PROMPT_ECHO_CHARS]
    unknown = image.model_kind == "connection" and image.provider_type != "unsloth_studio"
    seed = "" if unknown else f" (seed {image.seed})"
    text = (
        f"Generated a {image.width}x{image.height} image{seed} and saved it as "
        f"{saved['name']}. Prompt used: {shown}"
    )
    return (
        text + "\n__FILES__:" + json.dumps([saved]) + "\n__IMAGES__:" + json.dumps([saved["name"]])
    )


def _run_with_swap(arguments, prompt, workdir, cancel_event, timeout, account, loop) -> str:
    from fastapi import HTTPException

    from core.inference import chat_media_swap
    from core.inference.generation_ticket import GenerationTicket
    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
    from core.inference.media_chat_tools import media_chat_status

    loras = None
    if arguments.get("loras") and (name := chat_media_swap.default_image_model()):
        try:
            offers, about = _swap_loras(name)
            loras = _lora_selection(arguments["loras"], about, offers)
        except ValueError as exc:
            return f"Error: invalid generate_image arguments: {exc}"
        loras = [lora for lora in loras or () if lora["weight"]] or None
        arguments = {**arguments, "loras": loras}
    ticket = GenerationTicket()

    async def render(should_abort) -> str:
        import asyncio

        status = await asyncio.to_thread(media_chat_status, "text-to-image")
        if status is None:
            return ERR_NOT_LOADED
        if not offers_txt2img(status) and not arguments.get("edit_image"):
            return ERR_EDIT_ONLY
        try:
            request = _build_request(arguments, prompt, status, workdir)
        except _CannotEdit:
            return CANNOT_EDIT
        except (TypeError, ValueError) as exc:
            return f"Error: invalid generate_image arguments: {exc}"
        if should_abort():
            return ERR_STOPPED
        try:
            response = await _generate(request, ticket, swap_holds_admission = True)
        except GpuBusyForAnotherAccountError:
            return ERR_OTHER_ACCOUNT
        except HTTPException as exc:
            return _http_error(exc)
        return await asyncio.to_thread(_result_text, response, prompt, workdir, account)

    limit = _MAX_WAIT_S if timeout is None or timeout >= 9999 else max(1.0, float(timeout))
    return chat_media_swap.run_in_tool(
        loop = loop,
        account = account,
        render = render,
        cancel_event = cancel_event,
        render_limit_s = limit,
        stop_render = ticket.stop,
        **({"loras": loras} if loras else {}),
    )


def run_edit_picture(arguments: Any, **how) -> str:
    given = arguments if isinstance(arguments, dict) else {}
    picture = str(given.get("picture") or "").strip()
    if picture.lower() in ("", "newest"):
        picture = _newest_picture()
    if picture is None:
        return "Error: there is no picture in this chat to change."
    return run_generate_image({"prompt": given.get("prompt"), "edit_image": picture}, **how)


def run_generate_image(
    arguments: Any,
    *,
    workdir: str,
    cancel_event = None,
    timeout: Optional[float] = None,
) -> str:
    """Generate one image into ``workdir``; always a string, an ``Error: ...`` one on failure."""
    from core.inference.chat_media_swap import made_in_this_reply

    arguments = arguments if isinstance(arguments, dict) else {}
    try:
        text = _run(arguments, workdir, cancel_event, timeout)
        if arguments.get("edit_image"):
            text = re.sub(r"\AGenerated (?=a \d)", "Changed the picture into ", text)
        made, name = made_in_this_reply.get(), MADE_PICTURE.match(text)
        if made is not None and name:
            made.append(name[1])
        return text
    except Exception as exc:  # noqa: BLE001 - a tool result, never a crashed turn
        logger.warning("generate_image failed: %s", exc, exc_info = True)
        return f"Error: image generation failed: {exc}"
