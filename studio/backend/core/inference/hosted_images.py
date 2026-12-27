# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

# Same scheme as the frontend's buildExternalModelId.
GENERATOR_PREFIX = "external::"


class HostedImageError(RuntimeError):
    """The provider answered without a picture; the message is safe to show."""


@dataclass(frozen = True)
class Choice:
    field: str
    label: str
    options: tuple[str, ...]
    default: str
    hint: str = ""


@dataclass(frozen = True)
class HostedImageModel:
    id: str
    label: str
    api: str
    note: str
    max_images: int
    max_inputs: int
    choices: tuple[Choice, ...] = ()
    ratios: tuple[str, ...] = field(default = (), repr = False)

    def describe(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("api")
        out["size_limits"] = (
            None
            if out.pop("ratios")
            else {
                "multiple": _GPT_MULTIPLE,
                "max_side": _GPT_MAX_SIDE,
                "max_pixels": _GPT_MAX_PIXELS,
                "min_pixels": _GPT_MIN_PIXELS,
            }
        )
        return out


def _quality(*levels: str) -> Choice:
    return Choice(
        "quality",
        "Quality",
        ("auto", *levels),
        "auto",
        "Higher quality takes longer and costs more. Auto lets the model decide.",
    )


def _resolution(*sizes: str) -> Choice:
    return Choice(
        "resolution",
        "Resolution",
        sizes,
        "1K",
        "Width and height set the shape; this sets how large it is drawn. Larger costs more.",
    )


_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")
_WIDE_RATIOS = (*_RATIOS, "1:4", "4:1", "1:8", "8:1")
_GPT_QUALITY = _quality("low", "medium", "high", "xhigh", "max")
_NANO_SIZES = _resolution("1K", "2K", "4K")

# https://developers.openai.com/api/reference/resources/images/methods/generate/
# https://aistudio.google.com/docs/image-generation, /api-reference/generate-content (ImageConfig)
_MODELS: dict[str, tuple[HostedImageModel, ...]] = {
    "openai": (
        HostedImageModel(
            "gpt-image-2.6-flare",
            "GPT Image 2.6 Flare",
            "openai",
            "OpenAI's faster image model, for quick drafts and edits.",
            10,
            16,
            (_GPT_QUALITY,),
        ),
        HostedImageModel(
            "gpt-image-2.6-sunburst",
            "GPT Image 2.6 Sunburst",
            "openai",
            "OpenAI's most detailed image model.",
            10,
            16,
            (_GPT_QUALITY,),
        ),
        HostedImageModel(
            "gpt-image-2.5-flare",
            "GPT Image 2.5 Flare",
            "openai",
            "The previous fast model.",
            10,
            16,
            (_GPT_QUALITY,),
        ),
        HostedImageModel(
            "gpt-image-2.5-sunburst",
            "GPT Image 2.5 Sunburst",
            "openai",
            "The previous detailed model.",
            10,
            16,
            (_GPT_QUALITY,),
        ),
    ),
    "gemini": (
        HostedImageModel(
            "gemini-nano-banana-3",
            "Nano Banana 3",
            "gemini",
            "Google's newest image model, strong at editing and text.",
            4,
            14,
            (_NANO_SIZES,),
            _WIDE_RATIOS,
        ),
        HostedImageModel(
            "gemini-nano-banana-2.1",
            "Nano Banana 2.1",
            "gemini",
            "Fast generation and editing.",
            4,
            14,
            (_NANO_SIZES,),
            _WIDE_RATIOS,
        ),
        HostedImageModel(
            "gemini-3-pro-image",
            "Nano Banana Pro",
            "gemini",
            "The previous generation's detailed model.",
            4,
            14,
            (_NANO_SIZES,),
            _RATIOS,
        ),
        HostedImageModel(
            "gemini-3.1-flash-image",
            "Nano Banana 2",
            "gemini",
            "The previous generation's fast model.",
            4,
            14,
            (_NANO_SIZES,),
            _WIDE_RATIOS,
        ),
        HostedImageModel(
            "gemini-3.1-flash-lite-image",
            "Nano Banana 2 Lite",
            "gemini",
            "The cheapest and quickest; best with one input image.",
            4,
            14,
            (),
            _RATIOS,
        ),
    ),
}
_SNAPSHOT_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def provider_models(
    provider_type: Optional[str], base_url: Optional[str]
) -> tuple[HostedImageModel, ...]:
    """Only the provider's own API: a proxy under the same type may not serve these routes."""
    models = _MODELS.get(provider_type or "", ())
    if not models:
        return ()
    if provider_type == "gemini":
        from core.inference.providers import speaks_native_gemini
        return models if speaks_native_gemini(base_url) else ()
    return models if (urlsplit(base_url or "").hostname or "").lower() == "api.openai.com" else ()


def find(
    provider_type: Optional[str], base_url: Optional[str], model: str
) -> Optional[HostedImageModel]:
    model = model.strip()
    wanted = _SNAPSHOT_RE.sub("", model.lower())
    spec = next((m for m in provider_models(provider_type, base_url) if m.id == wanted), None)
    # The caller's own id: a dated snapshot must not run as the moving alias.
    return None if spec is None else replace(spec, id = model)


def is_gpt_image(model: str) -> bool:
    return model.strip().lower().rpartition("/")[2].startswith(("gpt-image", "chatgpt-image"))


def checked_choices(spec: HostedImageModel, given: Optional[Mapping[str, str]]) -> dict[str, str]:
    out = {}
    for choice in spec.choices:
        value = (given or {}).get(choice.field) or choice.default
        if value not in choice.options:
            raise ValueError(
                f"{spec.label} takes {choice.label.lower()} {', '.join(choice.options)}, not '{value}'."
            )
        out[choice.field] = value
    return out


_GPT_MULTIPLE = 16
_GPT_MAX_SIDE = 3840
_GPT_MIN_PIXELS = 655_360
_GPT_MAX_PIXELS = 8_294_400
_GPT_MAX_RATIO = 3.0


def gpt_size(width: int, height: int) -> str:
    ratio = min(_GPT_MAX_RATIO, max(1 / _GPT_MAX_RATIO, width / float(height)))
    pixels = min(_GPT_MAX_PIXELS, max(_GPT_MIN_PIXELS, width * height))

    def sides(area: float) -> tuple[int, int]:
        h = (area / ratio) ** 0.5
        return tuple(
            min(_GPT_MAX_SIDE, max(_GPT_MULTIPLE, round(side / _GPT_MULTIPLE) * _GPT_MULTIPLE))
            for side in (h * ratio, h)
        )

    w, h = sides(pixels)
    for _ in range(64):
        if w * h < _GPT_MIN_PIXELS or w * h > _GPT_MAX_PIXELS:
            pixels *= 1.01 if w * h < _GPT_MIN_PIXELS else 0.99
        elif max(w, h) > _GPT_MAX_RATIO * min(w, h):
            ratio = ratio * 0.99 if w > h else ratio / 0.99
        else:
            break
        w, h = sides(pixels)
    return f"{w}x{h}"


def edit_size(spec: HostedImageModel, images: list[bytes]) -> Optional[tuple[int, int]]:
    if spec.api != "openai" or not images:
        return None
    import io

    from PIL import Image

    with Image.open(io.BytesIO(images[0])) as image:
        return image.size


def nearest_ratio(width: int, height: int, ratios: tuple[str, ...]) -> str:
    import math

    target = math.log(width / float(height))

    def distance(name: str) -> float:
        w, _, h = name.partition(":")
        return abs(math.log(int(w) / int(h)) - target)

    return min(ratios, key = distance)


def gemini_body(
    spec: HostedImageModel,
    prompt: str,
    images: list[bytes],
    size: Optional[tuple[int, int]],
    choices: Mapping[str, str],
) -> dict[str, Any]:
    from core.inference.image_sources import media_type

    parts: list[dict[str, Any]] = [
        {
            "inlineData": {
                "mimeType": media_type(image) or "image/png",
                "data": base64.b64encode(image).decode("ascii"),
            }
        }
        for image in images
    ]
    parts.append({"text": prompt})
    config: dict[str, Any] = {}
    if size is not None and spec.ratios:
        config["aspectRatio"] = nearest_ratio(*size, spec.ratios)
    if choices.get("resolution"):
        config["imageSize"] = choices["resolution"]
    generation: dict[str, Any] = {"responseModalities": ["TEXT", "IMAGE"]}
    if config:
        generation["imageConfig"] = config
    return {"contents": [{"role": "user", "parts": parts}], "generationConfig": generation}


_BLOCKED = "The provider's safety filter blocked this image. Try a different prompt."


def gemini_image(payload: Any) -> str:
    payload = payload if isinstance(payload, dict) else {}
    feedback = payload.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise HostedImageError(_BLOCKED)
    said, reason = [], ""
    for candidate in payload.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        reason = str(candidate.get("finishReason") or reason)
        content = candidate.get("content")
        found = None
        for part in (content.get("parts") if isinstance(content, dict) else None) or []:
            if not isinstance(part, dict) or part.get("thought"):
                continue
            blob = part.get("inlineData") or part.get("inline_data")
            if isinstance(blob, dict) and blob.get("data"):
                found = str(blob["data"])
            elif part.get("text"):
                said.append(str(part["text"]))
        if found:
            return found
    if any(word in reason for word in ("SAFETY", "PROHIBITED", "BLOCKLIST", "RECITATION")):
        raise HostedImageError(_BLOCKED)
    text = " ".join(" ".join(said).split())
    raise HostedImageError(
        f"The model answered in text instead of a picture: {text[:300]}"
        if text
        else "The model did not return a picture. Try again or change the prompt."
    )


_KEY_REFUSED = "The provider refused the API key. Check it in Settings, Model providers."


def error_text(body: Any, status: int) -> str:
    if status == 401:
        # The provider's own text repeats part of the key.
        return _KEY_REFUSED
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    if isinstance(message, str) and message.strip():
        return " ".join(message.split())[:500]
    if status == 403:
        return _KEY_REFUSED
    if status == 429:
        return "The provider's rate or spending limit was reached. Try again later."
    return f"The provider answered with an error (HTTP {status})."


def parse_generator(name: Optional[str]) -> Optional[tuple[str, str]]:
    from urllib.parse import unquote

    if not isinstance(name, str) or not name.startswith(GENERATOR_PREFIX):
        return None
    provider_id, separator, model = name[len(GENERATOR_PREFIX) :].partition("::")
    model = unquote(model)
    return (provider_id, model) if separator and provider_id and model else None


def _on_own_network(base_url: str) -> bool:
    """By name or literal address only: a server the user runs, where nothing is charged and Stop ends the work."""
    from utils.hf_endpoint import is_loopback_host, is_private_host

    host = (urlsplit(base_url).hostname or "").rstrip(".").lower()
    return (
        is_loopback_host(host)
        or is_private_host(host)
        or (":" not in host and "." not in host)
        or host.endswith((".local", ".lan", ".internal", ".home.arpa"))
    )


def is_charged(provider_type: Optional[str], base_url: str, model: str) -> bool:
    from core.inference.remote_unsloth import REMOTE_UNSLOTH_PROVIDER_TYPE

    # The user's own second computer, also when it is reached over the internet.
    if provider_type == REMOTE_UNSLOTH_PROVIDER_TYPE:
        return False
    return find(provider_type, base_url, model) is not None or not _on_own_network(base_url)


class PaidQuestion:
    """Asked once per reply: one Allow covers every picture of it, up to the tool's own limit."""

    def __init__(self, generator: str):
        self._generator = generator
        self._slots: list[dict] = []

    def is_open(self) -> bool:
        if any(slot.get("decision") == "allow" for slot in self._slots):
            return False
        return self.card() is not None

    def card(self) -> Optional[dict[str, Any]]:
        from core.inference.generate_image_tool import _MAX_CONNECTED_PER_REPLY
        from core.inference.providers import get_base_url
        from storage import providers_db

        named = parse_generator(self._generator)
        config = providers_db.get_provider(named[0]) if named else None
        if config is None:
            return None
        kind, model = config["provider_type"], named[1]
        base_url = config["base_url"] or get_base_url(kind) or ""
        if not is_charged(kind, base_url, model):
            return None
        spec = find(kind, base_url, model)
        return {
            "model": spec.label if spec else model,
            "provider": config["display_name"],
            "limit": _MAX_CONNECTED_PER_REPLY,
        }

    def asked(self, slot: Any) -> None:
        if isinstance(slot, dict):
            self._slots.append(slot)
