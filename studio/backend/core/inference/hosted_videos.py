# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx

from core.inference.hosted_images import Choice, error_text


class HostedVideoError(RuntimeError):
    """The provider made no usable clip; the message is safe to show."""

    status: Optional[int] = None


_UNREAD = "The provider's answer could not be read."


class Unreachable(HostedVideoError):
    """Worth asking again. ``refused``: the provider is known not to have taken the request."""

    refused = False


@dataclass(frozen = True)
class HostedVideoModel:
    id: str
    label: str
    api: str
    note: str
    durations: tuple[int, ...]
    default_duration: int
    ratios: tuple[str, ...]
    choices: tuple[Choice, ...] = ()
    default_ratio: str = "16:9"
    supports_first_frame: bool = False
    supports_last_frame: bool = False
    supports_negative_prompt: bool = False
    supports_seed: bool = False
    has_audio: bool = False
    last_frame_max_s: Optional[int] = None
    prompt_max: Optional[int] = None

    def describe(self) -> dict[str, Any]:
        out = asdict(self)
        for internal in ("api", "last_frame_max_s", "prompt_max"):
            out.pop(internal)
        return {**out, "can_cancel": can_cancel(self)}


def _seconds(first: int, last: int) -> tuple[int, ...]:
    return tuple(range(first, last + 1))


def _resolution(*sizes: str, default: str = "720p") -> Choice:
    return Choice(
        "resolution", "Resolution", sizes, default, "A larger picture takes longer and costs more."
    )


def _sound(default: str = "on") -> Choice:
    return Choice("audio", "Sound", ("on", "off"), default, "Off makes a silent clip.")


_WIDE = ("16:9", "9:16")
_SIX = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9")
_GROK = ("16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9", "5:2")
_FRAMES = {"supports_first_frame": True, "supports_last_frame": True}


def _routed(
    id: str,
    label: str,
    note: str,
    durations: tuple[int, ...],
    default_duration: int,
    ratios: tuple[str, ...],
    *choices: Choice,
    **supports: Any,
) -> HostedVideoModel:
    supports.setdefault("has_audio", True)
    return HostedVideoModel(
        id, label, "openrouter", note, durations, default_duration, ratios, choices, **supports
    )


_MODELS: dict[str, tuple[HostedVideoModel, ...]] = {
    # Not listed: OpenAI's Videos API (Sora) shut down on 2026-09-24, Veo left the Gemini API on 2026-10-22.
    "gemini": (
        HostedVideoModel(
            "gemini-omni-1.2-flash",
            "Gemini Omni 1.2 Flash",
            "gemini",
            "Google's current video model. Always makes sound.",
            _seconds(3, 15),
            8,
            _WIDE,
            (_resolution("360p", "720p", "1080p", "4k"),),
            has_audio = True,
            last_frame_max_s = 10,
            **_FRAMES,
        ),
    ),
    # https://openrouter.ai/docs/guides/overview/multimodal/video-generation; limits from GET /api/v1/videos/models
    "openrouter": (
        _routed(
            "bytedance/seedance-2.6",
            "Seedance 2.6",
            "ByteDance's most detailed video model.",
            _seconds(4, 30),
            5,
            _SIX,
            _resolution("720p", "1080p", "4K"),
            _sound(),
            supports_seed = True,
            **_FRAMES,
        ),
        _routed(
            "bytedance/seedance-2.6-flash",
            "Seedance 2.6 Flash",
            "ByteDance's faster, cheaper model.",
            _seconds(4, 30),
            5,
            _SIX,
            _resolution("720p", "1080p"),
            _sound(),
            supports_seed = True,
            **_FRAMES,
        ),
        _routed(
            "bytedance/seedance-2.5-flash",
            "Seedance 2.5 Flash",
            "The previous fast model, down to 480p for cheap drafts.",
            _seconds(4, 30),
            5,
            _SIX,
            _resolution("480p", "720p"),
            _sound(),
            supports_seed = True,
            **_FRAMES,
        ),
        _routed(
            "google/veo-3.1",
            "Veo 3.1",
            "Google's detailed video model, with speech and sound.",
            (4, 6, 8),
            8,
            _WIDE,
            _resolution("720p", "1080p", "4K"),
            _sound(),
            supports_seed = True,
            supports_negative_prompt = True,
            **_FRAMES,
        ),
        _routed(
            "google/veo-3.1-fast",
            "Veo 3.1 Fast",
            "A quicker, cheaper Veo.",
            (4, 6, 8),
            8,
            _WIDE,
            _resolution("720p", "1080p", "4K"),
            _sound(),
            supports_seed = True,
            supports_negative_prompt = True,
            **_FRAMES,
        ),
        _routed(
            "google/veo-3.1-lite",
            "Veo 3.1 Lite",
            "The cheapest Veo.",
            (4, 6, 8),
            8,
            _WIDE,
            _resolution("720p", "1080p"),
            _sound(),
            supports_seed = True,
            supports_negative_prompt = True,
            **_FRAMES,
        ),
        _routed(
            "google/gemini-omni-1.2-flash",
            "Gemini Omni 1.2 Flash",
            "Google's newest video model. Always makes sound.",
            _seconds(3, 15),
            8,
            _WIDE,
            _resolution("360p", "720p", "1080p", "4K"),
            supports_seed = True,
            last_frame_max_s = 10,
            **_FRAMES,
        ),
        _routed(
            "alibaba/wan-3.0",
            "Wan 3.0",
            "Alibaba's newest Wan, with sound.",
            _seconds(2, 30),
            5,
            _SIX,
            _resolution("480p", "720p", "1080p"),
            _sound(),
            supports_seed = True,
            **_FRAMES,
        ),
        _routed(
            "alibaba/happywan",
            "HappyWan",
            "Alibaba's model for longer clips, up to 45 seconds.",
            _seconds(2, 45),
            5,
            _SIX,
            _resolution("480p", "720p", "1080p"),
            _sound(),
            supports_seed = True,
            **_FRAMES,
        ),
        _routed(
            "minimax/hailuo-3",
            "MiniMax H3",
            "MiniMax's video model at 2K, with sound.",
            _seconds(5, 15),
            5,
            _SIX,
            _resolution("2K", default = "2K"),
            _sound(),
            **_FRAMES,
        ),
        _routed(
            "minimax/hailuo-3-max",
            "MiniMax H3 Max",
            "Follows long prompts closely. Makes silent clips.",
            _seconds(5, 15),
            5,
            _SIX,
            _resolution("480p", "768p", default = "768p"),
            has_audio = False,
            **_FRAMES,
        ),
        _routed(
            "x-ai/grok-imagine-video-1.5",
            "Grok Imagine Video 1.5",
            "xAI's video model, with sound.",
            _seconds(1, 15),
            8,
            _GROK,
            _resolution("480p", "720p", "1080p"),
            _sound(),
            **_FRAMES,
        ),
        _routed(
            "black-forest-labs/flux-3-video",
            "FLUX 3 Video",
            "Black Forest Labs' video model, up to 4K.",
            _seconds(5, 20),
            5,
            (*_SIX, "2:1", "9:21"),
            _resolution("720p", "1080p", "2K", "4K"),
            _sound(),
            **_FRAMES,
        ),
        _routed(
            "runway/gen-4.5",
            "Runway Gen-4.5",
            "Runway's video model. Makes silent clips.",
            _seconds(2, 10),
            5,
            _WIDE,
            _resolution("720p"),
            supports_first_frame = True,
            supports_seed = True,
            has_audio = False,
        ),
    ),
    # https://docs.x.ai/developers/model-capabilities/video/generation, /video/reference-to-video
    "xai": (
        HostedVideoModel(
            "grok-imagine-video-1.5",
            "Grok Imagine Video 1.5",
            "xai",
            "xAI's detailed video model, with sound.",
            _seconds(1, 15),
            8,
            _GROK,
            (_resolution("480p", "720p", "1080p"), _sound()),
            has_audio = True,
            **_FRAMES,
        ),
        HostedVideoModel(
            "grok-imagine-video-1.5-lite",
            "Grok Imagine Video 1.5 Lite",
            "xai",
            "A quicker, cheaper Grok Imagine Video.",
            _seconds(1, 15),
            8,
            _GROK,
            (_resolution("480p", "720p", "1080p"), _sound()),
            supports_first_frame = True,
            has_audio = True,
        ),
    ),
    # https://platform.minimax.io/docs/api-reference/video-generation-v2-create, -v2-query
    "minimax": (
        HostedVideoModel(
            "MiniMax-H3",
            "MiniMax H3",
            "minimax",
            "MiniMax's video model, up to 2K, with sound.",
            _seconds(4, 15),
            5,
            _SIX,
            (_resolution("480P", "768P", "2K", default = "768P"), _sound()),
            has_audio = True,
            prompt_max = 7000,
            **_FRAMES,
        ),
        HostedVideoModel(
            "MiniMax-H3-Highspeed",
            "MiniMax H3 Highspeed",
            "minimax",
            "A quicker MiniMax H3.",
            _seconds(4, 15),
            5,
            _SIX,
            (_resolution("480P", "768P", default = "768P"), _sound()),
            has_audio = True,
            prompt_max = 7000,
            **_FRAMES,
        ),
        HostedVideoModel(
            "MiniMax-H3-Max",
            "MiniMax H3 Max",
            "minimax",
            "Follows long prompts more closely.",
            _seconds(5, 15),
            5,
            _SIX,
            (_resolution("480P", "768P", "1080P", default = "768P"), _sound()),
            has_audio = True,
            prompt_max = 50_000,
            **_FRAMES,
        ),
    ),
    # https://docs.z.ai/api-reference/video/generate-video, /video/get-video-status
    "zai": (
        HostedVideoModel(
            "cogvideox-3",
            "CogVideoX-3",
            "zai",
            "Z.ai's video model. Sound is ambient effects, not speech.",
            (5, 10),
            5,
            ("16:9", "9:16", "1:1"),
            (_resolution("720p", "1080p"), _sound("off")),
            has_audio = True,
            prompt_max = 512,
            **_FRAMES,
        ),
    ),
    # https://vercel.com/docs/ai-gateway/modalities/video-generation/text-to-video; its 300 KiB cap rules out frames.
    "vercel": (
        HostedVideoModel(
            "klingai/kling-4.0",
            "Kling 4.0",
            "vercel",
            "Kling's newest model, with sound. Text prompts only here.",
            _seconds(3, 30),
            5,
            _SIX,
            (_sound(),),
            has_audio = True,
            prompt_max = 2500,
        ),
        HostedVideoModel(
            "klingai/kling-v3.0-t2v",
            "Kling 3.0",
            "vercel",
            "The previous Kling, with a standard and a professional quality.",
            _seconds(3, 15),
            5,
            ("16:9", "9:16", "1:1"),
            (
                Choice(
                    "mode",
                    "Quality",
                    ("std", "pro"),
                    "std",
                    "Pro is more detailed, takes longer and costs more.",
                ),
                _sound(),
            ),
            supports_negative_prompt = True,
            has_audio = True,
            prompt_max = 2500,
        ),
    ),
}

_SERVED_AT = {
    "gemini": (("generativelanguage.googleapis.com",), "/v1beta"),
    "openrouter": (("openrouter.ai", "eu.openrouter.ai", "us.openrouter.ai"), "/api/v1"),
    "xai": (("api.x.ai", "api.grok.com"), "/v1"),
    "minimax": (("api.minimax.io",), "/v1"),
    "zai": (("api.z.ai",), "/api/paas/v4"),
    "vercel": (("ai-gateway.vercel.sh",), "/v1"),
}


def provider_models(
    provider_type: Optional[str], base_url: Optional[str]
) -> tuple[HostedVideoModel, ...]:
    hosts, path = _SERVED_AT.get(provider_type or "", ((), ""))
    parts = urlsplit(base_url or "")
    if parts.scheme != "https" or (parts.hostname or "").lower() not in hosts:
        return ()
    if parts.path.rstrip("/").removesuffix("/openai") != path:
        return ()
    return _MODELS[provider_type or ""]


def find(
    provider_type: Optional[str], base_url: Optional[str], model: str
) -> Optional[HostedVideoModel]:
    wanted = model.strip().lower()
    models = provider_models(provider_type, base_url)
    return next((m for m in models if m.id.lower() == wanted), None)


@dataclass(frozen = True)
class Order:
    prompt: str
    duration: int
    ratio: str
    choices: Mapping[str, str]
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None
    first_frame: Optional[bytes] = None
    last_frame: Optional[bytes] = None

    @property
    def sound(self) -> bool:
        return self.choices.get("audio") != "off"


def checked_order(
    spec: HostedVideoModel,
    *,
    prompt: str,
    duration: Optional[float] = None,
    ratio: Optional[str] = None,
    choices: Optional[Mapping[str, str]] = None,
    negative_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    first_frame: Optional[str] = None,
    last_frame: Optional[str] = None,
) -> Order:
    """``ValueError`` for anything ``spec`` does not take: a paid request is never changed silently."""
    from core.inference.hosted_images import checked_choices

    if spec.prompt_max and len(prompt) > spec.prompt_max:
        raise ValueError(f"{spec.label} takes a prompt of at most {spec.prompt_max} characters.")
    wanted = spec.default_duration if duration is None else duration
    if wanted not in spec.durations:
        offered = (
            f"{spec.durations[0]} to {spec.durations[-1]}"
            if len(spec.durations) > 4
            else ", ".join(map(str, spec.durations))
        )
        raise ValueError(f"{spec.label} makes clips of {offered} whole seconds, not {wanted:g}.")
    shape = ratio or spec.default_ratio
    if shape not in spec.ratios:
        raise ValueError(f"{spec.label} takes the shapes {', '.join(spec.ratios)}, not '{shape}'.")
    negative = (negative_prompt or "").strip()
    if negative and not spec.supports_negative_prompt:
        raise ValueError(f"{spec.label} does not take a negative prompt.")
    if seed is not None and not spec.supports_seed:
        raise ValueError(f"{spec.label} does not take a seed.")
    if seed is not None and not 0 <= seed <= SEED_MAX:
        raise ValueError(f"{spec.label} takes a seed from 0 to {SEED_MAX}.")
    if first_frame and not spec.supports_first_frame:
        raise ValueError(f"{spec.label} does not take a start frame.")
    if last_frame and not spec.supports_last_frame:
        raise ValueError(f"{spec.label} does not take an end frame.")
    if last_frame and not first_frame:
        raise ValueError(f"{spec.label} needs a start frame to go with the end frame.")
    if last_frame and spec.last_frame_max_s and wanted > spec.last_frame_max_s:
        raise ValueError(
            f"{spec.label} makes at most {spec.last_frame_max_s} seconds with an end frame."
        )
    chosen = checked_choices(spec, choices)
    if spec.api == "zai" and shape == "1:1" and chosen["resolution"] != "720p":
        raise ValueError(f"{spec.label} makes square clips at 720p only.")
    return Order(
        prompt = prompt,
        duration = int(wanted),
        ratio = shape,
        choices = chosen,
        negative_prompt = negative or None,
        seed = seed,
        first_frame = _frame_jpeg(first_frame) if first_frame else None,
        last_frame = _frame_jpeg(last_frame) if last_frame else None,
    )


_FRAME_MAX_SIDE = 3840
_FRAME_MAX_PIXELS = 100_000_000
_FRAME_MAX_BYTES = 5_000_000


SEED_MAX = 2**31 - 1


def _frame_jpeg(source: str) -> bytes:
    import io

    from PIL import Image

    from core.inference.image_orientation import exif_upright

    raw = source.strip()
    if raw.startswith("data:"):
        raw = raw.partition(",")[2]
    try:
        image = Image.open(io.BytesIO(base64.b64decode(raw)))
        if image.width * image.height > _FRAME_MAX_PIXELS:
            raise ValueError("too large")
        image.load()
        image = exif_upright(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        image = image.convert("RGB")
        image.thumbnail((_FRAME_MAX_SIDE, _FRAME_MAX_SIDE), Image.LANCZOS)
        for quality in (95, 88, 75, 60):
            out = io.BytesIO()
            image.save(out, format = "JPEG", quality = quality, subsampling = 0)
            if out.tell() <= _FRAME_MAX_BYTES:
                break
        return out.getvalue()
    except Exception as exc:  # noqa: BLE001 -- surfaced as a 400; Pillow's own message can hold the buffer
        raise ValueError("Could not read the start or end frame.") from exc


def _data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


@dataclass
class Report:
    phase: str = "rendering"
    done: bool = False
    progress: Optional[int] = None
    url: Optional[str] = None
    data: Optional[str] = None
    file: Optional[str] = None


def _said(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("message") or value.get("error") or value.get("code")
    if isinstance(value, list):
        return " ".join(filter(None, (_said(item) for item in value[:3])))[:500]
    return " ".join(str(value).split())[:500] if isinstance(value, (str, int)) else ""


_BLOCKED_WORDS = (
    "safety",
    "sensitive",
    "moderation",
    "content policy",
    "policy violation",
    "prohibited content",
)


def _is_blocked(said: str) -> bool:
    return any(word in said.lower() for word in _BLOCKED_WORDS)


def _refusal(
    value: Any, fallback: str = "The provider could not make this clip."
) -> HostedVideoError:
    said = _said(value)
    if _is_blocked(said):
        return HostedVideoError(
            f"The provider's safety filter blocked this clip. Try a different prompt. It said: {said}"
        )
    return HostedVideoError(f"The provider could not make this clip: {said}" if said else fallback)


def _percent(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100:
        return None
    return int(value)


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, list) and value else None


def _gemini_order(spec: HostedVideoModel, order: Order) -> dict[str, Any]:
    frames = [frame for frame in (order.first_frame, order.last_frame) if frame]
    body: dict[str, Any] = {
        "model": spec.id,
        "input": order.prompt,
        # The default holds one request open until the clip is done.
        "background": True,
        "store": True,
        "response_format": {
            "type": "video",
            "aspect_ratio": order.ratio,
            "resolution": order.choices["resolution"],
            "duration": f"{order.duration}s",
            "delivery": "uri",
        },
    }
    if frames:
        body["input"] = [
            {
                "type": "image",
                "mime_type": "image/jpeg",
                "data": base64.b64encode(frame).decode("ascii"),
            }
            for frame in frames
        ] + [{"type": "text", "text": order.prompt}]
        body["generation_config"] = {"video_config": {"task": "image_to_video"}}
    return body


_FILE_RE = re.compile(r"(?:^|/)files/([A-Za-z0-9_-]{1,128})")


def _gemini_report(payload: dict) -> Report:
    status = payload.get("status")
    if status == "in_progress":
        return Report()
    if status is None:
        raise Unreachable(_UNREAD)
    if status != "completed":
        raise _refusal(payload.get("errors") or payload.get("error"))
    said = []
    for step in payload.get("steps") or []:
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        for part in step.get("content") or []:
            part = _dict(part)
            if part.get("type") == "video":
                if part.get("data"):
                    return Report(done = True, data = str(part["data"]))
                if found := _FILE_RE.search(str(part.get("uri") or "")):
                    return Report(done = True, file = found.group(1))
            elif part.get("text"):
                said.append(str(part["text"]))
    text = " ".join(" ".join(said).split())
    raise HostedVideoError(
        f"The model answered in text instead of a clip: {text[:300]}"
        if text
        else "The model returned no clip. Its safety filter may have blocked it; try a different prompt."
    )


def _openrouter_order(spec: HostedVideoModel, order: Order) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": spec.id,
        "prompt": order.prompt,
        "duration": order.duration,
        "resolution": order.choices["resolution"],
        "aspect_ratio": order.ratio,
    }
    if "audio" in order.choices:
        body["generate_audio"] = order.sound
    if order.seed is not None:
        body["seed"] = order.seed
    frames = [("first_frame", order.first_frame), ("last_frame", order.last_frame)]
    if order.first_frame:
        body["frame_images"] = [
            {"type": "image_url", "image_url": {"url": _data_url(frame)}, "frame_type": kind}
            for kind, frame in frames
            if frame
        ]
    if order.negative_prompt:
        body["provider"] = {
            "options": {"google-vertex": {"parameters": {"negativePrompt": order.negative_prompt}}}
        }
    return body


def _openrouter_report(payload: dict) -> Report:
    status = payload.get("status")
    if status == "completed":
        url = _first(payload.get("unsigned_urls")) or _first(payload.get("urls"))
        return Report(done = True, url = str(url) if url else None)
    if status in ("failed", "cancelled", "expired"):
        raise _refusal(payload.get("error"))
    waiting = status == "pending" or payload.get("status_detail") == "queued_at_provider"
    return Report("queued" if waiting else "rendering", progress = _percent(payload.get("progress")))


def _xai_order(spec: HostedVideoModel, order: Order) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": spec.id,
        "prompt": order.prompt,
        "duration": order.duration,
        "aspect_ratio": order.ratio,
        "resolution": order.choices["resolution"],
        "generate_audio": order.sound,
    }
    if order.first_frame:
        body["image"] = {"url": _data_url(order.first_frame)}
    if order.last_frame:
        body["last_frame"] = {"url": _data_url(order.last_frame)}
    return body


def _xai_report(payload: dict) -> Report:
    status = payload.get("status")
    if status == "done":
        video = _dict(payload.get("video"))
        if video.get("respect_moderation") is False:
            raise _refusal("blocked by moderation")
        return Report(done = True, url = video.get("url"))
    if status in ("failed", "expired"):
        raise _refusal(payload.get("error"))
    return Report(progress = _percent(payload.get("progress")))


def _minimax_order(spec: HostedVideoModel, order: Order) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": order.prompt}]
    for role, frame in (("first_frame", order.first_frame), ("last_frame", order.last_frame)):
        if frame:
            content.append(
                {"type": "image_url", "image_url": {"url": _data_url(frame)}, "role": role}
            )
    return {
        "model": spec.id,
        "content": content,
        "resolution": order.choices["resolution"],
        "duration": order.duration,
        "ratio": "adaptive" if order.first_frame else order.ratio,
        "generate_audio": order.sound,
    }


def _minimax_report(payload: dict) -> Report:
    task = _dict(payload.get("task")) or payload
    status = task.get("status")
    if status == "succeeded":
        return Report(done = True, url = _dict(task.get("content")).get("url"))
    if status in ("failed", "cancelled"):
        raise _refusal(task.get("error"))
    return Report("queued" if status == "queued" else "rendering")


_ZAI_SIZES = {
    ("16:9", "720p"): "1280x720",
    ("9:16", "720p"): "720x1280",
    ("16:9", "1080p"): "1920x1080",
    ("9:16", "1080p"): "1080x1920",
}


def _zai_order(spec: HostedVideoModel, order: Order) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": spec.id,
        "prompt": order.prompt,
        "duration": order.duration,
        "size": _ZAI_SIZES.get((order.ratio, order.choices["resolution"]), "1024x1024"),
        "with_audio": order.sound,
    }
    if order.first_frame:
        frames = [frame for frame in (order.first_frame, order.last_frame) if frame]
        body["image_url"] = [_data_url(frame) for frame in frames]
    return body


def _zai_report(payload: dict) -> Report:
    status = payload.get("task_status")
    if status == "SUCCESS":
        return Report(done = True, url = _dict(_first(payload.get("video_result"))).get("url"))
    if status == "FAIL":
        raise _refusal(payload.get("error") or payload.get("message"))
    return Report()


def _vercel_order(spec: HostedVideoModel, order: Order) -> dict[str, Any]:
    body: dict[str, Any] = {
        "prompt": order.prompt,
        "n": 1,
        "aspectRatio": order.ratio,
        "duration": order.duration,
        "generateAudio": order.sound,
    }
    options = {
        **({"mode": order.choices["mode"]} if "mode" in order.choices else {}),
        **({"negativePrompt": order.negative_prompt} if order.negative_prompt else {}),
    }
    if options:
        body["providerOptions"] = {"klingai": options}
    return body


def _vercel_report(payload: dict) -> Report:
    status = payload.get("status")
    if status == "completed":
        video = _dict(_first(payload.get("videos")))
        return Report(done = True, url = video.get("url"), data = video.get("data"))
    if status in ("error", "cancelled"):
        raise _refusal(payload.get("error"))
    return Report()


@dataclass(frozen = True)
class _Api:
    submit: str
    order: Callable[[HostedVideoModel, Order], dict[str, Any]]
    handle: str
    poll: str
    report: Callable[[dict], Report]
    cancel: Optional[str] = None
    headers: Mapping[str, str] = field(default_factory = dict)


_APIS = {
    "gemini": _Api(
        "/interactions",
        _gemini_order,
        "id",
        "/interactions/{}",
        _gemini_report,
        cancel = "/interactions/{}/cancel",
        headers = {"Api-Revision": "2026-05-20"},
    ),
    "openrouter": _Api("/videos", _openrouter_order, "id", "/videos/{}", _openrouter_report),
    "xai": _Api("/videos/generations", _xai_order, "request_id", "/videos/{}", _xai_report),
    "minimax": _Api(
        "//v2/video_generation",
        _minimax_order,
        "task_id",
        "//v2/query/video_generation/{}",
        _minimax_report,
    ),
    "zai": _Api("/videos/generations", _zai_order, "id", "/async-result/{}", _zai_report),
    "vercel": _Api(
        "//v4/ai/video-model/start",
        _vercel_order,
        "operation",
        "//v4/ai/video-model/status",
        _vercel_report,
        headers = {
            "ai-gateway-protocol-version": "0.0.1",
            "ai-gateway-auth-method": "api-key",
            "ai-video-model-specification-version": "4",
        },
    ),
}


_REPLY_MAX_BYTES = 256 * 1024 * 1024
CLIP_MAX_BYTES = 1024 * 1024 * 1024
_SUBMIT_TIMEOUT = httpx.Timeout(600.0, connect = 15.0)
_POLL_TIMEOUT = httpx.Timeout(90.0, connect = 15.0)


def _url(client: Any, path: str) -> str:
    from core.inference.external_provider import _append_provider_path

    if not path.startswith("//"):
        return _append_provider_path(client.base_url, path)
    parts = urlsplit(client.base_url)
    return f"{parts.scheme}://{parts.netloc}{path[1:]}"


def _without_key(client: Any, text: str) -> str:
    return text.replace(client.api_key, "[key]") if client.api_key else text


def _http_failure(client: Any, status: int, raw: bytes) -> HostedVideoError:
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        body = None
    if status == 402 and not _said(body):
        text = "This provider account needs more credit. Add some there, then try again."
    elif isinstance(body, dict) and not body.get("error") and _said(body):
        text = _said(body)
    else:
        text = error_text(body, status)
    text = _without_key(client, text)
    if status in (408, 425, 429) or status >= 500:
        failure = Unreachable(text)
        failure.refused = status in (425, 429)
        return failure
    return _refusal(text) if _is_blocked(text) else HostedVideoError(text)


async def _ask(
    client: Any,
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: Optional[dict] = None,
    timeout: httpx.Timeout = _POLL_TIMEOUT,
) -> dict:
    """Redirects are not followed, so the key goes nowhere but the provider's own host."""
    from core.inference import external_provider

    raw = bytearray()
    try:
        async with external_provider._client().stream(
            method,
            _url(client, path),
            headers = {**client._auth_headers(), **headers},
            json = body,
            timeout = timeout,
            follow_redirects = False,
        ) as reply:
            async for chunk in reply.aiter_bytes():
                raw += chunk
                if len(raw) > _REPLY_MAX_BYTES:
                    raise HostedVideoError("The provider sent more data than a clip can hold.")
            status = reply.status_code
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise Unreachable(f"Could not reach the provider ({type(exc).__name__}).") from None
    if not 200 <= status < 300:
        failure = _http_failure(client, status, bytes(raw))
        failure.status = status
        raise failure
    try:
        payload = await asyncio.to_thread(json.loads, bytes(raw)) if raw else {}
    except (ValueError, RecursionError):
        raise Unreachable(_UNREAD) from None
    return _dict(payload)


async def submit(client: Any, spec: HostedVideoModel, order: Order) -> tuple[Any, Optional[Report]]:
    """Sent once, never again: a second request is a second charge."""
    api = _APIS[spec.api]
    try:
        payload = await _ask(
            client, "POST", api.submit, _headers(api, spec), api.order(spec, order), _SUBMIT_TIMEOUT
        )
    except Unreachable as exc:
        if exc.refused:
            raise HostedVideoError(str(exc)) from None
        said = str(exc) if str(exc).endswith((".", "!", "?")) else f"{exc}."
        raise HostedVideoError(
            f"{said} The clip was not sent again, so you are not charged twice. If the provider "
            "did receive it, it may still charge you."
        ) from None
    handle = payload.get(api.handle)
    if not handle or not isinstance(handle, (str, int, dict)):
        refusal = _refusal(payload.get("error"), "The provider did not start a job for this clip.")
        raise HostedVideoError(_without_key(client, str(refusal)))
    try:
        return handle, _report(api, payload) if payload.get("status") == "completed" else None
    except HostedVideoError:
        return handle, None


def _report(api: _Api, payload: dict) -> Report:
    try:
        return api.report(payload)
    except (AttributeError, KeyError, TypeError, ValueError):
        raise Unreachable(_UNREAD) from None


def _headers(api: _Api, spec: HostedVideoModel) -> dict[str, str]:
    return {**api.headers, **({"ai-model-id": spec.id} if spec.api == "vercel" else {})}


async def poll(client: Any, spec: HostedVideoModel, handle: Any) -> Report:
    api = _APIS[spec.api]
    try:
        if spec.api == "vercel":
            payload = await _ask(
                client, "POST", api.poll, _headers(api, spec), {"operation": handle}
            )
        else:
            path = api.poll.format(quote(str(handle), safe = ""))
            payload = await _ask(client, "GET", path, _headers(api, spec))
    except HostedVideoError as exc:
        # The clip is paid for by now, so a failed read never ends it by itself; only its own report does.
        failure = Unreachable(str(exc))
        failure.status = exc.status
        raise failure from None
    try:
        return _report(api, payload)
    except Unreachable:
        raise
    except HostedVideoError as exc:
        raise HostedVideoError(_without_key(client, str(exc))) from None


def can_cancel(spec: HostedVideoModel) -> bool:
    return _APIS[spec.api].cancel is not None


def known_model(api: Any, model: Any) -> Optional[HostedVideoModel]:
    return next(
        (m for models in _MODELS.values() for m in models if (m.api, m.id) == (api, model)), None
    )


async def cancel(client: Any, spec: HostedVideoModel, handle: Any) -> bool:
    """False also for a clip that was finished first."""
    api = _APIS[spec.api]
    if api.cancel is None:
        return False
    try:
        path = api.cancel.format(quote(str(handle), safe = ""))
        answer = await _ask(client, "POST", path, _headers(api, spec), {})
        return answer.get("status") != "completed"
    except HostedVideoError:
        return False


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    return (
        parts.scheme.lower(),
        (parts.hostname or "").lower(),
        parts.port or (443 if parts.scheme.lower() == "https" else 80),
    )


async def _public_request(url: str) -> tuple[httpx.AsyncClient, httpx.Request]:
    from core.inference import tools

    parts = urlsplit(url)
    host, port = parts.hostname or "", parts.port
    if not host or parts.scheme.lower() != "https" or parts.username or parts.password:
        raise HostedVideoError("The provider's link to the clip is not usable.")
    if tools._explicit_proxy_applies("https", tools._pinned_netloc(host, port)):
        client = httpx.AsyncClient(timeout = _POLL_TIMEOUT)
        return client, client.build_request("GET", url)
    ok, _, addresses = await asyncio.to_thread(
        tools._resolve_with_budget, host, port or 443, time.monotonic() + 30.0, None
    )
    if not ok or not addresses:
        raise Unreachable("The provider's link to the clip could not be opened.")
    client = httpx.AsyncClient(transport = _file_transport(), trust_env = False, timeout = _POLL_TIMEOUT)
    return client, client.build_request(
        "GET",
        httpx.URL(url).copy_with(host = addresses[0]),
        headers = {"Host": tools._pinned_netloc(host, port)},
        extensions = {"sni_hostname": host},
    )


def _file_transport() -> httpx.AsyncBaseTransport:
    return httpx.AsyncHTTPTransport(trust_env = False)


async def _save_link(
    client: Any,
    url: str,
    dest: Path,
    *,
    signed: bool = False,
) -> None:
    """``signed``: the link carries its own token, and the key must not go with it."""
    from core.inference import external_provider

    for _ in range(5):
        session: Optional[httpx.AsyncClient] = None
        try:
            own = not signed and _origin(url) == _origin(client.base_url)
            if own:
                http = external_provider._client()
                headers = client._auth_headers()
                headers.pop("Content-Type", None)
                request = http.build_request("GET", url, headers = headers, timeout = _POLL_TIMEOUT)
            else:
                http, request = await _public_request(url)
                session = http
            reply = await http.send(request, stream = True, follow_redirects = False)
            try:
                if reply.is_redirect:
                    url = urljoin(url, reply.headers.get("location", ""))
                    continue
                if reply.status_code != 200:
                    raise Unreachable(
                        f"The provider's file server answered HTTP {reply.status_code}."
                    )
                size = 0
                with open(dest, "wb") as out:
                    async for chunk in reply.aiter_bytes():
                        size += len(chunk)
                        if size > CLIP_MAX_BYTES:
                            raise HostedVideoError("The clip is too large to download.")
                        out.write(chunk)
                return
            finally:
                await reply.aclose()
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise Unreachable(f"The download stopped ({type(exc).__name__}).") from None
        except ValueError:
            raise HostedVideoError("The provider's link to the clip is not usable.") from None
        finally:
            if session is not None:
                await session.aclose()
    raise HostedVideoError("The provider's link to the clip redirects too many times.")


async def fetch(client: Any, spec: HostedVideoModel, report: Report, dest: Path) -> None:
    if report.data:
        if len(report.data) > _REPLY_MAX_BYTES:
            raise HostedVideoError("The clip is too large to download.")
        try:
            data = report.data.partition(",")[2] if report.data.startswith("data:") else report.data
            await asyncio.to_thread(lambda: dest.write_bytes(base64.b64decode(data)))
        except (binascii.Error, ValueError):
            raise HostedVideoError("The provider's clip could not be read.") from None
        return
    if report.file:
        state = await _ask(client, "GET", f"/files/{report.file}", {})
        if state.get("state") == "FAILED":
            raise _refusal(state.get("error"))
        if state.get("state") not in (None, "ACTIVE"):
            raise Unreachable("The provider is still preparing the file.")
        await _save_link(client, _url(client, f"/files/{report.file}:download?alt=media"), dest)
        return
    if not report.url:
        raise HostedVideoError("The provider finished without a clip.")
    await _save_link(client, str(report.url), dest, signed = spec.api == "vercel")


_PRICES_URL = "https://openrouter.ai/api/v1/videos/models"
_PRICES_KEPT_S, _PRICES_RETRY_S, _PRICES_WAIT_S = 6 * 3600.0, 300.0, 2.0
_prices: tuple[float, dict[str, dict]] = (0.0, {})


def _second_price(skus: Mapping[str, Any], resolution: str, sound: bool) -> Optional[float]:
    audio = "with_audio" if sound else "without_audio"
    for name, unit in (
        (f"duration_seconds_{audio}", 1.0),
        ("duration_seconds", 1.0),
        ("cents_per_video_output_second", 0.01),
        ("cents_per_second_output", 0.01),
    ):
        for sku in (f"{name}_{resolution.lower()}", name):
            try:
                price = float(skus[sku]) * unit
            except (KeyError, TypeError, ValueError):
                continue
            if 0 < price < 100:
                return round(price, 6)
    return None


async def _read_prices() -> None:
    from core.inference import external_provider

    global _prices
    _prices = (time.monotonic() + _PRICES_RETRY_S, _prices[1])
    try:
        reply = await external_provider._client().get(_PRICES_URL, timeout = 10.0)
        rows = reply.json()["data"] if reply.status_code == 200 else []
        found = {
            r["id"]: r["pricing_skus"] for r in rows if isinstance(r.get("pricing_skus"), dict)
        }
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return
    if found:
        _prices = (time.monotonic() + _PRICES_KEPT_S, found)


_reading_prices: Optional[asyncio.Task] = None


async def refresh_prices() -> None:
    global _reading_prices
    if time.monotonic() >= _prices[0]:
        if _reading_prices is None or _reading_prices.done():
            _reading_prices = asyncio.create_task(_read_prices())
        await asyncio.wait({_reading_prices}, timeout = _PRICES_WAIT_S)


def second_prices(spec: HostedVideoModel) -> dict[str, float]:
    skus = _prices[1].get(spec.id) if spec.api == "openrouter" else None
    options = {c.field: c.options for c in spec.choices}
    out = {}
    for resolution in options.get("resolution", ()) if skus else ():
        for audio in options.get("audio", ("on",)):
            price = _second_price(skus, resolution, audio != "off")
            if price is not None:
                out[f"{resolution}|{audio}"] = price
    return out


def probe(path: Path) -> dict[str, Any]:
    import av
    try:
        with av.open(str(path), container_options = {"protocol_whitelist": "file"}) as clip:
            if "mp4" not in clip.format.name.split(","):
                raise ValueError("not an MP4")
            stream = clip.streams.video[0]
            rate = float(stream.average_rate or stream.guessed_rate or 0)
            seconds = (
                float(stream.duration * stream.time_base)
                if stream.duration and stream.time_base
                else (clip.duration or 0) / 1_000_000
            )
            frames = stream.frames or sum(1 for p in clip.demux(stream) if p.size)
            if not (stream.width and stream.height and frames and (rate or seconds)):
                raise ValueError("no picture")
            return {
                "width": stream.width,
                "height": stream.height,
                "num_frames": frames,
                "fps": max(1, round(rate or frames / seconds)),
                "duration_s": round(seconds or frames / rate, 3),
                "has_audio": bool(clip.streams.audio),
            }
    except (av.error.FFmpegError, AttributeError, IndexError, ValueError) as exc:
        raise ValueError("The provider's file is not a playable MP4.") from exc
