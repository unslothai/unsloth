# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A clip's settings inside its MP4. Only the ``moov`` header is rewritten, so the media bytes stay as they were."""

from __future__ import annotations

import json
import math
import struct
from typing import Any, BinaryIO, Iterator, Optional

from loggers import get_logger

logger = get_logger(__name__)

_COMMENT, _TITLE = b"\xa9cmt", b"\xa9nam"
_ROOT = "unsloth"
_TITLE_MAX = 120
_COMMENT_MAX = 1024 * 1024
_MOOV_MAX = 64 * 1024 * 1024
_BOXES_MAX = 20_000

_TEXT, _NAME = ("text", 100_000), ("text", 300)
# A connection's id and name are left out: they name the user's account at a provider.
_FIELDS: dict[str, tuple] = {
    "prompt": _TEXT,
    "negative_prompt": _TEXT,
    "width": ("int", 1, 16384),
    "height": ("int", 1, 16384),
    "num_frames": ("int", 1, 100_000),
    "fps": ("int", 1, 240),
    "duration_s": ("float", 0.0, 86_400.0),
    "steps": ("int", 1, 10_000),
    "guidance": ("float", 0.0, 1000.0),
    "guidance_2": ("float", 0.0, 1000.0),
    "flow_shift": ("float", 0.0, 1000.0),
    "applied_flow_shift": ("float", 0.0, 1000.0),
    "audio_flow_shift": ("float", 0.0, 1000.0),
    "seed": ("int", 0, 2**64 - 1),
    "has_audio": ("bool",),
    "conditioning": _NAME,
    "aspect_ratio": _NAME,
    "model": _NAME,
    "model_kind": _NAME,
    "gguf_filename": _NAME,
    "transformer_quant": _NAME,
    "text_encoder_quant": _NAME,
    "memory_mode": _NAME,
    "offload_policy": _NAME,
    "draft_decode": ("bool",),
    "baked_loras": ("names",),
    "connection_options": ("options",),
    "created_at": _NAME,
}


def _checked(value: Any, rule: tuple) -> Any:
    kind = rule[0]
    if kind == "text":
        return value if isinstance(value, str) and len(value) <= rule[1] else None
    if kind == "bool":
        return value if isinstance(value, bool) else None
    if kind == "names":
        if not isinstance(value, list):
            return None
        return [name for name in value[:64] if isinstance(name, str) and 0 < len(name) <= 300]
    if kind == "options":
        if not isinstance(value, dict):
            return None
        return {
            key: option
            for key, option in list(value.items())[:32]
            if isinstance(option, str) and len(key) <= 64 and len(option) <= 64
        }
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if not rule[1] <= value <= rule[2]:
        return None
    if kind == "float":
        return float(value)
    return int(value) if value == int(value) else None


def checked_settings(given: Any) -> dict[str, Any]:
    if not isinstance(given, dict):
        return {}
    out = {}
    for name, rule in _FIELDS.items():
        value = _checked(given.get(name), rule)
        if value is not None and value != "" and value != [] and value != {}:
            out[name] = value
    return out


def _shareable(meta: dict[str, Any]) -> dict[str, Any]:
    from core.inference.model_ids import public_model_id

    out = checked_settings(meta)
    for name in ("model", "gguf_filename"):
        if name in out:
            out[name] = public_model_id(out[name])
    if "gguf_filename" in out:
        out["gguf_filename"] = out["gguf_filename"].replace("\\", "/").rpartition("/")[2]
    if "baked_loras" in out:
        out["baked_loras"] = [public_model_id(name) for name in out["baked_loras"]]
    return out


def _box(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I4s", len(body) + 8, kind) + body


def _children(buf: bytes, start: int, end: int) -> Iterator[tuple[bytes, int, int, int]]:
    while start < end:
        if end - start < 8:
            if not any(buf[start:end]):
                return
            raise ValueError("truncated box")
        size, kind = struct.unpack_from(">I4s", buf, start)
        body = start + 8
        if size == 1:
            if end - start < 16:
                raise ValueError("truncated box")
            size, body = struct.unpack_from(">Q", buf, body)[0], start + 16
        elif size == 0:
            size = end - start
        if size < body - start or start + size > end:
            raise ValueError("box out of range")
        yield kind, start, body, start + size
        start += size


def _top_level(src: BinaryIO, size: int) -> list[tuple[bytes, int, int, int]]:
    out, at = [], 0
    while at < size:
        src.seek(at)
        head = src.read(16)
        if len(head) < 8:
            raise ValueError("truncated file")
        length, kind = struct.unpack_from(">I4s", head)
        body = at + 8
        if length == 1:
            if len(head) < 16:
                raise ValueError("truncated file")
            length, body = struct.unpack_from(">Q", head, 8)[0], at + 16
        elif length == 0:
            length = size - at
        if length < body - at or at + length > size or len(out) >= _BOXES_MAX:
            raise ValueError("box out of range")
        out.append((kind, at, body, at + length))
        at += length
    return out


_HDLR = _box(b"hdlr", bytes(8), b"mdirappl", bytes(9))


def _with_tags(udta: bytes, tags: dict[bytes, str]) -> bytes:
    items = [
        _box(kind, _box(b"data", struct.pack(">II", 1, 0), text.encode("utf-8")))
        for kind, text in tags.items()
    ]
    kept, done = [], False
    for kind, start, body, end in _children(udta, 0, len(udta)):
        itunes = kind == b"meta" and udta[body + 8 : body + 12] == b"hdlr"
        if not itunes or udta[body + 20 : body + 24] != b"mdir" or done:
            kept.append(udta[start:end])
            continue
        parts = []
        for child, at, inner, stop in _children(udta, body + 4, end):
            if child == b"ilst":
                items = [
                    udta[a:c] for name, a, _, c in _children(udta, inner, stop) if name not in tags
                ] + items
            else:
                parts.append(udta[at:stop])
        kept.append(_box(b"meta", udta[body : body + 4], *parts, _box(b"ilst", *items)))
        done = True
    if not done:
        kept.append(_box(b"meta", bytes(4), _HDLR, _box(b"ilst", *items)))
    return b"".join(kept)


def _move_chunks(moov: bytearray, after: int, delta: int, media: list[tuple[int, int]]) -> None:
    """An offset outside the media data raises ValueError: a layout not understood here is left alone."""

    def walk(start: int, end: int, path: tuple[bytes, ...]) -> None:
        for kind, _, body, stop in _children(moov, start, end):
            if path and kind == path[0]:
                walk(body, stop, path[1:])
            elif not path and kind in (b"stco", b"co64"):
                code, width = (">I", 4) if kind == b"stco" else (">Q", 8)
                count = struct.unpack_from(">I", moov, body + 4)[0]
                if body + 8 + count * width > stop:
                    raise ValueError("chunk table out of range")
                for at in range(body + 8, body + 8 + count * width, width):
                    offset = struct.unpack_from(code, moov, at)[0]
                    if not any(first <= offset < last for first, last in media):
                        raise ValueError("chunk outside the media data")
                    if offset >= after:
                        if width == 4 and offset + delta >= 2**32:
                            raise ValueError("32-bit chunk table is full")
                        struct.pack_into(code, moov, at, offset + delta)

    walk(0, len(moov), (b"trak", b"mdia", b"minf", b"stbl"))


def tagged_header(src: BinaryIO, meta: dict[str, Any]) -> Optional[tuple[int, int, bytes]]:
    """``(start, end, moov)`` to put in place of ``src[start:end]``, or None when it cannot be done safely."""
    try:
        settings = _shareable(meta)
        comment = json.dumps({_ROOT: settings}, ensure_ascii = False)
        if not settings or len(comment) > _COMMENT_MAX:
            return None
        tags = {_COMMENT: comment}
        if title := " ".join(settings.get("prompt", "").split()):
            tags[_TITLE] = title if len(title) <= _TITLE_MAX else f"{title[: _TITLE_MAX - 3]}..."
        size = src.seek(0, 2)
        boxes = _top_level(src, size)
        headers = [box for box in boxes if box[0] == b"moov"]
        # A fragmented file or a file-level item table points at absolute offsets this does not move.
        if len(headers) != 1 or any(box[0] in (b"moof", b"meta") for box in boxes):
            return None
        _, start, body, end = headers[0]
        if end - start > _MOOV_MAX:
            return None
        src.seek(body)
        old = src.read(end - body)
        kept, udta = [], b""
        for kind, at, inner, stop in _children(old, 0, len(old)):
            if kind == b"udta" and not udta:
                udta = old[inner:stop]
            else:
                kept.append(old[at:stop])
        moov = bytearray(b"".join([*kept, _box(b"udta", _with_tags(udta, tags))]))
        delta = len(moov) + 8 - (end - start)
        media = [(box[2], box[3]) for box in boxes if box[0] == b"mdat"]
        _move_chunks(moov, end, delta, media)
        return start, end, _box(b"moov", bytes(moov))
    except Exception as exc:  # noqa: BLE001 -- the settings are an extra; the clip itself must be saved
        logger.info("video_metadata.not_embedded: %s", type(exc).__name__)
        return None


_TAGS_MAX = 8 * 1024 * 1024
_OLD_QUICKTIME = (b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot")


def _container_tags(src: BinaryIO) -> dict[str, str]:
    src.seek(0)
    magic = src.read(12)
    if magic[4:8] == b"ftyp" or magic[4:8] in _OLD_QUICKTIME:
        container = "mp4"
    elif magic[:4] == b"\x1a\x45\xdf\xa3":
        container = "matroska"
    else:
        return {}
    import av

    src.seek(0)
    # The format is fixed and no protocol is open to it, so the file can only be read as what it says it is.
    options = {"protocol_whitelist": "none", "analyzeduration": "1", "probesize": "65536"}
    # Without a mode PyAV takes an upload's temporary file ("w+b") for one to write.
    given = {"mode": "r", "format": container, "container_options": options}
    try:
        opened = av.open(src, metadata_errors = "ignore", **given)
    except TypeError as exc:
        # PyAV 19 dropped the argument.
        if "metadata_errors" not in str(exc):
            raise
        opened = av.open(src, **given)
    with opened as clip:
        return {
            str(k).lower(): str(v) for k, v in clip.metadata.items() if len(str(v)) <= _TAGS_MAX
        }


def _json(text: Any) -> Any:
    try:
        return json.loads(text) if isinstance(text, str) else text
    except (ValueError, RecursionError):
        return None


def read_settings(src: BinaryIO) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    try:
        tags = _container_tags(src)
        comment = _json(tags.get("comment"))
        comment = comment if isinstance(comment, dict) else {}
        if settings := checked_settings(comment.get(_ROOT)):
            return settings, "unsloth"
        graph = _json(tags.get("prompt") or comment.get("prompt"))
        if settings := checked_settings(_comfy_settings(graph)):
            return settings, "comfyui"
    except Exception as exc:  # noqa: BLE001 -- a stranger's file: unreadable means no settings
        logger.info("video_metadata.unreadable: %s", type(exc).__name__)
    return None, None


_COMFY_SAMPLERS = (
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
    "WanVideoSampler",
)
_COMFY_TEXT = ("text", "t5xxl", "clip_l", "positive_prompt", "prompt", "value", "string")
_COMFY_MODEL = ("unet_name", "ckpt_name", "model_name", "model")
_COMFY_HOPS = 8


def _comfy_settings(graph: Any) -> dict[str, Any]:
    if not isinstance(graph, dict):
        return {}

    def inputs_of(link: Any) -> Optional[dict]:
        if not isinstance(link, list) or not link or not isinstance(link[0], (str, int)):
            return None
        node = graph.get(str(link[0]))
        inputs = node.get("inputs") if isinstance(node, dict) else None
        return inputs if isinstance(inputs, dict) else None

    def value(given: Any, names: tuple[str, ...]) -> Any:
        for _ in range(_COMFY_HOPS):
            linked = inputs_of(given)
            if linked is None:
                return None if isinstance(given, list) else given
            given = next((linked[name] for name in names if name in linked), None)
        return None

    def prompt_of(link: Any) -> Any:
        for _ in range(_COMFY_HOPS):
            linked = inputs_of(link)
            if linked is None:
                return None
            for name in _COMFY_TEXT:
                text = value(linked.get(name), _COMFY_TEXT)
                if isinstance(text, str) and text.strip():
                    return text
            # An image-to-video or conditioning node passes both prompts through: output 0 and output 1.
            side = "negative" if len(link) > 1 and link[1] == 1 else "positive"
            link = linked.get(side, linked.get("conditioning"))
        return None

    def first(names: tuple[str, ...], among: tuple[str, ...]) -> Any:
        for inputs in nodes:
            if any(name in inputs for name in among):
                found = next((value(inputs[n], (n, "value")) for n in names if n in inputs), None)
                if found is not None:
                    return found
        return None

    nodes, sampler, kind = [], None, None
    for node in list(graph.values())[:_BOXES_MAX]:
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        nodes.append(inputs)
        if sampler is None and node.get("class_type") in _COMFY_SAMPLERS:
            sampler, kind = inputs, node["class_type"]
    if sampler is None:
        return {}
    if kind == "SamplerCustomAdvanced":
        guider = inputs_of(sampler.get("guider")) or {}
        sampler = {
            "positive": guider.get("positive", guider.get("conditioning")),
            "negative": guider.get("negative"),
            "cfg": guider.get("cfg"),
            "model": guider.get("model"),
            "seed": sampler.get("noise"),
            "steps": (inputs_of(sampler.get("sigmas")) or {}).get("steps"),
        }
    out = {
        "prompt": prompt_of(sampler.get("positive", sampler.get("text_embeds"))),
        "negative_prompt": prompt_of(sampler.get("negative")),
        "seed": value(
            sampler.get("seed", sampler.get("noise_seed")), ("seed", "noise_seed", "value")
        ),
        "steps": value(sampler.get("steps"), ("steps", "value")),
        "guidance": value(sampler.get("cfg"), ("cfg", "value")),
        "width": first(("width",), ("length", "num_frames")),
        "height": first(("height",), ("length", "num_frames")),
        "num_frames": first(("length", "num_frames"), ("length", "num_frames")),
        "fps": first(("fps", "frame_rate"), ("fps", "frame_rate")),
    }
    link = sampler.get("model")
    for _ in range(_COMFY_HOPS):
        linked = inputs_of(link) or {}
        name = next((linked[n] for n in _COMFY_MODEL if isinstance(linked.get(n), str)), None)
        if name:
            out["model"] = name
            break
        link = linked.get("model")
    return out
