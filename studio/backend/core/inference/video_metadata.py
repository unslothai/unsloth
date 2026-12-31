# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import math
import re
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
# No connection id or name: they name the user's account at a provider.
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


def _is_text(value: Any, longest: int) -> bool:
    if not isinstance(value, str) or len(value) > longest:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _checked(value: Any, rule: tuple) -> Any:
    kind = rule[0]
    if kind == "text":
        return value if _is_text(value, rule[1]) else None
    if kind == "bool":
        return value if isinstance(value, bool) else None
    if kind == "names":
        if not isinstance(value, list):
            return None
        return [name for name in value[:64] if name and _is_text(name, 300)]
    if kind == "options":
        if not isinstance(value, dict):
            return None
        return {
            key: option
            for key, option in list(value.items())[:32]
            if _is_text(key, 64) and _is_text(option, 64)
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
    try:
        settings = _shareable(meta)
        comment = json.dumps({_ROOT: settings}, ensure_ascii = False)
        if not settings or len(comment) > _COMMENT_MAX:
            return None
        # A join has a gallery title, but no generation recipe to restore.
        tags = {} if meta.get("joined_from") else {_COMMENT: comment}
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
    options = {"protocol_whitelist": "none", "analyzeduration": "1", "probesize": "65536"}
    # Mode "r": without it PyAV opens an upload's temporary file ("w+b") for writing.
    given = {"mode": "r", "format": container, "container_options": options}
    try:
        opened = av.open(src, metadata_errors = "ignore", **given)
    except TypeError as exc:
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


def read_settings(src: BinaryIO) -> tuple[Optional[dict[str, Any]], Optional[str], list[str]]:
    """The settings, whose they are, and what of a clip of another program does not come over."""
    try:
        tags = _container_tags(src)
        comment = _json(tags.get("comment"))
        comment = comment if isinstance(comment, dict) else {}
        if settings := checked_settings(comment.get(_ROOT)):
            return settings, "unsloth", []
        graph = _json(tags.get("prompt") or comment.get("prompt"))
        found = _comfy_settings(graph)
        if settings := checked_settings(found):
            return settings, "comfyui", _checked(found["notes"], ("names",))
    except Exception as exc:  # noqa: BLE001 -- a stranger's file: unreadable means no settings
        logger.info("video_metadata.unreadable: %s", type(exc).__name__)
    return None, None, []


_COMFY_SAMPLERS = (
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
    "WanVideoSampler",
)
# The same rules as parseComfyPrompt of the Images page; tests/fixtures/workflow_texts.json holds both to them.
_COMFY_TEXT = (
    *("text", "text_g", "t5xxl", "clip_g", "clip_l", "text_l", "mt5xl", "bert"),
    *("prompt", "positive_prompt"),
)
_COMFY_CARRIERS = ("text", "string", "value", "prompt", "source")
_COMFY_MODEL = ("unet_name", "ckpt_name", "model_name", "model")
_COMFY_HOPS = 8
_LORA_FILES = (".safetensors", ".gguf", ".ckpt", ".pt", ".bin")
_LORA_TAG = re.compile(r"<(?:lora|lyco|locon|loha|lokr):([^<>:]{1,300})", re.IGNORECASE)
_FILES_NAMED, _FILE_NAME_MAX = 16, 120


def _shortened(name: str) -> str:
    return name if len(name) <= _FILE_NAME_MAX else f"{name[: _FILE_NAME_MAX - 3]}..."


def _strength(given: Any) -> Optional[float]:
    known = isinstance(given, (int, float)) and not isinstance(given, bool) and abs(given) < 1e6
    return float(given) if known else None


def _comfy_settings(graph: Any) -> dict[str, Any]:
    if not isinstance(graph, dict):
        return {}

    def node_at(link: Any) -> dict:
        if not isinstance(link, list) or not link or not isinstance(link[0], (str, int)):
            return {}
        node = graph.get(str(link[0]))
        return node if isinstance(node, dict) and isinstance(node.get("inputs"), dict) else {}

    def source(link: Any) -> Any:
        """A switch with a readable setting stands for the input it lets through."""
        for _ in range(_COMFY_HOPS):
            node = node_at(link)
            if node.get("class_type") != "ComfySwitchNode":
                break
            on = node["inputs"].get("switch")
            if (setting := node_at(on)).get("class_type") == "PrimitiveBoolean":
                on = setting["inputs"].get("value")
            if not isinstance(on, bool):
                break
            link = node["inputs"].get("on_true" if on else "on_false")
        return link

    def inputs_of(link: Any) -> Optional[dict]:
        return node_at(source(link)).get("inputs")

    def is_wired(link: Any) -> bool:
        """Also to a damaged node, which gives no inputs."""
        link = source(link)
        return isinstance(link, list) and bool(link) and str(link[0]) in graph

    def value(given: Any, names: tuple[str, ...]) -> Any:
        for _ in range(_COMFY_HOPS):
            given = source(given)
            linked = inputs_of(given)
            if linked is None:
                return None if isinstance(given, list) else given
            given = next((linked[name] for name in names if name in linked), None)
        return None

    def text_at(given: Any, depth: int = 0) -> Optional[str]:
        """Only a text that arrives as it is written: a node that changes or generates it gives none."""
        given = source(given)
        if isinstance(given, str):
            return given
        node = node_at(given)
        if not node or depth > 6:
            return None
        inputs = node["inputs"]
        if node.get("class_type") == "StringConcatenate":
            parts = (inputs.get("string_a"), inputs.get("delimiter", ""), inputs.get("string_b"))
            texts = [text_at(part, depth + 1) for part in parts]
            if None in texts or sum(map(len, texts)) > _TEXT[1]:
                return None
            return "".join(texts)
        # ShowText saves what it last displayed beside the text it passes on.
        shown = node.get("class_type") == "ShowText|pysssss"
        carried = [
            (name, item)
            for name, item in inputs.items()
            if not isinstance(item, bool) and not (shown and re.fullmatch(r"text_\d+", name))
        ]
        if len(carried) != 1 or carried[0][0] not in _COMFY_CARRIERS:
            return None
        return text_at(carried[0][1], depth + 1)

    controls: dict[str, None] = {}

    def texts_of(link: Any, hops: list[int]) -> Optional[list[str]]:
        """The texts behind a conditioning, in order; None when the way to them is not certain."""
        while hops:
            hops.pop()
            link = source(link)
            node = node_at(link)
            if not node:
                return None
            inputs = node["inputs"]
            if node.get("class_type") == "ConditioningZeroOut":
                return []
            control = value(inputs.get("control_net"), ("control_net_name", "control_net"))
            if isinstance(control, str):
                controls[control] = None
            for pair in (
                ("conditioning_1", "conditioning_2"),
                ("conditioning_to", "conditioning_from"),
            ):
                if all(is_wired(inputs.get(side)) for side in pair):
                    both = [texts_of(inputs[side], hops) for side in pair]
                    return None if None in both else list(dict.fromkeys(both[0] + both[1]))
            # Two outputs: the first is the positive side, the second the negative one.
            output = (link[1] if len(link) > 1 else 0) or 0
            side, names = "", ()
            if output == 0:
                side, names = "positive", _COMFY_TEXT
            elif output == 1:
                side, names = "negative", ("negative_prompt",)
            written = [name for name in names if name in inputs]
            behind = inputs.get("conditioning", inputs.get(side))
            if not is_wired(behind):
                texts = [text_at(inputs[name]) for name in written]
                if not texts or None in texts:
                    return None
                return [next((text for text in texts if text.strip()), "")]
            if written:
                return None
            link = behind
        return None

    def read_texts(link: Any) -> Optional[list[str]]:
        texts = texts_of(link, [0] * 200)
        return None if texts is None else [text for text in texts if text.strip()]

    listed: set[int] = set()

    def loras_in(given: Any, key: str = "") -> list[str]:
        """The LoRAs that a loader of an add-on names, without those that are switched off."""
        is_lora = "lora" in key.lower()
        if isinstance(given, str):
            if is_lora and given.lower().endswith(_LORA_FILES):
                return [given]
            return [name.strip() for name in _LORA_TAG.findall(given)]
        if (linked := inputs_of(given)) is not None:
            if id(linked) in listed or not is_lora:
                return []
            listed.add(id(linked))
            return loras_in(linked, key)
        if isinstance(given, list):
            return [name for item in given for name in loras_in(item, key)]
        if not isinstance(given, dict) or given.get("on") is False or given.get("active") is False:
            return []
        names, count = [], given.get("lora_count")
        for name, item in given.items():
            number = re.search(r"_(\d{1,4})$", name)
            if number and given.get(f"switch_{number[1]}") == "Off":
                continue
            if number and isinstance(count, int) and int(number[1]) > count:
                continue
            names += loras_in(item, f"{key} {name}")
        return names

    walked: set[int] = set()
    loras: list[tuple[str, str]] = []

    def model_of(link: Any) -> Optional[str]:
        """The model file behind a sampler; the LoRAs on the way to it go into loras."""
        model, found = None, []
        while model is None and (node := node_at(source(link))) and id(node) not in walked:
            walked.add(id(node))
            inputs = node["inputs"]
            if node.get("class_type") not in ("LoraLoader", "LoraLoaderModelOnly"):
                found += [(name, "") for name in loras_in(inputs)]
            else:
                name = value(inputs.get("lora_name"), ("value",))
                weight = value(inputs.get("strength_model"), ("value",))
                if not isinstance(name, str):
                    found.append(("of a loader that could not be read", ""))
                elif weight != 0 or value(inputs.get("strength_clip"), ("value",)):
                    known = _strength(weight)
                    found.append((name, f"strength {known:g}, " if known else ""))
            model = next((inputs[n] for n in _COMFY_MODEL if isinstance(inputs.get(n), str)), None)
            link = inputs.get("model")
        loras.extend(reversed(found))
        return model

    def first(names: tuple[str, ...], among: tuple[str, ...]) -> Any:
        for inputs in nodes:
            if any(name in inputs for name in among):
                found = next((value(inputs[n], (n, "value")) for n in names if n in inputs), None)
                if found is not None:
                    return found
        return None

    nodes, sampler, kind, others = [], None, None, []
    for node in list(graph.values())[:_BOXES_MAX]:
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        nodes.append(inputs)
        if node.get("class_type") not in _COMFY_SAMPLERS:
            continue
        if sampler is None:
            sampler, kind = inputs, node["class_type"]
        else:
            others.append(inputs)
    if sampler is None:
        return {}
    if kind == "SamplerCustomAdvanced":
        guider = inputs_of(sampler.get("guider")) or {}
        sampler = {
            "positive": guider.get("positive", guider.get("conditioning")),
            "negative": guider.get("negative"),
            "cfg": guider.get("cfg", guider.get("video_cfg")),
            "model": guider.get("model"),
            "audio_cfg": guider.get("audio_cfg"),
            "seed": sampler.get("noise"),
            "steps": (inputs_of(sampler.get("sigmas")) or {}).get("steps"),
        }
    positive, negative = sampler.get("positive"), sampler.get("negative")
    if isinstance(embeds := source(sampler.get("text_embeds")), list) and embeds:
        # One output that carries both texts.
        positive, negative = embeds, [embeds[0], 1]
    guidance = value(sampler.get("cfg"), ("cfg", "value"))
    audio_guidance = _strength(value(sampler.get("audio_cfg"), ("value",)))
    texts, unwanted = read_texts(positive) or [], read_texts(negative)
    prompt = _checked("\n".join(texts), _TEXT)
    notes = []
    if not prompt:
        notes.append("prompt (no text could be read, the text in the box is kept)")
    elif len(texts) > 1:
        notes.append(f"prompt (joined from {len(texts)} texts of the workflow)")
    if unwanted is None and is_wired(negative) and (guidance, audio_guidance or 1) != (1, 1):
        notes.append("negative prompt (could not be read)")
    if audio_guidance is not None and audio_guidance != guidance:
        notes.append(f"audio guidance {audio_guidance:g} (there is no setting for it)")
    for name in list(controls)[:_FILES_NAMED]:
        notes.append(f"ControlNet {_shortened(name)} (not available for video)")
    out = {
        "prompt": prompt,
        "negative_prompt": "\n".join(unwanted or []),
        "seed": value(
            sampler.get("seed", sampler.get("noise_seed")), ("seed", "noise_seed", "value")
        ),
        "steps": value(sampler.get("steps"), ("steps", "value")),
        "guidance": guidance,
        "width": first(("width",), ("length", "num_frames")),
        "height": first(("height",), ("length", "num_frames")),
        "num_frames": first(("length", "num_frames"), ("length", "num_frames")),
        "fps": first(("fps", "frame_rate"), ("fps", "frame_rate")),
    }
    out["model"] = model_of(sampler.get("model"))
    for other in others:
        model_of(other.get("model", (inputs_of(other.get("guider")) or {}).get("model")))
    if out["model"] is None:
        named = {name for name, _ in loras}
        rest = [name for inputs in nodes for name in loras_in(inputs)]
        loras.extend((name, "") for name in dict.fromkeys(rest) if name not in named)
    for name, strength in loras[:_FILES_NAMED]:
        notes.append(f"LoRA {_shortened(name)} ({strength}add it by hand)")
    if len(loras) > _FILES_NAMED:
        notes.append(f"{len(loras) - _FILES_NAMED} more LoRAs (add it by hand)")
    out["notes"] = notes
    return out
