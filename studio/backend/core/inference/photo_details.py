# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import collections
import hashlib
import io
import json
import re
import threading
import zlib
from typing import Any, Optional

from core.inference.mcp_images import SENTINEL, split_images, text_before_envelope

_PICTURE_FIELDS = {
    "image_url",
    "image_base64",
    "images",
    "init_image",
    "mask_image",
    "reference_images",
    "image",
    "input_image",
}

# What a picture needs to look the same. The rest can name the place, the time or the camera.
_JPEG_KEEP = {0xE0: b"JFIF\0", 0xE2: b"ICC_PROFILE\0", 0xEE: b"Adobe"}
_PNG_KEEP = {
    *(b"tRNS", b"bKGD", b"pHYs", b"acTL", b"fcTL", b"fdAT"),
    *(b"cHRM", b"gAMA", b"iCCP", b"sBIT", b"sRGB", b"cICP", b"mDCV", b"cLLI"),
}
_WEBP_KEEP = {b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP"}

# MP4 and MOV; older ones start without ftyp.
_CLIP_STARTS = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"meta", b"uuid", b"udta")

_EXIF = b"Exif\0\0"
_JPEG_MARKER = re.compile(rb"\xff[^\x00\xff]")
_JPEG_SCAN_END = re.compile(rb"\xff[^\x00\xff\xd0-\xd7]")


def _turn_only(exif: bytes) -> bytes:
    from PIL import Image

    read, kept = Image.Exif(), Image.Exif()
    try:
        read.load(exif)
        turn = read.get(0x0112)
    except Exception:  # noqa: BLE001 - a malformed block turns nothing
        return b""
    if turn not in range(2, 9):
        return b""
    kept[0x0112] = turn
    return kept.tobytes()[len(_EXIF) :]


def _jpeg(raw: bytes) -> bytes:
    out, at = [raw[:2]], 2
    rotate = False
    while found := _JPEG_MARKER.search(raw, at):
        marker, at = raw[found.end() - 1], found.end()
        if marker == 0xD9:
            # Phones append clips and more pictures here, each with details of its own.
            out.append(found[0])
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            out.append(found[0])
            continue
        end = at + max(2, int.from_bytes(raw[at : at + 2], "big"))
        if marker == 0xDA:
            scan_end = _JPEG_SCAN_END.search(raw, end)
            end = scan_end.start() if scan_end else len(raw)
        if marker == 0xE1 and raw.startswith(_EXIF, at + 2):
            if turn := _turn_only(raw[at + 2 : end]):
                rotate = True
                turn = _EXIF + turn
                out.append(b"\xff\xe1" + (len(turn) + 2).to_bytes(2, "big") + turn)
        elif not (0xE0 <= marker <= 0xEF or marker == 0xFE) or (
            marker in _JPEG_KEEP and raw.startswith(_JPEG_KEEP[marker], at + 2)
        ):
            out.append(raw[found.start() : end])
        at = end
    else:
        out.append(raw[at:])
    clean = b"".join(out)
    if rotate:
        try:
            return _upright(clean)
        except Exception:  # noqa: BLE001 - keep the orientation if decoding fails
            pass
    return clean


def _png(raw: bytes) -> bytes:
    out, at = [raw[:8]], 8
    while at + 8 <= len(raw):
        kind, end = raw[at + 4 : at + 8], at + 12 + int.from_bytes(raw[at : at + 4], "big")
        if kind == b"eXIf":
            if turn := _turn_only(raw[at + 8 : end - 4]):
                out += len(turn).to_bytes(4, "big"), kind, turn
                out.append(zlib.crc32(kind + turn).to_bytes(4, "big"))
        elif not kind[0] & 0x20 or kind in _PNG_KEEP:
            out.append(raw[at:end])
        if kind == b"IEND":
            break
        at = end
    return b"".join(out)


def _gif(raw: bytes) -> bytes:
    def palette_size(flags: int) -> int:
        return 6 << (flags & 7) if flags & 0x80 else 0

    at = 13 + palette_size(raw[10])
    out = [raw[:at]]
    while at < len(raw):
        start, kind = at, raw[at]
        if kind == 0x3B:
            return b"".join(out) + b";"
        if kind == 0:
            at += 1
            continue
        if kind == 0x2C:
            # Image descriptor, optional local palette and LZW code size.
            at += 11 + palette_size(raw[at + 9])
            keep = True
        elif kind == 0x21:
            label = raw[at + 1]
            at += 2
            keep = label in (0x01, 0xF9) or (
                label == 0xFF
                and raw[at + 1 : at + 12] in (b"NETSCAPE2.0", b"ANIMEXTS1.0", b"ICCRGBG1012")
            )
        else:
            return raw
        while raw[at]:
            at += 1 + raw[at]
        at += 1
        if keep:
            out.append(raw[start:at])
    return b"".join(out)


def _webp(raw: bytes) -> bytes:
    out, at, turned = [], 12, 0
    while at + 8 <= len(raw):
        kind, size = raw[at : at + 4], int.from_bytes(raw[at + 4 : at + 8], "little")
        end = at + 8 + size + size % 2
        if kind == b"EXIF":
            if turn := _turn_only(raw[at + 8 : end]):
                turned = 0x08
                out.append(kind + len(turn).to_bytes(4, "little") + turn)
        elif kind in _WEBP_KEEP:
            out.append(raw[at:end])
        at = end
    if out and out[0].startswith(b"VP8X"):
        out[0] = out[0][:8] + bytes([out[0][8] & ~0x0C | turned]) + out[0][9:]
    body = b"WEBP" + b"".join(out)
    return b"RIFF" + len(body).to_bytes(4, "little") + body


# A chat sends its photos again with every question.
_TURNED: "collections.OrderedDict[bytes, bytes]" = collections.OrderedDict()
_TURNED_MAX_BYTES = 64 * 1024 * 1024
_TURNED_LOCK = threading.Lock()


def _upright(raw: bytes) -> bytes:
    from PIL import Image

    key = hashlib.sha256(raw).digest()
    with _TURNED_LOCK:
        if key in _TURNED:
            _TURNED.move_to_end(key)
            return _TURNED[key]
    with Image.open(io.BytesIO(raw)) as image:
        turned = _turned(image, len(raw)) or raw
    with _TURNED_LOCK:
        _TURNED[key] = turned
        while sum(map(len, _TURNED.values())) > _TURNED_MAX_BYTES:
            _TURNED.popitem(last = False)
    return turned


def _turned(image: Any, size: int) -> Optional[bytes]:
    from PIL import JpegImagePlugin

    from core.inference.image_orientation import exif_upright

    upright = exif_upright(image)
    tables = [list(image.quantization[key]) for key in sorted(image.quantization)]
    if upright.size != image.size:
        # Turned with the picture, or it loses more than it has to.
        tables = [[table[i % 8 * 8 + i // 8] for i in range(64)] for table in tables]
    # Some cameras pack tighter than Pillow does at first, and providers limit the size.
    for optimize, coarser in ((False, 1), (True, 1), (True, 1.2), (True, 1.5)):
        out = io.BytesIO()
        upright.save(
            out,
            format = "JPEG",
            qtables = [[min(255, round(step * coarser)) for step in table] for table in tables],
            subsampling = JpegImagePlugin.get_sampling(image),
            icc_profile = image.info.get("icc_profile"),
            progressive = bool(image.info.get("progressive")),
            optimize = optimize,
        )
        if out.tell() <= size:
            return out.getvalue()
    return None


def _boxes(data: bytes | bytearray, at: int, end: int):
    while at + 8 <= end:
        size, body = int.from_bytes(data[at : at + 4], "big"), at + 8
        if size == 1:
            size, body = int.from_bytes(data[at + 8 : at + 16], "big"), at + 16
        stop = min(at + size, end) if size else end
        if stop < body:
            return
        yield bytes(data[at + 4 : at + 8]), at, body, stop
        at = stop


def _blank_details(data: bytearray, at: int, end: int) -> None:
    for kind, start, body, stop in _boxes(data, at, end):
        if kind in (b"moov", b"trak", b"mdia"):
            _blank_details(data, body, stop)
        elif kind in (b"udta", b"meta", b"uuid"):
            # HEIF and AVIF use a file-level meta box to locate the primary picture.
            if kind == b"meta" and any(k == b"pitm" for k, *_ in _boxes(data, body + 4, stop)):
                continue
            # Blanked, not cut out: the index lists every frame by its position in the file.
            data[start + 4 : start + 8] = b"free"
            data[body:stop] = bytes(stop - body)
        elif kind in (b"mvhd", b"tkhd", b"mdhd"):
            times = 16 if data[body] else 8
            data[body + 4 : body + 4 + times] = bytes(times)


def _decoded(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate = True)
    except ValueError:
        plain = "".join(data.split()).rstrip("=").replace("-", "+").replace("_", "/")
        return base64.b64decode(plain + "=" * (-len(plain) % 4), validate = True)


def _clean(raw: bytes) -> bytes:
    if raw.startswith(b"\xff\xd8"):
        return _jpeg(raw)
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return _png(raw)
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return _gif(raw)
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return _webp(raw)
    if raw[4:8] in _CLIP_STARTS and any(k == b"moov" for k, *_ in _boxes(raw, 0, len(raw))):
        data = bytearray(raw)
        _blank_details(data, 0, len(data))
        return bytes(data)
    return raw


def without_details(url: str) -> str:
    head, comma, data = url.rpartition(",")
    if head and head.lstrip()[:5].lower() != "data:":
        return url
    try:
        raw = _decoded(data)
        clean = _clean(raw)
    except Exception:  # noqa: BLE001 - what can't be read goes out as it came
        return url
    return url if clean == raw else head + comma + base64.b64encode(clean).decode("ascii")


# Another Unsloth gets a tool's pictures inside the text of its answer.
def _tool_text(text: str) -> str:
    shown, images = split_images(text)
    if not images:
        return text
    clean = [{**image, "data": without_details(image["data"])} for image in images]
    if clean == images:
        return text
    head = text_before_envelope(text)
    notes = shown[len(head.rstrip()) :]
    return head + "\n" + SENTINEL + json.dumps(clean) + notes


# Changes a request in place, wherever its pictures are.
def drop_photo_details(value: Any, picture: bool = False) -> Any:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "content" and value.get("role") == "tool" and isinstance(item, str):
                value[key] = _tool_text(item)
            else:
                value[key] = drop_photo_details(item, picture or key in _PICTURE_FIELDS)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = drop_photo_details(item, picture)
    elif picture and isinstance(value, str):
        return without_details(value)
    return value
