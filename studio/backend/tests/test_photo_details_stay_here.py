# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import base64
import collections
import io
import json
import threading

import pytest
from PIL import Image, ImageChops, ImageCms, ImageDraw, PngImagePlugin

from core.inference.image_orientation import exif_upright
from core.inference.mcp_images import SENTINEL
from models.inference import ChatMessage
from routes import inference as routes

XMP = b'<x:xmpmeta xmlns:x="adobe:ns:meta/">SECRETPLACE</x:xmpmeta>'
ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
PROVIDERS = ["openai", "openai_codex", "anthropic", "gemini", "openrouter", "custom"]


def _exif(turn = 1):
    exif = Image.Exif()
    exif[0x010F], exif[0x0112] = "SECRETCAMERA", turn
    exif.get_ifd(0x8769)[0x9003] = "SECRET:12:20 18:04:11"
    exif.get_ifd(0x8825)[1] = "SECRETNORTH"
    return exif


def _scene(mode = "RGB", size = (96, 64)):
    image = Image.linear_gradient("L").resize(size).convert(mode)
    ImageDraw.Draw(image).rectangle((0, 0, 40, 20), fill = (220, 20, 20) if mode == "RGB" else None)
    return image


def _file(
    image = None,
    fmt = "JPEG",
    turn = 1,
    **extra,
) -> bytes:
    out = io.BytesIO()
    (image or _scene()).save(out, format = fmt, exif = _exif(turn), **extra)
    return out.getvalue()


def _url(raw: bytes, kind = "image/jpeg") -> str:
    return f"data:{kind};base64," + base64.b64encode(raw).decode()


def _raw(url: str) -> bytes:
    return base64.b64decode(url.partition(",")[2])


def _cleaned(raw: bytes) -> bytes:
    return _raw(routes.without_details(_url(raw)))


def _turned_photo(image, **extra) -> bytes:
    exif, out = Image.Exif(), io.BytesIO()
    exif[0x0112] = 6
    image.save(out, format = "JPEG", exif = exif, **extra)
    return out.getvalue()


def _open(raw: bytes):
    return Image.open(io.BytesIO(raw))


def _photo_message(url: str) -> ChatMessage:
    return ChatMessage(role = "user", content = [{"type": "image_url", "image_url": {"url": url}}])


def _sent(url: str, **kwargs) -> str:
    built = asyncio.run(
        routes._build_external_messages_async([_photo_message(url)], True, **kwargs)
    )
    return built[0]["content"][0]["image_url"]["url"]


@pytest.mark.parametrize("turn,size", [(1, (96, 64)), (6, (64, 96))])
@pytest.mark.parametrize("provider", [*PROVIDERS, "unsloth_studio", "claude_agent"])
def test_a_chat_photo_leaves_without_its_place_and_camera(provider, turn, size):
    photo = _file(turn = turn, comment = b"SECRET", xmp = XMP)
    assert b"SECRET" in photo
    raw = _raw(_sent(_url(photo), provider_type = provider))
    assert b"SECRET" not in raw and not _open(raw).getexif()
    assert _open(raw).size == size


def _tool_answer(photo: bytes, note: str = "") -> str:
    images = [{"data": base64.b64encode(photo).decode(), "mimeType": "image/jpeg", "name": "a.jpg"}]
    return "[1 image returned]\n" + SENTINEL + json.dumps(images) + note


@pytest.mark.parametrize("tool", ["mcp__photos__get", "read", "view_image"])
@pytest.mark.parametrize("provider", [*PROVIDERS, "unsloth_studio", "claude_agent"])
def test_a_photo_a_tool_opened_leaves_without_its_place(provider, tool):
    call = {"id": "c1", "type": "function", "function": {"name": tool, "arguments": "{}"}}
    messages = [
        ChatMessage(role = "assistant", content = "", tool_calls = [call]),
        ChatMessage(role = "tool", tool_call_id = "c1", content = _tool_answer(_file())),
        ChatMessage(role = "user", content = "Where is this?"),
    ]
    built = asyncio.run(
        routes._build_external_messages_async(messages, True, provider_type = provider)
    )
    assert SENTINEL not in json.dumps(built)
    (picture,) = [part for part in built[-1]["content"] if part["type"] == "image_url"]
    raw = _raw(picture["image_url"]["url"])
    assert b"SECRET" not in raw and not _open(raw).getexif()


@pytest.mark.parametrize(
    "text",
    [
        "\n" + SENTINEL,
        "\n" + SENTINEL + "[1, 2]",
        "\n" + SENTINEL + '{"data": "/9j/"}',
        "\n" + SENTINEL + '[{"data":"/9j/"}]',
        "\n" + SENTINEL + '[{"data": null}]',
    ],
)
def test_text_that_only_mentions_tool_pictures_stays_as_it_is(text):
    message = {"role": "tool", "content": text}
    assert routes.drop_photo_details([message]) == [{"role": "tool", "content": text}]


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_quoted_tool_answer_is_not_an_attachment(role):
    text = _tool_answer(_file())
    message = {"role": role, "content": text}
    routes.drop_photo_details(message)
    assert message["content"] == text


def test_tool_examples_are_not_attachments():
    answer = _tool_answer(_file())
    for text in (answer + "\n```", answer + "\nMore text", answer.replace("mimeType", "type")):
        message = {"role": "tool", "content": text}
        routes.drop_photo_details(message)
        assert message["content"] == text


def test_a_model_on_this_computer_gets_the_photo_as_it_is():
    url = _url(_file())
    assert _sent(url, provider_type = "custom", stays_here = True) == url


def test_photos_are_cleaned_off_the_event_loop(monkeypatch):
    seen = []
    clean = routes.drop_photo_details
    monkeypatch.setattr(
        routes,
        "drop_photo_details",
        lambda built: (seen.append(threading.current_thread()), clean(built)),
    )
    _sent(_url(_file()), provider_type = "openai")
    assert len(seen) == 1 and seen[0] is not threading.main_thread()


@pytest.mark.parametrize(
    "fmt,extra",
    [
        ("JPEG", {"xmp": XMP, "comment": b"SECRET", "progressive": True}),
        ("JPEG", {"xmp": XMP, "restart_marker_blocks": 1}),
        ("PNG", {}),
        ("WEBP", {"xmp": XMP, "lossless": True}),
    ],
)
def test_the_pixels_and_the_color_profile_stay(fmt, extra):
    before = _file(fmt = fmt, icc_profile = ICC, **extra)
    after = _cleaned(before)
    assert b"SECRET" in before and b"SECRET" not in after and len(after) < len(before)
    assert _open(after).tobytes() == _open(before).tobytes()
    assert _open(after).info["icc_profile"] == ICC


@pytest.mark.parametrize("fmt", ["PNG", "WEBP", "GIF"])
def test_transparency_and_movement_stay(fmt):
    frames = [Image.new("RGBA", (40, 30), (200, shade, 0, shade)) for shade in (0, 120, 255)]
    before = _file(frames[0], fmt, save_all = True, append_images = frames[1:], duration = 80, loop = 0)
    was, now = _open(before), _open(_cleaned(before))
    assert now.n_frames == was.n_frames == 3 and not now.getexif()
    for index in range(3):
        was.seek(index)
        now.seek(index)
        assert now.info.get("duration") == was.info.get("duration")
        assert now.convert("RGBA").tobytes() == was.convert("RGBA").tobytes()


def test_notes_in_a_png_stay_here():
    notes = PngImagePlugin.PngInfo()
    notes.add_text("Location", "SECRETPLACE")
    notes.add_itxt("XML:com.adobe.xmp", XMP.decode(), zip = False)
    after = _cleaned(_file(fmt = "PNG", pnginfo = notes))
    assert b"SECRET" not in after and _open(after).tobytes() == _scene().tobytes()


def test_gif_comments_and_xmp_stay_here():
    frames = [_scene(), Image.new("RGB", (96, 64), "red")]
    options = dict(save_all = True, append_images = frames[1:], duration = [80, 100], loop = 2)
    plain = _file(frames[0], "GIF", **options)
    tagged = _file(frames[0], "GIF", comment = b"SECRET" * 60, **options)
    xmp = b"!\xff\x0bXMP DataXMP" + XMP + b"\x01" + bytes(reversed(range(256))) + b"\0"
    photo = tagged[:-1] + xmp + b";"
    assert _open(photo).n_frames == 2 and b"SECRET" in photo
    assert _raw(_sent(_url(photo, "image/gif"), provider_type = "custom")) == plain


@pytest.mark.parametrize("turn", range(2, 9))
def test_a_turned_photo_arrives_upright_and_looks_the_same(turn):
    before = _file(turn = turn, icc_profile = ICC, quality = 93)
    after = _open(_cleaned(before))
    shown = exif_upright(_open(before))
    assert after.size == shown.size and not after.getexif()
    assert after.info["icc_profile"] == ICC
    worst = max(high for _, high in ImageChops.difference(after, shown).getextrema())
    assert worst <= 24


@pytest.mark.parametrize("packed", [{"optimize": True}, {"progressive": True}])
def test_a_turned_photo_never_grows_past_a_size_limit(packed):
    rows = Image.effect_noise((1, 512), 90).resize((768, 512)).convert("RGB")
    before = _turned_photo(rows, quality = 96, **packed)
    after = _cleaned(before)
    assert len(after) <= len(before)
    assert _open(after).size == (512, 768) and not _open(after).getexif()


def test_a_photo_that_only_fits_unturned_still_says_how_it_is_turned(monkeypatch):
    from core.inference import photo_details

    monkeypatch.setattr(photo_details, "_TURNED", collections.OrderedDict())
    monkeypatch.setattr(photo_details, "_turned", lambda *_: None)
    after = _cleaned(_file(turn = 6, comment = b"SECRET"))
    assert b"SECRET" not in after and dict(_open(after).getexif()) == {0x0112: 6}


def test_a_follow_up_does_not_turn_the_photo_again(monkeypatch):
    from core.inference import photo_details

    drawn = []
    turned = photo_details._turned
    monkeypatch.setattr(photo_details, "_TURNED", collections.OrderedDict())
    monkeypatch.setattr(
        photo_details, "_turned", lambda *photo: drawn.append(photo) or turned(*photo)
    )
    url = _url(_file(_scene(size = (128, 80)), turn = 6))
    first = routes.without_details(url)
    assert routes.without_details(url) == first and len(drawn) == 1
    monkeypatch.setattr(photo_details, "_TURNED_MAX_BYTES", 10)
    assert routes.without_details(_url(_file(turn = 6))) and not photo_details._TURNED


@pytest.mark.parametrize(
    "photo",
    [
        _file(turn = 6)[:-200],
        _file(fmt = "PNG", turn = 6),
        _file(Image.new("RGBA", (40, 30), (9, 9, 9, 90)), "PNG", turn = 6),
        _file(fmt = "WEBP", turn = 6),
    ],
    ids = ["cut off", "png", "clear png", "webp"],
)
def test_a_photo_that_is_not_redrawn_still_says_how_it_is_turned(photo):
    after = _cleaned(photo)
    assert b"SECRET" not in after and dict(_open(after).getexif()) == {0x0112: 6}


def test_what_a_phone_appends_to_a_photo_stays_here():
    photo = _file()
    after = _cleaned(photo + _file(comment = b"SECRET") + b"\0\0\0\x18ftypmp42SECRETCLIP")
    assert after == _cleaned(photo)


def test_a_damaged_photo_goes_out_as_damaged_as_it_was():
    photo = _file(comment = b"SECRET")
    cut = _cleaned(photo[:-120])
    assert b"SECRET" not in cut and photo[:-120].endswith(cut[-200:])
    table = photo.index(b"\xff\xdb")
    stray = photo[:table] + b"\0stray\0" + photo[table:]
    assert _open(_cleaned(stray)).tobytes() == _open(photo).tobytes()


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/a.jpg",
        "https://example.com/a;base64,/9j/4AAQ",
        "data:image/jpeg;base64,/9j/",
        "data:image/jpeg;base64,!!!",
        "data:image/gif;base64,R0lGODlhAQABAAAAACw=",
        "data:image/svg+xml,<svg/>",
        "",
    ],
)
def test_what_holds_no_photo_goes_out_as_it_was(url):
    assert routes.without_details(url) == url


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_a_photo_without_details_goes_out_as_it_was(fmt):
    out = io.BytesIO()
    _scene().save(out, format = fmt, icc_profile = ICC)
    url = _url(out.getvalue())
    assert routes.without_details(url) == url


@pytest.mark.parametrize(
    "spell",
    [
        lambda url: url.partition(",")[2],
        lambda url: url.replace("data:image/jpeg;base64", "DATA:image/jpeg;name=a.jpg;BASE64"),
        lambda url: url.replace("image/jpeg", "application/octet-stream"),
        lambda url: url.replace(";base64", ""),
        lambda url: url.rstrip("="),
        lambda url: "data:image/jpeg;base64," + url[23:].replace("+", "-").replace("/", "_"),
        lambda url: "\n".join(url[at : at + 76] for at in range(0, len(url), 76)),
    ],
    ids = ["bare", "head", "type", "no encoding", "unpadded", "urlsafe", "lines"],
)
def test_every_spelling_of_a_photo_is_cleaned(spell):
    photo = _file(_scene(size = (97, 61)), comment = b"SECRET")
    after = routes.without_details(spell(_url(photo)))
    assert _raw("," + after.rpartition(",")[2]) == _cleaned(photo)


def _box(
    kind: bytes,
    *parts: bytes,
    wide = False,
) -> bytes:
    body = b"".join(parts)
    if wide:
        return b"\0\0\0\x01" + kind + (16 + len(body)).to_bytes(8, "big") + body
    return (8 + len(body)).to_bytes(4, "big") + kind + body


def _clip(wide = False) -> bytes:
    times = bytes(4) + b"\xe2\x11\x22\x33" * 2 + b"rate"
    place = _box(b"\xa9xyz", b"\0\x15\x15\xc7SECRET+12.34-034.56/")
    track = _box(
        b"trak",
        _box(b"tkhd", times),
        _box(b"mdia", _box(b"mdhd", times), _box(b"minf", b"samples")),
        _box(b"udta", _box(b"name", b"SECRET")),
    )
    moov = _box(
        b"moov",
        *(_box(b"mvhd", times), track, _box(b"udta", place), _box(b"meta", b"SECRETKEYS")),
        wide = wide,
    )
    return b"".join(
        (_box(b"ftyp", b"qt  "), _box(b"mdat", b"FRAMES" * 9), moov, _box(b"uuid", b"SECRET" + XMP))
    )


@pytest.mark.parametrize("wide", [False, True])
def test_a_clip_loses_its_place_and_no_frame_moves(wide):
    before = _clip(wide)
    after = _raw(routes.without_details(_url(before, "video/mp4")))
    assert before.count(b"SECRET") == 5 and b"SECRET" not in after
    assert b"\xe2\x11\x22\x33" not in after
    assert len(after) == len(before) and after.index(b"FRAMES") == before.index(b"FRAMES")
    assert after.count(b"rate") == 3 and b"samples" in after


def test_file_level_location_is_removed_but_picture_index_stays():
    meta = _box(b"meta", bytes(4), _box(b"keys", b"com.apple.quicktime.location.ISO6709"))
    clip = _clip() + meta
    sent = _cleaned(clip)
    assert b"ISO6709" not in sent and len(sent) == len(clip)
    index = _box(b"meta", bytes(4), _box(b"pitm", bytes(4), b"\0\1"))
    picture = _box(b"ftyp", b"avif") + index + _box(b"mdat", b"pixels")
    assert _cleaned(picture) == picture
    assert _cleaned(picture + _box(b"moov")) == picture + _box(b"moov")


def test_a_clip_is_cleaned_before_it_is_made_smaller(monkeypatch):
    seen = []

    async def shrink(clip, _backend):
        seen.append(base64.b64decode(clip))
        return clip

    monkeypatch.setattr(routes, "_shrink_clip_for_llama", shrink)
    for clip in (_url(_clip(), "video/quicktime"), base64.b64encode(_clip()).decode()):
        sent = asyncio.run(routes._external_video_url(clip))
        assert sent.startswith("data:video/") and b"SECRET" not in _raw(sent)
    assert len(seen) == 2 and not any(b"SECRET" in raw for raw in seen)
