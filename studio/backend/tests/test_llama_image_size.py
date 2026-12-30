# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import collections
import io
from types import SimpleNamespace

import pytest
from PIL import Image

import routes.inference as inf
from core.inference.llama_cpp import LlamaCppBackend

QWEN = """
0.13.532.134 I load_hparams: projector:          qwen3vl_merger
0.13.532.136 I load_hparams: image_size:         768
0.13.532.138 I load_hparams: image_min_pixels:   8192
0.13.532.138 I load_hparams: image_max_pixels:   {}
"""
TILED = """
load_hparams: projector:          {}
load_hparams: image_size:         {}
load_hparams: image_max_pixels:   262144
load_hparams: preproc_tiles:      2 - {}
"""
QWEN_PIXELS = 2_166_784


def _backend(log = "", projector = "qwen3vl_merger", *, pixels = QWEN_PIXELS):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._process, backend._healthy = SimpleNamespace(poll = lambda: None), True
    backend._process.args = ["llama-server"]
    if pixels is not None:
        backend._process.args.extend(["--image-max-tokens", str(pixels // 32**2)])
    backend._stdout_lines = log.splitlines()
    backend._mmproj_projector_type, backend._extra_args = projector, None
    return backend


def _picture(size, mode = "RGB"):
    noise = Image.effect_noise((size[0] // 8, size[1] // 8), 60).resize(size)
    if mode == "I;16":
        return noise.convert("I").point(lambda v: v * 257).convert("I;16")
    if mode == "RGBA":
        noise = noise.convert("RGBA")
        noise.paste((0, 0, 0, 0), (0, 0, size[0] // 2, size[1]))
        return noise
    return noise.convert(mode)


def _encode(
    img,
    fmt = "JPEG",
    **options,
) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format = fmt, **options)
    return buf.getvalue()


def _data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


@pytest.fixture(autouse = True)
def _fresh_memo(monkeypatch):
    monkeypatch.setattr(inf, "_LLAMA_IMAGE_MEMO", collections.OrderedDict())
    monkeypatch.setattr(inf, "_llama_image_memo_chars", 0)


def _sent(raw: bytes, backend = None) -> bytes:
    body = inf._build_openai_passthrough_body(
        inf.ChatCompletionRequest(
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": _data_url(raw)}}],
                }
            ]
        ),
        llama_backend = _stub(backend or _backend()),
    )
    [part] = body["messages"][-1]["content"]
    return base64.b64decode(part["image_url"]["url"].partition(",")[2])


def _stub(backend, **fields):
    return SimpleNamespace(
        is_loaded = True,
        is_vision = True,
        supports_tools = False,
        _is_audio = False,
        model_identifier = "test-gguf",
        base_url = "http://llama.test",
        context_length = 32768,
        image_pixels_needed = getattr(backend, "image_pixels_needed", None),
        count_chat_tokens = lambda *_args, **_kwargs: 2,
        _request_reasoning_kwargs = lambda *_args, **_kwargs: None,
        **fields,
    )


def _open(raw: bytes):
    return Image.open(io.BytesIO(raw))


def test_a_phone_photo_is_sent_as_a_smaller_jpeg():
    raw = _encode(_picture((4032, 3024)), quality = 90)
    sent = _open(_sent(raw))
    assert (sent.format, sent.size) == ("JPEG", (2404, 1803))


def test_large_sixteen_bit_png_keeps_its_transparency_key():
    picture = Image.new("I;16", (4032, 3024), 30000)
    picture.putpixel((0, 0), 30001)
    raw = _encode(picture, "PNG", transparency = 30000)
    assert _sent(raw) == raw


@pytest.mark.parametrize("size", [(8000, 1000), (1000, 8000), (3840, 2160), (4000, 4000)])
@pytest.mark.parametrize("kept", [645_120, QWEN_PIXELS, 4_194_304])
def test_a_picture_never_drops_below_what_the_model_keeps(size, kept):
    width, height = inf._llama_image_size(size, _backend(pixels = kept).image_pixels_needed)
    assert width * height >= min(kept, size[0] * size[1])
    assert max(width, height) >= 2048 or (width, height) == size
    assert width / height == pytest.approx(size[0] / size[1], rel = 0.005)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
@pytest.mark.parametrize("size", [(2048, 1536), (2560, 1440), (1290, 2796)])
def test_a_picture_that_is_small_enough_is_sent_byte_for_byte(size, fmt):
    raw = _encode(_picture(size), fmt)
    assert _sent(raw) == raw


@pytest.mark.parametrize(
    "mode, fmt",
    [("RGB", "PNG"), ("L", "PNG"), ("P", "PNG"), ("1", "PNG"), ("I;16", "PNG"), ("RGBA", "PNG")]
    + [("P", "GIF"), ("RGB", "WEBP"), ("RGB", "TIFF"), ("CMYK", "JPEG"), ("L", "JPEG")],
)
def test_every_kind_of_large_picture_is_sent_as_a_smaller_jpeg(mode, fmt):
    picture = _picture((4032, 3024), mode)
    sent = _open(_sent(_encode(picture, fmt)))
    assert (sent.format, sent.size) == ("JPEG", (2404, 1803))
    expected = inf._mcp_flattened_rgb(picture).resize((9, 7), Image.Resampling.BOX)
    got = sent.convert("RGB").resize((9, 7), Image.Resampling.BOX)
    pairs = zip(got.tobytes(), expected.tobytes())
    assert max(abs(a - b) for a, b in pairs) <= 6


def test_only_the_first_frame_of_a_large_animation_is_sent():
    frames = [Image.new("RGB", (4032, 3024), colour) for colour in ("red", "blue")]
    raw = _encode(frames[0], "GIF", save_all = True, append_images = frames[1:])
    sent = _open(_sent(raw))
    assert sent.size == (2404, 1803)
    assert sent.getpixel((9, 9)) == pytest.approx((255, 0, 0), abs = 2)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_a_large_sideways_photo_arrives_upright(fmt):
    photo = Image.new("RGB", (4032, 3024), "blue")
    photo.paste("red", (0, 0, 2016, 3024))
    exif = photo.getexif()
    exif[0x0112] = 6
    sent = _open(_sent(_encode(photo, fmt, exif = exif)))
    assert (sent.format, sent.size) == ("JPEG", (1803, 2404))
    assert sent.getpixel((900, 100))[0] > 200 and sent.getpixel((900, 2300))[2] > 200
    assert sent.getexif().get(0x0112) in (None, 1)


def test_picture_tools_still_get_the_original():
    url = _data_url(_encode(_picture((4032, 3024))))
    part = {"type": "image_url", "image_url": {"url": url}}
    payload = inf.ChatCompletionRequest(messages = [{"role": "user", "content": [part]}])
    pixels = _backend().image_pixels_needed
    [message], _ = inf._openai_messages_for_gguf_chat(payload, True, image_pixels = pixels)
    sent = base64.b64decode(message["content"][0]["image_url"]["url"].partition(",")[2])
    assert _open(sent).size == (2404, 1803)
    assert inf._attached_pictures(payload) == (url,)


def test_the_same_photo_gives_the_same_bytes_after_a_restart():
    raw = _encode(_picture((4032, 3024)))
    first = _sent(raw)
    inf._LLAMA_IMAGE_MEMO.clear()
    assert _sent(raw) == first


def test_quiet_server_keeps_the_full_photo():
    raw = _encode(Image.new("RGB", (4096, 4096), "red"))
    assert _sent(raw, _backend("server is listening", "internvl")) == raw


@pytest.mark.parametrize("size", [(100000, 80), (80, 100000)])
def test_png_that_would_still_exceed_jpeg_dimensions_passes_through(size):
    raw = _encode(Image.new("L", size, 75), "PNG")
    assert _sent(raw) == raw


def test_a_model_that_keeps_more_gets_its_own_copy():
    raw = _encode(_picture((4032, 3024)))
    assert _open(_sent(raw)).size == (2404, 1803)
    assert _open(_sent(raw, _backend(pixels = 4_194_304))).size == (3344, 2508)
    assert _open(_sent(raw)).size == (2404, 1803)


@pytest.mark.parametrize(
    "backend, needed",
    [
        (_backend(), 2 * QWEN_PIXELS),
        (_backend(pixels = 4_194_304), 2 * 4_194_304),
        (_backend(QWEN.format(QWEN_PIXELS), pixels = None), None),
        (_backend("load_hparams: preproc_tiles: 2 - 36", "internvl"), None),
        (_backend(TILED.format("lfm2", 256, 10), "lfm2"), None),
        (_backend(TILED.format("internvl", 448, 36), "internvl"), None),
        (_backend("server is listening", "gemma3"), None),
        (_backend("server is listening", "step3vl"), None),
        (_backend("server is listening", "inkling"), None),
        (_backend(QWEN.format(3_211_264), "kimik31"), None),
    ],
)
def test_the_limit_is_read_from_the_running_server(backend, needed):
    assert backend.image_pixels_needed == needed


def test_a_restarted_server_is_read_again():
    backend = _backend()
    assert backend.image_pixels_needed == 2 * QWEN_PIXELS
    backend._stdout_lines = QWEN.format(4_194_304).splitlines()
    assert backend.image_pixels_needed == 2 * QWEN_PIXELS
    backend._process = SimpleNamespace(poll = lambda: None, args = ["llama-server", "--image-max-tokens", "4096"])
    assert backend.image_pixels_needed == 2 * 4_194_304


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
def test_every_chat_endpoint_sends_the_smaller_copy(monkeypatch, path):
    from auth.authentication import get_current_subject
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    seen = []

    def generate(**kwargs):
        seen.append(kwargs["messages"])
        yield "ok"

    backend = _stub(_backend(), generate_chat_completion = generate)
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: backend)
    app = FastAPI()
    app.include_router(inf.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"

    b64 = base64.b64encode(_encode(_picture((4032, 3024)))).decode("ascii")
    url = f"data:image/jpeg;base64,{b64}"
    source = {"type": "base64", "media_type": "image/jpeg", "data": b64}
    body = {
        "/v1/chat/completions": {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
            ]
        },
        "/v1/messages": {
            "max_tokens": 8,
            "messages": [{"role": "user", "content": [{"type": "image", "source": source}]}],
        },
        "/v1/responses": {
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": url}]}]
        },
    }[path]
    response = TestClient(app).post(path, json = body)
    assert response.status_code == 200, response.text
    [part] = [
        part
        for message in seen[-1]
        if isinstance(message["content"], list)
        for part in message["content"]
        if part["type"] == "image_url"
    ]
    raw = base64.b64decode(part["image_url"]["url"].partition(",")[2])
    assert _open(raw).size == (2404, 1803)


def test_explicit_vision_budget_does_not_depend_on_log_format():
    backend = _backend("server ready")
    backend._process.args = ["llama-server", "--image-max-tokens", "4096"]
    assert backend.image_pixels_needed == 2 * 4096 * 32**2
    backend._process = SimpleNamespace(args = ["llama-server", "--image-max-tokens=2048"])
    assert backend.image_pixels_needed == 2 * 2048 * 32**2
    backend._mmproj_projector_type = "minicpm_ocr_1_0"
    backend._process = SimpleNamespace(args = ["llama-server", "--image-max-tokens=256"])
    assert backend.image_pixels_needed is None
