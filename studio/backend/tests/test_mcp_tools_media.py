# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json

import pytest
from fastmcp.exceptions import ToolError
from pydantic import TypeAdapter, ValidationError

from studio_mcp import inputs, media
from studio_mcp.inputs import AudioInput, ImageInput, OptionalAudioInput, OptionalImageInput
from studio_mcp.outputs import ToolOutput

from .mcp_harness import (
    PNG,
    PNG_URL,
    bodies,
    file_spy,  # noqa: F401  (fixture)
    make_caller,
    run_tool,
)

LAN = {"public_base": "http://192.168.1.20:8888"}
TUNNEL = "https://abc-def.trycloudflare.com"
CLIP = "/v1/audio/gallery/clip-1/file"


@pytest.mark.parametrize(
    "caller,route_url,expected",
    [
        # Built from the outer request, never the host the forwarder used.
        (LAN, CLIP, f"http://192.168.1.20:8888{CLIP}"),
        (LAN, f"http://unsloth-mcp.invalid{CLIP}", f"http://192.168.1.20:8888{CLIP}"),
        (LAN, f"http://unsloth-mcp.invalid:80{CLIP}", f"http://192.168.1.20:8888{CLIP}"),
        (
            {},
            "/api/inference/images/gallery/i/file?thumb=1024",
            "http://127.0.0.1:8888/api/inference/images/gallery/i/file?thumb=1024",
        ),
        (
            {"public_base": "http://abc-def.trycloudflare.com", "cloudflare_url": TUNNEL},
            "/v1/videos/v1",
            f"{TUNNEL}/v1/videos/v1",
        ),
        # Another host keeps its own scheme while a tunnel is up.
        ({"cloudflare_url": TUNNEL}, "/v1/videos/v1", "http://127.0.0.1:8888/v1/videos/v1"),
        (
            {"public_base": "http://127.0.0.1:8888/studio"},
            CLIP,
            f"http://127.0.0.1:8888/studio{CLIP}",
        ),
    ],
)
def test_public_url(caller, route_url, expected):
    assert media.public_url(make_caller(**caller), route_url) == expected


@pytest.mark.parametrize(
    "route_url", ["/api/auth/api-keys", "/srv/gallery/x.png", "file:///srv/x.png"]
)
def test_non_media_links_are_refused(route_url):
    with pytest.raises(ToolError):
        media.public_url(make_caller(), route_url)


def test_gallery_paths_quote_the_id():
    assert media.image_gallery_path("a/b") == "/api/inference/images/gallery/a%2Fb/file"
    assert media.image_gallery_path("a", thumb = True).endswith("/a/file?thumb=1024")
    assert media.audio_gallery_path("c 1") == "/v1/audio/gallery/c%201/file"


def test_a_media_result_carries_the_output_as_json_text_first():
    class Out(ToolOutput):
        id: str

    result = media.media_result([media.image_content(b"png", "image/png")], Out(id = "a"))
    assert [c.type for c in result.content] == ["text", "image"]
    assert json.loads(result.content[0].text) == result.structured_content == {"id": "a"}


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"path": "/a", "data_url": "data:image/png;base64,AA=="},
        {"gallery_id": "a", "path": "/a"},
    ],
)
def test_an_image_input_takes_exactly_one_source(fields):
    with pytest.raises(ValidationError):
        ImageInput(**fields)


@pytest.mark.parametrize("bad_id", ["..", ".", "", "a/b", "a?x=1", "a\n", "a" * 129])
def test_an_image_input_rejects_invalid_gallery_id(bad_id):
    with pytest.raises(ValidationError):
        ImageInput(gallery_id = bad_id)


def test_an_oversized_file_is_refused_before_it_is_read(file_spy, tmp_path):
    path = tmp_path / "mcp-input-big.png"
    path.write_bytes(PNG + b"\x00" * 2048)
    with pytest.raises(ToolError, match = "larger than"):
        inputs.read_local(make_caller(), str(path), max_bytes = 1024)
    assert {kind for kind, _ in file_spy} == {"stat"}


def test_oversized_inline_data_is_refused_before_decoding(monkeypatch):
    decoded = []
    monkeypatch.setattr(inputs.base64, "b64decode", lambda *a, **k: decoded.append(a) or b"")
    with pytest.raises(ToolError, match = "larger than"):
        inputs.decode_base64("A" * 2000, 1024, "data_url")
    assert decoded == []


def test_blank_image_fields_count_as_not_given():
    image = ImageInput(path = "/a.png", data_url = "", gallery_id = "  ", video_id = "")
    assert image.model_dump(exclude_none = True) == {"path": "/a.png"}


BLANK_IMAGE = {"path": "", "data_url": "", "gallery_id": "", "video_id": ""}


BLANK_AUDIO = {
    key: ""
    for key in ("path", "data_base64", "filename", "input_id", "clip_id", "voice_id", "video_id")
}
OPTIONAL = [(OptionalImageInput, BLANK_IMAGE), (OptionalAudioInput, BLANK_AUDIO)]


@pytest.mark.parametrize("kind,blank", OPTIONAL)
def test_an_all_blank_optional_input_counts_as_omitted(kind, blank):
    detail = {"frame": "first"} if blank is BLANK_IMAGE else {"start_s": 0, "end_s": 0}
    for value in (None, "", {}, blank, dict.fromkeys(blank), {**blank, **detail}):
        assert TypeAdapter(kind).validate_python(value) is None


@pytest.mark.parametrize("kind,blank", OPTIONAL)
def test_an_optional_input_with_a_source_is_still_checked(kind, blank):
    adapter = TypeAdapter(kind)
    assert adapter.validate_python({**blank, "video_id": "abc"}).video_id == "abc"
    for wrong in (
        {"path": "/a", "video_id": "abc"},
        {"url": "https://example.com/a"},
        {**blank, "url": "https://example.com/a"},
        {"url": ""},
    ):
        with pytest.raises(ValidationError):
            adapter.validate_python(wrong)


@pytest.mark.parametrize(
    "kind,blank,detail",
    [
        (OptionalImageInput, BLANK_IMAGE, {"frame": "last"}),
        (OptionalImageInput, BLANK_IMAGE, {"frame": 3}),
        (OptionalAudioInput, BLANK_AUDIO, {"start_s": 4, "end_s": 8}),
    ],
)
def test_a_chosen_frame_or_cut_without_its_clip_is_refused(kind, blank, detail):
    """Dropped, the request to continue a clip would draw an unrelated one."""
    for value in ({**blank, **detail}, detail):
        with pytest.raises(ValidationError):
            TypeAdapter(kind).validate_python(value)


def test_a_filled_in_default_detail_goes_with_any_source():
    image = ImageInput(**{**BLANK_IMAGE, "gallery_id": "abc", "frame": "first"})
    assert image.model_dump(exclude_none = True) == {"gallery_id": "abc"}
    audio = AudioInput(**{**BLANK_AUDIO, "clip_id": "abc", "start_s": 0, "end_s": 0})
    assert audio.model_dump(exclude_none = True) == {"clip_id": "abc"}


GENERATE = "/api/inference/images/generate"
IMAGE_LISTS = [
    ("generate_image", {"prompt": "x", "init_image": PNG_URL}, "reference_images", GENERATE),
    ("generate_video", {"prompt": "x"}, "reference_images", "/v1/videos"),
    ("system_one", {"state": "x", "questions": {"q": {"type": "noul"}}}, "images", "/v1/systemone"),
]


@pytest.mark.parametrize("tool,args,field,route", IMAGE_LISTS)
def test_blank_entries_of_an_image_list_are_dropped(monkeypatch, tool, args, field, route):
    for images, kept in (([BLANK_IMAGE, {}], None), ([{**BLANK_IMAGE, **PNG_URL}, BLANK_IMAGE], 1)):
        sent = {**args, field: images}
        _result, studio = run_tool(monkeypatch, {}, tool, sent, fallback = {"id": "a"})
        (body,) = bodies(studio, route)
        assert len(body.get(field) or []) == (kept or 0)


@pytest.mark.parametrize("audio", [{}, {"clip_id": ""}, BLANK_AUDIO])
def test_a_required_audio_input_still_needs_a_source(monkeypatch, audio):
    result, studio = run_tool(monkeypatch, {}, "transcribe", {"audio": audio}, fallback = {})
    assert result["isError"] is True and studio.state.calls == []
    assert "Give exactly one of path" in result["content"][0]["text"]


def test_blank_audio_inputs_of_a_speak_call_are_left_out(monkeypatch):
    inputs = dict.fromkeys(("reference", "source", "emotion", "target"), BLANK_AUDIO)
    args = {"workflow": "speak", "text": "Hi", "mode": "", "cancel_id": "", **inputs}
    _result, studio = run_tool(monkeypatch, {}, "generate_audio", args, fallback = {})
    (body,) = bodies(studio, "/v1/audio/run")
    assert body["inputs"] == {} and "mode" not in body
