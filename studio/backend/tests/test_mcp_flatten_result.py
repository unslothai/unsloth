# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import mcp_client
from core.inference.mcp_client import (
    MAX_IMAGE_PAYLOAD_CHARS,
    MCP_IMAGES_SENTINEL,
    _flatten_result,
    call_tool_sync,
)
from core.inference.tool_loop_controller import is_tool_error, strip_result_for_model

PNG_B64 = "iVBORw0KGgoAAAANSUhEUg=="
WAV_B64 = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA="


def _text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type = "text", text = value)


def _image(data: str = PNG_B64, mime: str = "image/png") -> SimpleNamespace:
    return SimpleNamespace(type = "image", data = data, mimeType = mime)


def _audio(data: str = WAV_B64, mime: str = "audio/wav") -> SimpleNamespace:
    return SimpleNamespace(type = "audio", data = data, mimeType = mime)


def _blob_resource(
    data: str = PNG_B64,
    mime: str | None = "image/png",
    uri: str = "file:///out/gen.png",
) -> SimpleNamespace:
    return SimpleNamespace(
        type = "resource",
        resource = SimpleNamespace(uri = uri, mimeType = mime, blob = data),
    )


def _text_resource(text: str, mime: str = "text/plain") -> SimpleNamespace:
    return SimpleNamespace(
        type = "resource",
        resource = SimpleNamespace(uri = "file:///out/log.txt", mimeType = mime, text = text),
    )


def _resource_link(uri: str = "file:///out/gen.png", name = None) -> SimpleNamespace:
    return SimpleNamespace(type = "resource_link", uri = uri, name = name, mimeType = "image/png")


def _result(
    *blocks,
    is_error = False,
    structured = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        content = list(blocks),
        is_error = is_error,
        structured_content = structured,
    )


def test_text_only_result_unchanged():
    assert _flatten_result(_result(_text("hello"))) == "hello"


def test_image_only_result_keeps_image_and_notes_model():
    flat = _flatten_result(_result(_image()))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == "[1 image returned]"
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]


def test_text_plus_image_keeps_both():
    flat = _flatten_result(_result(_text("Took a screenshot"), _image()))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == "Took a screenshot\n[1 image returned]"
    assert json.loads(payload)[0]["mimeType"] == "image/png"


def test_multiple_images_pluralized():
    flat = _flatten_result(_result(_image(), _image(mime = "image/jpeg")))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert "[2 images returned]" in body
    assert [img["mimeType"] for img in json.loads(payload)] == ["image/png", "image/jpeg"]


def test_strip_result_for_model_drops_image_payload():
    flat = _flatten_result(_result(_text("Took a screenshot"), _image()))
    stripped = strip_result_for_model(flat)
    assert stripped == "Took a screenshot\n[1 image returned]"
    assert PNG_B64 not in stripped


def test_strip_preserves_literal_mcp_sentinel_in_text():
    # Tool text quoting the marker must not be truncated: the suffix is not a JSON image array.
    text = "before\n__MCP_IMAGES__: literal from source\nafter"
    assert strip_result_for_model(text) == text


def test_strip_preserves_non_image_json_after_marker():
    text = 'log line\n__MCP_IMAGES__:["not", "image", "dicts"]'
    assert strip_result_for_model(text) == text


def test_strip_removes_only_valid_terminal_envelope():
    text = (
        "Earlier mention: __MCP_IMAGES__: is documented here"
        "\n[1 image returned]"
        '\n__MCP_IMAGES__:[{"data": "AAAA", "mimeType": "image/png"}]'
    )
    assert strip_result_for_model(text) == (
        "Earlier mention: __MCP_IMAGES__: is documented here\n[1 image returned]"
    )


def test_strip_still_handles_images_and_rag_sentinels():
    assert strip_result_for_model('output\n__IMAGES__:["a.png"]') == "output"
    assert strip_result_for_model("answer\n__RAG_SOURCES__:[{}]") == "answer"


def test_error_result_keeps_error_prefix_and_images():
    flat = _flatten_result(_result(_text("boom"), _image(), is_error = True))
    assert flat.startswith("Error: boom")
    assert is_tool_error(flat)
    assert MCP_IMAGES_SENTINEL in flat


def test_image_only_error_no_longer_reports_no_content():
    flat = _flatten_result(_result(_image(), is_error = True))
    assert flat.startswith("Error: [1 image returned")
    assert "tool returned no content" not in flat


def test_oversized_image_omitted_with_note():
    huge = "A" * (MAX_IMAGE_PAYLOAD_CHARS + 1)
    flat = _flatten_result(_result(_image(data = huge)))
    assert flat == "[1 image omitted (too large)]"
    assert MCP_IMAGES_SENTINEL not in flat


def test_oversized_budget_shared_across_images():
    big = "A" * (MAX_IMAGE_PAYLOAD_CHARS - 10)
    flat = _flatten_result(_result(_image(data = big), _image()))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert "1 image returned" in body
    assert "1 image omitted (too large)" in body
    images = json.loads(payload)
    assert len(images) == 1 and images[0]["data"] == big


def test_audio_only_result_notes_the_attachment():
    assert (
        _flatten_result(_result(_audio()))
        == "[audio attachment (audio/wav) not shown to the model]"
    )


def test_text_plus_audio_keeps_text_and_appends_note():
    flat = _flatten_result(_result(_text("Recorded 1s"), _audio()))
    assert flat == "Recorded 1s\n[audio attachment (audio/wav) not shown to the model]"


def test_audio_mirrored_in_structured_content_is_not_dumped():
    structured = {"content": [{"type": "audio", "data": WAV_B64, "mimeType": "audio/wav"}]}
    flat = _flatten_result(_result(_audio(), structured = structured))
    assert flat == "[audio attachment (audio/wav) not shown to the model]"
    assert WAV_B64 not in flat


def test_image_mirrored_in_structured_content_is_not_dumped():
    structured = {"content": [{"type": "image", "data": PNG_B64, "mimeType": "image/png"}]}
    flat = _flatten_result(_result(_image(), structured = structured))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == "[1 image returned]"
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]
    assert PNG_B64 not in strip_result_for_model(flat)
    huge = "A" * (MAX_IMAGE_PAYLOAD_CHARS + 1)
    structured = {"content": [{"type": "image", "data": huge, "mimeType": "image/png"}]}
    assert _flatten_result(_result(_image(data = huge), structured = structured)) == (
        "[1 image omitted (too large)]"
    )


def test_image_and_audio_share_one_note():
    flat = _flatten_result(_result(_image(), _audio()))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == ("[1 image returned; audio attachment (audio/wav) not shown to the model]")
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]


def test_independent_structured_content_is_kept_beside_attachments():
    flat = _flatten_result(_result(_image(), structured = {"rows": 3, "max": 41.5}))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == '{"rows": 3, "max": 41.5}\n[1 image returned]'
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]
    assert _flatten_result(_result(_audio(), structured = {"duration_s": 1.0})) == (
        '{"duration_s": 1.0}\n[audio attachment (audio/wav) not shown to the model]'
    )


def test_zero_byte_attachments_are_noted():
    assert _flatten_result(_result(_audio(data = ""))) == (
        "[audio attachment (audio/wav) not shown to the model]"
    )
    assert (
        _flatten_result(
            _result(_blob_resource(data = "", mime = "text/csv", uri = "file:///out/empty.csv"))
        )
        == "[file attachment (text/csv) <file:///out/empty.csv> not shown to the model]"
    )


def test_partially_mirrored_structured_content_keeps_its_own_fields():
    structured = {
        "content": [{"type": "audio", "data": WAV_B64, "mimeType": "audio/wav"}],
        "duration_s": 1.0,
        "transcript": "hello",
    }
    flat = _flatten_result(_result(_audio(), structured = structured))
    assert flat == (
        '{"duration_s": 1.0, "transcript": "hello"}\n'
        "[audio attachment (audio/wav) not shown to the model]"
    )
    blob = _blob_resource(mime = "application/pdf", uri = "file:///out/report.pdf")
    mirrored = {
        "content": [
            {
                "type": "resource",
                "resource": {
                    "uri": "file:///out/report.pdf",
                    "mimeType": "application/pdf",
                    "blob": PNG_B64,
                },
            }
        ]
    }
    assert _flatten_result(_result(blob, structured = mirrored)) == (
        "[file attachment (application/pdf) <file:///out/report.pdf> not shown to the model]"
    )
    wrapped = {
        "type": "success",
        "content": [{"type": "audio", "data": WAV_B64, "mimeType": "audio/wav"}],
    }
    assert _flatten_result(_result(_audio(), structured = wrapped)) == (
        '{"type": "success"}\n[audio attachment (audio/wav) not shown to the model]'
    )
    nested = {"type": "success", "attachment": {"type": "audio", "data": WAV_B64}}
    assert _flatten_result(_result(_audio(), structured = nested)) == (
        '{"type": "success"}\n[audio attachment (audio/wav) not shown to the model]'
    )
    colocated = {"type": "audio", "data": WAV_B64, "mimeType": "audio/wav", "transcript": "hello"}
    assert _flatten_result(_result(_audio(), structured = colocated)) == (
        '{"transcript": "hello"}\n[audio attachment (audio/wav) not shown to the model]'
    )
    inner = {
        "content": [
            {
                "type": "resource",
                "resource": {
                    "uri": "file:///out/report.pdf",
                    "mimeType": "application/pdf",
                    "blob": PNG_B64,
                    "pages": 12,
                },
            }
        ]
    }
    assert _flatten_result(_result(blob, structured = inner)) == (
        '{"content": [{"resource": {"pages": 12}}]}\n'
        "[file attachment (application/pdf) <file:///out/report.pdf> not shown to the model]"
    )


def test_audio_only_error_keeps_error_prefix():
    flat = _flatten_result(_result(_audio(), is_error = True))
    assert flat == "Error: [audio attachment (audio/wav) not shown to the model]"
    assert is_tool_error(flat)


def test_structured_content_fallback_still_used():
    flat = _flatten_result(_result(structured = {"ok": True}))
    assert flat == '{"ok": true}'


def test_call_tool_sync_passes_raise_on_error_false_and_keeps_error_images(monkeypatch):
    # call_tool_sync must pass raise_on_error=False so is_error results reach _flatten_result.
    seen = {}

    class _FakeClient:
        async def call_tool(
            self,
            name,
            args,
            raise_on_error = True,
        ):
            seen["raise_on_error"] = raise_on_error
            return _result(_text("boom"), _image(), is_error = True)

    @contextlib.asynccontextmanager
    async def _fake_client(url, headers, use_oauth):
        yield _FakeClient()

    monkeypatch.setattr(mcp_client, "_client", _fake_client)
    out = call_tool_sync("http://x", None, "take_screenshot", {})

    assert seen["raise_on_error"] is False
    assert out.startswith("Error: boom")
    assert MCP_IMAGES_SENTINEL in out
    assert is_tool_error(out)


def test_stdio_session_call_also_passes_raise_on_error_false(monkeypatch):
    seen = {}

    class _FakeStdioClient:
        def __init__(self):
            self.connected = False
            self.transport = SimpleNamespace(_is_session_dead = lambda: False)

        async def __aenter__(self):
            self.connected = True
            return self

        async def __aexit__(self, *exc):
            self.connected = False

        def is_connected(self):
            return self.connected

        async def call_tool(
            self,
            name,
            args,
            raise_on_error = True,
        ):
            seen["raise_on_error"] = raise_on_error
            return _result(_text("boom"), _image(), is_error = True)

    monkeypatch.setattr(
        mcp_client, "_client", lambda url, headers, use_oauth = False: _FakeStdioClient()
    )
    try:
        out = call_tool_sync(
            "npx fake-stdio-server", None, "take_screenshot", {}, scope = "s=p:t=thread1"
        )
    finally:
        mcp_client.close_mcp_sessions()

    assert seen["raise_on_error"] is False
    assert out.startswith("Error: boom")
    assert MCP_IMAGES_SENTINEL in out
    assert is_tool_error(out)


def test_embedded_resource_image_is_rendered():
    flat = _flatten_result(_result(_blob_resource()))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == "[1 image returned]"
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]


def test_embedded_resource_image_shares_budget_with_image_content():
    flat = _flatten_result(_result(_text("rendered"), _image(), _blob_resource(mime = "image/webp")))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == "rendered\n[2 images returned]"
    assert [img["mimeType"] for img in json.loads(payload)] == ["image/png", "image/webp"]


def test_oversized_embedded_resource_image_omitted():
    huge = "A" * (MAX_IMAGE_PAYLOAD_CHARS + 1)
    assert _flatten_result(_result(_blob_resource(data = huge))) == "[1 image omitted (too large)]"


def test_embedded_text_resource_contributes_its_text():
    assert (
        _flatten_result(_result(_text_resource("saved to /out/gen.png"))) == "saved to /out/gen.png"
    )


def test_embedded_non_image_blob_notes_type_and_uri():
    flat = _flatten_result(
        _result(_blob_resource(mime = "application/pdf", uri = "file:///out/report.pdf"))
    )
    assert (
        flat
        == "[file attachment (application/pdf) <file:///out/report.pdf> not shown to the model]"
    )
    assert PNG_B64 not in flat


def test_embedded_blobs_are_noted_one_by_one():
    flat = _flatten_result(
        _result(
            _blob_resource(mime = "text/csv", uri = "file:///out/table.csv"),
            _blob_resource(mime = "application/zip", uri = "file:///out/archive.zip"),
        )
    )
    assert flat == (
        "[file attachment (text/csv) <file:///out/table.csv> not shown to the model; "
        "file attachment (application/zip) <file:///out/archive.zip> not shown to the model]"
    )


def test_resource_link_keeps_its_uri():
    assert _flatten_result(_result(_resource_link())) == "[resource: <file:///out/gen.png>]"
    assert _flatten_result(_result(_resource_link(name = "gen.png"))) == (
        "[resource: gen.png <file:///out/gen.png>]"
    )


def test_resource_link_does_not_displace_structured_content():
    flat = _flatten_result(_result(_resource_link(), structured = {"path": "/out/gen.png"}))
    assert flat == '[resource: <file:///out/gen.png>]\n{"path": "/out/gen.png"}'


def test_independent_structured_content_is_kept_beside_status_text():
    flat = _flatten_result(_result(_resource_link(), _text("done"), structured = {"total": 42}))
    assert flat == '[resource: <file:///out/gen.png>]\ndone\n{"total": 42}'
    flat = _flatten_result(_result(_text("42"), structured = {"temperatureF": "42"}))
    assert flat == '42\n{"temperatureF": "42"}'


def test_structured_content_keeps_the_tool_error_prefix():
    flat = _flatten_result(_result(_text("Error: request failed"), structured = {"code": "E_FAIL"}))
    assert flat == 'Error: request failed\n{"code": "E_FAIL"}'
    assert is_tool_error(flat)


def test_json_text_mirror_is_not_duplicated():
    flat = _flatten_result(
        _result(_text('{ "total": 42 }'), _text("done"), structured = {"total": 42})
    )
    assert flat == '{ "total": 42 }\ndone'


@pytest.mark.parametrize("value", [[{"name": "main", "protected": False}], [], 0, False, "ok"])
def test_unwrapped_json_mirror_is_not_duplicated(value):
    text = json.dumps(value)
    assert _flatten_result(_result(_text(text), structured = value)) == text


def test_unwrapped_split_list_only_drops_complete_mirrors():
    rows = [{"id": 1}, {"id": 2}]
    first, second = map(_text, map(json.dumps, rows))
    assert (
        _flatten_result(_result(first, second, structured = rows)) == f"{first.text}\n{second.text}"
    )
    assert _flatten_result(_result(first, structured = rows)) == f"{first.text}\n{json.dumps(rows)}"
    assert _flatten_result(_result(_text("[true]"), structured = [1])) == "[true]\n[1]"


@pytest.mark.parametrize(
    "connector, tool, payload, summary",
    [
        ("google-drive", "search_files", {}, "Google Drive returned 0 files on this page."),
        (
            "google-drive",
            "search_files",
            {"files": []},
            "Google Drive returned 0 files on this page.",
        ),
        (
            "google-drive",
            "list_recent_files",
            {"files": [{}]},
            "Google Drive returned 1 file on this page.",
        ),
        (
            "notion",
            "notion-search",
            {"results": [{}] * 7, "has_more": True},
            "Notion returned 7 results on this page.",
        ),
        ("notion", "notion-search", {"results": []}, "Notion returned 0 results on this page."),
        ("notion", "notion-search", {}, ""),
        ("notion", "notion-search", {"results": "bad"}, ""),
        ("google-drive", "search_files", {"error": "failed", "files": []}, ""),
        ("google-drive", "search_files", {"nextPageToken": "more"}, ""),
        ("google-drive", "get_file_metadata", {}, ""),
        ("dropbox", "search_files", {}, ""),
    ],
)
def test_chat_search_page_counts(monkeypatch, connector, tool, payload, summary):
    from core.inference.mcp_connectors import get_connector

    url = get_connector(connector).url
    text = json.dumps(payload)
    result = _result(_text(text), structured = payload)
    monkeypatch.setattr(mcp_client, "_call_session_tool", lambda *a, **kw: result)

    def call(endpoint):
        return call_tool_sync(endpoint, None, tool, {}, scope = "test")

    expected = f"{summary}\n{text}" if summary else text
    assert call(url) == expected
    assert call(url + "/other") == text
    result.structured_content = None
    assert call(url) == expected
    result.is_error = True
    assert call(url) == f"Error: {text}"


def test_json_wrapped_result_text_is_not_duplicated():
    for text, value in (
        ("[1, 2]", [1, 2]),
        ('{"count": 2}', {"count": 2}),
        ("8", 8),
        ("null", None),
    ):
        assert _flatten_result(_result(_text(text), structured = {"result": value})) == text


def test_json_boolean_and_number_are_distinct_results():
    text = '{"ok": true}'
    assert _flatten_result(_result(_text(text), structured = {"ok": 1})) == f'{text}\n{{"ok": 1}}'


def test_wrapped_list_mirrored_as_separate_blocks_is_not_duplicated():
    rows = '{"id": 1}\n{"id": 2}'
    structured = {"result": [{"id": 1}, {"id": 2}]}
    flat = _flatten_result(_result(*map(_text, rows.splitlines()), structured = structured))
    assert flat == rows


def test_a_partial_text_list_keeps_its_structured_result():
    first_row = '{"id": 1}'
    structured = {"result": [{"id": 1}, {"id": 2}]}
    assert (
        _flatten_result(_result(_text(first_row), structured = structured))
        == f"{first_row}\n{json.dumps(structured)}"
    )


def test_fastmcp_file_format_png_is_rendered():
    # fastmcp File(format='png') labels the blob application/png.
    flat = _flatten_result(_result(_blob_resource(mime = "application/png")))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body == "[1 image returned]"
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]


def test_application_image_subtypes_are_normalised():
    for mime, expected in (
        ("application/apng", "image/apng"),
        ("application/jpeg", "image/jpeg"),
        ("application/jpg", "image/jpeg"),
        ("application/webp", "image/webp"),
        ("application/GIF", "image/gif"),
        ("application/bmp", "image/bmp"),
        ("application/avif", "image/avif"),
        ("application/tif", "image/tiff"),
        ("application/tiff", "image/tiff"),
        ("application/ico", "image/vnd.microsoft.icon"),
        ("application/heic", "image/heic"),
        ("application/svg", "image/svg+xml"),
        ("application/svg+xml", "image/svg+xml"),
    ):
        flat = _flatten_result(_result(_blob_resource(mime = mime)))
        payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
        assert json.loads(payload) == [{"data": PNG_B64, "mimeType": expected}], mime


def test_blob_resource_without_mime_uses_uri_extension():
    flat = _flatten_result(_result(_blob_resource(mime = None)))
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]
    assert _flatten_result(_result(_blob_resource(mime = None, uri = "file:///out/report.pdf"))) == (
        "[file attachment <file:///out/report.pdf> not shown to the model]"
    )


def test_non_image_application_types_are_noted_not_rendered():
    for mime in ("application/pdf", "application/octet-stream", "application/json"):
        assert _flatten_result(_result(_blob_resource(mime = mime))) == (
            f"[file attachment ({mime}) <file:///out/gen.png> not shown to the model]"
        ), mime


def test_image_content_mime_is_passed_through_unchanged():
    flat = _flatten_result(_result(_image(mime = "image/png")))
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]


def test_mixed_case_image_mime_is_matched():
    for mime in ("IMAGE/PNG", "Image/Png", "image/PNG"):
        flat = _flatten_result(_result(_blob_resource(mime = mime)))
        payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
        assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}], mime


def test_mime_parameters_are_dropped_from_the_data_url_type():
    flat = _flatten_result(_result(_image(mime = "image/png; charset=binary")))
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]


def test_uri_query_and_fragment_are_not_part_of_the_name():
    # mimetypes read query/fragment before CPython 3.11.9/3.12.3/3.13 (gh-117217).
    for uri in (
        "file:///out/gen.png?download=1",
        "file:///out/gen.png#preview",
        "file:///out/gen.png?download=1#preview",
        "https://host/out/gen.png?sig=abc123",
    ):
        flat = _flatten_result(_result(_blob_resource(mime = None, uri = uri)))
        payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
        assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}], uri


def test_extension_only_in_the_query_is_not_an_image():
    for uri in ("file:///out/download?name=gen.png", "file:///out/download#gen.png"):
        assert _flatten_result(_result(_blob_resource(mime = None, uri = uri))) == (
            f"[file attachment <{uri}> not shown to the model]"
        ), uri


def test_data_uri_still_resolves_its_own_type():
    flat = _flatten_result(
        _result(_blob_resource(mime = None, uri = "data:image/png;base64,iVBORw0KGgo="))
    )
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]
    assert (
        _flatten_result(
            _result(_blob_resource(mime = None, uri = "data:application/pdf;base64,JVBERi0="))
        )
        == "[file attachment not shown to the model]"
    )


def test_a_bare_host_is_not_a_file_name():
    # urlsplit puts gen.png in netloc, not path; 3.10 guessed image/png from it.
    assert _flatten_result(_result(_blob_resource(mime = None, uri = "resource://gen.png"))) == (
        "[file attachment <resource://gen.png> not shown to the model]"
    )
    flat = _flatten_result(_result(_blob_resource(mime = None, uri = "resource://images/gen.png")))
    assert MCP_IMAGES_SENTINEL in flat


def test_malformed_image_types_never_reach_the_data_url():
    # Survivors are interpolated into data:<type>;base64, by the frontend.
    for mime in (
        "image/",
        "image//png",
        "image/*",
        "image/<script>",
        'image/png"',
        "image/png\nX-Injected: 1",
    ):
        flat = _flatten_result(_result(_blob_resource(mime = mime)))
        assert MCP_IMAGES_SENTINEL not in flat and "image attached" not in flat, mime


def test_unusual_but_valid_image_types_are_kept():
    for mime in ("image/svg+xml", "image/vnd.microsoft.icon", "image/x-icon", "image/jp2"):
        flat = _flatten_result(_result(_blob_resource(mime = mime)))
        payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
        assert json.loads(payload) == [{"data": PNG_B64, "mimeType": mime}], mime


def test_snake_case_mime_attribute_is_read_too():
    # mcp 2.x renames mimeType to mime_type and keeps camelCase only as an alias.
    block = SimpleNamespace(
        type = "resource",
        resource = SimpleNamespace(uri = "file:///out/gen.bin", mime_type = "image/png", blob = PNG_B64),
    )
    flat = _flatten_result(_result(block))
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/png"}]

    direct = SimpleNamespace(type = "image", data = PNG_B64, mime_type = "image/jpeg")
    flat = _flatten_result(_result(direct))
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/jpeg"}]


def test_registry_case_does_not_decide_whether_an_image_survives(monkeypatch):
    # Windows answers .jxl with image/JXL, Linux and macOS image/jxl; same type per RFC 9110.
    monkeypatch.setattr(
        mcp_client.mimetypes, "guess_type", lambda name, strict = True: ("image/JXL", None)
    )
    flat = _flatten_result(_result(_blob_resource(mime = "application/jxl")))
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": PNG_B64, "mimeType": "image/jxl"}]


# Unreal's CaptureViewport answers with the PNG inside JSON text rather than an image block.
BIG_PNG_B64 = PNG_B64 + "A" * 4096


def _unreal_capture(data: str = BIG_PNG_B64, mime: str = "image/png") -> str:
    return json.dumps(
        {"returnValue": {"image": {"mimeType": mime, "data": data}, "labels": ["Cube"]}}
    )


def test_image_inside_json_text_is_lifted_out_of_the_text():
    flat = _flatten_result(_result(_text(_unreal_capture())))
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert BIG_PNG_B64 not in body
    text, note = body.rsplit("\n", 1)
    assert note == "[1 image returned]"
    lifted = json.loads(text)["returnValue"]
    assert lifted["image"]["mimeType"] == "image/png"
    assert lifted["image"]["data"] == mcp_client._INLINE_IMAGE_PLACEHOLDER
    assert lifted["labels"] == ["Cube"]
    assert json.loads(payload) == [{"data": BIG_PNG_B64, "mimeType": "image/png"}]
    assert BIG_PNG_B64 not in strip_result_for_model(flat)


def test_image_inside_structured_content_preserves_status_and_link():
    flat = _flatten_result(
        _result(_text("Captured."), _resource_link(), structured = json.loads(_unreal_capture()))
    )
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body.startswith("Captured.\n[resource: <file:///out/gen.png>]\n")
    assert "Cube" in body
    assert BIG_PNG_B64 not in body
    assert json.loads(payload) == [{"data": BIG_PNG_B64, "mimeType": "image/png"}]


def test_inline_image_over_the_budget_still_leaves_the_text(monkeypatch):
    monkeypatch.setattr(mcp_client, "MAX_IMAGE_PAYLOAD_CHARS", 100)
    flat = _flatten_result(_result(_text(_unreal_capture())))
    assert MCP_IMAGES_SENTINEL not in flat
    assert BIG_PNG_B64 not in flat
    assert flat.endswith("[1 image omitted (too large)]")


def test_json_text_without_an_inline_image_is_untouched():
    other = [
        json.dumps({"mimeType": "application/pdf", "data": "J" * 4096}),
        json.dumps({"mimeType": "image/png", "data": "short"}) + " " * 2048,
        '{"mimeType": "image/png", "data": "' + "A" * 4096,  # not JSON: left as written
        "plain text " * 200 + '"mimeType"',
    ]
    for text in other:
        assert _flatten_result(_result(_text(text))) == text


def test_inline_image_mime_is_normalized_like_an_image_block():
    flat = _flatten_result(_result(_text(_unreal_capture(mime = "Image/PNG; q=1"))))
    payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1]
    assert json.loads(payload) == [{"data": BIG_PNG_B64, "mimeType": "image/png"}]


def test_lifted_image_follows_block_images_so_a_widget_keeps_its_own():
    # The widget seed byte-strips image blocks and refills them from the images list in order.
    flat = _flatten_result(
        _result(_text(_unreal_capture()), _image()), ui_resource_uri = "ui://scene/view"
    )
    payload = json.loads(flat.split("\n" + MCP_IMAGES_SENTINEL, 1)[1])
    assert [p["data"] for p in payload] == [PNG_B64, BIG_PNG_B64]


def test_inline_copy_of_an_image_block_is_not_added_twice():
    other = PNG_B64 + "B" * 4096
    flat = _flatten_result(
        _result(_image(BIG_PNG_B64), _text(_unreal_capture()), _text(_unreal_capture(other)))
    )
    body, payload = flat.split("\n" + MCP_IMAGES_SENTINEL, 1)
    assert body.endswith("[2 images returned]")
    assert [p["data"] for p in json.loads(payload)] == [BIG_PNG_B64, other]


def test_filesystem_style_content_mirror_is_not_duplicated():
    text = "line one\nline two"
    assert _flatten_result(_result(_text(text), structured = {"content": text})) == text
    extra = {"content": text, "size": len(text)}
    assert _flatten_result(_result(_text(text), structured = extra)) == f"{text}\n{json.dumps(extra)}"
    assert _flatten_result(_result(_text("ok"), structured = {"content": "other"})) == (
        'ok\n{"content": "other"}'
    )
