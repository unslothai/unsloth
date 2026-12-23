# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference.providers import get_provider_info, list_available_providers
from models.inference import ChatCompletionRequest

_SSE = (
    'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"a cat"}}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
).encode()
_PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


class _DeepSeekLikeServer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list = []

    def log_message(self, *args, **kwargs) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        self.seen.append((self.path, json.loads(self.rfile.read(length) or b"{}")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(_SSE)))
        self.end_headers()
        self.wfile.write(_SSE)


async def _chat(
    base_url: str,
    model: str,
    provider_type: str = "deepseek",
) -> str:
    import routes.inference as ri
    from starlette.requests import Request

    async def receive() -> dict:
        return {"type": "http.disconnect"}

    payload = ChatCompletionRequest(
        provider_type = provider_type,
        provider_base_url = base_url,
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": _PNG}},
                ],
            }
        ],
        model = model,
        stream = True,
    )
    request = Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "root_path": "",
            "scheme": "http",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        },
        receive,
    )
    response = await ri._proxy_to_external_provider(payload, request)
    return "".join([c if isinstance(c, str) else c.decode() async for c in response.body_iterator])


def _sent_user_content(model: str):
    _DeepSeekLikeServer.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _DeepSeekLikeServer)
    thread = threading.Thread(target = httpd.serve_forever, daemon = True)
    thread.start()
    loop = asyncio.new_event_loop()
    previous = ep_mod._http_client
    ep_mod._http_client = httpx.AsyncClient()
    try:
        streamed = loop.run_until_complete(
            _chat(f"http://127.0.0.1:{httpd.server_address[1]}/v1", model)
        )
        loop.run_until_complete(ep_mod._http_client.aclose())
    finally:
        ep_mod._http_client = previous
        loop.close()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout = 10)
    assert "a cat" in streamed
    [(path, body)] = _DeepSeekLikeServer.seen
    assert path == "/v1/chat/completions" and body["model"] == model
    [user] = [m for m in body["messages"] if m["role"] == "user"]
    return user["content"]


class _CustomGatewayServer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list = []
    models = {
        "data": [
            {"id": "acme/text:free", "architecture": {"input_modalities": ["text"]}},
            {"id": "acme/vision", "architecture": {"input_modalities": ["text", "image"]}},
        ]
    }

    def log_message(self, *args, **kwargs) -> None:
        return

    def do_GET(self) -> None:
        body = json.dumps(self.models).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        self.seen.append((self.path, json.loads(self.rfile.read(length) or b"{}")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(_SSE)))
        self.end_headers()
        self.wfile.write(_SSE)


def _sent_gateway_user_content(model: str):
    _CustomGatewayServer.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _CustomGatewayServer)
    thread = threading.Thread(target = httpd.serve_forever, daemon = True)
    thread.start()
    loop = asyncio.new_event_loop()
    previous = ep_mod._http_client
    previous_catalog = ep_mod._openrouter_catalog
    previous_locks = ep_mod._openrouter_catalog_locks
    previous_retry = ep_mod._openrouter_inputs_retry_at
    previous_refreshes = ep_mod._openrouter_refreshes
    ep_mod._http_client = httpx.AsyncClient()
    ep_mod._openrouter_catalog = {}
    ep_mod._openrouter_catalog_locks = {}
    ep_mod._openrouter_inputs_retry_at = {}
    ep_mod._openrouter_refreshes = {}
    try:
        streamed = loop.run_until_complete(
            _chat(f"http://127.0.0.1:{httpd.server_address[1]}/v1", model, "custom")
        )
        loop.run_until_complete(ep_mod._http_client.aclose())
    finally:
        ep_mod._http_client = previous
        ep_mod._openrouter_catalog = previous_catalog
        ep_mod._openrouter_catalog_locks = previous_locks
        ep_mod._openrouter_inputs_retry_at = previous_retry
        ep_mod._openrouter_refreshes = previous_refreshes
        loop.close()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout = 10)
    assert "a cat" in streamed
    posts = [
        (path, body)
        for path, body in _CustomGatewayServer.seen
        if path.endswith("/chat/completions")
    ]
    assert len(posts) == 1
    [user] = [m for m in posts[0][1]["messages"] if m["role"] == "user"]
    return user["content"]


def test_custom_gateway_text_only_model_gets_visible_placeholder():
    content = _sent_gateway_user_content("acme/text:free")
    assert "image_url" not in json.dumps(content)
    assert "What is in this image?" in content
    assert (
        "ERROR: Cannot read image (this model does not support image input). Inform the user."
        in content
    )


def test_custom_gateway_vision_model_still_receives_the_image():
    content = _sent_gateway_user_content("acme/vision")
    assert isinstance(content, list)
    assert {"type": "image_url", "image_url": {"url": _PNG}} in content


def test_deepseek_registry_marks_flash_vision_and_pro_text_only():
    deepseek = next(e for e in list_available_providers() if e["provider_type"] == "deepseek")
    assert deepseek["supports_vision"] is True
    vision = {m: c["vision"] for m, c in deepseek["model_capabilities"].items()}
    assert vision == {"deepseek-flash": True, "deepseek-v4-pro": False}


def test_deepseek_flash_sends_the_attached_image():
    content = _sent_user_content("deepseek-flash")
    assert isinstance(content, list)
    assert {"type": "image_url", "image_url": {"url": _PNG}} in content


def test_deepseek_v4_pro_gets_a_visible_placeholder_for_the_image():
    content = _sent_user_content("deepseek-v4-pro")
    assert "image_url" not in json.dumps(content)
    assert "What is in this image?" in content
    assert (
        "ERROR: Cannot read image (this model does not support image input). Inform the user."
        in content
    )


def test_caller_image_gate_honors_the_live_model_capabilities():
    from routes.inference import _external_reads_caller_images

    assert (
        _external_reads_caller_images(
            True, "acme/text", None, live_inputs = ["text"], provider_type = "custom"
        )
        is False
    )
    assert (
        _external_reads_caller_images(
            True, "acme/vision", None, live_inputs = ["text", "image"], provider_type = "custom"
        )
        is True
    )
    assert (
        _external_reads_caller_images(
            True, "acme/unknown", None, live_inputs = None, provider_type = "custom"
        )
        is True
    )


@pytest.mark.parametrize(
    "live_inputs, expected",
    [(["text"], False), (["text", "image"], True), (None, True)],
)
def test_custom_gateway_mcp_images_follow_live_modalities(live_inputs, expected):
    from routes.inference import _external_takes_mcp_images
    assert (
        _external_takes_mcp_images(
            "custom", True, "acme/model:free", get_provider_info("custom"), live_inputs = live_inputs
        )
        is expected
    )


@pytest.mark.parametrize(
    "model, expected",
    [("deepseek-flash", True), ("deepseek-v4-pro", False)],
)
def test_deepseek_mcp_pictures_follow_the_model(model, expected):
    from routes.inference import _external_takes_mcp_images
    info = get_provider_info("deepseek")
    assert _external_takes_mcp_images("deepseek", True, model, info) is expected


def test_caller_images_drop_only_for_a_registry_text_only_model():
    from routes.inference import _external_reads_caller_images

    info = {"model_capabilities": {"text": {"vision": False}, "vl": {"vision": True}}}
    assert _external_reads_caller_images(True, "text", info) is False
    assert _external_reads_caller_images(True, "vl", info) is True
    assert _external_reads_caller_images(True, "unlisted", info) is True
    assert _external_reads_caller_images(True, None, info) is True
    assert _external_reads_caller_images(True, "text", None) is True
    assert _external_reads_caller_images(False, "vl", info) is False
