# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Probe only - scratch, not a keeper."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import remote_unsloth
from models.inference import ChatCompletionRequest

import routes.inference as ri
from test_remote_unsloth_connections import _HANDSHAKE


def _peer_handler():
    class _Peer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a) -> None:
            return

        def do_GET(self):
            body = json.dumps(_HANDSHAKE).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            body["_headers"] = {k.lower(): v for k, v in self.headers.items()}
            body["_path"] = self.path
            self.server.recorded.append(body)
            frames = []
            if self.headers.get("X-Unsloth-Events") == "1":
                frames.append(
                    {
                        "type": "generation_progress",
                        "phase": "prefill",
                        "processed": 4096,
                        "total": 54548,
                        "tok_per_s": 1163.0,
                        "time_ms": 3500,
                    }
                )
                frames.append(
                    {
                        "type": "generation_progress",
                        "phase": "decode",
                        "tokens": 42,
                        "tok_per_s": 51.0,
                        "draft_n": 34,
                        "draft_accepted": 25,
                    }
                )
            frames.append(
                {"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]}
            )
            if body.get("stream_options", {}).get("include_usage"):
                # A real peer reports figures only when the client asked for them.
                frames.append(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 54548,
                            "completion_tokens": 42,
                            "total_tokens": 54590,
                        },
                        "timings": {
                            "prompt_n": 54548,
                            "prompt_ms": 47000.0,
                            "predicted_n": 42,
                            "predicted_ms": 823.0,
                            "predicted_per_second": 51.0,
                            "draft_n": 34,
                            "draft_n_accepted": 25,
                        },
                    }
                )
            sse = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
            raw = sse.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return _Peer


def _plain_chat(provider_type, **fields):
    import routes.inference as ri
    from test_external_provider_sampling_over_the_wire import _run, _Server

    remote_unsloth._probe_cache.clear()
    frames, raw = [], []
    with _Server(handler = _peer_handler()) as server:
        payload = ChatCompletionRequest(
            provider_type = provider_type,
            provider_base_url = server.base_url,
            messages = [{"role": "user", "content": "hi"}],
            model = "unsloth/Qwen3-0.6B-GGUF",
            stream = True,
            stream_options = {"include_usage": True},
            session_id = "sess-1",
            **fields,
        )

        async def go():
            response = await ri._proxy_to_external_provider(payload, _request_plain())
            async for part in response.body_iterator:
                text = part.decode() if isinstance(part, bytes) else part
                raw.append(text)
                for line in text.split("\n"):
                    data = line[len("data:") :].strip() if line.startswith("data:") else ""
                    if data and data != "[DONE]":
                        frames.append(json.loads(data))

        _run(go)
        chats = [b for b in server.bodies if b["_path"].endswith("/chat/completions")]
        return frames, chats[-1], "".join(raw)


def _request_plain():
    from starlette.requests import Request
    async def receive():
        return {"type": "http.disconnect"}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"content-type", b"application/json"), (b"x-unsloth-events", b"1")],
            "query_string": b"",
        },
        receive,
    )


def test_probe_plain_remote_chat():
    frames, body, raw = _plain_chat(remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE)
    print("\n--- UPSTREAM BODY KEYS:", sorted(k for k in body if not k.startswith("_")))
    print("--- UPSTREAM x-unsloth-events:", body["_headers"].get("x-unsloth-events"))
    print("--- UPSTREAM stream_options:", body.get("stream_options"))
    print("--- FRAME TYPES SEEN BY CALLER:", [f.get("type") for f in frames])
    print("--- TIMINGS SEEN BY CALLER:", [f.get("timings") for f in frames if f.get("timings")])


def test_probe_plain_custom():
    frames, body, raw = _plain_chat("llama_cpp")
    print("\n--- CUSTOM UPSTREAM stream_options:", body.get("stream_options"))
    print("--- CUSTOM FRAME TYPES:", [f.get("type") for f in frames])
