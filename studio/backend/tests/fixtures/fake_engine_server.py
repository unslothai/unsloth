# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A stand-in OpenAI-compatible engine: answers with whatever text ``FAKE_ENGINE_REPLY`` holds, so
a test can make it leak a tool call as text the way a real engine's parser sometimes does."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(
        self,
        status,
        body,
        content_type = "application/json",
    ):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        return (
            not self.server.key or self.headers.get("Authorization") == "Bearer " + self.server.key
        )

    def do_GET(self):
        if self.path == "/health":
            health = os.environ.get("FAKE_ENGINE_HEALTH")
            return self._send(
                200,
                json.loads(health)
                if health
                else {"status": "ok", "service": "fake-engine", "loaded": True},
            )
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path == "/v1/models":
            return self._send(200, {"data": [{"id": self.server.model}]})
        if self.path.startswith("/props") and os.environ.get("FAKE_ENGINE_TEMPLATE"):
            return self._send(200, {"chat_template": os.environ["FAKE_ENGINE_TEMPLATE"]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        if self.path == "/tokenize":
            text = json.dumps(body.get("messages") or body.get("prompt") or "")
            return self._send(200, {"tokens": len(text.split())})
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": "not found"})
        with open(self.server.requests, "a", encoding = "utf-8") as log:
            log.write(json.dumps(body) + "\n")
        reply = os.environ.get("FAKE_ENGINE_REPLY", "Hello from the fake engine.")
        if any(m.get("role") == "tool" for m in body.get("messages") or ()):
            reply = os.environ.get("FAKE_ENGINE_FINAL", reply)
        if not body.get("stream"):
            message = {"role": "assistant", "content": reply}
            return self._send(
                200,
                {
                    "id": "fake-1",
                    "model": self.server.model,
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
                },
            )
        chunks = [
            {"id": "fake-1", "choices": [{"index": 0, "delta": {"content": reply[i : i + 11]}}]}
            for i in range(0, len(reply), 11)
        ]
        chunks.append(
            {"id": "fake-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        )
        chunks.append(
            {"id": "fake-1", "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7}}
        )
        data = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        self._send(200, data.encode(), "text/event-stream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type = int, required = True)
    parser.add_argument("--model", required = True)
    parser.add_argument("--requests", required = True)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.key = os.environ.get("FAKE_ENGINE_KEY", "")
    server.model = args.model
    server.requests = args.requests
    print("loading model", flush = True)
    server.serve_forever()
