# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fake lemond 11.9.0 that logs each request to cache/requests.jsonl; accepts LemonadeServer args."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CATALOG = [
    {
        "id": "qwen3-0.6b-FLM",
        "checkpoint": "qwen3:0.6b",
        "labels": ["reasoning", "chat"],
        "size": 0.66,
        "max_context_window": 40960,
    },
    {
        "id": "qwen3-it-4b-FLM",
        "checkpoint": "qwen3-it:4b",
        "labels": ["tool-calling", "chat"],
        "size": 3.1,
        "max_context_window": 40960,
    },
    {
        "id": "gemma3-4b-FLM",
        "checkpoint": "gemma3:4b",
        "labels": ["vision", "chat"],
        "size": 4.5,
        "max_context_window": 131072,
    },
    {
        "id": "qwen3.8-mtp-27b-FLM",
        "checkpoint": "qwen3.8-mtp:27b",
        "labels": ["vision", "reasoning", "tool-calling", "chat"],
        "size": 18.1,
        # config.json's max_position_embeddings; FastFlowLM's engine stops at 8192.
        "max_context_window": 262144,
    },
    {
        "id": "d3-edge-FLM",
        "checkpoint": "d3:edge",
        "labels": ["decision", "chat"],
        "size": 0.58,
    },
    {
        "id": "qwen3.5-oga-hipep-9b-FLM",
        "checkpoint": "qwen3.5-oga-hipep:9b",
        "labels": ["vision", "reasoning", "tool-calling", "chat"],
        "size": 9.0,
    },
    {
        # FastFlowLM 1.0.17 adds rerankers; lemond labels them chat too.
        "id": "qwen3-reranker-8b-FLM",
        "checkpoint": "qwen3-reranker:8b",
        "labels": ["reranking", "chat"],
        "size": 5.98,
    },
    {
        # FastFlowLM 1.0.18 adds text-to-speech.
        "id": "qwen3-tts-1.7b-base-FLM",
        "checkpoint": "qwen3-tts:1.7b-base",
        "labels": ["tts", "chat"],
        "size": 3.5,
    },
    {
        "id": "embed-gemma-300m-FLM",
        "checkpoint": "embed-gemma:300m",
        "labels": ["embeddings"],
        "size": 0.62,
    },
    {
        "id": "Qwen3-0.6B-GGUF",
        "checkpoint": "unsloth/Qwen3-0.6B-GGUF:Q4_0",
        "labels": ["chat"],
        "recipe": "llamacpp",
    },
]


# Lemonade's ryzenai-llm (ONNX Runtime GenAI) rows, as server_models.json lists them; only with
# FAKE_LEMOND_ONNX=1, so the FastFlowLM tests see the catalog they always did.
ONNX_CATALOG = [
    {
        "id": "Qwen3-4B-Hybrid",
        "checkpoint": "amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid",
        "labels": ["chat", "reasoning"],
        "size": 5.17,
    },
    {
        "id": "Llama-3.2-1B-Instruct-NPU",
        "checkpoint": "amd/Llama-3.2-1B-Instruct-onnx-ryzenai-npu",
        "labels": ["chat"],
        "size": 1.96,
    },
    {
        "id": "Qwen3-1.7B-NPU",
        "checkpoint": "amd/Qwen3-1.7B_rai_1.9.0_npu",
        "labels": ["chat", "reasoning"],
        "size": 2.66,
    },
    {
        "id": "Qwen2.5-0.5B-Instruct-CPU",
        "checkpoint": "amd/Qwen2.5-0.5B-Instruct-quantized_int4-float16-cpu-onnx",
        "labels": ["chat"],
        "size": 0.834,
    },
]


def _catalog() -> list[dict]:
    rows = [{"recipe": "flm", **row} for row in CATALOG]
    if os.environ.get("FAKE_LEMOND_ONNX") == "1":
        rows += [{"recipe": "ryzenai-llm", **row} for row in ONNX_CATALOG]
    return rows


def _flm_list_rows() -> list[dict]:
    """Rows `flm list` adds from an FLM_CONFIG_PATH catalog, installed when its files are on disk."""
    path = os.environ.get("FLM_CONFIG_PATH")
    if not path:
        return []
    listing = json.loads(Path(path).read_text(encoding = "utf-8"))
    root = Path(os.environ.get("FLM_MODEL_PATH", ".")) / listing.get("model_path", "models")
    rows = []
    for family, sizes in listing.get("models", {}).items():
        if not family.startswith("local-"):
            continue
        for size, entry in sizes.items():
            folder = root / entry["name"]
            rows.append(
                {
                    "id": f"{family}-{size}-FLM",
                    "checkpoint": f"{family}:{size}",
                    "labels": [*entry.get("label", []), "chat"],
                    "size": entry.get("footprint"),
                    "installed": all((folder / name).is_file() for name in entry["files"]),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cache_dir")
    parser.add_argument("config_dir")
    parser.add_argument("--port", type = int, required = True)
    parser.add_argument("--host", default = "127.0.0.1")
    parser.add_argument("--no-broadcast", action = "store_true")
    parser.add_argument("--log-file", default = "auto")
    args = parser.parse_args()

    if os.environ.get("FAKE_LEMOND_IGNORE_SIGTERM") == "1":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    key = os.environ.get("LEMONADE_API_KEY", "")
    cache = Path(args.cache_dir)
    record = cache / "requests.jsonl"
    cache.mkdir(parents = True, exist_ok = True)
    (cache / "hf_hub_cache.txt").write_text(os.environ.get("HF_HUB_CACHE", ""), encoding = "utf-8")
    downloaded = set(json.loads(os.environ.get("FAKE_LEMOND_DOWNLOADED", "[]")))
    flm_rows = _flm_list_rows()
    downloaded.update(row["id"] for row in flm_rows if row.pop("installed"))
    loaded: dict[str, dict] = {}
    recipes: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a) -> None:
            return

        def _send(self, status: int, body) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if self.path == "/live":
                return True
            if self.headers.get("Authorization") != f"Bearer {key}":
                self._send(401, {"error": "Invalid or missing API key"})
                return False
            return True

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            with open(record, "a", encoding = "utf-8") as handle:
                handle.write(json.dumps({"path": self.path, "body": body}) + "\n")
            return body

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            if self.path == "/live":
                self._send(200, {"status": "ok"})
            elif self.path == "/v1/health":
                self._send(
                    200,
                    {
                        "status": "ok",
                        "all_models_loaded": [
                            {
                                "model_name": name,
                                "device": "npu",
                                "loaded": True,
                                "recipe": recipes.get(name, "flm"),
                                "recipe_options": options,
                            }
                            for name, options in loaded.items()
                        ],
                    },
                )
            elif self.path.startswith("/v1/models"):
                if os.environ.get("FAKE_LEMOND_MODELS_FAILS") == "1":
                    self._send(200, {"status": "error", "message": "catalog unavailable"})
                    return
                self._send(
                    200,
                    {
                        "data": [
                            {**row, "downloaded": row["id"] in downloaded}
                            for row in [*_catalog(), *({"recipe": "flm", **r} for r in flm_rows)]
                        ]
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            body = self._body()
            name = body.get("model_name")
            if self.path == "/v1/install" and body.get("recipe") == "ryzenai-llm":
                if os.environ.get("FAKE_LEMOND_ONNX_INSTALL_ERROR"):
                    message = os.environ["FAKE_LEMOND_ONNX_INSTALL_ERROR"]
                    self._send(500, {"error": {"message": message}})
                    return
                server_dir = cache / "bin" / "ryzenai-server" / "npu"
                server_dir.mkdir(parents = True, exist_ok = True)
                (server_dir / "ryzenai-server.exe").write_bytes(b"")
                self._send(200, {"status": "success", "recipe": "ryzenai-llm", "backend": "npu"})
            elif self.path == "/v1/install":
                time.sleep(float(os.environ.get("FAKE_LEMOND_INSTALL_SECONDS", "0")))
                flm = cache / "bin" / "flm" / "npu" / "flm"
                flm.parent.mkdir(parents = True, exist_ok = True)
                report = os.environ.get("FAKE_FLM_VALIDATE", '{"ready": true}')
                pause = os.environ.get("FAKE_FLM_VALIDATE_SECONDS", "0")
                version = os.environ.get("FAKE_FLM_VERSION", "")
                answer_version = (
                    f'[ "$1" = version ] && {{ echo \'{{"version": "{version}"}}\'; exit 0; }}\n'
                    if version
                    else ""
                )
                flm.write_text(
                    f'#!/bin/sh\n{answer_version}[ "$1" = validate ] && sleep {pause}\n'
                    f"echo '{report}'\n",
                    encoding = "utf-8",
                )
                flm.chmod(0o755)
                if os.environ.get("FAKE_LEMOND_INSTALL_ERROR"):
                    self._send(500, {"error": {"message": os.environ["FAKE_LEMOND_INSTALL_ERROR"]}})
                    return
                self._send(200, {"status": "success", "recipe": "flm", "backend": "npu"})
            elif self.path == "/v1/pull":
                pull = os.environ.get("FAKE_LEMOND_PULL")
                if pull == "error":
                    self._send(200, {"status": "error", "message": "disk full"})
                    return
                progress = 'data: {"file":"model.q4nx","file_index":2,"total_files":4,"percent":40,"bytes_downloaded":4,"bytes_total":10}\n\n'
                if pull == "truncated":
                    events = progress.encode()
                else:
                    downloaded.add(name)
                    events = (
                        progress + "event: complete\n"
                        'data: {"file":"","file_index":4,"total_files":4,"percent":100}\n\n'
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(events)))
                self.end_headers()
                self.wfile.write(events)
            elif self.path == "/v1/load":
                time.sleep(float(os.environ.get("FAKE_LEMOND_LOAD_SECONDS", "0")))
                if name not in downloaded:
                    self._send(404, {"error": {"message": f"Model '{name}' was not found."}})
                    return
                if name == os.environ.get("FAKE_LEMOND_LOAD_FAILS_FOR"):
                    message = os.environ.get("FAKE_LEMOND_LOAD_ERROR", "flm failed to start")
                    self._send(500, {"error": {"message": message}})
                    return
                recipe = next((row["recipe"] for row in _catalog() if row["id"] == name), "flm")
                if (
                    recipe == "ryzenai-llm"
                    and not (
                        cache / "bin" / "ryzenai-server" / "npu" / "ryzenai-server.exe"
                    ).is_file()
                ):
                    self._send(500, {"error": {"message": "ryzenai-server is not installed"}})
                    return
                loaded.clear()
                recipes.clear()
                # lemond fills in its 4096-token default when a load names no ctx_size.
                options = {"ctx_size": body.get("ctx_size") or 4096}
                if recipe == "flm":
                    options["flm_args"] = ""
                loaded[name] = options
                recipes[name] = recipe
                self._send(200, {"status": "success", "model_name": name, "recipe": recipe})
            elif self.path == "/v1/chat/completions":
                model = body.get("model")
                if model not in loaded:
                    self._send(404, {"error": {"message": f"Model '{model}' is not loaded."}})
                    return
                reply = f"Hello from {model} on {recipes.get(model, 'flm')}."
                if body.get("stream"):
                    chunks = [
                        {
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant", "content": reply}}
                            ]
                        },
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    ]
                    events = (
                        "".join(
                            "data: "
                            + json.dumps(
                                {
                                    "id": "chatcmpl-fake",
                                    "object": "chat.completion.chunk",
                                    "model": model,
                                    **chunk,
                                }
                            )
                            + "\n\n"
                            for chunk in chunks
                        )
                        + "data: [DONE]\n\n"
                    )
                    data = events.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                message = {"role": "assistant", "content": reply}
                self._send(
                    200,
                    {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11},
                    },
                )
            elif self.path == "/v1/unload":
                failure = os.environ.get("FAKE_LEMOND_UNLOAD_FAILS")
                if failure == "1":
                    self._send(500, {"error": {"message": "unload failed"}})
                    return
                if failure == "200":
                    self._send(200, {"status": "error", "message": "unload failed"})
                    return
                if name:
                    loaded.pop(name, None)
                else:
                    loaded.clear()
                self._send(200, {"status": "success"})
            elif self.path == "/v1/delete":
                if os.environ.get("FAKE_LEMOND_DELETE_FAILS") == "1":
                    self._send(200, {"status": "error", "message": "file in use"})
                    return
                downloaded.discard(name)
                self._send(200, {"status": "success", "message": f"Deleted model: {name}"})
            else:
                self._send(404, {"error": "not found"})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"fake lemond listening on {args.port}", flush = True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
