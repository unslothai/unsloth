# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fake FastFlowLM 1.0.18 for the real flm_host.py. Logs its serves and requests to FAKE_FLM_RECORD."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import select
import socket
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATE = Path(os.environ["FAKE_FLM_RECORD"])
MODELS = {
    "qwen3:0.6b": {"label": ["reasoning"], "footprint": 0.65},
    "qwen3-asr:1.7b": {"label": ["audio", "transcription"], "footprint": 3.6},
    "qwen3-tts:1.7b-customvoice": {"label": ["audio", "tts"], "footprint": 3.5},
    "qwen3-tts:1.7b-base": {"label": ["audio", "tts"], "footprint": 3.5},
}
VOICES = "vivian serena uncle_fu dylan eric ryan aiden ono_anna sohee".split()
LANGUAGES = (
    "auto chinese english japanese korean german french russian portuguese spanish italian".split()
)
# Frames of 80 ms at 24 kHz, four for each request.
SPEECH = b"\x10\x00" * 1920 * 4


def speech_problem(body: dict) -> str | None:
    """The refusals of 1.0.18 that Unsloth Studio could run into."""
    if body.get("voice", "vivian") not in VOICES:
        return f"Unknown voice '{body['voice']}'"
    if body.get("language", "auto") not in LANGUAGES:
        return f"Unknown language '{body['language']}'"
    if body.get("speed", 1.0) != 1.0:
        return "speed must be 1.0"
    if body.get("response_format", "wav") not in ("wav", "pcm"):
        return "response_format must be wav or pcm"
    if body.get("temperature", 0.9) <= 0:
        return "temperature must be greater than 0"
    if len(body["input"]) > 4096:
        return "input is longer than 4096 characters"
    if body["model"].endswith("-base"):
        if "ref_audio" not in body:
            return "ref_audio is required"
        with wave.open(io.BytesIO(base64.b64decode(body["ref_audio"]))) as clip:
            if not 0.5 <= clip.getnframes() / clip.getframerate() <= 30:
                return "ref_audio must be 0.5 to 30 seconds long"
    return None


def record(**row) -> None:
    with open(STATE / "requests.jsonl", "a", encoding = "utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def field(body: bytes, name: str) -> str | None:
    found = re.search(rb'name="%b"\r\n\r\n(.*?)\r\n--' % name.encode(), body, re.S)
    return found.group(1).decode() if found else None


def serve(args: list[str]) -> None:
    asr = args[args.index("--asr") + 1] if "--asr" in args else None
    speaks = any("tts" in arg for arg in args)
    record(serve = args)
    if speaks and (STATE / "tts_fails").exists():
        print("[ERROR]  Failed to load TTS model: out of NPU memory", flush = True)
        sys.exit(1)
    if asr and (STATE / "asr_fails").exists():
        print("[ERROR]  Failed to load ASR model: out of NPU memory", flush = True)
        sys.exit(1)
    if (STATE / "chat_fails").exists() and not args[0].startswith("-"):
        print("[ERROR]  Failed to load default model", flush = True)
        sys.exit(1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def reply(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self.reply(200, {"data": []})

        def hold(self) -> bool:
            """Works until the test releases it. False when the client hung up, as FastFlowLM checks."""
            while not (STATE / "release").exists():
                if select.select([self.connection], [], [], 0.05)[0]:
                    if not self.connection.recv(1, socket.MSG_PEEK):
                        return False
            return True

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/v1/audio/transcriptions":
                fields = {
                    k: field(raw, k) for k in ("model", "language", "prompt", "response_format")
                }
                record(transcription = fields, wav = b"RIFF" in raw)
                if (STATE / "hold_asr").exists() and not self.hold():
                    record(cancelled = self.path)
                    return
                self.reply(
                    200, {"text": " Hello from the NPU. ", "language": "english", "duration": 1.0}
                )
                return
            payload = json.loads(raw)
            if self.path == "/v1/audio/speech":
                record(speech = payload)
                problem = speech_problem(payload)
                if problem or not speaks:
                    self.reply(400, {"error": {"message": problem or "No TTS model is loaded"}})
                    return
                if (STATE / "hold_tts").exists() and not self.hold():
                    record(cancelled = self.path)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm")
                self.send_header("Content-Length", str(len(SPEECH)))
                ended = "false" if (STATE / "cut_short").exists() else "true"
                self.send_header("X-FLM-Audio-Ended", ended)
                self.end_headers()
                self.wfile.write(SPEECH)
                return
            record(chat = payload.get("model"))
            if (STATE / "hold_chat").exists():
                self.hold()
            self.reply(200, {"model": payload.get("model")})

    port = int(args[args.index("--port") + 1])
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


command, *rest = sys.argv[1:]
if command == "serve":
    serve(rest)
elif command == "list":
    installed = json.loads((STATE / "installed.json").read_text(encoding = "utf-8"))
    print(json.dumps({"models": [
        {"name": name, "installed": name in installed, **row} for name, row in MODELS.items()
    ]}))  # fmt: skip
elif command == "version":
    print('{"version": "1.0.18"}')
elif command == "validate":
    print('{"ready": true}')
