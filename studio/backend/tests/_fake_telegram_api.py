# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A local stand-in for the Telegram Bot API, for end-to-end tests of the claw's Telegram channel."""

from __future__ import annotations

import email.parser
import email.policy
import itertools
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

OWNER_ID = 5550001
STRANGER_ID = 5550999

_BOT = {"id": 777000111, "is_bot": True, "first_name": "Claw", "username": "fake_claw_bot"}
_UPLOADS = {"sendPhoto", "sendDocument", "sendAnimation", "sendVideo", "sendAudio", "sendVoice"}


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


def serve(respond: Callable[[BaseHTTPRequestHandler, bytes], Optional[tuple[int, Any]]]) -> _Server:
    """Answer each request with respond's (status, JSON or bytes); None means it wrote the answer."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                answer = respond(self, raw)
            except Exception as exc:
                answer = 500, {"ok": False, "description": repr(exc)}
            if answer is None:
                return
            code, body = answer
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_POST = do_GET

    server = _Server(("127.0.0.1", 0), Handler)
    server.base = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target = server.serve_forever, args = (0.02,), daemon = True).start()
    return server


class FakeTelegram:
    def __init__(self, token: str, upload_dir: Path):
        self.token = token
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents = True, exist_ok = True)
        self._lock = threading.Condition()
        self._updates: list[dict] = []
        self._update_id = itertools.count(int(time.time()))
        self._message_id = itertools.count(int(time.time()) % 1_000_000 * 100)
        self._file_id = itertools.count(1)
        self._files: dict[str, Path] = {}
        self.sent: list[dict] = []
        self.calls: dict[str, int] = {}
        self.fail_next: dict[str, int] = {}
        self.refuse: dict[str, str] = {}  # method -> 400 description, once
        self.webhook = False
        self.allowed = ["message"]

    def _push(self, kind: str, body: dict) -> dict:
        with self._lock:
            update = {kind: body, "update_id": next(self._update_id)}
            self._updates.append(update)
            self._lock.notify_all()
        return update

    def _message(self, from_id: int, chat_id: Optional[int], message_id: int, **fields) -> dict:
        chat = chat_id or from_id
        user = {"id": from_id, "is_bot": False, "first_name": "Tester", "username": f"u{from_id}"}
        return {
            "message_id": message_id,
            "from": user,
            "chat": {"id": chat, "type": "private" if chat > 0 else "group"},
            "date": int(time.time()),
            **fields,
        }

    def _inject(self, from_id: int, chat_id: Optional[int], **fields) -> dict:
        mid = next(self._message_id)
        return self._push("message", self._message(from_id, chat_id, mid, **fields))

    def _file(self, path: str, **fields) -> dict:
        fid = f"file{next(self._file_id)}"
        self._files[fid] = Path(path)
        size = Path(path).stat().st_size
        return {"file_id": fid, "file_unique_id": fid, "file_size": size, **fields}

    def inject_text(
        self,
        text: str,
        from_id: int = OWNER_ID,
        chat_id: Optional[int] = None,
    ) -> dict:
        return self._inject(from_id, chat_id, text = text)

    def inject_document(
        self,
        path: str,
        file_name: Optional[str] = None,
    ) -> dict:
        name = file_name or Path(path).name
        return self._inject(OWNER_ID, None, document = self._file(path, file_name = name))

    def inject_voice(self, path: str) -> dict:
        return self._inject(OWNER_ID, None, voice = self._file(path, duration = 3))

    def press(
        self,
        message_id: int,
        data: str,
        from_id: int = OWNER_ID,
        chat_id: Optional[int] = None,
    ) -> dict:
        message = self._message(from_id, chat_id, int(message_id))
        query = {
            "id": f"cb{next(self._file_id)}",
            "from": message.pop("from"),
            "chat_instance": str(message["chat"]["id"]),
            "message": message,
            "data": data,
        }
        return self._push("callback_query", query)

    def sent_after(self, seq: int) -> list[dict]:
        with self._lock:
            return [m for m in self.sent if m["seq"] > seq]

    def _record(self, method: str, params: dict, files: dict) -> dict:
        with self._lock:
            entry = {
                "seq": len(self.sent) + 1,
                "method": method,
                "message_id": next(self._message_id),
                **{k: params.get(k) for k in ("chat_id", "text", "caption", "parse_mode")},
                "reply_markup": params.get("reply_markup"),
                "edited_message_id": params.get("message_id"),
                "files": files,
            }
            self.sent.append(entry)
            self._lock.notify_all()
        return entry

    def _get_updates(self, params: dict) -> list[dict]:
        offset = params.get("offset") or 0
        # As Telegram does: a poll that names no kinds gets the ones the last poll named.
        self.allowed = params.get("allowed_updates") or self.allowed
        deadline = time.time() + min(float(params.get("timeout") or 0), 30.0)
        with self._lock:
            self._updates = [u for u in self._updates if u["update_id"] >= offset]
            while True:
                wanted = [u for u in self._updates if any(kind in u for kind in self.allowed)]
                left = deadline - time.time()
                if wanted or left <= 0:
                    return wanted
                self._lock.wait(min(left, 1.0))

    def handle(self, method: str, params: dict, files: dict) -> tuple[int, dict]:
        with self._lock:
            self.calls[method] = self.calls.get(method, 0) + 1
            if self.fail_next.get(method):
                self.fail_next[method] -= 1
                return _error(429, "Too Many Requests", parameters = {"retry_after": 1})
            refused = self.refuse.pop(method, None)
        refused = refused or self._refusal(method, params)
        if refused:
            return _error(400, refused)
        result: Any = True
        if method == "getMe":
            result = _BOT
        elif method == "deleteWebhook":
            self.webhook = False
        elif method == "getUpdates":
            if self.webhook:
                return _error(409, "Conflict: can't use getUpdates method while webhook is active")
            result = self._get_updates(params)
        elif method == "getFile":
            fid = params["file_id"]
            size = self._files[fid].stat().st_size
            name = self._files[fid].name
            result = {"file_id": fid, "file_size": size, "file_path": f"docs/{fid}/{name}"}
        elif method == "sendMessage" or method in _UPLOADS:
            result = self._record(method, params, files)
        elif method in ("sendChatAction", "answerCallbackQuery", "editMessageText"):
            self._record(method, params, {})
        else:
            return _error(404, f"Not Found: method {method}")
        return 200, {"ok": True, "result": result}

    def _refusal(self, method: str, params: dict) -> Optional[str]:
        needs_text = method in ("sendMessage", "editMessageText")
        if needs_text and not (params.get("text") or "").strip():
            return "Bad Request: message text is empty"
        for field, limit in (("text", 4096), ("caption", 1024)):
            text = params.get(field) or ""
            if len(text) > limit:
                return f"Bad Request: message {'caption ' if field == 'caption' else ''}is too long"
            if params.get("parse_mode") == "HTML" and _html_error(text):
                return f"Bad Request: can't parse entities: {_html_error(text)}"
        return None

    def _respond(self, handler: BaseHTTPRequestHandler, raw: bytes) -> tuple[int, Any]:
        parts = urlparse(handler.path).path.strip("/").split("/")
        if len(parts) > 3 and parts[:2] == ["file", f"bot{self.token}"]:
            return 200, self._files[parts[3]].read_bytes()
        if parts[0] != f"bot{self.token}":
            return _error(401, "Unauthorized")
        ctype = handler.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/form-data"):
            return self.handle(parts[1], json.loads(raw or b"{}"), {})
        params, files = {}, {}
        head = b"Content-Type: " + ctype.encode() + b"\r\n\r\n"
        form = email.parser.BytesParser(policy = email.policy.HTTP).parsebytes(head + raw)
        for part in form.iter_parts():
            key = part.get_param("name", header = "content-disposition")
            filename, payload = part.get_filename(), part.get_payload(decode = True) or b""
            if not filename:
                params[key] = payload.decode()
                continue
            dest = self.upload_dir / f"{time.time_ns()}-{os.path.basename(filename)}"
            dest.write_bytes(payload)
            files[key] = {"filename": filename, "path": str(dest), "size": len(payload)}
        return self.handle(parts[1], params, files)

    def start(self) -> str:
        self.server = serve(self._respond)
        return self.server.base

    def stop(self) -> None:
        self.server.stop()


def _error(code: int, description: str, **extra) -> tuple[int, dict]:
    return code, {"ok": False, "error_code": code, "description": description, **extra}


_MARKUP = re.compile(
    r"<(/?)(b|strong|i|em|u|ins|s|strike|del|code|pre|a|tg-spoiler|span|blockquote|tg-emoji)"
    r"(?:\s[^<>]*)?>|&(?:lt|gt|amp|quot|#\d+|#x[0-9a-fA-F]+);|[<&]"
)


def _html_error(text: str) -> Optional[str]:
    stack: list[str] = []
    for match in _MARKUP.finditer(text):
        closing, tag = match.groups()
        if match.group() in ("<", "&") or (closing and stack[-1:] != [tag]):
            return f"unexpected {match.group()} at byte offset {match.start()}"
        if closing:
            stack.pop()
        elif tag:
            stack.append(tag)
    return f"can't find end tag for {stack[-1]}" if stack else None
