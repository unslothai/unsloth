# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A local stand-in for the Telegram Bot API, for end-to-end tests of the claw's Telegram channel.

It speaks the subset of the Bot API the channel uses (getMe, getUpdates long polling, sendMessage,
sendPhoto, sendDocument, sendAnimation, sendVideo, sendChatAction, getFile and file downloads,
deleteWebhook, inline keyboards with answerCallbackQuery and editMessageText) at `/bot<token>/<method>` and `/file/bot<token>/<path>`, plus a test control surface
under `/_test/`:

- POST /_test/text      {"text", "from_id"?, "chat_id"?, "reply_to"?}  -> queue an inbound message
- POST /_test/document  {"path", "file_name"?, "caption"?, "mime_type"?} -> queue an inbound file
- POST /_test/photo     {"path", "caption"?}                           -> queue an inbound photo
- POST /_test/press     {"message_id", "data", "from_id"?}             -> press an inline button
- POST /_test/conflict  {"on": bool}                                   -> getUpdates answers 409
- GET  /_test/sent?after=<seq>                                         -> bot output since seq
- GET  /_test/stats                                                    -> counters

Everything stays in memory; files the bot uploads are written under `upload_dir`.
"""

from __future__ import annotations

import email.parser
import email.policy
import itertools
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

BOT_ID = 777000111
OWNER_ID = 5550001
STRANGER_ID = 5550999


class _QuietServer(ThreadingHTTPServer):
    """A client hanging up mid-request (the claw stopping during a long poll) is normal here:
    no traceback, which daemon threads would otherwise print while the interpreter exits."""

    def handle_error(self, request, client_address) -> None:
        import sys
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class FakeTelegram:
    def __init__(
        self,
        token: str = "TEST:token",
        upload_dir: Optional[Path] = None,
    ):
        self.token = token
        self.upload_dir = Path(upload_dir or "/tmp/fake-telegram-uploads")
        self.upload_dir.mkdir(parents = True, exist_ok = True)
        self._lock = threading.Condition()
        self._updates: list[dict] = []
        # Telegram's update ids only grow; a restarted fake must not fall below a stored offset.
        self._update_id = itertools.count(int(time.time()))
        self._message_id = itertools.count(int(time.time()) % 1_000_000 * 100)
        self._file_id = itertools.count(1)
        self._files: dict[str, Path] = {}
        self.sent: list[dict] = []
        self.calls: dict[str, int] = {}
        self.fail_next: dict[str, int] = {}
        # getUpdates answers 409, as Telegram does while another program polls the same bot.
        self.conflict = False
        self.server: Optional[ThreadingHTTPServer] = None
        self.thread: Optional[threading.Thread] = None

    def _push(self, update: dict) -> dict:
        with self._lock:
            update["update_id"] = next(self._update_id)
            self._updates.append(update)
            self._lock.notify_all()
        return update

    def _message(self, from_id: int, chat_id: Optional[int], **fields) -> dict:
        chat = chat_id or from_id
        msg = {
            "message_id": next(self._message_id),
            "from": {
                "id": from_id,
                "is_bot": False,
                "first_name": "Tester",
                "username": f"u{from_id}",
            },
            "chat": {"id": chat, "type": "private" if chat > 0 else "group"},
            "date": int(time.time()),
        }
        msg.update(fields)
        return msg

    def inject_text(
        self,
        text: str,
        from_id: int = OWNER_ID,
        chat_id: Optional[int] = None,
        reply_to: Optional[dict] = None,
    ) -> dict:
        fields: dict[str, Any] = {"text": text}
        if reply_to:
            fields["reply_to_message"] = reply_to
        return self._push({"message": self._message(from_id, chat_id, **fields)})

    def _register_file(self, path: str) -> tuple[str, int]:
        fid = f"file{next(self._file_id)}"
        p = Path(path)
        self._files[fid] = p
        return fid, p.stat().st_size

    def inject_document(
        self,
        path: str,
        file_name: Optional[str] = None,
        caption: str = "",
        mime_type: str = "application/octet-stream",
        from_id: int = OWNER_ID,
    ) -> dict:
        fid, size = self._register_file(path)
        doc = {
            "file_id": fid,
            "file_unique_id": fid,
            "file_name": file_name or Path(path).name,
            "mime_type": mime_type,
            "file_size": size,
        }
        fields: dict[str, Any] = {"document": doc}
        if caption:
            fields["caption"] = caption
        return self._push({"message": self._message(from_id, None, **fields)})

    def inject_photo(
        self,
        path: str,
        caption: str = "",
        from_id: int = OWNER_ID,
        media_group: Optional[str] = None,
    ) -> dict:
        fid, size = self._register_file(path)
        photo = [
            {"file_id": fid, "file_unique_id": fid, "width": 640, "height": 480, "file_size": size}
        ]
        fields: dict[str, Any] = {"photo": photo}
        if caption:
            fields["caption"] = caption
        if media_group:
            fields["media_group_id"] = media_group
        return self._push({"message": self._message(from_id, None, **fields)})

    def press(
        self,
        message_id: int,
        data: str,
        from_id: int = OWNER_ID,
        chat_id: Optional[int] = None,
    ) -> dict:
        """The owner (or someone else) presses an inline button under a bot message."""
        sender = self._message(from_id, None)["from"]
        chat = chat_id or from_id
        query = {
            "id": f"cb{next(self._file_id)}",
            "from": sender,
            "chat_instance": str(chat),
            "message": {
                "message_id": int(message_id),
                "chat": {"id": chat, "type": "private" if chat > 0 else "group"},
                "date": int(time.time()),
            },
            "data": data,
        }
        return self._push({"callback_query": query})

    def sent_after(self, seq: int) -> list[dict]:
        with self._lock:
            return [m for m in self.sent if m["seq"] > seq]

    def wait_sent(
        self,
        seq: int,
        timeout: float,
        predicate = None,
    ) -> list[dict]:
        deadline = time.time() + timeout
        with self._lock:
            while True:
                out = [m for m in self.sent if m["seq"] > seq]
                if out and (predicate is None or predicate(out)):
                    return out
                left = deadline - time.time()
                if left <= 0:
                    return out
                self._lock.wait(min(left, 1.0))

    def _record(self, method: str, params: dict, files: dict) -> dict:
        with self._lock:
            mid = next(self._message_id)
            entry = {
                "seq": len(self.sent) + 1,
                "method": method,
                "message_id": mid,
                "chat_id": params.get("chat_id"),
                "text": params.get("text"),
                "caption": params.get("caption"),
                "parse_mode": params.get("parse_mode"),
                "reply_markup": _json_param(params.get("reply_markup")),
                "edited_message_id": _int(params.get("message_id")),
                "callback_query_id": params.get("callback_query_id"),
                "files": files,
                "time": time.time(),
            }
            self.sent.append(entry)
            self._lock.notify_all()
        return {
            "message_id": mid,
            "chat": {"id": _int(params.get("chat_id"))},
            "date": int(time.time()),
            "text": params.get("text") or "",
        }

    def handle(self, method: str, params: dict, files: dict) -> tuple[int, dict]:
        with self._lock:
            self.calls[method] = self.calls.get(method, 0) + 1
            if self.fail_next.get(method):
                self.fail_next[method] -= 1
                return 429, {
                    "ok": False,
                    "error_code": 429,
                    "description": "Too Many Requests: retry after 1",
                    "parameters": {"retry_after": 1},
                }
        if method == "getMe":
            return 200, {
                "ok": True,
                "result": {
                    "id": BOT_ID,
                    "is_bot": True,
                    "first_name": "Claw",
                    "username": "fake_claw_bot",
                },
            }
        if method in ("deleteWebhook", "sendChatAction"):
            if method == "sendChatAction":
                self._record(method, params, {})
            return 200, {"ok": True, "result": True}
        if method == "getUpdates":
            if self.conflict:
                return 409, {
                    "ok": False,
                    "error_code": 409,
                    "description": "Conflict: terminated by other getUpdates request; make sure "
                    "that only one bot instance is running",
                }
            offset = _int(params.get("offset")) or 0
            timeout = min(float(params.get("timeout") or 0), 30.0)
            allowed = _json_param(params.get("allowed_updates")) or ["message"]
            deadline = time.time() + timeout

            def wanted() -> list[dict]:
                return [u for u in self._updates if any(kind in u for kind in allowed)]

            with self._lock:
                self._updates = [u for u in self._updates if u["update_id"] >= offset]
                while not wanted() and time.time() < deadline:
                    self._lock.wait(min(deadline - time.time(), 1.0))
                return 200, {"ok": True, "result": wanted()}
        if method == "answerCallbackQuery":
            self._record(method, params, {})
            return 200, {"ok": True, "result": True}
        if method == "editMessageText":
            if not (params.get("text") or "").strip():
                return 400, {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: message text is empty",
                }
            self._record(method, params, {})
            return 200, {"ok": True, "result": True}
        if method == "getFile":
            fid = params.get("file_id")
            if fid not in self._files:
                return 400, {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: invalid file_id",
                }
            p = self._files[fid]
            return 200, {
                "ok": True,
                "result": {
                    "file_id": fid,
                    "file_unique_id": fid,
                    "file_size": p.stat().st_size,
                    "file_path": f"docs/{fid}/{p.name}",
                },
            }
        if method == "sendMessage":
            text = params.get("text") or ""
            if not text.strip():
                return 400, {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: message text is empty",
                }
            if len(text) > 4096:
                return 400, {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: message is too long",
                }
            if params.get("parse_mode") == "HTML":
                err = _html_error(text)
                if err:
                    return 400, {
                        "ok": False,
                        "error_code": 400,
                        "description": f"Bad Request: can't parse entities: {err}",
                    }
            return 200, {"ok": True, "result": self._record(method, params, {})}
        if method in ("sendPhoto", "sendDocument", "sendAnimation", "sendVideo"):
            if not files:
                return 400, {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: there is no file",
                }
            cap = params.get("caption") or ""
            if len(cap) > 1024:
                return 400, {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: message caption is too long",
                }
            if params.get("parse_mode") == "HTML" and cap:
                err = _html_error(cap)
                if err:
                    return 400, {
                        "ok": False,
                        "error_code": 400,
                        "description": f"Bad Request: can't parse entities: {err}",
                    }
            return 200, {"ok": True, "result": self._record(method, params, files)}
        return 404, {"ok": False, "error_code": 404, "description": f"Not Found: method {method}"}

    def start(self, port: int = 0) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(
                self,
                code: int,
                body: Any,
                ctype: str = "application/json",
            ):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _params(self) -> tuple[dict, dict]:
                url = urlparse(self.path)
                params = {k: v[-1] for k, v in parse_qs(url.query).items()}
                files: dict = {}
                length = int(self.headers.get("Content-Length") or 0)
                if not length:
                    return params, files
                ctype = self.headers.get("Content-Type", "")
                raw = self.rfile.read(length)
                if ctype.startswith("application/json"):
                    params.update(json.loads(raw or b"{}"))
                elif ctype.startswith("multipart/form-data"):
                    msg = email.parser.BytesParser(policy = email.policy.HTTP).parsebytes(
                        b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + raw
                    )
                    for part in msg.iter_parts():
                        key = part.get_param("name", header = "content-disposition")
                        filename = part.get_filename()
                        payload = part.get_payload(decode = True) or b""
                        if filename:
                            dest = (
                                fake.upload_dir
                                / f"{int(time.time()*1000)}-{os.path.basename(filename)}"
                            )
                            dest.write_bytes(payload)
                            files[key] = {
                                "filename": filename,
                                "path": str(dest),
                                "size": len(payload),
                            }
                        else:
                            params[key] = payload.decode("utf-8", "replace")
                else:
                    params.update({k: v[-1] for k, v in parse_qs(raw.decode()).items()})
                return params, files

            def do_GET(self):
                self._dispatch()

            def do_POST(self):
                self._dispatch()

            def _dispatch(self):
                url = urlparse(self.path)
                parts = url.path.strip("/").split("/")
                try:
                    if parts[0] == "_test":
                        return self._control(parts[1] if len(parts) > 1 else "")
                    if parts[0] == "file" and len(parts) >= 3 and parts[1] == f"bot{fake.token}":
                        fid = parts[3] if len(parts) > 3 else ""
                        p = fake._files.get(fid)
                        if not p:
                            return self._send(404, {"ok": False})
                        return self._send(200, p.read_bytes(), "application/octet-stream")
                    if len(parts) == 2 and parts[0] == f"bot{fake.token}":
                        params, files = self._params()
                        code, body = fake.handle(parts[1], params, files)
                        return self._send(code, body)
                    if len(parts) == 2 and parts[0].startswith("bot"):
                        return self._send(
                            401, {"ok": False, "error_code": 401, "description": "Unauthorized"}
                        )
                    return self._send(404, {"ok": False})
                except Exception as exc:  # surface server bugs to the test, not as a hang
                    return self._send(500, {"ok": False, "description": repr(exc)})

            def _control(self, op: str):
                params, _ = self._params()
                if op == "text":
                    u = fake.inject_text(
                        params["text"],
                        int(params.get("from_id") or OWNER_ID),
                        params.get("chat_id"),
                        params.get("reply_to"),
                    )
                elif op == "document":
                    u = fake.inject_document(
                        params["path"],
                        params.get("file_name"),
                        params.get("caption", ""),
                        params.get("mime_type", "application/octet-stream"),
                        int(params.get("from_id") or OWNER_ID),
                    )
                elif op == "photo":
                    u = fake.inject_photo(
                        params["path"],
                        params.get("caption", ""),
                        int(params.get("from_id") or OWNER_ID),
                    )
                elif op == "press":
                    u = fake.press(
                        int(params["message_id"]),
                        params["data"],
                        int(params.get("from_id") or OWNER_ID),
                    )
                elif op == "conflict":
                    fake.conflict = bool(params.get("on"))
                    return self._send(200, {"ok": True})
                elif op == "sent":
                    return self._send(200, {"sent": fake.sent_after(int(params.get("after") or 0))})
                elif op == "stats":
                    return self._send(
                        200,
                        {
                            "calls": fake.calls,
                            "sent": len(fake.sent),
                            "pending_updates": len(fake._updates),
                        },
                    )
                elif op == "fail":
                    fake.fail_next[params["method"]] = int(params.get("count") or 1)
                    return self._send(200, {"ok": True})
                else:
                    return self._send(404, {"ok": False})
                return self._send(200, {"ok": True, "update": u})

        self.server = _QuietServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target = self.server.serve_forever, daemon = True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()


_ALLOWED_TAGS = {
    "b",
    "strong",
    "i",
    "em",
    "u",
    "ins",
    "s",
    "strike",
    "del",
    "code",
    "pre",
    "a",
    "tg-spoiler",
    "span",
    "blockquote",
    "tg-emoji",
}


def _html_error(text: str) -> Optional[str]:
    """Approximate Telegram's HTML entity parser: unknown tags, unbalanced tags, bare '<' or '&'."""
    import re

    stack: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "<":
            m = re.match(r"<(/?)([a-zA-Z-]+)([^<>]*)>", text[i:])
            if not m:
                return f"unsupported start tag at byte offset {i}"
            closing, tag = m.group(1), m.group(2).lower()
            if tag not in _ALLOWED_TAGS:
                return f'unsupported start tag "{tag}" at byte offset {i}'
            if closing:
                if not stack or stack[-1] != tag:
                    return f'unmatched end tag at byte offset {i}, expected "</{stack[-1] if stack else ""}>"'
                stack.pop()
            else:
                stack.append(tag)
            i += m.end()
            continue
        if ch == "&":
            m = re.match(r"&(lt|gt|amp|quot|#\d+|#x[0-9a-fA-F]+);", text[i:])
            if not m:
                return f"unsupported entity at byte offset {i}"
            i += m.end()
            continue
        i += 1
    if stack:
        return f'can\'t find end tag corresponding to start tag "{stack[-1]}"'
    return None


def _json_param(value: Any) -> Any:
    """A Bot API object parameter: JSON in a JSON body, a JSON string in a form."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _int(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    import sys

    fake = FakeTelegram(token = sys.argv[1] if len(sys.argv) > 1 else "TEST:token")
    print(fake.start(int(sys.argv[2]) if len(sys.argv) > 2 else 0), flush = True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        fake.stop()
