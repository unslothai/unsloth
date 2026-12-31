# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The slice of lemond's API Studio uses, served from Studio's Python over AMD-signed flm.exe
(lemond.exe is unsigned, so Smart App Control may refuse it). Started with lemond's arguments."""

from __future__ import annotations

import argparse
import hmac
import http.client
import json
import os
import queue
import re
import select
import shlex
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional
from urllib.parse import parse_qs

import httpx

# FastFlowLM modes with no chat endpoint.
_NOT_CHAT = frozenset({"embeddings", "reranking", "transcription", "realtime-transcription", "tts"})
_HIDDEN = {"creationflags": 0x08000000} if sys.platform == "win32" else {}  # CREATE_NO_WINDOW
_START_SECONDS = 600
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "transfer-encoding",
    "content-length",
    "host",
    "authorization",
}


def model_id(tag: str) -> str:
    return tag.replace(":", "-") + "-FLM"


def _context_window(folder: Optional[Path]) -> Optional[int]:
    # Same value as lemond reports.
    try:
        value = json.loads((folder / "config.json").read_text(encoding = "utf-8"))
        value = value.get("max_position_embeddings")
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return value if isinstance(value, int) and value > 0 else None


def catalog_row(entry: dict[str, Any], models_dir: Optional[Path] = None) -> dict[str, Any]:
    tag = str(entry.get("name") or entry.get("model") or "")
    labels = [str(label) for label in entry.get("label") or []]
    if not _NOT_CHAT.intersection(labels):
        labels.append("chat")
    folder = str(entry.get("url") or "").rstrip("/").rpartition("/")[2]
    installed = bool(entry.get("installed"))
    return {
        "id": model_id(tag),
        "checkpoint": tag,
        "labels": labels,
        "size": entry.get("footprint"),
        "downloaded": installed,
        "recipe": "flm",
        "max_context_window": _context_window(models_dir / folder)
        if installed and folder and models_dir
        else None,
    }


def json_object(output: str, key: str) -> Optional[dict[str, Any]]:
    """Skip text around the JSON: Flm.run joins stdout and stderr."""
    decoder = json.JSONDecoder()
    first = output.find("{")
    starts = sorted({first, *(m.start() for m in re.finditer(r"^\{", output, re.M))} - {-1})
    for start in starts:
        try:
            value, _end = decoder.raw_decode(output, start)
        except ValueError:
            continue
        if isinstance(value, dict) and key in value:
            return value
    return None


def log(message: str, tag: str = "FlmHost") -> None:
    """flm echoes prompts, so Studio keeps (Process) lines only during a load."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"
    try:
        print(f"{stamp} [Info] ({tag}) {message}", flush = True)
    except (OSError, ValueError):
        pass


def _die_with_spawner() -> None:
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6", use_errno = True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


class _Spawner:
    """Linux sends PDEATHSIG when the spawning thread exits, so a request thread would kill flm serve at once."""

    def __init__(self) -> None:
        self._jobs: queue.Queue = queue.Queue()
        threading.Thread(target = self._loop, daemon = True, name = "flm-spawner").start()

    def _loop(self) -> None:
        while True:
            fn, box, done = self._jobs.get()
            try:
                box.append((True, fn()))
            except BaseException as exc:  # noqa: BLE001 -- re-raised in the caller
                box.append((False, exc))
            done.set()

    def popen(self, cmd: list[str], **kwargs: Any) -> subprocess.Popen:
        if sys.platform != "linux":
            return subprocess.Popen(cmd, **kwargs)
        box: list = []
        done = threading.Event()
        self._jobs.put(
            (lambda: subprocess.Popen(cmd, preexec_fn = _die_with_spawner, **kwargs), box, done)
        )
        done.wait()
        ok, value = box[0]
        if not ok:
            raise value
        return value


class Flm:
    def __init__(self, cache_dir: Path) -> None:
        # Linux's `flm` wrapper adds the bundled XRT libraries to the library path.
        binary = (
            cache_dir / "bin" / "flm" / "npu" / ("flm.exe" if sys.platform == "win32" else "flm")
        )
        if not binary.is_file():
            raise SystemExit(f"FastFlowLM is not installed under {cache_dir}.")
        self.binary = binary
        self.models_dir = Path(os.environ.get("FLM_MODEL_PATH") or cache_dir / "flm") / "models"

    def run(
        self,
        *args: str,
        timeout: float = 600.0,
        stdin: str = "",
    ) -> tuple[int, str]:
        try:
            done = subprocess.run(
                [str(self.binary), *args],
                input = stdin,
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = timeout,
                **_HIDDEN,
            )
        except OSError as exc:
            # Windows refusing flm.exe (Smart App Control) is a failed run with its reason.
            return 1, f"[ERROR] {exc}"
        output = (done.stdout or "") + (done.stderr or "")
        if done.returncode and not output.strip():
            # A refused DLL (Smart App Control) exits 0xC0E90002 without output.
            output = f"[ERROR] exit code {done.returncode} (0x{done.returncode & 0xFFFFFFFF:08X})"
        # flm exits 0 even after [ERROR], so the text decides.
        return (done.returncode or (1 if "[ERROR]" in output else 0)), output

    def catalog(self) -> list[dict[str, Any]]:
        code, output = self.run("list", "--json", timeout = 120.0)
        report = None if code else json_object(output, "models")
        if report is None:
            raise RuntimeError(f"flm list failed: {output.strip()[-300:]}")
        models = report.get("models") or []
        return [catalog_row(entry, self.models_dir) for entry in models if isinstance(entry, dict)]


class Plan(NamedTuple):
    """What one `flm serve` runs: a chat model, a speech model beside it, or speech alone."""

    model_id: Optional[str] = None
    tag: Optional[str] = None
    ctx: Optional[int] = None
    flm_args: str = ""
    asr_id: Optional[str] = None
    asr_tag: Optional[str] = None
    tts_id: Optional[str] = None
    tts_tag: Optional[str] = None

    @property
    def empty(self) -> bool:
        return not (self.tag or self.asr_tag or self.tts_tag)

    def command(self, binary: Path, port: int) -> list[str]:
        # Without a chat model, text-to-speech takes its place.
        served = self.tag or self.tts_tag
        cmd = [str(binary), "serve", *([served] if served else [])]
        cmd += ["--port", str(port), "--host", "127.0.0.1", "--quiet"]
        if self.asr_tag:
            cmd += ["--asr", self.asr_tag]
        if self.tag and self.tts_tag:
            cmd += ["--tts", self.tts_tag]
        if self.ctx:
            cmd += ["--ctx-len", str(self.ctx)]
        if self.flm_args.strip():
            cmd += shlex.split(self.flm_args, posix = sys.platform != "win32")
        return cmd

    def rows(self) -> list[dict[str, Any]]:
        models = [
            (self.model_id, self.tag, {"ctx_size": self.ctx}),
            (self.asr_id, self.asr_tag, {}),
            (self.tts_id, self.tts_tag, {}),
        ]
        return [
            {
                "model_name": name, "checkpoint": tag, "device": "npu",
                "recipe": "flm", "loaded": True, "recipe_options": options,
            }
            for name, tag, options in models
            if tag
        ]  # fmt: skip


class Serving:
    """The one `flm serve` child: the NPU takes one FastFlowLM process, so speech shares the chat model's."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.process: Optional[subprocess.Popen] = None
        self.plan = Plan()
        self.port: Optional[int] = None
        self.requests = 0
        self.restarting = False

    @property
    def model_id(self) -> Optional[str]:
        return self.plan.model_id

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def begin_restart(self) -> bool:
        """False while a reply is running: a restart would cut it off."""
        with self.changed:
            if self.requests or self.restarting:
                return False
            self.restarting = True
            return True

    def end_restart(self) -> None:
        with self.changed:
            self.restarting = False
            self.changed.notify_all()

    @contextmanager
    def request(self) -> Iterator[tuple[Optional[int], Plan]]:
        """Waits out a speech restart, so a chat sent meanwhile is answered by the same model."""
        with self.changed:
            self.changed.wait_for(lambda: not self.restarting, timeout = _START_SECONDS)
            self.requests += 1
            port, plan = (self.port, self.plan) if self.alive() else (None, Plan())
        try:
            yield port, plan
        finally:
            with self.changed:
                self.requests -= 1

    def stop(self) -> None:
        with self.lock:
            process, self.process = self.process, None
            self.plan, self.port = Plan(), None
        if process is not None and process.poll() is None:
            process.kill()
            try:
                process.wait(timeout = 15)
            except subprocess.TimeoutExpired:
                pass


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_owner_check():
    # As a script, only this file's folder is importable.
    backend = str(Path(__file__).resolve().parents[2])
    if backend not in sys.path:
        sys.path.insert(0, backend)
    try:
        import psutil  # noqa: F401
        from core.inference.port_owner import listener_is_ours
    except Exception as exc:  # noqa: BLE001 -- the load goes on unchecked
        log(f"Could not load the port check: {exc}")
        return None
    return listener_is_ours


def _is_ours(process: subprocess.Popen, port: int) -> bool:
    """False only when another process provably holds flm serve's port."""
    check = _load_owner_check()
    return check is None or check(process, port)[0]


# Elsewhere a second bind fails, and reading all sockets there means reading all processes.
_PORTS_CAN_BE_SHARED = sys.platform == "win32"


def _port_sharer(process: subprocess.Popen, port: int) -> Optional[int]:
    """PID of another listener on flm serve's port: flm's SO_REUSEADDR binds a taken port on Windows; either gets the chats."""
    if not _PORTS_CAN_BE_SHARED:
        return None
    try:
        import psutil

        others = {
            conn.pid
            for conn in psutil.net_connections(kind = "tcp4")
            # Windows can report a live listener as NONE.
            if conn.status in (psutil.CONN_LISTEN, psutil.CONN_NONE)
            and not conn.raddr
            and tuple(conn.laddr) == ("127.0.0.1", port)
            and conn.pid
        } - {process.pid}
        if others:
            others -= {c.pid for c in psutil.Process(process.pid).children(recursive = True)}
        return min(others, default = None)
    except Exception as exc:  # noqa: BLE001 -- the load goes on unchecked
        log(f"Could not check who shares port {port}: {exc}")
    return None


def _relay(process: subprocess.Popen, tail: list[str]) -> None:
    """Never stops reading: a full pipe would block flm serve mid-reply."""
    for line in process.stdout:  # type: ignore[union-attr]
        line = line.rstrip()
        tail.append(line)
        del tail[:-80]
        log(line, "Process")


def _hang_up_with_client(
    client: socket.socket, upstream: socket.socket, done: threading.Event
) -> None:
    while not done.wait(0.1):
        try:
            readable, _, _ = select.select([client], [], [], 0)
            if not readable or client.recv(1, socket.MSG_PEEK):
                continue
        except (OSError, ValueError):
            pass
        try:
            upstream.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        return


def make_handler(
    flm: Flm,
    serving: Serving,
    api_key: str,
    spawner: Optional[_Spawner] = None,
):
    spawner = spawner or _Spawner()
    # Pooled so first tokens skip connection setup; trust_env off keeps loopback off system proxies.
    client = httpx.Client(trust_env = False, timeout = httpx.Timeout(600.0, connect = 10.0))

    def find(model_name: str) -> dict[str, Any]:
        for row in flm.catalog():
            if model_name in (row["id"], row["checkpoint"]):
                return row
        raise KeyError(f"{model_name} is not a FastFlowLM model.")

    def speech_fields(body: dict[str, Any]) -> dict[str, Optional[str]]:
        fields = {}
        for role in ("asr", "tts"):
            row = find(str(body[role])) if body.get(role) else {}
            fields |= {f"{role}_id": row.get("id"), f"{role}_tag": row.get("checkpoint")}
        return fields

    def start(plan: Plan) -> Optional[str]:
        """Replaces the child with one serving ``plan``. Returns why it failed, or None."""
        port = _free_port()
        cmd = plan.command(flm.binary, port)
        serving.stop()
        log(f"Starting: {' '.join(cmd)}")
        failed = "FastFlowLM failed to start"
        try:
            process = spawner.popen(
                cmd, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, stdin = subprocess.DEVNULL,
                text = True, encoding = "utf-8", errors = "replace", **_HIDDEN,
            )  # fmt: skip
        except OSError as exc:
            return f"{failed}: {exc}"
        tail: list[str] = []
        threading.Thread(target = _relay, args = (process, tail), daemon = True).start()
        _load_owner_check()  # imports while flm serve starts
        deadline = time.monotonic() + _START_SECONDS
        while time.monotonic() < deadline:
            if process.poll() is not None:
                time.sleep(0.2)
                code = process.returncode
                reason = next(
                    (l for l in reversed(tail) if l.strip()),
                    f"exit code {code} (0x{code & 0xFFFFFFFF:08X})",
                )
                return f"{failed}: {reason}"
            try:
                if client.get(
                    f"http://127.0.0.1:{port}/v1/models",
                    # Windows retries a refused loopback connect every 0.5 s: retry sooner.
                    timeout = httpx.Timeout(2.0, connect = 0.05),
                ).status_code == 200 and _is_ours(process, port):
                    sharer = _port_sharer(process, port)
                    if sharer is None:
                        break
                    process.kill()
                    return (
                        f"{failed}: process {sharer} also listens on its port {port}. "
                        "Load the model again."
                    )
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        else:
            process.kill()
            return "FastFlowLM did not start in time"
        with serving.lock:
            serving.process, serving.plan, serving.port = process, plan, port
        return None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True  # small SSE chunks must not wait on delayed ACKs

        def log_message(self, fmt, *args) -> None:
            pass

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": {"message": message, "type": "server_error"}})

        def _authorized(self) -> bool:
            if self.path == "/live":
                return True
            sent = self.headers.get("Authorization", "").encode()
            if api_key and not hmac.compare_digest(sent, f"Bearer {api_key}".encode()):
                self._error(401, "Invalid API key.")
                return False
            return True

        def _body(self) -> Any:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            return json.loads(raw) if raw else {}

        def do_GET(self) -> None:
            if not self._authorized():
                return
            path = self.path.split("?", 1)[0]
            if path == "/live":
                self._json(200, {"status": "ok"})
            elif path == "/v1/health":
                with serving.lock:
                    loaded = serving.plan.rows() if serving.alive() else []
                self._json(200, {"status": "ok", "all_models_loaded": loaded})
            elif path == "/v1/models":
                query = parse_qs(self.path.partition("?")[2])
                show_all = (query.get("show_all") or [""])[0].lower() in ("true", "1")
                try:
                    rows = flm.catalog()
                    rows = rows if show_all else [r for r in rows if r["downloaded"]]
                    self._json(200, {"object": "list", "data": rows})
                except Exception as exc:  # noqa: BLE001 -- reported to Studio
                    self._error(500, str(exc))
            elif path.startswith("/v1/models/") and path.endswith("/options"):
                # Studio reads flm_args only; loads never save options.
                self._json(200, {"effective": {"flm_args": "", "ctx_size": -1}, "saved": {}})
            else:
                self._proxy("GET")

        def do_POST(self) -> None:
            if not self._authorized():
                return
            path = self.path.split("?", 1)[0]
            routes = {
                "/internal/set": lambda body: self._json(200, {}),
                "/v1/install": self._install,
                "/v1/pull": self._pull,
                "/v1/load": self._load,
                "/v1/unload": self._unload,
                "/internal/speech": self._speech,
                "/v1/delete": self._delete,
            }
            if path not in routes:
                self._proxy("POST")
                return
            try:
                body = self._body()
            except ValueError:
                self._error(400, "Invalid JSON.")
                return
            routes[path](body if isinstance(body, dict) else {})

        def _install(self, body: dict[str, Any]) -> None:
            # Studio installs the pinned, signed FastFlowLM; only report what is here.
            code, output = flm.run("version", "--json", timeout = 30.0)
            if code:
                self._error(500, f"FastFlowLM does not run: {output.strip()[-300:]}")
            else:
                self._json(200, {"status": "success"})

        def _pull(self, body: dict[str, Any]) -> None:
            try:
                row = find(str(body.get("model_name") or ""))
            except Exception as exc:  # noqa: BLE001
                self._error(404, str(exc))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            code, output = flm.run("pull", row["checkpoint"], timeout = 24 * 3600.0)
            for line in output.splitlines()[-20:]:
                log(line, "Process")
            if code:
                event = {
                    "error": output.strip().splitlines()[-1]
                    if output.strip()
                    else "flm pull failed"
                }
                self.wfile.write(f"event: error\ndata: {json.dumps(event)}\n\n".encode())
            else:
                self.wfile.write(
                    f"event: complete\ndata: {json.dumps({'status': 'success', 'model': row['id']})}\n\n".encode()
                )
            self.wfile.flush()
            self.close_connection = True

        def _load(self, body: dict[str, Any]) -> None:
            try:
                row = find(str(body.get("model_name") or ""))
                speech = speech_fields(body)
            except Exception as exc:  # noqa: BLE001
                self._error(404, str(exc))
                return
            ctx = body.get("ctx_size")
            extra = body.get("flm_args")
            plan = Plan(
                model_id = row["id"],
                tag = row["checkpoint"],
                ctx = ctx if isinstance(ctx, int) else row.get("max_context_window"),
                flm_args = extra if isinstance(extra, str) else "",
                **speech,
            )
            reason = start(plan)
            if reason is not None:
                self._error(500, f"Failed to load model '{row['id']}': {reason}")
                return
            self._json(200, {"status": "success", "model_name": row["id"]})

        def _speech(self, body: dict[str, Any]) -> None:
            """flm serve takes its speech models only at start, so changing one restarts it with the same chat model."""
            try:
                speech = speech_fields(body)
            except Exception as exc:  # noqa: BLE001
                self._error(404, str(exc))
                return
            if not serving.begin_restart():
                self._error(409, "The NPU is answering a request.")
                return
            try:
                before = serving.plan
                plan = before if body.get("keep_chat", True) else Plan()
                plan = plan._replace(**speech)
                reason, restored = None, True
                if plan.empty:
                    serving.stop()
                else:
                    reason = start(plan)
                    if reason is not None and before.tag:
                        restored = start(before) is None
            finally:
                serving.end_restart()
            if reason is not None:
                message = f"Failed to load the speech model: {reason}"
                error = {"message": message, "type": "server_error"}
                self._json(500, {"error": error, "chat_restored": restored})
                return
            self._json(200, {"status": "success"})

        def _unload(self, body: dict[str, Any]) -> None:
            serving.stop()
            self._json(200, {"status": "success"})

        def _delete(self, body: dict[str, Any]) -> None:
            try:
                row = find(str(body.get("model_name") or ""))
            except Exception as exc:  # noqa: BLE001
                self._error(422, str(exc))
                return
            if row["id"] in (serving.plan.model_id, serving.plan.asr_id, serving.plan.tts_id):
                serving.stop()
            code, output = flm.run("remove", row["checkpoint"], stdin = "y\n", timeout = 300.0)
            if code:
                self._error(500, output.strip()[-300:] or "flm remove failed")
            else:
                self._json(200, {"status": "success"})

        def _proxy(self, method: str) -> None:
            with serving.request() as (port, plan):
                self._forward(method, port, plan)

        def _forward(self, method: str, port: Optional[int], plan: Plan) -> None:
            if port is None:
                self._error(
                    404 if method == "GET" else 503,
                    f"No route {self.path}, and no model is loaded.",
                )
                return
            raw = (
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if method == "POST"
                else b""
            )
            if self.path.startswith("/v1/audio/"):
                self._forward_audio(port, raw)
                return
            if raw and plan.tag and "json" in (self.headers.get("Content-Type") or ""):
                try:
                    payload = json.loads(raw)
                    if isinstance(payload, dict) and "model" in payload:
                        payload["model"] = plan.tag  # flm serve names models by tag
                        raw = json.dumps(payload).encode()
                except ValueError:
                    pass
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
            try:
                with client.stream(method, f"http://127.0.0.1:{port}{self.path}", content = raw or None,
                                   headers = headers) as upstream:  # fmt: skip
                    self.send_response(upstream.status_code)
                    for key, value in upstream.headers.items():
                        if key.lower() not in _HOP_HEADERS:
                            self.send_header(key, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in upstream.iter_raw():
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except httpx.HTTPError as exc:
                self._error(502, f"FastFlowLM did not answer: {exc}")
            self.close_connection = True

        def _forward_audio(self, port: int, raw: bytes) -> None:
            """Chat waits behind speech, and FastFlowLM stops one only when its connection closes."""
            upstream = http.client.HTTPConnection("127.0.0.1", port, timeout = _START_SECONDS)
            done = threading.Event()
            try:
                upstream.connect()
                threading.Thread(
                    target = _hang_up_with_client,
                    args = (self.connection, upstream.sock, done),
                    daemon = True,
                ).start()
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
                try:
                    upstream.request("POST", self.path, body = raw, headers = headers)
                    reply = upstream.getresponse()
                except (OSError, http.client.HTTPException) as exc:
                    self._error(502, f"FastFlowLM did not answer: {exc}")
                    return
                self.send_response(reply.status)
                for key, value in reply.getheaders():
                    if key.lower() not in _HOP_HEADERS:
                        self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := reply.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except ConnectionRefusedError as exc:
                self._error(502, f"FastFlowLM did not answer: {exc}")
            except (OSError, http.client.HTTPException):
                pass  # one side hung up mid-reply
            finally:
                done.set()
                upstream.close()
                self.close_connection = True

    return Handler


def exit_with_parent(parent_pid: int, serving: Serving) -> None:
    """Linux needs no watcher: PDEATHSIG kills flm_host when Studio dies, and flm serve when flm_host dies."""
    if sys.platform != "win32" or parent_pid <= 0:
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE

    def wait() -> None:
        if handle:
            kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        serving.stop()
        os._exit(0)

    threading.Thread(target = wait, daemon = True, name = "parent-watch").start()


class _HostServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR would share a port another process holds.
    allow_reuse_address = sys.platform != "win32"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("cache_dir", type = Path)
    parser.add_argument("config_dir", type = Path)
    parser.add_argument("--port", type = int, required = True)
    parser.add_argument("--host", default = "127.0.0.1")
    args, _ = parser.parse_known_args(
        argv
    )  # ignores lemond-only flags (--no-broadcast, --log-file)
    # flm prints emoji; a cp1252 pipe would raise.
    sys.stdout.reconfigure(encoding = "utf-8", errors = "replace")
    flm = Flm(args.cache_dir)
    serving = Serving()
    exit_with_parent(os.getppid(), serving)
    server = _HostServer(
        ("127.0.0.1", args.port), make_handler(flm, serving, os.environ.get("LEMONADE_API_KEY", ""))
    )
    log(f"FastFlowLM host (no Lemonade) on 127.0.0.1:{args.port} using {flm.binary}")
    try:
        server.serve_forever()
    finally:
        serving.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
