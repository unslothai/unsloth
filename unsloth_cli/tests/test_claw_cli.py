# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth claw`: setup and pairing against a local fake Bot API, status from local files, and
the run loop against a fake Studio (start, event stream, Ctrl+C, stop)."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studio.backend.tests._fake_telegram_api import (  # noqa: E402
    OWNER_ID,
    STRANGER_ID,
    FakeTelegram,
)
from unsloth_cli import app  # noqa: E402
from unsloth_cli.commands import claw  # noqa: E402

TOKEN = "123456789:AAbbCCddEEffGGhhIIjjKKllMMnnOOppQQr"
CODE = "123456"


@pytest.fixture
def home(tmp_path, monkeypatch):
    studio_home = tmp_path / "studio"
    studio_home.mkdir()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(studio_home))
    for name in (
        "UNSLOTH_CLAW_TELEGRAM_TOKEN",
        "UNSLOTH_CLAW_TELEGRAM_API_BASE",
        "UNSLOTH_STUDIO_URL",
        "TZ",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(claw, "_new_pairing_code", lambda: CODE)
    monkeypatch.setattr(claw, "_stdin_is_tty", lambda: False)
    # No Studio unless a test provides one.
    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: None)
    return studio_home / "claw"


@pytest.fixture
def telegram(tmp_path):
    fake = FakeTelegram(token = TOKEN, upload_dir = tmp_path / "uploads")
    base = fake.start()
    fake.base = base
    yield fake
    fake.stop()


def _cfg():
    return claw._claw_config()


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _write_paired_config(api_base: str = "http://127.0.0.1:9") -> None:
    cfg = _cfg()
    cfg.save_token(TOKEN)
    config = cfg.load_config()
    config["telegram"].update(
        {
            "api_base": api_base,
            "owner_user_id": OWNER_ID,
            "owner_chat_id": OWNER_ID,
            "bot_username": "fake_claw_bot",
        }
    )
    config["timezone"] = "Europe/Berlin"
    cfg.save_config(config)


def test_help_lists_claw_and_its_commands():
    runner = CliRunner()
    top = runner.invoke(app, ["--help"])
    assert top.exit_code == 0, top.output
    assert "claw" in top.output
    sub = runner.invoke(app, ["claw", "--help"])
    assert sub.exit_code == 0, sub.output
    for name in ("setup", "pair", "status", "path", "--full-access", "--keep-studio"):
        assert name in sub.output


def test_path_prints_claw_home(home):
    result = CliRunner().invoke(app, ["claw", "path"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == str(home)


def test_setup_pairs_only_the_right_code_from_a_private_chat(home, telegram):
    telegram.inject_text("hello there")
    telegram.inject_text("/pair 000000")
    # Right code, wrong place: a group chat and a mention of another bot.
    telegram.inject_text(f"/pair {CODE}", from_id = STRANGER_ID, chat_id = -1001)
    telegram.inject_text(f"/pair@other_bot {CODE}", from_id = STRANGER_ID)
    telegram.inject_text(f"/pair@fake_claw_bot {CODE}")
    telegram.inject_text("sent after pairing")

    result = CliRunner().invoke(
        app,
        [
            "claw",
            "setup",
            "--token-stdin",
            "--telegram-api-base",
            telegram.base,
            "--timezone",
            "Europe/Berlin",
        ],
        input = TOKEN + "\n",
    )
    assert result.exit_code == 0, result.output
    assert "Bot: @fake_claw_bot" in result.output
    assert f"Send /pair {CODE} to @fake_claw_bot" in result.output
    assert f"Paired with Telegram user {OWNER_ID}" in result.output

    secrets_path = home / "secrets.json"
    config_path = home / "claw.json"
    assert _mode(secrets_path) == 0o600
    assert _mode(config_path) == 0o600
    assert json.loads(secrets_path.read_text()) == {"telegram_bot_token": TOKEN}
    config = json.loads(config_path.read_text())
    assert config["timezone"] == "Europe/Berlin"
    assert config["telegram"] == {
        "enabled": True,
        "api_base": telegram.base,
        "owner_user_id": OWNER_ID,
        "owner_chat_id": OWNER_ID,
        "bot_username": "fake_claw_bot",
    }
    assert TOKEN not in result.output

    greetings = [m for m in telegram.sent if m["method"] == "sendMessage"]
    assert [(m["chat_id"], m["text"]) for m in greetings] == [
        (OWNER_ID, claw._pairing().PAIRED_GREETING)
    ]
    assert telegram.calls.get("deleteWebhook") == 1
    # Acknowledged through the pairing message only: what came after is left for the backend.
    assert [u["message"]["text"] for u in telegram._updates] == ["sent after pairing"]


def test_setup_accepts_start_with_the_code(home, telegram):
    telegram.inject_text(f"/start {CODE}")
    result = CliRunner().invoke(
        app,
        [
            "claw",
            "setup",
            "--token-stdin",
            "--telegram-api-base",
            telegram.base,
            "--timezone",
            "UTC",
        ],
        input = TOKEN + "\n",
    )
    assert result.exit_code == 0, result.output
    assert _cfg().is_paired(_cfg().load_config())


def test_five_wrong_codes_void_the_pairing(home, telegram):
    _cfg().save_token(TOKEN)
    for _ in range(claw._pairing().PAIR_MAX_WRONG):
        telegram.inject_text("/pair 111111")
    telegram.inject_text(f"/pair {CODE}")
    result = CliRunner().invoke(
        app, ["claw", "pair"], env = {"UNSLOTH_CLAW_TELEGRAM_API_BASE": telegram.base}
    )
    assert result.exit_code == 1
    assert "void" in result.output
    assert not _cfg().is_paired(_cfg().load_config())
    assert not [m for m in telegram.sent if m["method"] == "sendMessage"]


def test_owner_id_skips_pairing(home, telegram):
    result = CliRunner().invoke(
        app,
        [
            "claw",
            "setup",
            "--token-stdin",
            "--telegram-api-base",
            telegram.base,
            "--timezone",
            "UTC",
            "--owner-id",
            "42",
        ],
        input = TOKEN + "\n",
    )
    assert result.exit_code == 0, result.output
    telegram_config = _cfg().load_config()["telegram"]
    assert (telegram_config["owner_user_id"], telegram_config["owner_chat_id"]) == (42, 42)
    assert "getUpdates" not in telegram.calls


def test_setup_rejects_a_malformed_token(home, telegram):
    result = CliRunner().invoke(
        app,
        ["claw", "setup", "--token-stdin", "--telegram-api-base", telegram.base],
        input = "not-a-token\n",
    )
    assert result.exit_code == 2
    assert not (home / "secrets.json").exists()
    assert "getMe" not in telegram.calls


def test_setup_rejects_a_token_telegram_does_not_know(home, telegram):
    other = "987654321:ZZbbCCddEEffGGhhIIjjKKllMMnnOOppQQr"
    result = CliRunner().invoke(
        app,
        ["claw", "setup", "--token-stdin", "--telegram-api-base", telegram.base],
        input = other + "\n",
    )
    assert result.exit_code == 2
    assert "rejected" in result.output
    assert other not in result.output
    assert not (home / "secrets.json").exists()


def test_setup_rejects_an_unknown_timezone(home, telegram):
    result = CliRunner().invoke(
        app,
        [
            "claw",
            "setup",
            "--token-stdin",
            "--telegram-api-base",
            telegram.base,
            "--timezone",
            "Mars/Olympus",
        ],
        input = TOKEN + "\n",
    )
    assert result.exit_code == 2
    assert "Unknown timezone" in result.output


@pytest.mark.parametrize(
    "text, chat_type, verdict",
    [
        (f"/pair {CODE}", "private", True),
        (f"/start {CODE}", "private", True),
        (f"/pair@Fake_Claw_Bot {CODE}", "private", True),
        ("/pair 654321", "private", False),
        ("/start 654321", "private", False),
        ("/start café", "private", False),
        ("/pair １２３４５６", "private", False),
        (f"/pair {CODE}", "group", None),
        (f"/pair@other_bot {CODE}", "private", None),
        ("/start", "private", None),
        (f"{CODE}", "private", None),
        (f"please /pair {CODE}", "private", None),
    ],
)
def test_pairing_attempt_classification(text, chat_type, verdict):
    update = {
        "update_id": 1,
        "message": {
            "text": text,
            "chat": {"id": 7, "type": chat_type},
            "from": {"id": 7, "is_bot": False},
        },
    }
    assert claw._pairing_attempt(update, CODE, "fake_claw_bot") is verdict


def test_pairing_asks_for_messages_whatever_polled_before(monkeypatch):
    """Pairing asks for messages: unset, getUpdates keeps the previous poller's filter."""
    polls = []

    def telegram(
        api_base,
        token,
        method,
        params = None,
        timeout = 20.0,
    ):
        polls.append((method, params))
        message = {"chat": {"id": 7, "type": "private"}, "from": {"id": 7}, "text": f"/pair {CODE}"}
        return [{"update_id": 1, "message": message}]

    monkeypatch.setattr(claw, "_new_pairing_code", lambda: CODE)
    monkeypatch.setattr(claw, "_telegram", telegram)
    assert claw._wait_for_pairing("http://127.0.0.1:9", TOKEN, "fake_claw_bot") == (7, 7)
    assert polls[0][1]["allowed_updates"] == ["message"]


def test_status_from_local_files_when_studio_is_down(home):
    _write_paired_config()
    result = CliRunner().invoke(app, ["claw", "status"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Configured: yes (bot @fake_claw_bot)" in out
    assert f"Paired:     yes (owner {OWNER_ID})" in out
    assert "Unsloth Studio is not running" in out
    assert "Europe/Berlin" in out
    assert "sandbox" in out
    assert str(home) in out


def test_status_unconfigured(home):
    result = CliRunner().invoke(app, ["claw", "status"])
    assert result.exit_code == 0, result.output
    assert "Configured: no" in result.output
    assert "Paired:     no" in result.output


def test_run_without_config_off_a_terminal_exits_2(home):
    result = CliRunner().invoke(app, ["claw"])
    assert result.exit_code == 2
    assert "unsloth claw setup" in result.output


class FakeStudio:
    """Just the claw routes, with a scripted event stream per connection."""

    def __init__(self):
        self.requests: list = []
        self.streams: list = []
        self.start_status = 200
        self.start_body: dict = {"running": True, "bot_username": "fake_claw_bot"}
        self.unauthorized_once = {"/api/claw/start"}
        self.status_body: dict = {"running": False}
        self.closed = threading.Event()
        self.server = None

    def start(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _record(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}") if length else None
                path = self.path.split("?")[0]
                fake.requests.append(
                    {
                        "method": self.command,
                        "path": self.path,
                        "body": body,
                        "auth": self.headers.get("Authorization"),
                    }
                )
                return path, body

            def do_POST(self):
                path, _ = self._record()
                if path in fake.unauthorized_once:
                    fake.unauthorized_once.discard(path)
                    return self._json(401, {"detail": "expired"})
                if path == "/api/claw/start":
                    return self._json(fake.start_status, fake.start_body)
                if path == "/api/claw/stop":
                    return self._json(200, {"running": False})
                return self._json(404, {"detail": "Not Found"})

            def do_GET(self):
                path, _ = self._record()
                if path == "/api/claw/status":
                    return self._json(200, fake.status_body)
                if path != "/api/claw/events":
                    return self._json(404, {"detail": "Not Found"})
                script = fake.streams.pop(0) if fake.streams else []
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in script:
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    self.wfile.flush()
                if fake.streams:
                    return  # close: the client reconnects for the next script
                # Hold the stream open like the backend does until the client goes away.
                deadline = time.monotonic() + 10
                try:
                    while time.monotonic() < deadline:
                        time.sleep(0.05)
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except OSError:
                    pass
                fake.closed.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target = self.server.serve_forever, daemon = True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def posted(self, path):
        return [
            r
            for r in self.requests
            if r["method"] == "POST" and r["path"] == path and r["body"] is not None
        ]


@pytest.fixture
def studio(home, monkeypatch):
    fake = FakeStudio()
    base = fake.start()
    fake.base = base
    minted = []

    def mint():
        minted.append(1)
        return f"jwt-{len(minted)}"

    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: base)
    monkeypatch.setattr(claw, "verify_studio_identity", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(claw, "_studio_token", mint)
    monkeypatch.setattr(claw, "_RECONNECT_INITIAL_S", 0.01)
    fake.minted = minted
    yield fake
    fake.stop()


def _interrupt_on(text):
    """Simulate Ctrl+C right after the event carrying `text` is printed."""
    original = claw._format_event

    def wrapped(event, verbose):
        line = original(event, verbose)
        if event.get("text") == text:
            if line:
                print(line)
            raise KeyboardInterrupt
        return line

    return wrapped


def _now_ms(offset_s: float = 0) -> int:
    return int((time.time() + offset_s) * 1000)


def test_run_prints_events_and_stops_on_ctrl_c(home, studio, monkeypatch):
    _write_paired_config()
    reply = "x" * 312
    studio.streams = [
        [
            # Backlog from an earlier session: older than this run, so not printed.
            {"seq": 1, "type": "inbound", "time": _now_ms(-3600), "text": "yesterday's message"},
            {
                "seq": 2,
                "type": "status",
                "time": _now_ms(),
                "text": "Claw started as @fake_claw_bot.",
            },
            {"type": "ping", "running": True},
            {
                "seq": 3,
                "type": "inbound",
                "time": _now_ms(),
                "text": "what's the weather",
                "files": [],
            },
            {"seq": 4, "type": "reply", "time": _now_ms(), "text": reply, "files": ["plot.png"]},
            {
                "seq": 5,
                "type": "job_run",
                "time": _now_ms(),
                "text": "morning-news: started",
                "job": "morning-news",
                "phase": "started",
            },
            {
                "seq": 6,
                "type": "job_run",
                "time": _now_ms(),
                "text": "morning-news: ok, finding, delivered",
                "job": "morning-news",
                "phase": "finished",
                "outcome": "finding",
                "delivered": True,
            },
            {"seq": 7, "type": "notice", "time": _now_ms(), "text": "bye"},
        ]
    ]
    monkeypatch.setattr(claw, "_format_event", _interrupt_on("bye"))
    result = CliRunner().invoke(app, ["claw", "--full-access"])
    assert result.exit_code == 130, result.output

    out = result.output
    assert "tools run on this computer without the sandbox" in out
    assert "yesterday's message" not in out
    assert "status: Claw started as @fake_claw_bot." in out
    assert "<- owner: what's the weather" in out
    assert "-> reply (312 chars, 1 file)" in out
    assert reply not in out
    assert "job morning-news: started" in out
    assert "job morning-news: ok, finding, delivered" in out
    assert "Claw stopped after 0 min: 1 message in, 1 reply, 1 job run, 0 errors." in out

    (start,) = studio.posted("/api/claw/start")[-1:]
    lease = start["body"]["lease_id"]
    assert str(uuid.UUID(lease)) == lease
    assert start["body"]["full_access"] is True
    assert start["body"]["model"] is None
    # The first start got a 401, so the token was minted again and the request retried.
    assert len(studio.posted("/api/claw/start")) == 2
    assert start["auth"] == "Bearer jwt-2"
    (stop,) = studio.posted("/api/claw/stop")
    assert stop["body"] == {"lease_id": lease}
    events = [r for r in studio.requests if r["path"].startswith("/api/claw/events")]
    assert events and all(f"lease_id={lease}" in r["path"] for r in events)
    assert studio.closed.wait(5)


def test_run_reconnects_past_the_last_event_seen(home, studio, monkeypatch):
    _write_paired_config()
    first = {"seq": 1, "type": "inbound", "time": _now_ms(), "text": "first"}
    studio.streams = [
        [first],
        # The backend replays its backlog on every connect; `after` must skip what was printed.
        [first, {"seq": 2, "type": "notice", "time": _now_ms(), "text": "after reconnect"}],
    ]
    monkeypatch.setattr(claw, "_format_event", _interrupt_on("after reconnect"))
    result = CliRunner().invoke(app, ["claw", "-v"])
    assert result.exit_code == 130, result.output
    assert result.output.count("<- owner: first") == 1
    assert "reconnected to Unsloth Studio" in result.output
    assert "[notice] after reconnect" in result.output
    events = [r["path"] for r in studio.requests if r["path"].startswith("/api/claw/events")]
    assert len(events) == 2
    assert "after=" not in events[0]
    assert events[1].endswith("&after=1")
    assert len(studio.posted("/api/claw/stop")) == 1


def test_run_ends_when_a_ping_reports_the_claw_stopped(home, studio):
    _write_paired_config()
    studio.streams = [
        [
            {"seq": 1, "type": "error", "time": _now_ms(), "text": "Telegram 409 Conflict"},
            {"seq": 2, "type": "status", "time": _now_ms(), "text": "Claw stopped (watchdog)."},
            {"type": "ping", "running": False},
        ]
    ]
    result = CliRunner().invoke(app, ["claw"])
    assert result.exit_code == 1
    assert "error: Telegram 409 Conflict" in result.output
    assert "The claw stopped." in result.output
    assert "1 error." in result.output
    assert len(studio.posted("/api/claw/stop")) == 1


def test_banner_shows_the_access_the_backend_chose(home, studio):
    """claw.json can grant full access without --full-access; the banner says what is in effect."""
    _write_paired_config()
    studio.start_body = {"running": True, "bot_username": "fake_claw_bot", "full_access": True}
    studio.streams = [[{"type": "ping", "running": False}]]
    result = CliRunner().invoke(app, ["claw"])
    assert "(full access)" in result.output
    assert "sandboxed tools" not in result.output
    assert studio.posted("/api/claw/start")[-1]["body"]["full_access"] is False


def test_run_reports_another_claw_with_409(home, studio):
    _write_paired_config()
    studio.unauthorized_once = set()
    studio.start_status = 409
    studio.start_body = {"detail": "Another claw is running (started 5 min ago)."}
    result = CliRunner().invoke(app, ["claw"])
    assert result.exit_code == 1
    assert "Another claw is running (started 5 min ago)." in result.output
    assert not [r for r in studio.requests if r["path"].startswith("/api/claw/events")]


def test_run_warns_that_a_running_studio_keeps_its_api_base(home, studio, monkeypatch):
    _write_paired_config()
    studio.streams = [[{"seq": 1, "type": "notice", "time": _now_ms(), "text": "bye"}]]
    monkeypatch.setattr(claw, "_format_event", _interrupt_on("bye"))
    result = CliRunner().invoke(app, ["claw", "--telegram-api-base", "http://127.0.0.1:1"])
    assert result.exit_code == 130, result.output
    assert "uses its own Telegram API base setting" in result.output
    assert "UNSLOTH_CLAW_TELEGRAM_API_BASE" not in os.environ


def test_run_settings_reach_unsloth_run_and_the_claw_waits_for_the_model(home, monkeypatch):
    """Options the claw does not know are `unsloth run` load settings; Studio started for a model
    is `unsloth run`, and the claw starts once the model is loaded."""
    from unsloth_cli.commands import start as start_mod

    launched = []

    class Server:
        def __init__(self, command, **kwargs):
            launched.append(command)

        def poll(self):
            return None

    logs = iter(["", "Loading...", "  Model loaded: org/m-GGUF (Q4_K_M)"])
    monkeypatch.setattr(claw.subprocess, "Popen", Server)
    monkeypatch.setattr(claw.time, "sleep", lambda s: None)
    monkeypatch.setattr(start_mod, "_studio_healthy", lambda base: True)
    monkeypatch.setattr(start_mod, "_read_log", lambda path: next(logs))
    monkeypatch.setattr(claw, "_port_free", lambda host, port: True)
    monkeypatch.setattr(start_mod, "_auto_served_server", None)
    monkeypatch.setattr("atexit.register", lambda function: function)
    settings = ["--context-length", "8192", "--cache-type-k", "q8_0", "--engine", "auto"]
    base, server = claw._start_studio("http://127.0.0.1:8888", "org/m-GGUF:Q4_K_M", settings)
    assert launched[0][launched[0].index("-H") - 1] == "run"
    assert launched[0][launched[0].index("--model") :] == [
        "--model",
        "org/m-GGUF:Q4_K_M",
        *settings,
    ]
    assert next(logs, None) is None  # it read the log until the model was loaded
    claw._start_studio("http://127.0.0.1:8888", None, [])
    assert launched[1][launched[1].index("-H") - 1] == "studio" and "--model" not in launched[1]
    # --silent would hide the banner the claw waits for: it is not passed on.
    logs = iter(["  Model loaded: org/m-GGUF (Q4_K_M)"])
    claw._start_studio(
        "http://127.0.0.1:8888", "org/m-GGUF", ["--silent", "-q", "--engine", "auto"]
    )
    assert launched[2][launched[2].index("--model") :] == [
        "--model",
        "org/m-GGUF",
        "--engine",
        "auto",
    ]


def test_llama_short_flags_reach_unsloth_run_whole(home, studio, monkeypatch):
    """`-ctv` and `-dev` end in our -v: Click must not split them."""
    _write_paired_config()
    forwarded = []
    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: None)
    monkeypatch.setattr(
        claw,
        "_start_studio",
        lambda base, model, run_args: forwarded.append(run_args) or (studio.base, None),
    )
    monkeypatch.setattr(claw, "_load_model", lambda *a: None)
    studio.streams = [[{"type": "ping", "running": False}]]
    flags = ["-ctv", "q8_0", "-dev", "CUDA0", "--context-length", "8192"]
    CliRunner().invoke(app, ["claw", "--model", "org/m-GGUF", *flags, "-v"])
    assert forwarded == [flags]


def test_a_connection_model_loads_nothing_in_studio(home, studio, monkeypatch):
    """A connection model never goes to `unsloth run` or a local load."""
    config_model = "external::provider-id::gemini-3-pro"
    _write_paired_config()
    cfg = _cfg()
    config = cfg.load_config()
    config["model"] = config_model
    cfg.save_config(config)
    started = []
    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: None)
    monkeypatch.setattr(
        claw,
        "_start_studio",
        lambda base, model, run_args: started.append(model) or (studio.base, None),
    )
    monkeypatch.setattr(claw, "_load_model", lambda *a: pytest.fail("loaded a connection model"))
    studio.streams = [[{"type": "ping", "running": False}], [{"type": "ping", "running": False}]]
    CliRunner().invoke(app, ["claw"])
    assert started == [None]
    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: studio.base)
    CliRunner().invoke(app, ["claw", "--model", "external::other::model"])
    assert studio.posted("/api/claw/start")[-1]["body"]["model"] == "external::other::model"


def test_a_second_claw_does_not_load_its_model_over_the_first(home, studio, monkeypatch):
    _write_paired_config()
    studio.status_body = {"running": True}
    monkeypatch.setattr(
        claw, "_load_model", lambda *a: pytest.fail("swapped the running claw's model")
    )
    result = CliRunner().invoke(app, ["claw", "--model", "org/other-GGUF:Q4_K_M"])
    assert result.exit_code == 1 and "already running" in result.output
    assert not studio.posted("/api/claw/start")


def test_run_settings_cannot_change_a_running_studio(home, studio):
    _write_paired_config()
    result = CliRunner().invoke(
        app, ["claw", "--model", "org/m", "--context-length", "8192", "-v", "-ctk", "q8_0"]
    )
    assert result.exit_code == 2, result.output
    assert "--context-length 8192 -ctk q8_0 cannot change how it loads a model" in result.output
    assert not studio.posted("/api/claw/start")


def test_setup_refuses_while_the_claw_is_running(home, studio, telegram):
    studio.status_body = {"running": True}
    result = CliRunner().invoke(
        app,
        ["claw", "setup", "--token-stdin", "--telegram-api-base", telegram.base],
        input = TOKEN + "\n",
    )
    assert result.exit_code == 1
    assert "stop the claw first" in result.output
    assert "getMe" not in telegram.calls


def test_status_from_a_running_studio(home, studio):
    studio.status_body = {
        "configured": True,
        "paired": True,
        "running": True,
        "bot_username": "fake_claw_bot",
        "owner_user_id": OWNER_ID,
        "model": "unsloth/Qwen4-8B-GGUF:UD-Q4_K_XL",
        "access": "sandbox",
        "timezone": "Europe/Berlin",
        "claw_home": "/x/claw",
        "workspace": "/x/workspace",
        "jobs": [
            {
                "slug": "morning-news",
                "title": "Quote",
                "schedule": "daily 09:00",
                "enabled": True,
                "deliver": "always",
                "next_run_at": None,
            },
        ],
        "last_error": None,
    }
    result = CliRunner().invoke(app, ["claw", "status"])
    assert result.exit_code == 0, result.output
    assert f"yes (Studio at {studio.base})" in result.output
    assert "unsloth/Qwen4-8B-GGUF:UD-Q4_K_XL" in result.output
    assert "morning-news  daily 09:00  (on, deliver always)" in result.output


def test_format_event_clips_unless_verbose():
    long = "word " * 60
    event = {"type": "inbound", "time": _now_ms(), "text": long}
    short = claw._format_event(event, verbose = False)
    assert short.endswith("...")
    assert len(short.split("<- owner: ", 1)[1]) == claw._CLIP_CHARS
    assert claw._format_event(event, verbose = True).endswith(long)
    reply = {"type": "reply", "time": 0, "text": "hi"}
    assert claw._format_event(reply, verbose = False).endswith("-> reply (2 chars)")
    assert claw._format_event(reply, verbose = True).endswith("-> reply (2 chars): hi")
    assert claw._format_event({"type": "ping", "time": 0}, verbose = True) is None
