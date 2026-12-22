# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth claw`: setup and pairing against a local fake Bot API, status and run."""

from __future__ import annotations

import itertools
import json
import stat
import sys
import threading
import time
import uuid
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
    serve,
)
from unsloth_cli import app  # noqa: E402
from unsloth_cli.commands import claw  # noqa: E402
from unsloth_cli.commands import start as start_mod  # noqa: E402

TOKEN = "123456789:AAbbCCddEEffGGhhIIjjKKllMMnnOOppQQr"
CODE = "123456"


def _invoke(*args, **kwargs):
    return CliRunner().invoke(app, ["claw", *args], **kwargs)


def _setup(telegram, token, *args):
    base = ("--telegram-api-base", telegram.base)
    return _invoke("setup", "--token-stdin", *base, *args, input = token + "\n")


def _shows(result, *texts):
    assert [text for text in texts if text not in result.output] == [], result.output


@pytest.fixture
def home(tmp_path, monkeypatch):
    studio_home = tmp_path / "studio"
    studio_home.mkdir()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(studio_home))
    claw_env = ("UNSLOTH_CLAW_TELEGRAM_TOKEN", "UNSLOTH_CLAW_TELEGRAM_API_BASE")
    for name in (*claw_env, "UNSLOTH_STUDIO_URL", "TZ"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(claw, "_new_pairing_code", lambda: CODE)
    monkeypatch.setattr(claw, "_stdin_is_tty", lambda: False)
    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: None)
    return studio_home / "claw"


@pytest.fixture
def telegram(tmp_path):
    fake = FakeTelegram(token = TOKEN, upload_dir = tmp_path / "uploads")
    fake.base = fake.start()
    yield fake
    fake.stop()


def test_setup_pairs_only_the_right_code_from_a_private_chat(home, telegram):
    telegram.allowed = ["callback_query"]  # an earlier poller's choice, which Telegram remembers
    telegram.inject_text("hello there")
    telegram.inject_text("/pair 000000")
    telegram.inject_text(f"/pair {CODE}", from_id = STRANGER_ID, chat_id = -1001)
    telegram.inject_text(f"/pair@other_bot {CODE}", from_id = STRANGER_ID)
    telegram.inject_text(f"/pair@fake_claw_bot {CODE}")
    telegram.inject_text("sent after pairing")

    result = _setup(telegram, TOKEN, "--timezone", "Europe/Berlin")
    assert result.exit_code == 0, result.output
    paired = f"Paired with Telegram user {OWNER_ID}"
    _shows(result, f"Send /pair {CODE} to @fake_claw_bot", paired)
    assert TOKEN not in result.output

    secrets, config = home / "secrets.json", home / "claw.json"
    assert [stat.S_IMODE(path.stat().st_mode) for path in (secrets, config)] == [0o600, 0o600]
    assert json.loads(secrets.read_text()) == {"telegram_bot_token": TOKEN}
    saved = json.loads(config.read_text())
    assert saved["timezone"] == "Europe/Berlin"
    assert saved["telegram"] == {
        "enabled": True,
        "api_base": telegram.base,
        "owner_user_id": OWNER_ID,
        "owner_chat_id": OWNER_ID,
        "bot_username": "fake_claw_bot",
    }
    assert [(m["method"], m["chat_id"], m["text"]) for m in telegram.sent] == [
        ("sendMessage", OWNER_ID, claw._pairing().PAIRED_GREETING)
    ]
    assert telegram.calls["deleteWebhook"] == 1
    assert [u["message"]["text"] for u in telegram._updates] == ["sent after pairing"]


def test_five_wrong_codes_void_the_pairing(home, telegram):
    cfg = claw._claw_config()
    cfg.save_token(TOKEN)
    for _ in range(claw._pairing().PAIR_MAX_WRONG):
        telegram.inject_text("/pair 111111")
    telegram.inject_text(f"/pair {CODE}")
    result = _invoke("pair", env = {"UNSLOTH_CLAW_TELEGRAM_API_BASE": telegram.base})
    assert result.exit_code == 1 and "void" in result.output
    assert not cfg.is_paired(cfg.load_config())
    assert not telegram.sent


def test_owner_id_skips_pairing_and_a_malformed_token_is_not_saved(home, telegram):
    result = _invoke()
    assert result.exit_code == 2 and "unsloth claw setup" in result.output
    assert _setup(telegram, "not-a-token").exit_code == 2
    assert not (home / "secrets.json").exists()
    assert not telegram.calls

    result = _setup(telegram, TOKEN, "--timezone", "UTC", "--owner-id", "42")
    assert result.exit_code == 0, result.output
    saved = claw._claw_config().load_config()["telegram"]
    assert (saved["owner_user_id"], saved["owner_chat_id"]) == (42, 42)
    assert "getUpdates" not in telegram.calls


class FakeStudio:
    def __init__(self):
        self.requests, self.streams, self.start_answers = [], [], []
        bot = {"telegram": {"bot_username": "fake_claw_bot"}}
        self.start_body: dict = {"running": True, "channels": bot}
        self.status_body: dict = {"running": False}
        self.jobs_body: dict = {"jobs": []}
        self.closed = threading.Event()
        self.server = serve(self._respond)
        self.base = self.server.base

    def _respond(self, handler, raw):
        auth = handler.headers.get("Authorization")
        body = json.loads(raw or b"null")
        self.requests.append({"path": handler.path, "body": body, "auth": auth})
        path = handler.path.split("?")[0]
        if path == "/api/claw/events":
            return self._stream(handler)
        if path == "/api/claw/start" and self.start_answers:
            return self.start_answers.pop(0)
        return 200, {
            "/api/claw/start": self.start_body,
            "/api/claw/stop": {"running": False},
            "/api/claw/status": self.status_body,
            "/api/claw/jobs": self.jobs_body,
        }[path]

    def _stream(self, handler):
        handler.send_response(200)
        handler.end_headers()
        for event in self.streams.pop(0):
            handler.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        if self.streams:
            return
        deadline = time.monotonic() + 10
        try:
            while time.monotonic() < deadline:
                time.sleep(0.05)
                handler.wfile.write(b": keepalive\n\n")
        except OSError:
            self.closed.set()

    def asked(self, path):
        return [r for r in self.requests if r["path"].startswith(path)]


@pytest.fixture
def studio(home, monkeypatch):
    cfg = claw._claw_config()
    cfg.save_token(TOKEN)
    config = cfg.load_config()
    config["telegram"].update(owner_user_id = OWNER_ID, owner_chat_id = OWNER_ID)
    cfg.save_config(config)
    fake = FakeStudio()
    jwts = (f"jwt-{n}" for n in itertools.count(1))
    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: fake.base)
    monkeypatch.setattr(claw, "verify_studio_identity", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(claw, "_studio_token", lambda: next(jwts))
    monkeypatch.setattr(claw, "_RECONNECT_INITIAL_S", 0.01)
    yield fake
    fake.server.stop()


@pytest.fixture
def started(studio, monkeypatch):
    """No Studio runs yet: what the claw starts one with, and how it leaves it."""
    calls = []

    def start_studio(base, model, run_args):
        calls.append((model, run_args))
        return studio.base, object()

    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: None)
    monkeypatch.setattr(claw, "_start_studio", start_studio)
    monkeypatch.setattr(claw, "_load_model", lambda *a: pytest.fail("loaded a model twice"))
    monkeypatch.setattr(claw, "_follow_events", lambda *a: "The claw stopped.")
    monkeypatch.setattr(start_mod, "_keep_auto_served", lambda: calls.append("keep") or True)
    monkeypatch.setattr(start_mod, "_shutdown_auto_served", lambda: calls.append("shutdown"))
    return calls


def _event(seq, kind, text, **fields):
    return {"seq": seq, "type": kind, "time": int(time.time() * 1000), "text": text, **fields}


def test_run_prints_events_and_stops_on_ctrl_c(studio, monkeypatch):
    studio.start_answers = [(401, {"detail": "expired"})]
    reply = "x" * 312
    finished = {"phase": "finished", "outcome": "finding", "delivered": True}
    studio.streams = [
        [
            _event(1, "inbound", "an hour ago", time = int(time.time() - 3600) * 1000),
            _event(2, "status", "Claw started as @fake_claw_bot."),
            {"type": "ping", "running": True},
            _event(3, "inbound", "what's the weather", files = []),
            _event(4, "reply", reply, files = ["plot.png"]),
            _event(5, "job_run", "news: started", job = "news", phase = "started"),
            _event(6, "job_run", "news: ok, finding, delivered", job = "news", **finished),
            _event(7, "notice", "Ctrl+C"),
        ]
    ]
    format_event = claw._format_event

    def interrupted(event, verbose):
        if event.get("text") == "Ctrl+C":
            raise KeyboardInterrupt
        return format_event(event, verbose)

    monkeypatch.setattr(claw, "_format_event", interrupted)
    result = _invoke("--full-access")
    assert result.exit_code == 130, result.output
    _shows(
        result,
        "tools run on this computer without the sandbox",
        "status: Claw started as @fake_claw_bot.",
        "<- owner: what's the weather",
        "-> reply (312 chars, 1 file)",
        "job news: started",
        "job news: ok, finding, delivered",
        "Claw stopped after 0 min: 1 message in, 1 reply, 1 job run, 0 errors.",
    )
    assert "an hour ago" not in result.output
    assert reply not in result.output

    _, start = studio.asked("/api/claw/start")
    lease = start["body"]["lease_id"]
    assert str(uuid.UUID(lease)) == lease
    assert start["body"] == {"lease_id": lease, "full_access": True, "model": None}
    assert start["auth"] == "Bearer jwt-2"
    assert [r["body"] for r in studio.asked("/api/claw/stop")] == [{"lease_id": lease}]
    events = studio.asked("/api/claw/events")
    assert events and all(f"lease_id={lease}" in r["path"] for r in events)
    assert studio.closed.wait(5)


def test_run_reconnects_past_the_last_event_seen_and_ends_when_the_claw_stopped(studio):
    first = _event(1, "inbound", "first")
    error = _event(2, "error", "Telegram 409 Conflict")
    notice = _event(3, "notice", "after reconnect")
    studio.streams = [[first], [first, error, notice, {"type": "ping", "running": False}]]
    result = _invoke("-v")
    assert result.exit_code == 1
    assert result.output.count("<- owner: first") == 1
    _shows(
        result,
        "reconnected to Unsloth",
        "[notice] after reconnect",
        "Telegram 409 Conflict",
        "The claw stopped.",
        "1 error.",
    )
    before, after = [r["path"] for r in studio.asked("/api/claw/events")]
    assert "after=" not in before and after.endswith("&after=1")
    assert len(studio.asked("/api/claw/stop")) == 1


def test_a_second_claw_neither_runs_nor_swaps_the_model_nor_sets_up(studio, telegram, monkeypatch):
    studio.start_answers = [(409, {"detail": "Another claw is running (started 5 min ago)."})]
    result = _invoke()
    assert result.exit_code == 1 and "Another claw is running (started 5" in result.output
    assert not studio.asked("/api/claw/events")

    studio.status_body = {"running": True}
    monkeypatch.setattr(claw, "_load_model", lambda *a: pytest.fail("swapped the running model"))
    result = _invoke("--model", "org/other-GGUF:Q4_K_M")
    assert result.exit_code == 1 and "already running" in result.output
    assert len(studio.asked("/api/claw/start")) == 1

    result = _setup(telegram, TOKEN)
    assert result.exit_code == 1 and "stop the claw first" in result.output
    assert not telegram.calls


def test_run_settings_reach_unsloth_run_and_the_claw_waits_for_the_model(monkeypatch):
    launched = []

    class Server:
        def __init__(self, command, **kwargs):
            launched.append(command)

        def poll(self):
            return None

    ready = "  Model loaded: org/m-GGUF (Q4_K_M)"
    logs = iter(["", "Loading...", ready, ready])
    monkeypatch.setattr(claw.subprocess, "Popen", Server)
    monkeypatch.setattr(claw.time, "sleep", lambda s: None)
    monkeypatch.setattr(start_mod, "_studio_healthy", lambda base: True)
    monkeypatch.setattr(start_mod, "_read_log", lambda path: next(logs))
    monkeypatch.setattr(claw, "_port_free", lambda host, port: True)
    monkeypatch.setattr(start_mod, "_auto_served_server", None)
    monkeypatch.setattr("atexit.register", lambda function: function)

    def launch(model, *settings):
        claw._start_studio("http://127.0.0.1:8888", model, list(settings))
        command = launched[-1]
        return command[command.index("-H") - 1], command[command.index("--no-cloudflare") + 1 :]

    settings = ["--context-length", "8192", "--cache-type-k", "q8_0"]
    model = ["--model", "org/m-GGUF"]
    assert launch("org/m-GGUF", *settings) == ("run", [*model, *settings])
    assert next(logs) == ready
    assert launch(None) == ("studio", [])
    logs = iter([ready])
    assert launch("org/m-GGUF", "--silent", "-q", *settings) == ("run", [*model, *settings])


def test_a_connection_model_loads_nothing_in_studio(studio, started, monkeypatch):
    cfg = claw._claw_config()
    cfg.save_config({**cfg.load_config(), "model": "external::provider-id::gemini-3-pro"})
    _invoke()
    assert started == [(None, []), "shutdown"]
    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: studio.base)
    loaded = []
    monkeypatch.setattr(claw, "_load_model", lambda base, studio, model: loaded.append(model))
    for model in ("external::other::model", "org/m-GGUF"):
        _invoke("--model", model)
        assert studio.asked("/api/claw/start")[-1]["body"]["model"] == model
    assert loaded == ["org/m-GGUF"]


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("attached", [False, True])
def test_the_studio_we_start_gets_the_flags_whole_and_follows_keep_studio(
    studio, started, monkeypatch, keep, attached
):
    def interrupted(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(claw, "_follow_events", interrupted)
    studio.start_body["attached"] = attached
    flags = ["-ctv", "q8_0", "-dev", "CUDA0", "--context-length", "8192"]
    result = _invoke("--model", "org/m-GGUF", *flags, *(["--keep-studio"] if keep else []))
    assert result.exit_code == (0 if attached else 130), result.output
    assert started == [("org/m-GGUF", flags), "keep" if keep else "shutdown"]
    assert ("unsloth studio stop" in result.output) is keep
    assert len(studio.asked("/api/claw/stop")) == (0 if attached else 1)


def test_status_from_a_running_studio(studio):
    telegram = {"paired": True, "bot_username": "fake_claw_bot", "owner_user_id": OWNER_ID}
    studio.status_body = {
        "configured": True,
        "running": True,
        "channels": {"telegram": telegram},
        "model": {"id": "unsloth/Qwen4-8B-GGUF:UD-Q4_K_XL"},
        "workspace": "/x/workspace",
    }
    job = {"slug": "news", "schedule": "daily 09:00", "enabled": True, "deliver": "always"}
    studio.jobs_body = {"jobs": [job]}
    result = _invoke("status")
    assert result.exit_code == 0, result.output
    _shows(
        result,
        f"yes (Unsloth at {studio.base})",
        "unsloth/Qwen4-8B-GGUF:UD-Q4_K_XL",
        f"yes (owner {OWNER_ID})",
        "news  daily 09:00  (on, deliver always)",
        "/x/workspace",
    )
