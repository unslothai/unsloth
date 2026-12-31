# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import itertools
import json
import stat
import sys
import time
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
STOPPED = {"type": "ping", "running": False}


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
    telegram.allowed = ["callback_query"]
    telegram.inject_text("hello there")
    telegram.inject_text("/pair 000000")
    telegram.inject_text(f"/pair {CODE}", from_id = STRANGER_ID, chat_id = -1001)
    telegram.inject_text(f"/pair@other_bot {CODE}", from_id = STRANGER_ID)
    telegram.inject_text(f"/pair@fake_claw_bot {CODE}")
    telegram.inject_text("sent after pairing")

    result = _setup(telegram, TOKEN, "--timezone", "Europe/Berlin")
    assert result.exit_code == 0, result.output
    _shows(result, f"Send /pair {CODE} to @fake_claw_bot", f"Paired with Telegram user {OWNER_ID}")
    assert TOKEN not in result.output

    for name in ("secrets.json", "claw.json"):
        assert stat.S_IMODE((home / name).stat().st_mode) == 0o600
    assert json.loads((home / "secrets.json").read_text()) == {"telegram_bot_token": TOKEN}
    saved = json.loads((home / "claw.json").read_text())
    owner = saved["telegram"]["owner_user_id"], saved["telegram"]["owner_chat_id"]
    assert (saved["timezone"], owner) == ("Europe/Berlin", (OWNER_ID, OWNER_ID))
    assert [m["chat_id"] for m in telegram.sent] == [OWNER_ID]
    assert telegram.calls["deleteWebhook"] == 1
    assert [u["message"]["text"] for u in telegram._updates] == ["sent after pairing"]


@pytest.mark.parametrize("void_at", [5, 100])
def test_five_wrong_codes_lock_their_sender_out(home, telegram, monkeypatch, void_at):
    cfg, pairing = claw._claw_config(), claw._pairing()
    cfg.save_token(TOKEN)
    monkeypatch.setattr(pairing, "PAIR_MAX_WRONG_ALL", void_at)
    monkeypatch.setattr(pairing, "PAIR_TTL_S", 2)
    for _ in range(pairing.PAIR_MAX_WRONG):
        telegram.inject_text("/pair 111111")
    telegram.inject_text(f"/pair {CODE}")
    result = _invoke("pair", env = {"UNSLOTH_CLAW_TELEGRAM_API_BASE": telegram.base})
    assert result.exit_code == 1
    assert ("void" if void_at == 5 else pairing.PAIR_LOCKED) in result.output
    assert not cfg.is_paired(cfg.load_config())
    assert not telegram.sent


def test_owner_id_skips_pairing_and_a_malformed_token_is_not_saved(home, telegram):
    assert _invoke().exit_code == 2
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
        self.bodies: dict = {
            "start": {"running": True, "channels": {"telegram": {"bot_username": "fake_claw_bot"}}},
            "stop": {"running": False},
            "status": {"running": False},
        }
        self.server = serve(self._respond)
        self.base = self.server.base

    def _respond(self, handler, raw):
        path = handler.path.removeprefix("/api/claw/")
        auth = handler.headers.get("Authorization")
        self.requests.append({"path": path, "body": json.loads(raw or b"null"), "auth": auth})
        name = path.split("?")[0]
        if name == "start" and self.start_answers:
            return self.start_answers.pop(0)
        if name != "events":
            return 200, self.bodies[name]
        handler.send_response(200)
        handler.end_headers()
        for event in self.streams.pop(0) if self.streams else [STOPPED]:
            handler.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    def asked(self, name):
        return [r for r in self.requests if r["path"].startswith(name)]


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
    monkeypatch.setattr(claw, "_load_model", lambda *a: pytest.fail("swapped the model"))
    yield fake
    fake.server.stop()


def _event(seq, kind, text, **fields):
    return {"seq": seq, "type": kind, "time": int(time.time() * 1000), "text": text, **fields}


def _interrupt(*args):
    raise KeyboardInterrupt


def test_run_prints_events_and_stops_on_ctrl_c(studio, monkeypatch):
    studio.start_answers = [(401, {"detail": "expired"})]
    studio.streams.append(
        [
            _event(1, "inbound", "an hour ago", time = int(time.time() - 3600) * 1000),
            _event(2, "inbound", "what's the weather", files = []),
            _event(3, "reply", "x" * 312, files = ["plot.png"]),
            _event(4, "job_run", "news: started", job = "news", phase = "started"),
            _event(5, "notice", "Ctrl+C"),
        ]
    )
    emit = claw._emit
    monkeypatch.setattr(claw, "_emit", lambda *a: _interrupt() if a[0]["seq"] == 5 else emit(*a))
    result = _invoke("--full-access")
    assert result.exit_code == 130, result.output
    _shows(
        result,
        "tools run on this computer without the sandbox",
        "<- owner: what's the weather",
        "-> reply (312 chars, 1 file)",
        "job news: started",
        "1 message in, 1 reply",
    )
    assert "an hour ago" not in result.output
    assert "x" * 312 not in result.output

    _, start = studio.asked("start")
    lease = start["body"]["lease_id"]
    assert lease and start["body"] == {"lease_id": lease, "full_access": True, "model": None}
    assert start["auth"] == "Bearer jwt-2"
    assert [r["body"] for r in studio.asked("stop")] == [{"lease_id": lease}]
    assert [f"lease_id={lease}" in r["path"] for r in studio.asked("events")] == [True]


def test_run_reconnects_past_the_last_event_seen_and_ends_when_the_claw_stopped(studio):
    first = _event(1, "inbound", "first")
    studio.streams = [[first], [first, _event(2, "error", "Telegram 409 Conflict"), STOPPED]]
    result = _invoke("-v")
    assert result.exit_code == 1
    assert result.output.count("<- owner: first") == 1
    _shows(result, "reconnected to Unsloth", "Telegram 409 Conflict", "The claw stopped.")
    before, after = [r["path"] for r in studio.asked("events")]
    assert "after=" not in before and after.endswith("&after=1")
    assert len(studio.asked("stop")) == 1


def test_a_restarted_studio_whose_claw_is_stopped_ends_the_run(studio):
    restarted = {"type": "ping", "running": False, "seq": 0}
    studio.streams = [[_event(5, "inbound", "first")], [restarted], [restarted], [restarted]]
    result = _invoke()
    assert result.exit_code == 1
    _shows(result, "The claw stopped.")
    assert len(studio.asked("events")) == 2


def test_a_second_claw_neither_runs_nor_swaps_the_model_nor_sets_up(studio, telegram):
    studio.start_answers = [(409, {"detail": "Another claw is running (started 5 min ago)."})]
    result = _invoke()
    assert result.exit_code == 1 and "Another claw is running (started 5" in result.output
    assert not studio.asked("events")

    studio.bodies["status"] = {"running": True}
    result = _invoke("--model", "org/other-GGUF:Q4_K_M")
    assert result.exit_code == 1 and "already running" in result.output
    assert len(studio.asked("start")) == 1

    assert _setup(telegram, TOKEN).exit_code == 1
    assert not telegram.calls


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("attached", [False, True])
def test_the_studio_we_start_gets_the_flags_whole_and_follows_keep_studio(
    studio, monkeypatch, keep, attached
):
    calls = []

    def start_studio(base, model, run_args):
        calls.append((model, run_args))
        return studio.base, object()

    monkeypatch.setattr(claw, "find_studio_server", lambda timeout = 3.0: None)
    monkeypatch.setattr(claw, "_start_studio", start_studio)
    monkeypatch.setattr(claw, "_follow_events", _interrupt)
    monkeypatch.setattr(start_mod, "_keep_auto_served", lambda: calls.append("keep") or True)
    monkeypatch.setattr(start_mod, "_shutdown_auto_served", lambda: calls.append("shutdown"))
    studio.bodies["start"]["attached"] = attached
    flags = ["-ctv", "q8_0", "-dev", "CUDA0", "--context-length", "8192"]
    result = _invoke("--model", "org/m-GGUF", *flags, *(["--keep-studio"] if keep else []))
    assert result.exit_code == (0 if attached else 130), result.output
    assert calls == [("org/m-GGUF", flags), "keep" if keep else "shutdown"]
    assert len(studio.asked("stop")) == (0 if attached else 1)


def test_status_from_a_running_studio(studio):
    studio.bodies["status"] = {
        "configured": True,
        "running": True,
        "channels": {"telegram": {"paired": True, "owner_user_id": OWNER_ID}},
    }
    job = {"slug": "news", "schedule": "daily 09:00", "enabled": True, "deliver": "always"}
    studio.bodies["jobs"] = {"jobs": [job]}
    result = _invoke("status")
    assert result.exit_code == 0, result.output
    _shows(result, studio.base, f"owner {OWNER_ID}", "news  daily 09:00")


@pytest.mark.skipif(not hasattr(time, "tzset"), reason = "Windows cannot change the zone here")
def test_status_shows_runs_in_the_agents_time_zone(studio, monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        studio.bodies["status"] = {"running": True, "timezone": "Europe/Lisbon"}
        weekly = {"slug": "news", "schedule": "weekdays 08:30", "next_run_at": 1798792200000}
        once = {"slug": "bread", "schedule": "once on 2026-12-31 11:05", "completed": True}
        studio.bodies["jobs"] = {"jobs": [{**weekly, "enabled": True}, {**once, "enabled": True}]}
        out = _invoke("status").output
    finally:
        monkeypatch.undo()
        time.tzset()
    assert "next 2027-01-01 08:30" in out
    assert "bread  once on 2026-12-31 11:05  (done" in out
