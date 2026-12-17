# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth claw`: a personal agent the owner talks to over Telegram, run by Unsloth Studio.

The CLI is a controller: Studio's backend polls Telegram and runs the agent. Setup and pairing
talk to the Bot API directly, so they work before Studio is running.
"""

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlparse

import click
import typer
from typer.core import TyperGroup

from unsloth_cli._inference import (
    _USER_AGENT,
    _studio_token,
    ensure_studio_backend_path,
    find_studio_server,
    is_loopback_url,
    urlopen_local,
    urlopen_no_redirect,
    verify_studio_identity,
)


class _ClawGroup(TyperGroup):
    """`unsloth claw [options]` runs the claw: its own options may come anywhere, and the rest are
    `unsloth run` load settings. A subcommand parses as usual."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if any(arg in self.commands for arg in args):
            return super().parse_args(ctx, args)
        # A group stops at its first positional, such as the value of --context-length.
        ctx.allow_interspersed_args = True
        return click.Command.parse_args(self, ctx, args)

    def make_parser(self, ctx: click.Context):
        # Unknown short tokens pass whole, as in `unsloth run`: Click would split `-ctv q8_0`
        # into `-ct q8_0` plus our -v.
        parser = super().make_parser(ctx)
        match_short = getattr(parser, "_match_short_opt", None)
        short_opts = getattr(parser, "_short_opt", None)
        if match_short is None or short_opts is None:
            return parser

        def _match_short_opt(arg, state):
            if len(arg) > 2 and arg[:2] not in short_opts:
                state.largs.append(arg)
                return
            match_short(arg, state)

        parser._match_short_opt = _match_short_opt
        return parser


claw_app = typer.Typer(
    cls = _ClawGroup,
    help = "Run a personal agent you talk to over Telegram, inside Unsloth Studio.",
    epilog = "Other options are `unsloth run` load settings for the model, used when this "
    "command starts Studio: --engine, --context-length, --gpus, or llama-server flags such as "
    "--cache-type-k q8_0 --cache-type-v q8_0. See `unsloth run --help`.",
    invoke_without_command = True,
    context_settings = {
        "help_option_names": ["-h", "--help"],
        "allow_extra_args": True,
        "ignore_unknown_options": True,
    },
)

_DEFAULT_STUDIO_URL = "http://127.0.0.1:8888"
# A saved connection's model, which its provider answers: Studio loads nothing for it.
_CONNECTION_PREFIX = "external::"
_TOKEN_RE = re.compile(r"^\d+:[A-Za-z0-9_-]{30,}$")
_POLL_TIMEOUT_S = 30
# Pings arrive every ~15 s, so three missed ones mean a dead stream.
_EVENTS_READ_TIMEOUT_S = 45.0
_RECONNECT_INITIAL_S = 1.0
_RECONNECT_MAX_S = 15.0
# The backend stops an unwatched claw after 120 s, so a longer outage cannot be resumed.
_RECONNECT_GIVE_UP_S = 300.0
_PLAIN_STUDIO_START_TIMEOUT_S = 300
_CLIP_CHARS = 100
_STOP_TIMEOUT_S = 5.0
_FULL_ACCESS_BANNER = (
    "WARNING: --full-access: tools run on this computer without the sandbox. The agent can "
    "read, change and delete any file your user can, and run any program."
)


def _claw_config():
    """The backend's claw config module (plain files, no heavy imports)."""
    ensure_studio_backend_path(seed_cache_env = False)
    from core.claw import config

    return config


def _fail(message: str, code: int = 1):
    typer.echo(message, err = True)
    raise typer.Exit(code = code)


def _stdin_is_tty() -> bool:
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


class TelegramError(Exception):
    def __init__(
        self,
        message: str,
        code: Optional[int] = None,
    ):
        super().__init__(message)
        self.code = code


def _redact(text: str, token: str) -> str:
    return text.replace(token, "<token>") if token else text


def _telegram(
    api_base: str,
    token: str,
    method: str,
    params: Optional[dict] = None,
    timeout: float = 20.0,
):
    """Call one Bot API method and return its `result`, else raise TelegramError."""
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/bot{token}/{method}",
        data = json.dumps(params or {}).encode(),
        headers = {"Content-Type": "application/json", "User-Agent": _USER_AGENT},
        method = "POST",
    )
    try:
        with urlopen_local(request, timeout = timeout) as response:
            body = json.loads(response.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode() or "{}")
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        body.setdefault("error_code", exc.code)
        body.setdefault("description", f"HTTP {exc.code}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None) or exc
        raise TelegramError(_redact(f"could not reach {api_base}: {reason}", token)) from None
    if not isinstance(body, dict) or not body.get("ok"):
        body = body if isinstance(body, dict) else {}
        code = body.get("error_code")
        raise TelegramError(
            _redact(str(body.get("description") or "unknown error"), token),
            code if isinstance(code, int) else None,
        )
    return body.get("result")


def _bot_username(api_base: str, token: str) -> str:
    try:
        me = _telegram(api_base, token, "getMe")
    except TelegramError as exc:
        if exc.code in (401, 404):
            _fail("Telegram rejected the bot token. Copy it again from @BotFather.", code = 2)
        _fail(f"Couldn't check the bot token with Telegram: {exc}")
    username = (me or {}).get("username") if isinstance(me, dict) else None
    if not username:
        _fail("Telegram did not return a bot username for this token.")
    return str(username)


def _pairing():
    """The pairing checks the Claw window uses too (standard library only)."""
    ensure_studio_backend_path(seed_cache_env = False)
    from core.claw.channels import telegram_pairing

    return telegram_pairing


def _new_pairing_code() -> str:
    return _pairing().new_pairing_code()


def _pairing_attempt(update: dict, code: str, bot_username: str) -> Optional[bool]:
    """True for the right code in a private chat, False for a wrong guess, else None."""
    return _pairing().pairing_attempt(update, code, bot_username)


def _acknowledge(api_base: str, token: str, offset: Optional[int]) -> None:
    """Confirm processed updates so the backend's poller does not replay them."""
    if offset is None:
        return
    try:
        _telegram(api_base, token, "getUpdates", {"offset": offset, "timeout": 0})
    except TelegramError:
        pass


def _wait_for_pairing(api_base: str, token: str, bot_username: str) -> tuple:
    """Long-poll getUpdates until the owner sends the code; return (user_id, chat_id)."""
    pairing = _pairing()
    code = _new_pairing_code()
    typer.echo(
        f"Send /pair {code} to @{bot_username} from your Telegram account "
        f"(expires in {pairing.PAIR_TTL_S // 60} minutes)."
    )
    deadline = time.monotonic() + pairing.PAIR_TTL_S
    offset: Optional[int] = None
    wrong = 0
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            _acknowledge(api_base, token, offset)
            _fail("The pairing code expired. Run `unsloth claw pair` for a new one.")
        wait = int(max(1, min(_POLL_TIMEOUT_S, left)))
        # Unset, getUpdates keeps the filter of whatever polled this bot before.
        params: dict = {"timeout": wait, "allowed_updates": ["message"]}
        if offset is not None:
            params["offset"] = offset
        try:
            updates = _telegram(api_base, token, "getUpdates", params, timeout = wait + 15)
        except TelegramError as exc:
            if exc.code == 409:
                _fail(
                    "Telegram reports another program polling this bot (409 Conflict). Stop it "
                    "(a running `unsloth claw`, or another bot using this token) and try again."
                )
            if exc.code == 401:
                _fail("Telegram rejected the bot token. Run `unsloth claw setup` again.", code = 2)
            typer.echo(f"Telegram: {exc}. Retrying.", err = True)
            time.sleep(2)
            continue
        for update in updates or []:
            update_id = update.get("update_id") if isinstance(update, dict) else None
            if isinstance(update_id, int):
                offset = update_id + 1
            verdict = _pairing_attempt(update, code, bot_username)
            if verdict is True:
                _acknowledge(api_base, token, offset)
                message = update["message"]
                return message["from"]["id"], message["chat"]["id"]
            if verdict is False:
                wrong += 1
                if wrong >= pairing.PAIR_MAX_WRONG:
                    _acknowledge(api_base, token, offset)
                    _fail(
                        f"{pairing.PAIR_MAX_WRONG} wrong pairing codes: this code is void. "
                        "Run `unsloth claw pair` for a new one."
                    )


def _load_config_or_fail(cfg, apply_env: bool = True) -> dict:
    try:
        return cfg.load_config(apply_env = apply_env)
    except ValueError as exc:
        _fail(f"Couldn't read the claw config: {exc}")


def _effective_api_base(cfg, flag: Optional[str]) -> str:
    if flag:
        return flag.strip().rstrip("/")
    return _load_config_or_fail(cfg)["telegram"]["api_base"]


def _save_config(cfg, updates: dict, api_base_flag: Optional[str]) -> None:
    # Without the env override, which applies to one run only.
    config = _load_config_or_fail(cfg, apply_env = False)
    if api_base_flag:
        config["telegram"]["api_base"] = api_base_flag.strip().rstrip("/")
    for key, value in updates.items():
        if isinstance(value, dict):
            config.setdefault(key, {}).update(value)
        else:
            config[key] = value
    cfg.save_config(config)


def _valid_timezone(name: str) -> bool:
    if not name:
        return False
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(name)
        return True
    except Exception:
        return False


def _system_timezone() -> str:
    candidates = []
    env = (os.environ.get("TZ") or "").strip().lstrip(":")
    if env:
        candidates.append(env)
    try:
        import tzlocal
        candidates.append(tzlocal.get_localzone_name())
    except Exception:
        pass
    try:
        link = os.readlink("/etc/localtime")
        if "zoneinfo/" in link:
            candidates.append(link.split("zoneinfo/", 1)[1])
    except OSError:
        pass
    try:
        candidates.append(Path("/etc/timezone").read_text(encoding = "utf-8").strip())
    except OSError:
        pass
    return next((name for name in candidates if name and _valid_timezone(name)), "UTC")


def _choose_timezone(flag: Optional[str], interactive: bool) -> str:
    if flag:
        if not _valid_timezone(flag):
            _fail(f"Unknown timezone {flag!r}. Use an IANA name such as Europe/Berlin.", code = 2)
        return flag
    detected = _system_timezone()
    if not interactive:
        return detected
    while True:
        answer = typer.prompt("Timezone", default = detected).strip()
        if _valid_timezone(answer):
            return answer
        typer.echo(f"Unknown timezone {answer!r}. Use an IANA name such as Europe/Berlin.")


def _read_token(cfg, token_stdin: bool, interactive: bool) -> str:
    if token_stdin:
        return sys.stdin.readline().strip()
    saved = cfg.load_token()
    if saved and (not interactive or typer.confirm("Keep the saved bot token?", default = True)):
        return saved
    if not interactive:
        _fail(
            "No bot token. Pass it on stdin with `unsloth claw setup --token-stdin`, "
            f"or set {cfg.TOKEN_ENV}.",
            code = 2,
        )
    typer.echo("Create a bot with @BotFather in Telegram (/newbot) and paste its token.")
    from unsloth_cli.commands._password_prompt import read_masked

    try:
        return read_masked("Bot token: ").strip()
    except EOFError:
        _fail("No token entered.", code = 2)


class _StudioAuthError(RuntimeError):
    pass


class _Studio:
    """Authenticated JSON calls to a local Studio; a 401 re-mints the desktop token once."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self._token: Optional[str] = None

    def _auth(self, refresh: bool = False) -> str:
        if self._token is None or refresh:
            self._token = _studio_token()
            if not self._token:
                raise _StudioAuthError(
                    "Couldn't authenticate with the local Unsloth Studio (no admin account in "
                    "its auth database). Open Studio once in a browser, then retry."
                )
        return self._token

    def request(
        self,
        method: str,
        path: str,
        payload = None,
        timeout: float = 30.0,
        accept: str = "application/json",
    ):
        for attempt in (0, 1):
            request = urllib.request.Request(
                f"{self.base}{path}",
                data = None if payload is None else json.dumps(payload).encode(),
                headers = {
                    "Authorization": f"Bearer {self._auth(refresh = attempt > 0)}",
                    "Content-Type": "application/json",
                    "Accept": accept,
                    "User-Agent": _USER_AGENT,
                },
                method = method,
            )
            try:
                return urlopen_no_redirect(request, timeout = timeout)
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    continue
                raise

    def json(
        self,
        method: str,
        path: str,
        payload = None,
        timeout: float = 30.0,
    ) -> dict:
        with self.request(method, path, payload, timeout) as response:
            body = json.loads(response.read().decode() or "{}")
        return body if isinstance(body, dict) else {}


def _http_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(exc.read().decode() or "{}")
        detail = body.get("detail")
        if detail:
            return detail if isinstance(detail, str) else json.dumps(detail)
    except Exception:
        pass
    return f"HTTP {exc.code}"


def _local_studio(timeout: float = 3.0) -> Optional[str]:
    """A running Studio on this machine that proved its identity, else None."""
    base = find_studio_server(timeout = timeout)
    if base and is_loopback_url(base) and verify_studio_identity(base, timeout = timeout):
        return base
    return None


def _remote_status(base: str) -> Optional[dict]:
    """/api/claw/status, or None when this Studio has no claw routes or does not answer."""
    try:
        return _Studio(base).json("GET", "/api/claw/status", timeout = 10)
    except (urllib.error.URLError, OSError, ValueError, _StudioAuthError):
        return None


def _refuse_while_running() -> None:
    """Pairing consumes getUpdates, which Telegram allows one consumer at a time."""
    base = _local_studio(timeout = 2.0)
    status = _remote_status(base) if base else None
    if status and status.get("running"):
        _fail(
            f"The claw is running in Unsloth Studio at {base}. Pair from the Claw window, or "
            "stop the claw first (Stop in the Claw window, or Ctrl+C in its `unsloth claw` "
            "terminal), then run this again."
        )


def _pair_and_save(
    cfg, api_base: str, token: str, bot_username: str, api_base_flag: Optional[str]
) -> int:
    user_id, chat_id = _wait_for_pairing(api_base, token, bot_username)
    _save_config(
        cfg,
        {
            "telegram": {
                "owner_user_id": user_id,
                "owner_chat_id": chat_id,
                "bot_username": bot_username,
            }
        },
        api_base_flag,
    )
    try:
        _telegram(
            api_base, token, "sendMessage", {"chat_id": chat_id, "text": _pairing().PAIRED_GREETING}
        )
    except TelegramError as exc:
        typer.echo(f"Paired, but the greeting could not be sent: {exc}", err = True)
    typer.echo(f"Paired with Telegram user {user_id}.")
    return user_id


def _run_setup(
    *,
    token_stdin: bool,
    api_base_flag: Optional[str],
    timezone: Optional[str],
    owner_id: Optional[int],
    interactive: bool,
) -> None:
    cfg = _claw_config()
    _refuse_while_running()
    token = _read_token(cfg, token_stdin, interactive)
    if not _TOKEN_RE.match(token):
        _fail(
            "That does not look like a bot token (expected digits, a colon, then 30+ characters).",
            code = 2,
        )
    api_base = _effective_api_base(cfg, api_base_flag)
    bot_username = _bot_username(api_base, token)
    typer.echo(f"Bot: @{bot_username}")
    try:
        _telegram(api_base, token, "deleteWebhook", {"drop_pending_updates": False})
    except TelegramError as exc:
        _fail(f"Couldn't remove the bot's webhook: {exc}")
    tz = _choose_timezone(timezone, interactive)
    if (os.environ.get(cfg.TOKEN_ENV) or "").strip() != token:
        cfg.save_token(token)
    # Saved before pairing, so `unsloth claw pair` can resume if the code expires.
    _save_config(cfg, {"timezone": tz, "telegram": {"bot_username": bot_username}}, api_base_flag)
    typer.echo(f"Timezone: {tz}")
    if owner_id is not None:
        if owner_id <= 0:
            _fail("--owner-id must be a positive Telegram user id.", code = 2)
        # A private chat's id is the user's id.
        _save_config(
            cfg, {"telegram": {"owner_user_id": owner_id, "owner_chat_id": owner_id}}, api_base_flag
        )
        typer.echo(f"Owner: Telegram user {owner_id}.")
    else:
        _pair_and_save(cfg, api_base, token, bot_username, api_base_flag)
    typer.echo(f"Claw files: {cfg.claw_home()}")
    typer.echo("Setup complete.")


@claw_app.command("setup")
def setup(
    token_stdin: bool = typer.Option(False, "--token-stdin", help = "Read the token from stdin."),
    telegram_api_base: Optional[str] = typer.Option(
        None, "--telegram-api-base", help = "Bot API base URL (a self-hosted Bot API server)."
    ),
    timezone: Optional[str] = typer.Option(
        None, "--timezone", help = "IANA timezone for schedules and dates. Default: this computer's"
    ),
    owner_id: Optional[int] = typer.Option(
        None, "--owner-id", help = "Your numeric Telegram user id, to skip pairing."
    ),
):
    """Save the Telegram bot token and timezone, then pair your Telegram account."""
    _run_setup(
        token_stdin = token_stdin,
        api_base_flag = telegram_api_base,
        timezone = timezone,
        owner_id = owner_id,
        interactive = _stdin_is_tty() and not token_stdin,
    )
    typer.echo("Start the claw with: unsloth claw")


@claw_app.command("pair")
def pair():
    """Pair your Telegram account with the bot (setup must have saved a token)."""
    cfg = _claw_config()
    token = cfg.load_token()
    if not token:
        _fail("No bot token saved. Run `unsloth claw setup` first.", code = 2)
    _refuse_while_running()
    api_base = _effective_api_base(cfg, None)
    bot_username = _bot_username(api_base, token)
    _pair_and_save(cfg, api_base, token, bot_username, None)


@claw_app.command("path")
def path():
    """Print the claw's home folder (persona, memory and job files)."""
    typer.echo(str(_claw_config().claw_home()))


def _yes_no(value) -> str:
    return "yes" if value else "no"


@claw_app.command("status")
def status():
    """Show whether the claw is configured, paired and running."""
    cfg = _claw_config()
    base = _local_studio(timeout = 2.0)
    remote = _remote_status(base) if base else None
    if remote is not None:
        bot = remote.get("bot_username") or ""
        rows = [
            ("Configured", _yes_no(remote.get("configured")) + (f" (bot @{bot})" if bot else "")),
            (
                "Paired",
                _yes_no(remote.get("paired"))
                + (f" (owner {remote['owner_user_id']})" if remote.get("owner_user_id") else ""),
            ),
            ("Running", _yes_no(remote.get("running")) + f" (Studio at {base})"),
            ("Model", remote.get("model") or "whatever Studio has loaded"),
            ("Access", remote.get("access") or "sandbox"),
            ("Timezone", remote.get("timezone") or "UTC"),
            ("Claw home", remote.get("claw_home") or str(cfg.claw_home())),
        ]
        if remote.get("workspace"):
            rows.append(("Workspace", remote["workspace"]))
        if remote.get("last_error"):
            rows.append(("Last error", remote["last_error"]))
        jobs = remote.get("jobs") or []
    else:
        config = _load_config_or_fail(cfg)
        telegram = config.get("telegram") or {}
        bot = telegram.get("bot_username") or ""
        owner = telegram.get("owner_user_id")
        rows = [
            ("Configured", _yes_no(cfg.load_token()) + (f" (bot @{bot})" if bot else "")),
            ("Paired", _yes_no(cfg.is_paired(config)) + (f" (owner {owner})" if owner else "")),
            (
                "Running",
                "no (Unsloth Studio is not running)"
                if base is None
                else f"unknown (Studio at {base} has no claw support)",
            ),
            ("Model", config.get("model") or "whatever Studio has loaded"),
            ("Access", config.get("access") or "sandbox"),
            ("Timezone", config.get("timezone") or "UTC"),
            ("Claw home", str(cfg.claw_home())),
        ]
        jobs = []
    width = max(len(label) for label, _ in rows) + 2
    for label, value in rows:
        typer.echo(f"{label + ':':<{width}}{value}")
    if jobs:
        typer.echo(f"Jobs ({len(jobs)}):")
        for job in jobs:
            state = "on" if job.get("enabled", True) else "paused"
            next_run = job.get("next_run_at")
            when = f", next {_clock(next_run, with_date = True)}" if next_run else ""
            typer.echo(
                f"  {job.get('slug')}  {job.get('schedule') or ''}  "
                f"({state}, deliver {job.get('deliver') or 'on_finding'}{when})"
            )


def _clock(value, with_date: bool = False) -> str:
    """Local wall-clock time for an epoch in ms (or s), or an ISO string passed through."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = value / 1000 if value > 1e11 else value
        return time.strftime("%Y-%m-%d %H:%M" if with_date else "%H:%M:%S", time.localtime(seconds))
    if isinstance(value, str) and value:
        return value
    return time.strftime("%H:%M:%S")


def _clip(text: str, verbose: bool) -> str:
    text = str(text or "")
    if verbose:
        return text
    text = " ".join(text.split())
    return text if len(text) <= _CLIP_CHARS else text[: _CLIP_CHARS - 3].rstrip() + "..."


def _count_files(value) -> int:
    if isinstance(value, list):
        return len(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _format_event(event: dict, verbose: bool) -> Optional[str]:
    """One terminal line for a claw event, or None for keepalives."""
    kind = event.get("type")
    if kind == "ping" or not kind:
        return None
    stamp = _clock(event.get("time"))
    text = event.get("text") or ""
    if kind == "inbound":
        files = _count_files(event.get("files"))
        attached = f" [+{_plural(files, 'file')}]" if files else ""
        who = event.get("from") or "owner"
        return f"{stamp}  <- {who}: {_clip(text, verbose)}{attached}"
    if kind == "reply":
        details = [_plural(len(text), "char")]
        files = _count_files(event.get("files"))
        if files:
            details.append(_plural(files, "file"))
        line = f"{stamp}  -> reply ({', '.join(details)})"
        return f"{line}: {text}" if verbose and text else line
    if kind == "job_run":
        slug = str(event.get("job") or event.get("slug") or "?")
        # The backend's text already reads "<slug>: <status>, <outcome>, delivered".
        if text.startswith(f"{slug}:"):
            line = f"{stamp}  job {_clip(text, verbose)}"
        else:
            line = f"{stamp}  job {slug}: {event.get('outcome') or _clip(text, verbose)}"
        message = event.get("message")
        return f"{line}\n{message}" if verbose and message else line
    if not text:
        # Window bookkeeping (queue, live runs, settings): nothing to print.
        return None
    if kind == "notice":
        return f"{stamp}  [notice] {_clip(text, verbose)}"
    if kind == "error":
        return f"{stamp}  error: {_clip(text, verbose)}"
    if kind == "status":
        return f"{stamp}  status: {_clip(text, verbose)}"
    if kind == "ignored":
        return f"{stamp}  ignored: {_clip(text, verbose)}"
    return None


def _iter_sse(response):
    """Decoded `data:` payloads of a Server-Sent Events stream."""
    data: list = []
    while True:
        raw = response.readline()
        if not raw:
            return
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            if data:
                payload = "\n".join(data)
                data = []
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    yield event
            continue
        if line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)


class _Stats:
    def __init__(self):
        self.started = time.monotonic()
        self.inbound = 0
        self.replies = 0
        self.jobs = 0
        self.errors = 0

    def count(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "inbound":
            self.inbound += 1
        elif kind == "reply":
            self.replies += 1
        elif kind == "job_run" and event.get("phase") != "started":
            self.jobs += 1
        elif kind == "error":
            self.errors += 1

    def summary(self) -> str:
        minutes = int((time.monotonic() - self.started) // 60)
        took = f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"
        replies = "1 reply" if self.replies == 1 else f"{self.replies} replies"
        return (
            f"Claw stopped after {took}: {_plural(self.inbound, 'message')} in, {replies}, "
            f"{_plural(self.jobs, 'job run')}, {_plural(self.errors, 'error')}."
        )


def _emit(event: dict, verbose: bool) -> None:
    line = _format_event(event, verbose)
    if line is None:
        return
    if event.get("type") == "error":
        typer.secho(line, fg = typer.colors.RED)
    else:
        typer.echo(line)


def _follow_events(
    studio: _Studio,
    lease_id: str,
    verbose: bool,
    stats: _Stats,
    server = None,
    since_ms: int = 0,
) -> str:
    """Print events until the claw stops and return why; reconnect with backoff on drops.

    The stream opens with a backlog of recent events: `after` resumes past the last one seen,
    and events older than `since_ms` (earlier sessions) are skipped.
    """
    backoff = _RECONNECT_INITIAL_S
    lost_since: Optional[float] = None
    last_seq = 0
    while True:
        path = f"/api/claw/events?lease_id={quote(lease_id)}"
        if last_seq:
            path += f"&after={last_seq}"
        try:
            response = studio.request(
                "GET", path, timeout = _EVENTS_READ_TIMEOUT_S, accept = "text/event-stream"
            )
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500 and exc.code not in (401, 408, 429):
                return f"The claw is no longer running: {_http_detail(exc)}"
            response = None
        except (urllib.error.URLError, OSError):
            response = None
        if response is not None:
            if lost_since is not None:
                typer.echo(f"{_clock(None)}  reconnected to Unsloth Studio")
            lost_since = None
            backoff = _RECONNECT_INITIAL_S
            try:
                with response:
                    for event in _iter_sse(response):
                        seq = event.get("seq")
                        if isinstance(seq, int):
                            if seq <= last_seq:
                                continue
                            last_seq = seq
                        stamp = event.get("time")
                        if isinstance(stamp, int) and stamp < since_ms:
                            continue
                        stats.count(event)
                        _emit(event, verbose)
                        # Pings carry the service state, so a claw stopped elsewhere ends this too.
                        if event.get("running") is False:
                            return "The claw stopped" + (
                                f": {event['text']}" if event.get("text") else "."
                            )
            except (OSError, ValueError):
                pass
        if server is not None and server.poll() is not None:
            return "The Unsloth Studio server this command started has exited."
        now = time.monotonic()
        if lost_since is None:
            lost_since = now
            typer.echo(
                f"{_clock(None)}  lost the Unsloth Studio event stream; reconnecting", err = True
            )
        elif now - lost_since > _RECONNECT_GIVE_UP_S:
            gone = int(_RECONNECT_GIVE_UP_S)
            return f"Unsloth Studio at {studio.base} has not answered for {gone} s."
        time.sleep(backoff)
        backoff = min(backoff * 2, _RECONNECT_MAX_S)


def _port_free(host: str, port: int) -> bool:
    import socket
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _free_port(host: str) -> int:
    import socket
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def _start_studio(base: str, model: Optional[str], run_args: list[str]) -> tuple:
    """Start Studio on loopback, with `unsloth run` when there is a model so every load setting
    of that command applies; return (base, server) once it serves, and the model is loaded."""
    import atexit

    from unsloth_cli.commands import start as start_mod
    from unsloth_cli.commands.studio import _managed_cli_argv

    # The claw waits for the load banner these hide; Studio's output goes to a log here anyway.
    run_args = [arg for arg in run_args if arg not in ("--silent", "-q")]
    parsed = urlparse(base)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8888
    if not _port_free(host, port):
        port = _free_port(host)
    base = start_mod._effective_base(base, port)
    command = [
        *_managed_cli_argv(Path(sys.executable)),
        "run" if model else "studio",
        "-H",
        host,
        "-p",
        str(port),
        "--no-cloudflare",
        *(["--model", model, *run_args] if model else []),
    ]
    log_path = Path(tempfile.gettempdir()) / f"unsloth-claw-studio-{os.getpid()}.log"
    typer.echo("Starting Unsloth Studio")
    typer.echo(f"Server log: {log_path}")
    log_path.unlink(missing_ok = True)
    log = os.fdopen(os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")
    kwargs: dict = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        # Own session, so Ctrl+C here reaches only this CLI and the stop request still lands.
        kwargs["start_new_session"] = True
    try:
        server = subprocess.Popen(command, **kwargs)
    finally:
        log.close()
    start_mod._auto_served_server = server
    atexit.register(start_mod._shutdown_auto_served)
    if model:
        typer.echo(f"Loading {model}{' ' + ' '.join(run_args) if run_args else ''}")
    deadline = time.monotonic() + _PLAIN_STUDIO_START_TIMEOUT_S
    healthy = False
    # No deadline once Studio serves: a download can take long, and `unsloth run` exits if the
    # load fails.
    while healthy or time.monotonic() < deadline:
        if server.poll() is not None:
            tail = start_mod._redacted_log_tail(log_path)
            start_mod._shutdown_auto_served()
            _fail(f"Unsloth Studio stopped before it was ready. Last log lines:\n{tail}")
        healthy = healthy or start_mod._studio_healthy(base)
        if healthy and (not model or "Model loaded:" in start_mod._read_log(log_path)):
            if model:
                typer.echo(f"Model ready: {model}")
            return base, server
        time.sleep(1.0)
    start_mod._shutdown_auto_served()
    _fail(
        f"Unsloth Studio did not become ready in {_PLAIN_STUDIO_START_TIMEOUT_S} s. See {log_path}."
    )


def _attach_or_start(
    api_base_flag: Optional[str], cfg, model: Optional[str], run_args: list[str]
) -> tuple:
    """Return (base, server); server is a Popen only when this command started Studio."""
    from unsloth_cli.commands import start as start_mod

    base = find_studio_server()
    if base is not None:
        if not is_loopback_url(base):
            _fail(f"The claw runs only on a local Unsloth Studio; {base} is not on this computer.")
        if not verify_studio_identity(base):
            _fail(
                f"Couldn't verify that {base} is your Unsloth Studio (another user or program "
                "may own that port)."
            )
        if run_args:
            _fail(
                f"Unsloth Studio is already running at {base}, so {' '.join(run_args)} cannot "
                "change how it loads a model. Load the model with those settings in Studio, or "
                "stop Studio and run this again.",
                code = 2,
            )
        if api_base_flag:
            typer.echo(
                f"Warning: Unsloth Studio is already running at {base} and uses its own Telegram "
                "API base setting; --telegram-api-base applies only to a Studio this command "
                "starts.",
                err = True,
            )
        return base, None
    expected = os.environ.get("UNSLOTH_STUDIO_URL", _DEFAULT_STUDIO_URL).rstrip("/")
    if not is_loopback_url(expected) or urlparse(expected).scheme != "http":
        _fail(
            f"No Unsloth Studio answers at {expected}, and the claw starts one only on a "
            "local http:// address."
        )
    expected = start_mod._effective_base(expected)
    if api_base_flag:
        os.environ[cfg.API_BASE_ENV] = api_base_flag.strip().rstrip("/")
    if run_args and not model:
        _fail(f"{' '.join(run_args)}: load settings need a model; pass --model.", code = 2)
    return _start_studio(expected, model, run_args)


def _load_model(base: str, studio: _Studio, model: str) -> None:
    from unsloth_cli.commands import start as start_mod

    repo, variant = start_mod._split_repo_variant(model)
    entry = start_mod._resolve_model(
        base, studio._auth(), repo, start_mod.LoadOptions(gguf_variant = variant)
    )
    typer.echo(f"Model ready: {entry.get('id', repo)}")


def _stop_claw(studio: _Studio, lease_id: str, server, keep_studio: bool) -> None:
    """Best-effort stop; a second Ctrl+C exits at once."""
    from unsloth_cli.commands import start as start_mod

    previous = None
    try:
        previous = signal.signal(signal.SIGINT, lambda *_: os._exit(130))
    except ValueError:
        pass
    try:
        try:
            with studio.request(
                "POST", "/api/claw/stop", {"lease_id": lease_id}, timeout = _STOP_TIMEOUT_S
            ):
                pass
        except Exception:
            pass
        if server is not None:
            if keep_studio and start_mod._keep_auto_served():
                typer.echo(
                    f"Unsloth Studio is still running at {studio.base}. "
                    "Stop it with: unsloth studio stop"
                )
            else:
                start_mod._shutdown_auto_served()
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


def _run_claw(
    *,
    model: Optional[str],
    full_access: bool,
    keep_studio: bool,
    studio_url: Optional[str],
    telegram_api_base: Optional[str],
    verbose: bool,
    run_args: list[str],
) -> None:
    cfg = _claw_config()
    if studio_url:
        os.environ["UNSLOTH_STUDIO_URL"] = studio_url.strip().rstrip("/")
    config = _load_config_or_fail(cfg)
    if not cfg.load_token() or not cfg.is_paired(config):
        if not _stdin_is_tty():
            _fail(
                "The claw is not set up yet. Run `unsloth claw setup` in a terminal, or "
                "`unsloth claw setup --token-stdin` with the bot token on stdin.",
                code = 2,
            )
        _run_setup(
            token_stdin = False,
            api_base_flag = telegram_api_base,
            timezone = None,
            owner_id = None,
            interactive = True,
        )
        config = _load_config_or_fail(cfg)
    if full_access:
        typer.secho(_FULL_ACCESS_BANNER, fg = typer.colors.RED, bold = True, err = True)
    chosen = model or config.get("model")
    local_model = None if (chosen or "").startswith(_CONNECTION_PREFIX) else chosen
    base, server = _attach_or_start(telegram_api_base, cfg, local_model, run_args)
    studio = _Studio(base)
    lease_id = str(uuid.uuid4())
    try:
        # A Studio this command started has loaded the claw's model; a running one loads only
        # what --model names, so the claw does not swap the model of a Studio someone is using.
        if model and local_model and server is None:
            # Checked before the load, which would swap the model of the claw already running.
            if (_remote_status(base) or {}).get("running"):
                _fail("A claw is already running. Stop it first (Ctrl+C in its terminal).")
            _load_model(base, studio, model)
        # A margin for the clock granularity between this process and the backend.
        since_ms = int(time.time() * 1000) - 2000
        try:
            started = studio.json(
                "POST",
                "/api/claw/start",
                {"lease_id": lease_id, "model": model, "full_access": full_access},
            )
        except urllib.error.HTTPError as exc:
            detail = _http_detail(exc)
            if exc.code == 404:
                detail = (
                    "this Unsloth Studio has no claw support; update it with "
                    "`unsloth studio update`"
                )
            elif exc.code == 400:
                detail += " Run `unsloth claw setup` to fix the configuration."
            _fail(f"Couldn't start the claw: {detail}")
        except (urllib.error.URLError, OSError) as exc:
            _fail(f"Couldn't reach Unsloth Studio at {base}: {getattr(exc, 'reason', None) or exc}")
    except BaseException:
        if server is not None:
            from unsloth_cli.commands import start as start_mod
            start_mod._shutdown_auto_served()
        raise
    bot = started.get("bot_username") or (config.get("telegram") or {}).get("bot_username") or ""
    # The backend's answer: claw.json can grant full access without the flag.
    full = started.get("access") == "full" or started.get("full_access", full_access)
    access = "full access" if full else "sandboxed tools"
    stats = _Stats()
    if started.get("attached"):
        # Started from the Claw window: this terminal follows it and leaves it running.
        typer.echo(
            f"The claw runs in Unsloth Studio at {base} (@{bot}, {access}), started from the "
            "Claw window. Following it; Ctrl+C stops following."
        )
        try:
            reason = _follow_events(studio, lease_id, verbose, stats, server, since_ms)
        except KeyboardInterrupt:
            typer.echo("")
            typer.echo("The claw keeps running in Unsloth Studio.")
            raise typer.Exit(code = 0)
        typer.echo(reason, err = True)
        raise typer.Exit(code = 1)
    typer.echo(
        f"Claw running as @{bot} in Unsloth Studio at {base} ({access}). Press Ctrl+C to stop."
    )
    try:
        reason = _follow_events(studio, lease_id, verbose, stats, server, since_ms)
    except KeyboardInterrupt:
        typer.echo("")
        typer.echo("Stopping the claw...")
        _stop_claw(studio, lease_id, server, keep_studio)
        typer.echo(stats.summary())
        raise typer.Exit(code = 130)
    typer.echo(reason, err = True)
    _stop_claw(studio, lease_id, server, keep_studio)
    typer.echo(stats.summary())
    raise typer.Exit(code = 1)


@claw_app.callback(invoke_without_command = True)
def claw(
    ctx: typer.Context,
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help = "Load this model (REPO[:VARIANT]) for the claw. Default: claw.json's model, "
        "else what Studio has loaded.",
    ),
    full_access: bool = typer.Option(
        False, "--full-access", help = "Run tools on this computer without the sandbox."
    ),
    keep_studio: bool = typer.Option(
        False, "--keep-studio", help = "Leave a Studio this command started running after Ctrl+C."
    ),
    studio_url: Optional[str] = typer.Option(
        None,
        "--studio-url",
        help = "Local Unsloth Studio URL. Default: the running one, else http://127.0.0.1:8888.",
    ),
    telegram_api_base: Optional[str] = typer.Option(
        None, "--telegram-api-base", help = "Bot API base URL for a Studio this command starts."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help = "Print full message texts."),
):
    """Run the claw: Unsloth Studio answers your Telegram messages until Ctrl+C."""
    if ctx.invoked_subcommand is not None:
        return
    try:
        _run_claw(
            model = model,
            full_access = full_access,
            keep_studio = keep_studio,
            studio_url = studio_url,
            telegram_api_base = telegram_api_base,
            verbose = verbose,
            run_args = list(ctx.args),
        )
    except _StudioAuthError as exc:
        _fail(str(exc))
