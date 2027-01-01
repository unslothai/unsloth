# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import atexit
import base64
import concurrent.futures
import contextvars
import hashlib
import importlib
import ipaddress
import json
import logging
import ssl
import mimetypes
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import aclosing, asynccontextmanager, contextmanager, nullcontext
from functools import cache, partial, wraps
from typing import Any, Optional, get_type_hints
from urllib.parse import parse_qs, quote, unquote, unquote_plus, urljoin, urlsplit, urlunsplit
from weakref import WeakKeyDictionary

from loggers import get_logger
from utils.account_context import (
    OWNER_ACCOUNT_ID,
    account_thread,
    current_account_id,
    is_owner_context,
    via_api_key_context,
)

from core.inference import mcp_images

logger = get_logger(__name__)

MCP_TOOL_PREFIX = "mcp__"
_WINDOWS_BATCH_ALWAYS_UNSAFE_ARGUMENT_CHARS = frozenset('%!"\r\n')
_WINDOWS_BATCH_UNQUOTED_UNSAFE_ARGUMENT_CHARS = frozenset("&|<>^()")

# Failed probes cool off, so a down server doesn't hang every send.
FAILED_PROBE_COOLOFF_SECONDS = 60.0
OAUTH_FAILED_PROBE_COOLOFF_SECONDS = 300.0

_oauth_token_store = None
_account_oauth_token_stores: dict[str, Any] = {}
_oauth_refresh_locks: dict[Any, threading.Lock] = {}
_oauth_refresh_locks_guard = threading.Lock()
_oauth_callback_ports: set[int] = set()


def _managed_mcp_restricted() -> bool:
    return not is_owner_context()


def _account_key(value):
    if is_owner_context():
        return value
    return current_account_id(), value


def _public_mcp_addresses(url: str) -> list[str]:
    from fastapi import HTTPException
    from core.inference.providers import _metadata_address, _metadata_host, managed_private_url_hint
    from utils.managed_provider_url_settings import get_managed_private_provider_urls_allowed

    private_allowed = get_managed_private_provider_urls_allowed()
    detail = "Managed accounts may only use public-network HTTP MCP servers."
    if not private_allowed:
        detail += managed_private_url_hint()
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("HTTP URL required")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Use MCP headers for credentials")
        host = parsed.hostname
        if "%" in host:
            raise ValueError("Scoped addresses are not public")
        if _metadata_host(host):
            raise ValueError("Cloud metadata address")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = socket.getaddrinfo(host, port, type = socket.SOCK_STREAM)
        if not addresses:
            raise ValueError("No addresses")
        for *_, sockaddr in addresses:
            address = ipaddress.ip_address(sockaddr[0])
            address = getattr(address, "ipv4_mapped", None) or address
            if _metadata_address(str(address)):
                raise ValueError("Cloud metadata address")
            if private_allowed:
                continue
            if not address.is_global or address.is_multicast or address.is_reserved:
                raise ValueError("Non-public address")
        return list(dict.fromkeys(sockaddr[0] for *_, sockaddr in addresses))
    except (OSError, ValueError, UnicodeError) as exc:
        raise HTTPException(status_code = 400, detail = detail) from exc


def validate_mcp_address(url: str) -> None:
    # Studio's Decisions server runs in process; with a local model no request leaves this machine.
    if not _managed_mcp_restricted() or (is_studio_decisions(url) and _local_decisions()):
        return
    if is_studio_tools(url):
        return
    if is_stdio(url):
        from fastapi import HTTPException
        raise HTTPException(
            status_code = 400,
            detail = "Only the installation owner may register local-command MCP servers.",
        )
    _public_mcp_addresses(url)


def _public_http_client_factory(**kwargs):
    """Pins public destinations, redirects and OAuth discovery too; ignores proxy env vars, which could reach LAN."""
    from mcp.shared._httpx_utils import create_mcp_http_client

    client_type = get_type_hints(create_mcp_http_client)["return"]
    http = importlib.import_module(client_type.__module__.split(".")[0])

    class PublicTransport(http.AsyncBaseTransport):
        def __init__(self):
            # Separate pools retain TLS identity when two names resolve to one IP.
            self.transports = {}

        async def handle_async_request(self, request):
            addresses = await asyncio.to_thread(_public_mcp_addresses, str(request.url))
            origin = (request.url.scheme, request.url.host, request.url.port)
            if origin not in self.transports:
                self.transports[origin] = http.AsyncHTTPTransport(trust_env = False)
            # localhost answers ::1 first while most local servers bind 127.0.0.1 only.
            for index, address in enumerate(addresses):
                pinned = http.Request(
                    method = request.method,
                    url = request.url.copy_with(host = address),
                    headers = request.headers,
                    stream = request.stream,
                    extensions = {**request.extensions, "sni_hostname": request.url.host},
                )
                try:
                    return await self.transports[origin].handle_async_request(pinned)
                except (http.ConnectError, http.ConnectTimeout):
                    if index == len(addresses) - 1:
                        raise

        async def aclose(self):
            for transport in self.transports.values():
                await transport.aclose()

    kwargs["trust_env"] = False
    kwargs["transport"] = PublicTransport()
    kwargs.setdefault("follow_redirects", True)
    if kwargs.get("timeout") is None:
        kwargs["timeout"] = http.Timeout(30.0, read = 300.0)
    return client_type(**kwargs)


def _is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _tool_http_client_factory(*, loopback: bool = False, **kwargs):
    """No read cap: _race_tool_call enforces each call's budget, which the SDK's 300s cap would cut short."""
    if _managed_mcp_restricted():
        client = _public_http_client_factory(**kwargs)
    else:
        from mcp.shared._httpx_utils import create_mcp_http_client

        kwargs.pop("follow_redirects", None)
        client = create_mcp_http_client(**kwargs)
        if loopback:
            # HTTP(S)_PROXY would route this machine's own servers (and their headers) through the proxy.
            client = type(client)(
                timeout = client.timeout,
                headers = kwargs.get("headers"),
                auth = kwargs.get("auth"),
                trust_env = False,
            )
    t = client.timeout
    client.timeout = type(t)(connect = t.connect, read = None, write = t.write, pool = t.pool)
    if kwargs.get("auth") is None:
        # An OAuth client answers its own 401/403 by signing in.
        client.event_hooks["response"].append(note_refusal)
    if _PROBE_ANSWER.get() is not None:
        client.event_hooks["response"].append(note_probe_answer)
    tracker = _SESSION_POSTS.get()
    if tracker is not None:
        tracker.install(client)
    return client


class _PostSlot:
    __slots__ = ("key", "token", "rid")

    def __init__(self, key):
        self.key, self.token, self.rid = key, None, None


class _PostTracker:
    """Open POSTs of a cached session, each bound to its call, so only an abandoned call's open reply counts."""

    def __init__(self):
        self.lock = threading.Lock()
        self.open: set = set()
        self.waiting: list = []  # dispatches whose POST is not sent yet, FIFO per (method, target)
        self.abandoned: dict = {}  # open POST token -> when its call was abandoned
        self.bound: dict = {}  # JSON-RPC id -> slot, so a redirected POST stays with its call
        self.installed = False

    def enqueue(self, slot: _PostSlot) -> None:
        # Called on the session loop as the call starts, so the FIFO follows the SDK's send order.
        if slot.key is not None:
            with self.lock:
                self.waiting.append(slot)

    def rebind(self, slot: _PostSlot) -> None:
        with self.lock:
            if self.bound.get(slot.rid) is slot:
                del self.bound[slot.rid]
            slot.token = slot.rid = None
            if slot.key is not None and slot not in self.waiting:
                self.waiting.append(slot)

    def settle(self, slot: _PostSlot, abandoned: bool) -> None:
        with self.lock:
            if slot in self.waiting:
                self.waiting.remove(slot)
            if abandoned and slot.token in self.open:
                self.abandoned[slot.token] = time.monotonic()
            elif not abandoned and self.bound.get(slot.rid) is slot:
                del self.bound[slot.rid]

    def pending(self) -> Optional[tuple]:
        """(oldest abandonment time, count) of abandoned replies still open, else None."""
        with self.lock:
            if not self.abandoned:
                return None
            return min(self.abandoned.values()), len(self.abandoned)

    def _sent(self, token, key, rid) -> None:
        with self.lock:
            self.open.add(token)
            slot = self.bound.get(rid)
            if slot is not None and slot.key == key:
                slot.token = token
                return
            for slot in self.waiting:
                if slot.key == key:
                    slot.token, slot.rid = token, rid
                    self.waiting.remove(slot)
                    self.bound[rid] = slot
                    break

    def _closed(self, token) -> None:
        with self.lock:
            self.open.discard(token)
            self.abandoned.pop(token, None)

    def install(self, client) -> None:
        http = sys.modules[type(client).__module__.split(".")[0]]
        tracker = self

        class Stream(http.AsyncByteStream):
            def __init__(self, inner, token):
                self.inner, self.token = inner, token

            async def __aiter__(self):
                async for chunk in self.inner:
                    yield chunk

            async def aclose(self):
                try:
                    await self.inner.aclose()
                finally:
                    tracker._closed(self.token)

        class Transport(http.AsyncBaseTransport):
            def __init__(self, inner):
                self.inner = inner

            async def handle_async_request(self, request):
                if request.method != "POST":
                    return await self.inner.handle_async_request(request)
                token, (key, rid) = object(), _rpc_target(request)
                if key is None or key[0] not in ("tools/call", "resources/read"):
                    # Only a call's reply may outlive the SDK's old read cap; probes and handshakes keep it.
                    request.extensions["timeout"] = {
                        **request.extensions.get("timeout", {}),
                        "read": _ABANDONED_REPLY_TIMEOUT,
                    }
                tracker._sent(token, key, rid)
                try:
                    response = await self.inner.handle_async_request(request)
                except BaseException:
                    tracker._closed(token)
                    raise
                response.stream = Stream(response.stream, token)
                return response

            async def aclose(self):
                await self.inner.aclose()

        # No public httpx hook for a request ending without a response; unwrappable clients keep the deadline.
        if not hasattr(client, "_transport") or not isinstance(
            getattr(client, "_mounts", None), dict
        ):
            return
        client._transport = Transport(client._transport)
        client._mounts = {k: (v if v is None else Transport(v)) for k, v in client._mounts.items()}
        self.installed = True


def _rpc_target(request) -> tuple:
    """((JSON-RPC method, tool name or URI), id) of a request POST, else (None, None)."""
    try:
        msg = json.loads(request.content)
        if "id" not in msg or "method" not in msg:
            return None, None
        params = msg.get("params") or {}
        return (msg["method"], params.get("name") or params.get("uri")), msg["id"]
    except Exception:  # noqa: BLE001
        return None, None


REFUSED_SERVER = "the MCP server refused"
_REFUSED = {
    401: "the token (HTTP 401: it is missing, wrong or expired)",
    403: "access (HTTP 403: the token is not allowed to use it)",
}


class McpAccessRefused(Exception):
    def __init__(
        self,
        status: int,
        fix: str = "Check its Authorization header, or turn on OAuth sign-in if the server uses it.",
    ):
        super().__init__(f"The server refused {_REFUSED[status]}. {fix}")
        self.status = status


class BotTokenRefused(McpAccessRefused, ValueError):
    """Native provider validation error with a definitive token refusal."""


_PROBING = contextvars.ContextVar("mcp_probing", default = False)

# The SDK reports a 401/403 as "Server returned an error response", so each call keeps the status itself.
_REFUSALS: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "mcp_refusals", default = None
)


def watch_refusals() -> list:
    seen: list = []
    _REFUSALS.set(seen)
    return seen


async def note_refusal(response) -> None:
    seen = _REFUSALS.get()
    if seen is not None and (
        response.status_code in _REFUSED or (_PROBING.get() and response.status_code == 429)
    ):
        seen[:] = [response.status_code]


_PROBE_ANSWER: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "mcp_probe_answer", default = None
)


def _endpoint(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}".rstrip("/").lower()


def _transport_key(url: str) -> str:
    # Path case and query pick the server; only scheme and host are lowercased.
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


async def note_probe_answer(response) -> None:
    seen = _PROBE_ANSWER.get()
    # OAuth discovery and registration share this client; only the MCP endpoint's own answer counts.
    if seen is None or _endpoint(str(response.request.url)) not in seen["endpoints"]:
        return
    location = response.headers.get("location")
    if response.is_redirect and location:
        seen["endpoints"].add(_endpoint(urljoin(str(response.request.url), location)))
        return
    # Diagnostics only: the header is spoofable, so never base trust on it.
    seen["studio_mcp"] = (
        response.status_code == 404
        and response.request.url.path == "/mcp/"
        and _is_loopback_url(str(response.request.url))
        and "unsloth-studio"
        in {s.strip().lower() for s in response.headers.get("server", "").split(",")}
    )
    seen["status"] = response.status_code
    seen["html"] = "html" in response.headers.get("content-type", "").lower()
    seen["oauth"] = "resource_metadata" in response.headers.get("www-authenticate", "").lower()


# Set by _McpSession.connect so _tool_http_client_factory can hook the client the SDK builds.
_SESSION_POSTS: contextvars.ContextVar[Optional[_PostTracker]] = contextvars.ContextVar(
    "mcp_session_posts", default = None
)


def is_stdio(address: str) -> bool:
    return not address.strip().lower().startswith(("http://", "https://"))


def _split_windows_command_line(address: str) -> list[str]:
    """Parse Windows argv by the rules list2cmdline() writes, so trailing backslashes stay undoubled."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    backslashes = 0
    arg_started = False
    i = 0

    while i < len(address):
        ch = address[i]
        if ch == "\\":
            backslashes += 1
            i += 1
            continue
        if ch == '"':
            current.extend("\\" * (backslashes // 2))
            if backslashes % 2:
                current.append('"')
            else:
                in_quotes = not in_quotes
            arg_started = True
            backslashes = 0
            i += 1
            continue
        # list2cmdline splits only on space and tab; other whitespace is argument data.
        if ch in (" ", "\t") and not in_quotes:
            if backslashes:
                current.extend("\\" * backslashes)
                arg_started = True
                backslashes = 0
            if arg_started or current:
                parts.append("".join(current))
                current = []
                arg_started = False
            i += 1
            while i < len(address) and address[i] in (" ", "\t"):
                i += 1
            continue
        if backslashes:
            current.extend("\\" * backslashes)
            arg_started = True
            backslashes = 0
        current.append(ch)
        arg_started = True
        i += 1

    if backslashes:
        current.extend("\\" * backslashes)
        arg_started = True
    if in_quotes:
        raise ValueError("No closing quotation")
    if arg_started or current:
        parts.append("".join(current))
    return parts


def parse_stdio_command(address: str) -> list[str]:
    posix = sys.platform != "win32"
    if posix:
        return shlex.split(address, posix = posix)
    if address.lstrip().startswith("'"):
        raise ValueError("Single-quoted executables are not supported on Windows")
    return _split_windows_command_line(address)


def join_stdio_command(parts: list[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(parts)
    return shlex.join(parts)


def _windows_batch_argument_is_unsafe(argument: str) -> bool:
    if _WINDOWS_BATCH_ALWAYS_UNSAFE_ARGUMENT_CHARS.intersection(argument):
        return True
    serialized = subprocess.list2cmdline([argument])
    is_quoted = serialized.startswith('"') and serialized.endswith('"')
    return not is_quoted and bool(
        _WINDOWS_BATCH_UNQUOTED_UNSAFE_ARGUMENT_CHARS.intersection(argument)
    )


def _without_value(exe: str) -> str:
    # A path can hold spaces, as in "C:\\Program Files", so only " -" or "=" ends it there.
    is_path = re.match(r"[/~\\]|[A-Za-z]:", exe)
    cut = re.search(r"=|\s-" if is_path else r"[=\s]", exe)
    return f"{exe[: cut.end()]}..." if cut else exe


def _session_log_id(url: str) -> str:
    """Never log the raw address: argv and query can hold credentials."""
    digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    if not is_stdio(url):
        try:
            label = urlsplit(url).hostname or "<url>"
        except Exception:  # noqa: BLE001
            label = "<invalid>"
        return f"{label}#{digest}"
    try:
        parts = parse_stdio_command(url)
        exe = os.path.basename(_without_value(parts[0])) if parts else "<empty>"
    except Exception:  # noqa: BLE001
        exe = "<invalid>"
    return f"{exe}#{digest}"


# httpx prints a redirect's Location as sent, so it can be relative.
_URL_IN_TEXT = re.compile(
    r"(?:(https?://)(?:[^/\s?#\"]*@)?([^/\s?#@'\"]+)|(?<=Redirect location: '))(?:[^\s'\"]|'+(?=\w))*",
    re.IGNORECASE,
)


def _host_only(match) -> str:
    return f"{match[1] or ''}{match[2] or ''}/..."


def _rewrite_error(error: BaseException, rewrite) -> None:
    for item in _error_chain(error):
        item.args = tuple(rewrite(arg) if isinstance(arg, str) else arg for arg in item.args)
        if isinstance(getattr(item, "filename", None), str):
            item.filename = rewrite(item.filename)
        # MCPError prints this copy, not its args.
        data = getattr(item, "error", None)
        if isinstance(getattr(data, "message", None), str):
            data.message = rewrite(data.message)


_NOT_A_KEY = re.compile(r"--.*|([A-Za-z]:)?[/\\].*|[~.@].*|[a-z._:/-]+(@.*)?")


def _address_hider(url: str):
    """Hides key-like address pieces; a URL with a login or query keeps only its host."""
    exe, urls, words, values = "", [url], [], []
    try:
        if is_stdio(url):
            exe, *args = parse_stdio_command(url)
            urls = [match[0] for arg in args for match in _URL_IN_TEXT.finditer(arg)]
            others = " ".join(_URL_IN_TEXT.sub(" ", arg) for arg in args)
            words = re.split(r"[\s\"'{}]", others)
            words += [word.partition("=")[2] for word in words] + re.split(r"[=:,\s\"'{}]", others)
        for parts in map(urlsplit, urls):
            userinfo = parts.netloc.rpartition("@")[0]
            words += parts.path.split("/")
            values += [p.partition("=")[2] or p for p in parts.query.split("&")]
            values += userinfo.partition(":")[::2]
    except ValueError:
        return lambda text: text
    values += [word for word in words if not _NOT_A_KEY.fullmatch(word)]
    # A server can quote a key decoded, or encoded from a command's.
    forms = {form for v in values for form in (v, unquote(v), unquote_plus(v))}
    forms |= {quote(form, safe = "") for form in forms}
    private = [form for form in forms if len(form) >= 6]

    def rewrite(text):
        if exe:
            text = text.replace(exe, _without_value(exe))
        # Before the URLs, whose end a decoded key can hide.
        for piece in sorted(private, key = len, reverse = True):
            text = text.replace(piece, "...")
        return _URL_IN_TEXT.sub(
            lambda url: _host_only(url) if re.search("[?@]", url[0]) else url[0], text
        )

    return rewrite


def _hide_address(error: BaseException, url: str) -> None:
    _rewrite_error(error, _address_hider(url))


async def _log_from_server(url: str, message) -> None:
    from fastmcp.client.logging import default_log_handler
    text = _address_hider(url)(str(message.data))
    await default_log_handler(message.model_copy(update = {"data": text}))


class _HideAddresses(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        if record.exc_info and record.exc_info[1]:
            # Log only: the error keeps its text, as the user may need a redirect's target.
            text += "\n" + logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        record.msg, record.args = _URL_IN_TEXT.sub(_host_only, text), None
        return True


def _remote_pauses_local_mcp() -> bool:
    """A LAN listener always pauses local-command MCP servers; a public tunnel does until the owner allows them."""
    from utils.host_policy import lan_connector_active, tunnel_connector_active

    if lan_connector_active():
        return True
    if tunnel_connector_active():
        from utils.remote_access_settings import remote_access_allows_mcp
        return not remote_access_allows_mcp()
    return False


def stdio_mcp_enabled() -> bool:
    """Stdio MCP spawns local processes outside the sandbox, so it needs UNSLOTH_STUDIO_ALLOW_STDIO_MCP=1."""
    if _managed_mcp_restricted():
        return False
    if os.environ.get("UNSLOTH_STUDIO_ALLOW_STDIO_MCP") != "1":
        return False
    from state.tool_policy import get_cli_tool_policy
    from utils.host_policy import loopback_default_active

    if loopback_default_active() and (_remote_pauses_local_mcp() or get_cli_tool_policy() is False):
        return False
    return True


def stdio_mcp_disabled_reason() -> str:
    """Must name the actual cause: the env var would enable local commands on a published API."""
    if _managed_mcp_restricted():
        return "Only the installation owner may register local-command MCP servers."
    from state.tool_policy import get_cli_tool_policy
    from utils.host_policy import loopback_default_active

    if os.environ.get("UNSLOTH_STUDIO_ALLOW_STDIO_MCP") == "1" and loopback_default_active():
        if _remote_pauses_local_mcp():
            return (
                "Local commands are disabled while Remote Access is on, because the "
                "server is reachable from outside this machine. Allow MCP in the Cloudflare "
                "HTTPS settings, turn off Remote Access, or use an http:// or https:// URL instead."
            )
        if get_cli_tool_policy() is False:
            return (
                "Local commands are disabled because tools are disabled for this "
                "server. Restart without --disable-tools, or use an http:// or "
                "https:// URL instead."
            )
    return (
        "Local commands aren't enabled on this server. To allow them, set "
        "UNSLOTH_STUDIO_ALLOW_STDIO_MCP=1 and restart Unsloth, or use an "
        "http:// or https:// URL instead."
    )


def stdio_mcp_disabled_class() -> Optional[str]:
    """Compact reason class for a local-command MCP server that policy currently pauses.

    Returns None when local-command MCP is enabled. Mirrors stdio_mcp_disabled_reason()
    without the long user-facing text, for the model-facing availability summary.
    """
    if stdio_mcp_enabled():
        return None
    if _managed_mcp_restricted():
        return "not permitted for this account (local-command MCP)"
    from state.tool_policy import get_cli_tool_policy
    from utils.host_policy import loopback_default_active

    if os.environ.get("UNSLOTH_STUDIO_ALLOW_STDIO_MCP") != "1":
        return "local-command MCP disabled on this host"
    if loopback_default_active():
        if _remote_pauses_local_mcp():
            return "paused while Remote Access is on (local-command MCP)"
        if get_cli_tool_policy() is False:
            return "paused by host policy (local-command MCP)"
    return "not available on this host"


# OAuth needs minutes for browser sign-in; stdio allows first-run package download.
_HTTP_PROBE_TIMEOUT = 8.0
_OAUTH_PROBE_TIMEOUT = 305.0
_STDIO_PROBE_TIMEOUT = 60.0


def probe_timeout(
    address: str,
    use_oauth: bool,
    oauth_flow: Optional[str] = None,
) -> float:
    if use_oauth and oauth_flow != OAUTH_FLOW_WEB:
        return _OAUTH_PROBE_TIMEOUT
    return _STDIO_PROBE_TIMEOUT if is_stdio(address) else _HTTP_PROBE_TIMEOUT


_STDIO_STDERR: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "_STDIO_STDERR", default = None
)
_STDERR_TAIL_CHARS = 600
_STDERR_LOG_CHARS = 4000
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class StdioStderr:
    tail = ""
    log = ""


@contextmanager
def capture_stdio_stderr(url: str, captured: StdioStderr):
    try:
        sink = tempfile.TemporaryFile() if is_stdio(url) else None
    except OSError:
        sink = None
    if sink is None:
        yield
        return
    token = _STDIO_STDERR.set(sink)
    try:
        yield
    finally:
        _STDIO_STDERR.reset(token)
        text = ""
        try:
            sink.seek(0)
            # Colors first: one inside a key would hide it from the search.
            text = _ANSI_ESCAPE.sub("", sink.read().decode("utf-8", "replace"))
            text = _address_hider(url)(text)
            sink.close()
            if text and sys.stderr is not None:
                sys.stderr.write(text)
        except (OSError, ValueError):
            pass
        from utils.native_path_leases import redact_native_paths

        # Redact first: whitespace folding or truncation can split a registered path.
        text = redact_native_paths(text)
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        captured.log = "\n".join(lines)[-_STDERR_LOG_CHARS:]
        text = " ".join(text.split())
        if len(text) > _STDERR_TAIL_CHARS:
            text = "..." + text[-_STDERR_TAIL_CHARS:]
        captured.tail = text


def stdio_probe_error(url: str, detail: str, captured: StdioStderr) -> str:
    if not is_stdio(url):
        return detail
    notes = [detail.rstrip(". ")]
    if captured.tail:
        notes.append(f"Server stderr: {captured.tail}")
    try:
        arguments = parse_stdio_command(url)[1:]
    except ValueError:
        arguments = []
    padded = [str(i) for i, arg in enumerate(arguments, 1) if arg.strip() and arg != arg.strip()]
    if padded:
        notes.append(
            f"Argument {', '.join(padded)} starts or ends with a space; "
            "remove it unless the server expects it"
        )
    return ". ".join(notes)


def oauth_probe_error(detail: str, error: Exception, use_oauth: bool) -> str:
    if not use_oauth or not isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return detail
    reason = detail.rstrip(". ") if str(error).strip() else "Timed out"
    return (
        f"{reason}. If a browser sign-in was open and showed a redirect URI error, "
        "change the OAuth callback host and try again."
    )


_DNS_FAILURES = (
    "nodename nor servname",
    "name or service not known",
    "getaddrinfo failed",
    "temporary failure in name resolution",
    "no address associated",
)
_TIMEOUT_NAMES = frozenset({"ConnectTimeout", "ReadTimeout", "PoolTimeout", "WriteTimeout"})
NOT_AN_MCP_ENDPOINT = "Check the address: most MCP servers end in /mcp."


def _error_chain(error: BaseException) -> list[BaseException]:
    seen: dict[int, BaseException] = {}
    stack = [error]
    while stack and len(seen) < 64:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen[id(current)] = current
        stack.extend(getattr(current, "exceptions", ()) or ())
        stack.extend((current.__cause__, current.__context__))
    return list(seen.values())


def _registration_status(error: BaseException) -> Optional[int]:
    """HTTP status of a refused dynamic client registration; 0 when the SDK gave none."""
    for item in _error_chain(error):
        found = re.search(r"Registration failed: (\d{3})\b", str(item))
        if found:
            return int(found.group(1))
        if type(item).__name__ == "OAuthRegistrationError":
            return 0
    return None


def registration_refused(error: BaseException) -> bool:
    status = _registration_status(error)
    # A rate limit or an outage says nothing about whether registration exists.
    return status is not None and status != 429 and status < 500


def _http_answer(chain: list[BaseException]) -> tuple[Optional[int], bool, bool]:
    for item in chain:
        answer = getattr(item, "mcp_probe_answer", None)
        if isinstance(answer, dict) and answer.get("status") is not None:
            return answer["status"], bool(answer.get("html")), bool(answer.get("studio_mcp"))
    for item in chain:
        status = getattr(getattr(item, "response", None), "status_code", None)
        if isinstance(status, int):
            return status, False, False
    return None, False, False


_PLAIN_HTTP_FAILURES = ("wrong version number", "record layer failure", "unknown protocol")
_INSTALL_HINTS = {
    **dict.fromkeys(("npx", "npm", "node"), "Install Node.js from nodejs.org"),
    **dict.fromkeys(("uvx", "uv"), "Install uv from docs.astral.sh/uv"),
    **dict.fromkeys(("bunx", "bun"), "Install Bun from bun.sh"),
    "docker": "Install Docker and start it",
}
_ADDRESS_WITHOUT_SCHEME = re.compile(r"(localhost|[\w-]+(\.[\w-]+)+)(:\d+)?(/\S*)?", re.ASCII)


def _local_error_detail(chain: list[BaseException], url: str) -> Optional[str]:
    try:
        command = parse_stdio_command(url)[0]
    except (ValueError, IndexError):
        return None
    if any(isinstance(item, FileNotFoundError) for item in chain):
        if _ADDRESS_WITHOUT_SCHEME.fullmatch(command) and ("/" in command or ":" in command):
            return f"This looks like a web address. Add http:// or https:// before {command}"
        name = _launcher_name(command)
        if hint := _INSTALL_HINTS.get(name):
            return f"{name} is not installed on this computer. {hint}, then try again."
        return (
            f"Could not find {command!r} on this computer. Check the command, or use its full path."
        )
    if any(isinstance(item, PermissionError) for item in chain) and stdio_mcp_enabled():
        return f"{command!r} is not a program this computer can run."
    if any(isinstance(item, (TimeoutError, asyncio.TimeoutError)) for item in chain):
        return (
            f"{_launcher_name(command)} started but did not answer as an MCP server. "
            "Check its arguments."
        )
    if any(str(item).strip() == "Connection closed" for item in chain):
        return f"{_launcher_name(command)} stopped right after it started"
    return None


def connection_error_detail(
    error: BaseException,
    url: str,
    fallback: str = "Could not connect. Try again.",
) -> str:
    from fastapi import HTTPException
    from utils.code_integrity import refused_library_message
    from utils.encryption_support import EncryptionUnavailable
    from utils.utils import safe_curated_detail

    chain = _error_chain(error)
    for item in chain:
        if isinstance(item, (McpAccessRefused, McpSignInRequired, EncryptionUnavailable)):
            return str(item)
        if isinstance(item, HTTPException) and isinstance(item.detail, str):
            return item.detail
    if (refused := refused_library_message(error, "Using MCP servers")) is not None:
        return refused
    if is_stdio(url):
        return _local_error_detail(chain, url) or safe_curated_detail(error, fallback)
    parts = urlsplit(url)
    host = parts.netloc.rpartition("@")[2] or url
    lowered = " ".join(str(item) for item in chain).lower()
    status, html, studio_mcp = _http_answer(chain)
    if registration_refused(error):
        return (
            f"{host} does not let apps register for sign-in automatically. Create an OAuth app "
            "with the provider, add Studio's redirect URL to it, then enter its client ID and "
            "secret."
        )
    if (refused := _registration_status(error)) is not None:
        return (
            f"{host}'s sign-in service is having problems (HTTP {refused}). Try again in a minute."
        )
    if any(marker in lowered for marker in _PLAIN_HTTP_FAILURES):
        return f"{host} does not use HTTPS. Start its address with http:// instead."
    if any(isinstance(item, ssl.SSLError) for item in chain) or "certificate" in lowered:
        return (
            f"Could not make a secure connection to {host}: its certificate was not accepted. "
            "Check the address, or the server's HTTPS certificate."
        )
    if any(isinstance(item, socket.gaierror) for item in chain) or any(
        marker in lowered for marker in _DNS_FAILURES
    ):
        return f"Could not find {parts.hostname or host}. Check the address for typos."
    if "timed out" in lowered or any(
        isinstance(item, (TimeoutError, asyncio.TimeoutError))
        or type(item).__name__ in _TIMEOUT_NAMES
        for item in chain
    ):
        return (
            f"{host} did not answer in time. Check the address, or try again if the server is "
            "still starting."
        )
    if server_unreachable(error):
        return f"Nothing answered at {host}. Check the address and that the server is running."
    if studio_mcp and _is_loopback_url(url):
        return (
            f"Unsloth Studio at {host} returned HTTP 404. Agent connections may be off. "
            "Its owner can turn on Settings → Agents → Allow agent connections."
        )
    if status in (404, 405, 410):
        return f"{host} has no MCP server at this address (HTTP {status}). {NOT_AN_MCP_ENDPOINT}"
    if status is not None and status >= 500:
        return f"{host} is having problems (HTTP {status}). Try again in a minute."
    if status is not None and status >= 400:
        return (
            f"{host} rejected the request (HTTP {status}). Check the address and any access token."
        )
    if html:
        return f"{host} answered with a web page, not an MCP server. {NOT_AN_MCP_ENDPOINT}"
    if any(type(item).__name__ in ("ValidationError", "JSONDecodeError") for item in chain):
        return f"{host} answered, but not as an MCP server. {NOT_AN_MCP_ENDPOINT}"
    leaf = error
    while getattr(leaf, "exceptions", None):
        leaf = leaf.exceptions[0]
    detail = safe_curated_detail(leaf, fallback)
    detail = detail.split("\nFor more information check:", 1)[0].strip()
    return detail.removeprefix("Client failed to connect:").strip() or fallback


def parse_server_headers(server: dict) -> Optional[dict]:
    """For stdio servers this dict is the process env, not HTTP headers."""
    raw = server.get("headers_json")
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def connection_headers(server: dict) -> Optional[dict]:
    from storage.mcp_servers_db import require_readable
    require_readable(server)
    return parse_server_headers(server)


def may_be_local(server: dict) -> bool:
    """An address that cannot be read can be a command, so it keeps the rules of one."""
    from storage.mcp_servers_db import UNREADABLE_ADDRESS
    return is_stdio(server["url"]) or server["url"] == UNREADABLE_ADDRESS


def _oauth_store():
    global _oauth_token_store
    if not is_owner_context():
        from key_value.aio._utils.sanitization import AlwaysHashStrategy
        from key_value.aio.stores.filetree import FileTreeStore
        from utils.paths.storage_roots import account_path, ensure_dir

        account_id = current_account_id()
        if account_id not in _account_oauth_token_stores:
            _account_oauth_token_stores[account_id] = FileTreeStore(
                data_directory = ensure_dir(account_path("mcp-oauth-tokens")),
                key_sanitization_strategy = AlwaysHashStrategy(),
                collection_sanitization_strategy = AlwaysHashStrategy(),
            )
        return _account_oauth_token_stores[account_id]
    if _oauth_token_store is None:
        from key_value.aio._utils.sanitization import AlwaysHashStrategy
        from key_value.aio.stores.filetree import FileTreeStore
        from utils.paths.storage_roots import ensure_dir, studio_root

        # Hash keys: FileTreeStore treats '://' in raw URLs as nested directories.
        _oauth_token_store = FileTreeStore(
            data_directory = ensure_dir(studio_root() / "mcp-oauth-tokens"),
            key_sanitization_strategy = AlwaysHashStrategy(),
            collection_sanitization_strategy = AlwaysHashStrategy(),
        )
    return _oauth_token_store


def _strip_client_id_under_basic_auth(auth) -> None:
    """Strict servers (Notion) 401 on client_id in the body under Basic auth (RFC 6749 2.3)."""
    context = getattr(auth, "context", None)
    prepare = getattr(context, "prepare_token_auth", None)
    if prepare is None:
        logger.warning("MCP OAuth: prepare_token_auth missing; client_id fixup skipped")
        return

    def prepare_token_auth(data, headers = None):
        data, headers = prepare(data, headers)
        if "Authorization" in headers:
            data = {k: v for k, v in data.items() if k != "client_id"}
        return data, headers

    try:
        context.prepare_token_auth = prepare_token_auth
    except Exception as exc:  # noqa: BLE001
        # The SDK reach-in must never break OAuth: without it only strict servers fail.
        logger.warning("MCP OAuth: client_id fixup could not be applied: %s", exc)


class _RootSlashIssuer(str):
    """The SDK compares a PRM-advertised issuer with a plain ``!=``; apply its own root-slash rule there."""

    __slots__ = ()

    def __eq__(self, other):
        from mcp.client.auth.utils import issuers_match
        if not isinstance(other, str):
            return False
        try:
            return issuers_match(str.__str__(self), str.__str__(other))
        except ValueError:
            return False

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = str.__hash__


def _accept_root_issuer_slash(auth) -> None:
    """Google advertises https://accounts.google.com/ but issues it without the slash (python-sdk#1919)."""
    expected = getattr(auth, "_expected_issuer", None)
    if expected is None:
        logger.warning("MCP OAuth: _expected_issuer missing; issuer slash fixup skipped")
        return

    def _expected_issuer():
        issuer = expected()
        return _RootSlashIssuer(issuer) if type(issuer) is str else issuer

    try:
        auth._expected_issuer = _expected_issuer
    except Exception as exc:  # noqa: BLE001
        logger.warning("MCP OAuth: issuer slash fixup could not be applied: %s", exc)


_OAUTH_METADATA_COLLECTION = "mcp-oauth-server-metadata"


def _token_came_from(auth, metadata) -> bool:
    """Whether the saved token fits the saved server. Older sign-ins do not name theirs; the two are saved together."""
    from mcp.client.auth.utils import issuers_match

    token, client = getattr(auth, "_stored_token", None), auth.context.client_info
    return (
        token is not None
        and client is not None
        and token.bound_client_id in (None, client.client_id)
        and token.token_endpoint in (None, str(metadata.token_endpoint))
        and (token.bound_issuer is None or issuers_match(token.bound_issuer, str(metadata.issuer)))
    )


def _remember_server_metadata(auth, store) -> None:
    """Fresh providers skip discovery and refresh at <origin>/token: 404 on better-auth (#18164)."""
    from mcp.shared.auth import OAuthMetadata

    adapter = getattr(auth, "token_storage_adapter", None)
    context = getattr(auth, "context", None)
    initialize = getattr(auth, "_initialize", None)
    if adapter is None or context is None or initialize is None:
        logger.warning("MCP OAuth: provider internals missing; token endpoint is not remembered")
        return
    key = auth.mcp_url
    set_tokens, clear = adapter.set_tokens, adapter.clear

    async def _initialize():
        await initialize()
        try:
            raw = await store.get(key = key, collection = _OAUTH_METADATA_COLLECTION)
            if not raw:
                return
            metadata = OAuthMetadata.model_validate(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MCP OAuth: could not load the saved server metadata: %s", exc)
            return
        context.oauth_metadata = metadata
        if not hasattr(context, "token_endpoint"):
            return
        # fastmcp>=4.2.11 refreshes only where the token came from; asking the MCP server drops Google's token.
        if hasattr(context, "token_client_id"):  # 4.2.12
            if not _token_came_from(auth, metadata):
                context.oauth_metadata = None
                return
            context.token_client_id = context.client_info.client_id
        elif hasattr(context, "token_issuer"):  # 4.2.11
            if context.token_issuer is None:
                context.token_issuer = context.current_issuer()
            else:
                context.auth_server_url = context.token_issuer
        context.token_endpoint = context.current_token_endpoint()

    async def _set_tokens(tokens):
        await set_tokens(tokens)
        if context.oauth_metadata is None:
            return
        try:
            await store.put(
                key = key,
                value = context.oauth_metadata.model_dump(mode = "json", exclude_none = True),
                collection = _OAUTH_METADATA_COLLECTION,
                ttl = 60 * 60 * 24 * 365,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("MCP OAuth: could not save the server metadata: %s", exc)

    async def _clear():
        await clear()
        await store.delete(key = key, collection = _OAUTH_METADATA_COLLECTION)

    auth._initialize = _initialize
    adapter.set_tokens = _set_tokens
    adapter.clear = _clear


def _issued_secret_method(info, metadata) -> None:
    method = info.token_endpoint_auth_method
    if not getattr(info, "client_secret", None) or method not in (None, "none"):
        return
    supported = getattr(metadata, "token_endpoint_auth_methods_supported", None) or []
    if method == "none" and "none" in supported:
        return
    info.token_endpoint_auth_method = (
        "client_secret_basic"
        if "client_secret_basic" in supported or not supported
        else "client_secret_post"
    )


def _send_issued_secret(auth) -> None:
    adapter = getattr(auth, "token_storage_adapter", None)
    if adapter is None:
        return
    set_info = adapter.set_client_info

    async def _set(info):
        _issued_secret_method(info, auth.context.oauth_metadata)
        await set_info(info)

    adapter.set_client_info = _set


@asynccontextmanager
async def _address_client(auth, refusal):
    """Home Assistant identifies an app by its callback origin (IndieAuth)."""
    from fastmcp.client.auth.oauth import ClientNotFoundError

    context = auth.context
    authorize = auth._perform_authorization

    @wraps(authorize)
    async def _perform_authorization():
        try:
            return await authorize()
        except ClientNotFoundError:
            raise refusal

    context.client_metadata_url = urljoin(str(context.client_metadata.redirect_uris[0]), "/")
    auth._perform_authorization = _perform_authorization
    try:
        yield
    finally:
        context.client_metadata_url = None
        auth._perform_authorization = authorize


def oauth_refresh_lock(url: str) -> threading.Lock:
    with _oauth_refresh_locks_guard:
        return _oauth_refresh_locks.setdefault(_account_key(url), threading.Lock())


def _serialize_token_refresh(auth, lock: threading.Lock) -> None:
    """Parallel refreshes each rotate the token and the last saved can be revoked (#18164)."""
    from mcp.client.auth.exceptions import OAuthRegistrationError

    flow = auth.async_auth_flow

    @wraps(flow)
    async def async_auth_flow(request):
        refused = None
        registration_error = None
        while True:
            held = False
            if refused is not None or not auth._initialized or not auth.context.is_token_valid():
                while not lock.acquire(blocking = False):
                    await asyncio.sleep(0.05)
                held = True
            try:
                if held:
                    await auth._initialize()
                    tokens = auth.context.current_tokens
                    if refused is not None and tokens and tokens.access_token == refused:
                        auth.context.token_expiry_time = time.time() - 1
                client = (
                    _address_client(auth, registration_error)
                    if registration_error
                    else nullcontext()
                )
                async with client, aclosing(flow(request)) as gen:
                    response = None
                    while True:
                        try:
                            sent = await gen.asend(response)
                        except StopAsyncIteration:
                            return
                        if held and sent is request:
                            lock.release()
                            held = False
                        response = yield sent
                        if (
                            sent is request
                            and response.status_code == 401
                            and refused is None
                            and auth.context.can_refresh_token()
                        ):
                            refused = auth.context.current_tokens.access_token
                            break
            except OAuthRegistrationError as exc:
                metadata = auth.context.oauth_metadata
                if (
                    registration_error is not None
                    or auth.context.client_info is not None
                    or metadata is None
                    or metadata.registration_endpoint
                    or not metadata.client_id_metadata_document_supported
                    or not registration_refused(exc)
                ):
                    raise
                registration_error = exc
            finally:
                if held:
                    lock.release()

    auth.async_auth_flow = async_auth_flow


OAUTH_FLOW_WEB = "web"
OAUTH_CLIENT_NAME = "Unsloth Studio"


class McpSignInRequired(RuntimeError):
    def __init__(self, message: str = ""):
        super().__init__(
            message
            or "Sign in to this app first: open Settings > Apps, MCP & Skills and choose Sign in."
        )


def find_error(error: BaseException, kind: type) -> Optional[BaseException]:
    seen: set[int] = set()
    stack = [error]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, kind):
            return current
        stack.extend(getattr(current, "exceptions", ()) or ())
        stack.extend((current.__cause__, current.__context__))
    return None


def sign_in_required(error: BaseException) -> Optional[McpSignInRequired]:
    return find_error(error, McpSignInRequired)


def disabled_tool_names(row: Optional[dict]) -> frozenset[str]:
    try:
        parsed = json.loads((row or {}).get("disabled_tools_json") or "[]")
    except (TypeError, ValueError):
        return frozenset()
    if not isinstance(parsed, list):
        return frozenset()
    return frozenset(name for name in parsed if isinstance(name, str))


def allowed_tool_names(row: dict) -> Optional[frozenset[str]]:
    raw = row.get("allowed_tools_json")
    if raw is None:
        return None
    try:
        names = json.loads(raw)
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            return frozenset(names)
    except (TypeError, ValueError):
        pass
    return frozenset()


def tool_enabled(row: Optional[dict], name: str) -> bool:
    if not row or name in disabled_tool_names(row):
        return False
    allowed = allowed_tool_names(row)
    if allowed is not None and name not in allowed:
        return False
    if row.get("connector_id"):
        from core.inference.mcp_connectors import connector_for_row, slack_scopes, slack_tools

        entry = connector_for_row(row)
        if entry and entry.id == "slack":
            return name in slack_tools(slack_scopes(row))
        return bool(entry and (entry.allowed_tools is None or name in entry.allowed_tools))
    return True


class _QuietSignInRequired(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        error = record.exc_info[1] if record.exc_info else None
        return error is None or sign_in_required(error) is None


logging.getLogger("mcp.client.auth.oauth2").addFilter(_QuietSignInRequired())
# After the filter above, which needs the error itself.
for _name in (
    "mcp.client.streamable_http",
    "mcp.client.sse",
    "mcp.client.auth.oauth2",
    "fastmcp.client.auth.oauth",
):
    logging.getLogger(_name).addFilter(_HideAddresses())


def _refuse_interactive_sign_in(auth, server_id: Optional[str], session: Optional[str]) -> None:
    async def redirect_handler(_authorization_url: str) -> None:
        adapter = auth.token_storage_adapter
        try:
            await adapter._storage_oauth_token.delete(key = adapter._get_token_cache_key())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "MCP OAuth: could not drop a dead sign-in for %s: %s",
                _session_log_id(auth.mcp_url),
                exc,
            )
        _invalidate_oauth_catalog(server_id, session)
        raise McpSignInRequired()

    async def callback_handler():
        raise McpSignInRequired()

    auth.context.redirect_handler = redirect_handler
    auth.context.callback_handler = callback_handler
    flow = auth.async_auth_flow

    async def async_auth_flow(request):
        if not auth._initialized:
            await auth._initialize()
        if auth.context.current_tokens is None:
            _invalidate_oauth_catalog(server_id, session)
            raise McpSignInRequired()
        async with aclosing(flow(request)) as gen:
            response = None
            while True:
                try:
                    sent = await gen.asend(response)
                except StopAsyncIteration:
                    return
                response = yield sent
                # A scope denial is not a revoked login: never erase the token.
                if response.status_code == 403:
                    return
                # Likewise a rate-limited or failing token endpoint: a full sign-in would delete the saved login.
                if _is_token_refresh(sent) and (
                    response.status_code == 429 or response.status_code >= 500
                ):
                    raise RuntimeError(
                        f"{sent.url.host} could not renew this connector's sign-in right now "
                        f"(HTTP {response.status_code}). Try again shortly."
                    )

    auth.async_auth_flow = async_auth_flow


def _is_token_refresh(request) -> bool:
    try:
        return request.method == "POST" and b"grant_type=refresh_token" in request.content
    except Exception:  # noqa: BLE001
        return False


def _use_web_sign_in(auth, web) -> None:
    from pydantic import AnyHttpUrl

    redirect = [AnyHttpUrl(web.redirect_uri)]
    auth.context.client_metadata.redirect_uris = redirect
    static = getattr(auth, "_static_client_info", None)
    if static is not None:
        static.redirect_uris = redirect
    auth.context.redirect_handler = partial(web.authorize, auth)
    auth.context.callback_handler = web.wait_for_callback


_oauth_signins: dict[str, dict] = {}
_SIGNIN_STARTED: contextvars.ContextVar[Optional[asyncio.Event]] = contextvars.ContextVar(
    "_SIGNIN_STARTED", default = None
)


def _share_signin_link(auth) -> None:
    open_browser = auth.context.redirect_handler
    wait_for_callback = auth.context.callback_handler
    states = []

    async def redirect_handler(authorization_url: str) -> None:
        state = parse_qs(urlsplit(authorization_url).query).get("state", [""])[0]
        _oauth_signins[state] = {
            "account_id": current_account_id(),
            "url": auth.mcp_url,
            "authorization_url": authorization_url,
            "redirect_uri": str(auth.context.client_metadata.redirect_uris[0]),
        }
        if (started := _SIGNIN_STARTED.get()) is not None:
            started.set()
        try:
            await open_browser(authorization_url)
        except BaseException:
            _oauth_signins.pop(state, None)
            raise
        states.append(state)

    async def callback_handler():
        try:
            return await wait_for_callback()
        finally:
            _oauth_signins.pop(states.pop(), None)

    auth.context.redirect_handler = redirect_handler
    auth.context.callback_handler = callback_handler


def pending_oauth_signins() -> list[dict]:
    account_id = current_account_id()
    return [
        {"url": signin["url"], "authorization_url": signin["authorization_url"]}
        for signin in _oauth_signins.values()
        if signin["account_id"] == account_id
    ]


async def until_signin(probe) -> asyncio.Task:
    started = asyncio.Event()
    token = _SIGNIN_STARTED.set(started)
    try:
        task = asyncio.ensure_future(probe)
    finally:
        _SIGNIN_STARTED.reset(token)
    waiting = asyncio.ensure_future(started.wait())
    await asyncio.wait((task, waiting), return_when = asyncio.FIRST_COMPLETED)
    waiting.cancel()
    return task


async def complete_oauth_signin(callback_url: str) -> None:
    import httpx

    returned = urlsplit(callback_url.strip())
    signin = _oauth_signins.get(parse_qs(returned.query).get("state", [""])[0])
    if signin is None or signin["account_id"] != current_account_id():
        raise ValueError("This sign-in is no longer waiting. Start it again.")
    expected = urlsplit(signin["redirect_uri"])
    if returned[:3] != expected[:3]:
        raise ValueError(f"Paste the full address that starts with {signin['redirect_uri']}.")
    try:
        async with httpx.AsyncClient(trust_env = False, timeout = 10.0) as client:
            await client.get(urlunsplit((*expected[:3], returned.query, "")))
    except httpx.HTTPError as exc:
        raise ValueError("Studio could not finish this sign-in. Paste the address again.") from exc


# RFC 8252 7.3 prefers the IP literal; servers that signed in before the choice keep localhost.
OAUTH_CALLBACK_HOSTS = ("127.0.0.1", "localhost")
DEFAULT_OAUTH_CALLBACK_HOST = "127.0.0.1"


@cache
def _scoped_client_metadata_type():
    from mcp.shared.auth import OAuthClientMetadata
    class ScopedClientMetadata(OAuthClientMetadata):
        # Discovery overwrites scope with the server's challenge; keep the configured one.
        def __setattr__(self, name, value):
            if name != "scope":
                super().__setattr__(name, value)

    return ScopedClientMetadata


def _reuse_registered_redirect_port(auth, host: str) -> None:
    authorize = getattr(auth, "_perform_authorization", None)
    if authorize is None or host not in OAUTH_CALLBACK_HOSTS:
        return

    async def authorize_on_fresh_port(saved):
        context = auth.context
        client, uris = context.client_info, context.client_metadata.redirect_uris
        if not saved or client.client_id != urljoin(str(saved[0]), "/"):
            return await authorize()
        # Home Assistant refuses a callback outside the client ID's address, but only after the login.
        context.client_info = client.model_copy(
            update = {"client_id": urljoin(str(uris[0]), "/"), "redirect_uris": uris}
        )
        request = await authorize()
        await context.storage.set_client_info(context.client_info)
        return request

    @wraps(authorize)
    async def _perform_authorization():
        # Some servers match the entire registered URI, including the loopback port.
        saved = getattr(auth.context.client_info, "redirect_uris", None)
        port = saved[0].port if saved else None
        if not port or str(saved[0]) != f"http://{host}:{port}/callback":
            return await authorize_on_fresh_port(saved)
        # FastMCP awaits the authorization server before starting its own listener.
        with _oauth_refresh_locks_guard:
            claimed = port not in _oauth_callback_ports
            if claimed:
                _oauth_callback_ports.add(port)
        if not claimed:
            return await authorize_on_fresh_port(saved)
        metadata = auth.context.client_metadata
        fresh_port, fresh_uris = auth.redirect_port, metadata.redirect_uris
        try:
            try:
                probe = await asyncio.get_running_loop().create_server(
                    asyncio.Protocol, host, port, start_serving = False
                )
            except OSError:
                return await authorize_on_fresh_port(saved)
            probe.close()
            metadata.redirect_uris = [saved[0]]
            auth.redirect_port = port
            return await authorize()
        finally:
            auth.redirect_port, metadata.redirect_uris = fresh_port, fresh_uris
            with _oauth_refresh_locks_guard:
                _oauth_callback_ports.remove(port)

    auth._perform_authorization = _perform_authorization


def _oauth(
    url: str,
    oauth_client_id: Optional[str] = None,
    oauth_client_secret: Optional[str] = None,
    oauth_callback_host: Optional[str] = None,
    oauth_isolated: bool = False,
    oauth_flow: Optional[str] = None,
    oauth_web = None,
    oauth_scopes: Optional[list[str]] = None,
    oauth_resource: Optional[str] = None,
    oauth_session: Optional[str] = None,
    oauth_server_id: Optional[str] = None,
):
    from fastmcp.client.auth import OAuth

    if oauth_isolated:
        from key_value.aio.stores.memory import MemoryStore
        store = MemoryStore()
    else:
        store = _oauth_store()
        if oauth_session:
            from key_value.aio.wrappers.prefix_keys import PrefixKeysWrapper
            store = PrefixKeysWrapper(store, prefix = oauth_session)
    # A pre-registered client skips Dynamic Client Registration (Google's MCP servers lack /register).
    auth = OAuth(
        mcp_url = url,
        token_storage = store,
        client_id = oauth_client_id,
        client_secret = oauth_client_secret,
        callback_host = oauth_callback_host or DEFAULT_OAUTH_CALLBACK_HOST,
        scopes = oauth_scopes or None,
        client_name = OAUTH_CLIENT_NAME,
        additional_client_metadata = {"client_uri": "https://unsloth.ai"},
    )
    if oauth_resource:
        # Audience only (RFC 8707): discovery and validation still use the server URL.
        auth.context.get_resource_url = lambda: oauth_resource
        auth.context.should_include_resource_param = lambda protocol_version = None: True
    if oauth_scopes:
        auth.context.client_metadata = _scoped_client_metadata_type().model_validate(
            auth.context.client_metadata.model_dump()
        )
    _strip_client_id_under_basic_auth(auth)
    _accept_root_issuer_slash(auth)
    _remember_server_metadata(auth, store)
    _send_issued_secret(auth)
    _serialize_token_refresh(auth, oauth_refresh_lock(auth.mcp_url))
    if oauth_web is not None:
        _use_web_sign_in(auth, oauth_web)
    elif oauth_flow == OAUTH_FLOW_WEB or via_api_key_context():
        _refuse_interactive_sign_in(
            auth, None if oauth_isolated else oauth_server_id, oauth_session
        )
    else:
        if not oauth_client_id:
            _reuse_registered_redirect_port(
                auth, oauth_callback_host or DEFAULT_OAUTH_CALLBACK_HOST
            )
        _share_signin_link(auth)
    return auth


async def _granted_tools(url, oauth):
    from core.inference import mcp_connectors

    tokens = await _oauth(url, **oauth).token_storage_adapter.get_tokens()
    if tokens is None or not tokens.access_token:
        if not oauth.get("oauth_isolated"):
            _invalidate_oauth_catalog(oauth.get("oauth_server_id"), oauth.get("oauth_session"))
        raise McpSignInRequired("Sign in before using this app.")
    if url == mcp_connectors.get_connector("slack").url:
        if not mcp_connectors.slack_grant_matches(tokens.scope, oauth["oauth_scopes"]):
            raise McpSignInRequired("Slack permissions changed. Sign in again.")
        return mcp_connectors.slack_tools(oauth["oauth_scopes"])
    return mcp_connectors.scoped_tools(url, tokens.scope)


async def _check_tool_grant(url, name, oauth):
    if oauth.get("oauth_scopes"):
        allowed = await _granted_tools(url, oauth)
        if allowed is not None and name not in allowed:
            raise PermissionError("This tool is outside the permissions granted to this app.")


async def oauth_sign_in_state(url: str, **oauth) -> str:
    try:
        adapter = _oauth(url, **oauth).token_storage_adapter
        tokens = await adapter.get_tokens()
        if tokens is None or not tokens.access_token:
            return "signed_out"
        if oauth.get("oauth_scopes"):
            from core.inference.mcp_connectors import get_connector, slack_grant_matches
            if url == get_connector("slack").url and not slack_grant_matches(
                tokens.scope, oauth["oauth_scopes"]
            ):
                return "expired"
        if tokens.refresh_token:
            return "signed_in"
        expires_at = await adapter.get_token_expiry()
        if expires_at is not None and expires_at <= time.time():
            return "expired"
        return "signed_in"
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "MCP OAuth: could not read the sign-in state for %s: %s", _session_log_id(url), exc
        )
        return "signed_out"


_ACCOUNT_CLAIMS = ("email", "preferred_username", "upn", "name")


def token_account_label(access_token: Optional[str]) -> Optional[str]:
    """Display only, so the JWT signature is not checked."""
    parts = (access_token or "").split(".")
    if len(parts) != 3:
        return None
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(claims, dict):
        return None
    for claim in _ACCOUNT_CLAIMS:
        value = claims.get(claim)
        if isinstance(value, str) and value.strip() and value.isprintable():
            return value.strip()[:120]
    return None


async def oauth_account_label(url: str, **oauth) -> Optional[str]:
    try:
        tokens = await _oauth(url, **oauth).token_storage_adapter.get_tokens()
    except Exception:  # noqa: BLE001
        return None
    return token_account_label(tokens.access_token) if tokens else None


async def clear_oauth_tokens_async(url: str, *, oauth_session: Optional[str] = None) -> None:
    """Call on delete, URL change or OAuth disable: fastmcp keys tokens by URL, so a re-register reuses them."""
    try:
        await _oauth(url, oauth_session = oauth_session).token_storage_adapter.clear()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to clear OAuth tokens for %s: %s", _session_log_id(url), exc)


_IS_WINDOWS = os.name == "nt"
_NODE_COMMANDS = frozenset({"node", "npm", "npx"})
_WINDOWS_LAUNCHER_SUFFIXES = (".cmd", ".exe", ".bat", ".ps1")


def _launcher_name(command: str) -> str:
    name = os.path.basename(command).lower()
    for suffix in _WINDOWS_LAUNCHER_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _is_node_command(command: str) -> bool:
    return _launcher_name(command) in _NODE_COMMANDS


def _command_selects_runtime(command: Optional[str]) -> bool:
    """A path to node picks the runtime regardless of PATH; children must share that Node."""
    return (
        command is not None and bool(os.path.dirname(command)) and _launcher_name(command) == "node"
    )


def _runtime_requirements(command: Optional[str]) -> tuple[bool, bool]:
    """Each launcher checks only what it runs, so npx never needs a separate npm executable on PATH."""
    name = _launcher_name(command) if command is not None else None
    if name == "node":
        return False, False
    if command is not None and os.path.dirname(command):
        return False, False
    if name == "npm":
        return True, False
    if name == "npx":
        return False, True
    return True, True


def _path_key(env: dict) -> str:
    """Windows env names are case-insensitive, so match any case there."""
    if _IS_WINDOWS:
        for key in env:
            if key.upper() == "PATH":
                return key
    return "PATH"


STDIO_FOLDER_VARIABLE = "UNSLOTH_MCP_FOLDER"


def _stdio_folder(headers: Optional[dict]) -> Optional[str]:
    folder = ((headers or {}).get(STDIO_FOLDER_VARIABLE) or "").strip()
    if not folder:
        return None
    folder = os.path.expanduser(folder)
    if not os.path.isdir(folder):
        raise ValueError(f"The folder this server runs in does not exist: {folder}")
    return folder


def _stdio_env(headers: Optional[dict], command: Optional[str] = None) -> Optional[dict]:
    env = {k: v for k, v in (headers or {}).items() if k != STDIO_FOLDER_VARIABLE}
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("stdio environment names and values must be strings")
        if "\x00" in key or "\x00" in value:
            raise ValueError("stdio environment must not contain NUL characters")
        if "=" in key:
            raise ValueError("stdio environment variable names must not contain '='")
    key = _path_key(env)
    base = env.get(key)
    if isinstance(base, str) and not base:
        # An explicitly empty PATH is a deliberate sandbox: hand it over untouched.
        return env
    if command is not None and not _is_node_command(command):
        return env or None
    if _command_selects_runtime(command):
        return env or None
    if not isinstance(base, str):
        base = os.environ.get("PATH", "")
    try:
        from utils.node_runtime import path_with_managed_node
        require_npm, require_npx = _runtime_requirements(command)
        patched = path_with_managed_node(base, require_npm = require_npm, require_npx = require_npx)
    except (ImportError, OSError, ValueError):
        patched = base
    if patched and patched != env.get(key):
        env[key] = patched
    return env or None


def _stdio_argv(parts: list, env: Optional[dict]) -> list:
    """Windows resolves the command against the parent env before ``env`` applies, so argv[0] needs a full path."""
    path_key = _path_key(env or {})
    explicit_path = env is not None and path_key in env
    path = (env or {}).get(path_key)
    if not isinstance(path, str):
        path = os.environ.get("PATH", "")
    try:
        resolved = shutil.which(parts[0], path = path)
    except OSError:
        resolved = None
    if _IS_WINDOWS and resolved is None and explicit_path and not os.path.dirname(parts[0]):
        raise ValueError(f"Cannot find {parts[0]!r} on the MCP server's configured PATH")
    executable = resolved or parts[0]
    if _IS_WINDOWS:
        suffix = os.path.splitext(executable)[1].lower()
        if suffix in {".cmd", ".bat"} and _launcher_name(executable) in {"npm", "npx"}:
            launcher_dir = os.path.dirname(executable)
            cli = os.path.join(
                launcher_dir,
                "node_modules",
                "npm",
                "bin",
                f"{_launcher_name(executable)}-cli.js",
            )
            sibling_node = os.path.join(launcher_dir, "node.exe")
            try:
                node = (
                    sibling_node
                    if os.path.isfile(sibling_node)
                    else shutil.which("node", path = path)
                )
                cli_exists = os.path.isfile(cli)
            except OSError:
                node = None
                cli_exists = False
            if node and cli_exists:
                # bypass cmd.exe so shell metacharacters remain literal argv.
                return [node, cli, *parts[1:]]
            raise ValueError(
                f"Cannot launch {executable!r} without its Node executable and npm CLI script"
            )
        if suffix in {".cmd", ".bat"} and any(
            _windows_batch_argument_is_unsafe(argument) for argument in parts[1:]
        ):
            raise ValueError(
                "Windows batch launchers cannot safely preserve these MCP command arguments; "
                "invoke the executable directly, or use node.exe with the JavaScript entry point"
            )
    return [executable, *parts[1:]]


def _local_decisions() -> bool:
    from core.systemone.catalog import parse_connection
    from utils.systemone_settings import get_model
    return parse_connection(get_model()) is None


def is_studio_decisions(url: str) -> bool:
    from routes.systemone import MCP_PATH
    from utils.host_policy import is_loopback_host

    parts = urlsplit(url)
    return (
        parts.scheme == "http"
        and is_loopback_host(parts.hostname or "")
        and parts.path.rstrip("/") == MCP_PATH
    )


def is_studio_tools(url: str) -> bool:
    from core.inference.studio_tools_mcp import STUDIO_TOOLS_MCP_PATH
    from utils.host_policy import is_loopback_host

    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return False
    return (
        parts.scheme == "http"
        and is_loopback_host(host)
        and parts.path.rstrip("/") == STUDIO_TOOLS_MCP_PATH
    )


def _client(
    url: str,
    headers: Optional[dict],
    use_oauth: bool = False,
    **oauth,
):
    validate_mcp_address(url)
    from fastmcp import Client

    _accept_tools_without_a_schema()
    from core.inference.mcp_connectors import NATIVE_URLS

    if url in NATIVE_URLS:
        from core.inference.mcp_providers import provider_server
        return Client(provider_server(url, headers, use_oauth, oauth))

    if is_studio_decisions(url):
        from routes.systemone import decisions_mcp
        return Client(decisions_mcp)

    if is_studio_tools(url):
        # Listing only: calls go through studio_tools_mcp.call, which binds the caller.
        from core.inference.studio_tools_mcp import chat_tools_mcp
        return Client(chat_tools_mcp())

    if is_stdio(url):
        if not stdio_mcp_enabled():
            raise PermissionError("stdio MCP servers are disabled on this host")
        from fastmcp.client.transports import StdioTransport

        parts = parse_stdio_command(url)
        if not parts:
            raise ValueError(f"Empty stdio command: {url!r}")
        # keep_alive=False tears the subprocess down so a one-shot call leaves no orphan.
        env = _stdio_env(headers, parts[0])
        argv = _stdio_argv(parts, env)
        sink = _STDIO_STDERR.get()
        return Client(
            StdioTransport(
                command = argv[0],
                args = argv[1:],
                env = env,
                keep_alive = False,
                **({"cwd": folder} if (folder := _stdio_folder(headers)) else {}),
                **({"log_file": sink} if sink is not None else {}),
            ),
            log_handler = partial(_log_from_server, url),
        )

    from fastmcp.client.transports import SSETransport, StreamableHttpTransport
    from fastmcp.mcp_config import infer_transport_type_from_url

    auth = _oauth(url, **oauth) if use_oauth else None

    sse = (
        infer_transport_type_from_url(url) == "sse"
        or _transport_key(url) in _SSE_ENDPOINTS
        or _TRY_SSE.get()
    )
    transport_cls = SSETransport if sse else StreamableHttpTransport
    if _managed_mcp_restricted() and auth is not None:
        auth.httpx_client_factory = _public_http_client_factory
    return Client(
        transport_cls(
            url = url,
            headers = headers or None,
            auth = auth,
            httpx_client_factory = partial(_tool_http_client_factory, loopback = _is_loopback_url(url)),
        ),
        log_handler = partial(_log_from_server, url),
        message_handler = partial(_note_from_server, url),
    )


# Servers from before streamable HTTP answer its POST with one of these and only speak SSE (MCP 2025-03-26).
_SSE_ENDPOINTS: set[str] = set()
_SSE_FALLBACK_STATUSES = frozenset({400, 404, 405, 406, 411, 415})
_TRY_SSE: contextvars.ContextVar[bool] = contextvars.ContextVar("mcp_try_sse", default = False)


def oauth_storage_kwargs(row: dict) -> dict:
    if row.get("oauth_session"):
        return {"oauth_session": row["oauth_session"]}
    if row.get("oauth_flow") == OAUTH_FLOW_WEB and row.get("id"):
        return {"oauth_session": row["id"]}
    return {}


def oauth_client_kwargs(row: dict) -> dict:
    # Empty unless configured, so test doubles of _client without these kwargs keep working.
    kwargs = {}
    if row.get("connector_id"):
        from core.inference.mcp_connectors import connector_for_row
        if not connector_for_row(row):
            raise ValueError("This connector no longer matches its configured provider.")
    if row.get("oauth_client_id"):
        kwargs["oauth_client_id"] = row["oauth_client_id"]
        kwargs["oauth_client_secret"] = row.get("oauth_client_secret")
    if row.get("oauth_callback_host") not in (None, DEFAULT_OAUTH_CALLBACK_HOST):
        kwargs["oauth_callback_host"] = row["oauth_callback_host"]
    if row.get("use_oauth"):
        kwargs.update(oauth_storage_kwargs(row))
        if row.get("oauth_resource"):
            kwargs["oauth_resource"] = row["oauth_resource"]
        if row.get("oauth_scopes_json"):
            kwargs["oauth_scopes"] = json.loads(row["oauth_scopes_json"])
    if row.get("use_oauth") and row.get("oauth_flow") == OAUTH_FLOW_WEB:
        kwargs["oauth_flow"] = OAUTH_FLOW_WEB
        if row.get("id"):
            kwargs["oauth_server_id"] = row["id"]
    if row.get("connector_id"):
        from core.inference.mcp_connectors import connector_oauth_kwargs
        kwargs.update(connector_oauth_kwargs(row))
    return kwargs


_SESSION_IDLE_TTL = 300.0
_STDIO_SESSION_IDLE_TTL = 3600.0
_SESSION_REAP_INTERVAL = 30.0
_STDIO_CONNECT_TIMEOUT = 60.0  # allows first-run `npx -y ...` package download
_SESSION_CLOSE_TIMEOUT = 10.0
_SESSION_WEDGE_MARGIN = 15.0
_SESSION_LIVENESS_TIMEOUT = 5.0
_CANCEL_UNWIND_TIMEOUT = 2.0
# With no read cap, a session with abandoned replies still open is retired after the old cap or a pile-up.
_ABANDONED_REPLY_TIMEOUT = 300.0
_MAX_ABANDONED_REPLIES = 8
# Idle HTTP sessions are re-proved with tools/list: servers may expire them and HTTP has no probe.
_HTTP_IDLE_RECHECK = 30.0
_DEFAULT_MAX_SESSIONS = 32


def _max_sessions_from_env() -> int:
    # Legacy stdio-specific name; still honoured for existing deployments.
    raw = os.environ.get("UNSLOTH_STUDIO_MAX_MCP_SESSIONS")
    if raw is None:
        raw = os.environ.get("UNSLOTH_STUDIO_MAX_STDIO_MCP_SESSIONS")
    if raw is None:
        return _DEFAULT_MAX_SESSIONS
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MAX_SESSIONS


_MAX_SESSIONS = _max_sessions_from_env()


def _connect_window(url: str, timeout: Optional[float]) -> Optional[float]:
    """Only stdio gets the cold-start cap, as its first run may download a package."""
    if timeout is None or not is_stdio(url):
        return timeout
    return min(timeout, _STDIO_CONNECT_TIMEOUT)


class _ConnectTimeout(asyncio.TimeoutError):
    """Carries the expired window, which may be stdio's cold-start cap, not the caller's timeout."""

    def __init__(self, window: Optional[float]):
        super().__init__()
        self.window = window


def _is_tool_error(exc: BaseException) -> bool:
    """ToolError (tool ran and errored) leaves the transport alive, so the session is kept."""
    try:
        from fastmcp.exceptions import ToolError
    except Exception:  # noqa: BLE001
        return False
    return isinstance(exc, ToolError)


def _is_protocol_error(exc: BaseException) -> bool:
    """A JSON-RPC error proves the connection is alive, so it must not retire the session."""
    for module, name in (
        ("mcp.shared.exceptions", "MCPError"),
        ("mcp.shared.exceptions", "McpError"),
    ):
        try:
            cls = getattr(__import__(module, fromlist = [name]), name, None)
        except Exception:  # noqa: BLE001
            continue
        if cls is not None and isinstance(exc, cls):
            return getattr(exc, "error", None) is not None
    return False


# HTTP 404 for an unknown Mcp-Session-Id, so the request never ran; wording and code vary by SDK.
_SESSION_GONE_MESSAGES = ("Session terminated", "Session not found")
_SESSION_GONE_CODES = (32600, -32600, -32001)


def _is_session_terminated(exc: BaseException) -> bool:
    error = getattr(exc, "error", None)
    return (
        _is_protocol_error(exc)
        and getattr(error, "message", None) in _SESSION_GONE_MESSAGES
        and getattr(error, "code", None) in _SESSION_GONE_CODES
    )


# SEP-2243: HeaderMismatch rejects a tools/call (unrun) that lacks the Mcp-Param-* headers.
_HEADER_MISMATCH = -32020


def _is_header_mismatch(exc: BaseException) -> bool:
    return _is_protocol_error(exc) and getattr(exc.error, "code", None) == _HEADER_MISMATCH


def _speaks_param_headers(client) -> bool:
    # Protocol versions are ISO dates; Mcp-Param-* start at 2026-07-28.
    return str(getattr(client, "protocol_version", None) or "") >= "2026-07-28"


async def _call_tool_with_param_headers(
    client,
    name: str,
    args: dict,
    config_check = None,
):
    """The spec's recovery: on HeaderMismatch re-list tools and resend once."""
    try:
        return await client.call_tool(name, args, raise_on_error = False)
    except Exception as exc:
        if not _is_header_mismatch(exc):
            raise
    logger.info("MCP tool %r rejected for missing Mcp-Param-* headers; re-listing tools", name)
    await client.list_tools()
    if config_check is not None and not config_check():
        raise RuntimeError("MCP server was updated or removed during the call")
    # The resend is a new POST: bind it to this call's slot so a Stop or timeout still counts its reply.
    call_slot = _CALL_SLOT.get()
    if call_slot is not None:
        call_slot[0].rebind(call_slot[1])
    return await client.call_tool(name, args, raise_on_error = False)


def _stream_closed(client) -> Optional[bool]:
    # mcp 2.x flags its dispatcher once the read stream ends; None if the SDK hides it.
    try:
        closed = client.session._dispatcher._closed
    except Exception:  # noqa: BLE001
        return None
    return closed if isinstance(closed, bool) else None


def _connection_lost(session, exc: BaseException) -> bool:
    # The SDK raises its own MCPError -32000 for a dropped stream, which reads like a server reply.
    closed = _stream_closed(session.client)
    if closed is not None:
        return closed
    error = getattr(exc, "error", None)
    return (
        getattr(error, "code", None) == -32000
        and getattr(error, "message", None) == "Connection closed"
    )


def _transport_dead(session) -> bool:
    """Only stdio and a closed stream can prove a transport dead; otherwise HTTP is unknown and returns False."""
    client = getattr(session, "client", None)
    if client is None:
        return True
    if _stream_closed(client):
        return True
    transport = getattr(client, "transport", None)
    probe = getattr(transport, "_is_session_dead", None)
    if callable(probe):
        try:
            if probe():
                return True
        except Exception:  # noqa: BLE001
            pass
    connect_task = getattr(transport, "_connect_task", None)
    if connect_task is not None:
        try:
            if connect_task.done():
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _needs_idle_recheck(session, idle_for: float, remaining: Optional[float]) -> bool:
    """A server may drop an idle HTTP session silently; skipped when the budget cannot afford the probe."""
    if is_stdio(session.url):
        return False
    # Negative means this borrower connected the session itself, so its handshake is proof enough.
    if idle_for < 0.0 or idle_for < _HTTP_IDLE_RECHECK:
        return False
    return remaining is None or remaining > _SESSION_LIVENESS_TIMEOUT * 2


def _session_responsive(
    session,
    budget: Optional[float] = None,
    cancel_event = None,
    timeout_is_fatal: bool = True,
) -> bool:
    """The probe is one raw tools/list page, not ping or the auto-paginating list_tools."""
    client = session.client
    if client is None:
        return False
    window = _SESSION_LIVENESS_TIMEOUT if budget is None else min(_SESSION_LIVENESS_TIMEOUT, budget)
    if window <= 0:
        # No budget left to ask in; that is not evidence either way.
        return not timeout_is_fatal
    probe = getattr(client, "list_tools_mcp", None) or client.list_tools
    try:
        # margin=0: a wedged loop must fail inside the window, not 15s past it.
        session.run(_race_tool_call(probe(), window, cancel_event), window, margin = 0.0)
    except _MCPCancelled:
        raise
    except (asyncio.TimeoutError, _SessionWedged):
        return not timeout_is_fatal
    except Exception as exc:  # noqa: BLE001
        # A JSON-RPC error means the transport works; reconnecting would lose session state.
        if (
            _is_session_terminated(exc)
            or not _is_protocol_error(exc)
            or _connection_lost(session, exc)
        ):
            return False
    session.dirty = False
    session.proved_at = time.monotonic()
    return True


class _SessionWedged(Exception):
    pass


class _SessionClosed(Exception):
    """The session was closed (server update/delete/shutdown) mid-call."""


def _abort_future(future) -> None:
    # Let the cancelled coroutine unwind before its loop is stopped.
    future.cancel()
    try:
        future.result(1.0)
    except BaseException:  # noqa: BLE001
        pass


def _poolable_oauth(oauth: Optional[dict]) -> bool:
    """Scoped connectors (Slack, Google) check their grant and ask for approval per call, so they reconnect."""
    oauth = oauth or {}
    return bool(
        oauth.get("oauth_flow") == OAUTH_FLOW_WEB
        and oauth.get("oauth_session")
        and not oauth.get("oauth_scopes")
        and not oauth.get("oauth_isolated")
    )


def _oauth_key(oauth: Optional[dict]) -> tuple:
    if not oauth:
        return ()
    return tuple(
        (name, str(oauth.get(name) or ""))
        for name in ("oauth_session", "oauth_client_id", "oauth_server_id")
    )


class _McpSession:
    def __init__(
        self,
        url: str,
        headers: Optional[dict],
        use_oauth: bool = False,
        oauth: Optional[dict] = None,
    ):
        self.oauth = dict(oauth or {}) if use_oauth and not is_stdio(url) else {}
        if use_oauth and not is_stdio(url) and not _poolable_oauth(self.oauth):
            raise ValueError("OAuth MCP servers cannot use a shared session")
        self.url = url
        self.account_id = current_account_id()
        self.headers = headers
        self.client = None
        self.closed = threading.Event()
        self.defunct = False  # discarded; close once in_flight drains
        self.dirty = False  # a call was abandoned on it; ping before reuse
        self.abandoned_at: Optional[float] = None
        self.abandoned = 0
        self.posts = _PostTracker()
        self._close_lock = threading.Lock()
        self.call_lock = threading.Lock()
        # stdio is one ordered byte stream; HTTP POSTs can run in parallel.
        self.serialize_calls = is_stdio(url)
        self.last_used = time.monotonic()
        # Measured from proof of life, not checkout, so a concurrent borrower still sees the idle gap.
        self.proved_at = self.last_used
        self.in_flight = 0  # guarded by _mcp_sessions_lock
        # Windows: force ProactorEventLoop; SelectorEventLoop cannot spawn subprocesses.
        if sys.platform == "win32":
            self.loop = asyncio.ProactorEventLoop()
        else:
            self.loop = asyncio.new_event_loop()
        self._thread = account_thread(target = self._run_loop, name = "mcp-session", daemon = True)
        self._thread.start()

    def note_abandoned(self, slot: _PostSlot) -> None:
        """On stdio there is no reply socket to leak."""
        if is_stdio(self.url):
            return
        if self.posts.installed:
            self.posts.settle(slot, abandoned = True)
            return
        if self.abandoned_at is None:
            self.abandoned_at = time.monotonic()
        self.abandoned += 1

    def abandoned_overdue(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        if self.posts.installed:
            pending = self.posts.pending()
            if pending is None:
                return False
            oldest, count = pending
        elif self.abandoned_at is None:
            return False
        else:
            oldest, count = self.abandoned_at, self.abandoned
        return count >= _MAX_ABANDONED_REPLIES or now - oldest >= _ABANDONED_REPLY_TIMEOUT

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()

    def connect(self, timeout: Optional[float], cancel_event) -> None:
        saved = _saved_lists(self.url, self.headers) if is_stdio(self.url) else []

        async def _open():
            _SESSION_POSTS.set(self.posts)
            client = _client(self.url, self.headers, bool(self.oauth), **self.oauth)
            await client.__aenter__()
            # No await between: close() must see the client after a racing abort.
            self.client = client
            if saved:
                try:
                    listed = await asyncio.wait_for(client.list_tools(), _SESSION_LIVENESS_TIMEOUT)
                    _settle_saved_lists(saved, listed)
                except Exception:  # noqa: BLE001
                    logger.debug("MCP tools/list after connect failed", exc_info = True)
            # Discovery lists tools on another client: list here so the first call carries Mcp-Param-*.
            if not is_stdio(self.url) and _speaks_param_headers(client):
                probe = getattr(client, "list_tools_mcp", None) or client.list_tools
                try:
                    await asyncio.wait_for(probe(), _SESSION_LIVENESS_TIMEOUT)
                except Exception as exc:  # noqa: BLE001
                    _hide_address(exc, self.url)
                    logger.debug(
                        "MCP tools/list after connect failed for %s",
                        _session_log_id(self.url),
                        exc_info = True,
                    )
            return client

        future = asyncio.run_coroutine_threadsafe(_open(), self.loop)
        window = _connect_window(self.url, timeout)
        deadline = None if window is None else time.monotonic() + window
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _abort_future(future)
                raise _MCPCancelled
            try:
                future.result(0.05)
                return
            except (concurrent.futures.TimeoutError, asyncio.TimeoutError):
                if future.done():
                    _settle_saved_lists(saved, None)
                    raise  # the connect itself failed fast; don't wait out the window
                if deadline is not None and time.monotonic() >= deadline:
                    _abort_future(future)
                    _settle_saved_lists(saved, None)
                    raise _ConnectTimeout(window)
            except Exception:
                _settle_saved_lists(saved, None)
                raise

    def is_connected(self) -> bool:
        client = self.client
        if client is None:
            return False
        probe = getattr(client, "is_connected", None)
        try:
            return bool(probe()) if callable(probe) else True
        except Exception:
            return False

    def run(
        self,
        coro,
        timeout: Optional[float],
        margin: float = _SESSION_WEDGE_MARGIN,
    ):
        self.last_used = time.monotonic()
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        # Margin only catches a wedged loop; poll so a closed session can't hang forever.
        deadline = None if timeout is None else time.monotonic() + timeout + margin
        try:
            while True:
                try:
                    return future.result(0.25)
                except concurrent.futures.CancelledError:
                    # Only close() cancels in-flight tasks (in _shutdown).
                    raise _SessionClosed
                except (concurrent.futures.TimeoutError, asyncio.TimeoutError):
                    if future.done():
                        raise  # the call's own timeout; the session stays usable
                    if self.closed.is_set():
                        future.cancel()
                        raise _SessionClosed
                    if deadline is not None and time.monotonic() >= deadline:
                        future.cancel()
                        raise _SessionWedged
        finally:
            self.last_used = time.monotonic()

    def close(self) -> None:
        # Setting `closed` first also unblocks run() waiters (they poll it).
        with self._close_lock:
            if self.closed.is_set():
                return
            self.closed.set()
        loop = getattr(self, "loop", None)
        loop_alive = loop is not None and not loop.is_closed()
        if loop_alive:

            async def _shutdown() -> None:
                # On the loop thread, it serializes with an aborted connect() that finished.
                client, self.client = self.client, None
                if client is not None:
                    await client.__aexit__(None, None, None)
                # Cancel in-flight calls so they unwind before loop.stop.
                for task in asyncio.all_tasks():
                    if task is not asyncio.current_task():
                        task.cancel()

            try:
                asyncio.run_coroutine_threadsafe(_shutdown(), loop).result(_SESSION_CLOSE_TIMEOUT)
            except Exception as exc:  # noqa: BLE001
                _hide_address(exc, getattr(self, "url", ""))
                logger.warning(
                    "MCP session close failed for %s: %s",
                    _session_log_id(getattr(self, "url", "")),
                    exc,
                )
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        else:
            self.client = None
        thread = getattr(self, "_thread", None)
        if thread is not None:
            thread.join(timeout = 5.0)


_mcp_sessions: dict[tuple, _McpSession] = {}


# The global lock only guards the dicts, so a slow connect or close never blocks unrelated servers.
class _McpKeyLock:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.users = 0  # guarded by _mcp_sessions_lock


_mcp_key_locks: dict[tuple, _McpKeyLock] = {}
_mcp_sessions_lock = threading.Lock()
_mcp_reaper_started = False
_mcp_cleanup_lock = threading.Lock()
_mcp_cleanup_queue: list = []
# Depth past which an evicting caller closes the overflow itself.
_MAX_PENDING_CLOSES = 8
_MAX_CLOSE_THREADS = 16
_mcp_cleanup_worker: Optional[threading.Thread] = None
# Bumped on every close so an in-flight connect discards its session instead of publishing it.
_mcp_close_all_gen = 0
_mcp_account_close_gen: dict[str, int] = {}
_mcp_url_close_gen: dict[str | tuple[str, str], int] = {}
_mcp_cfg_close_gen: dict[str | tuple[str, str], int] = {}
_mcp_connects_in_flight = 0

_ANY_HEADERS = object()


def _headers_key(headers: Optional[dict]) -> tuple:
    return tuple(sorted((headers or {}).items()))


def _url_close_key(url: str) -> str | tuple[str, str]:
    # Key by digest: commands/URLs/env may hold secrets and these maps are never pruned.
    return _account_key(hashlib.sha256(url.encode()).hexdigest())


def _cfg_close_key(
    url: str,
    headers: Optional[dict],
    session: Optional[str] = None,
) -> str | tuple[str, str]:
    key = (url, _headers_key(headers), session)
    return _account_key(hashlib.sha256(repr(key).encode()).hexdigest())


def _mcp_close_generation(
    url: str,
    headers: Optional[dict],
    session = None,
):
    return (
        (_mcp_close_all_gen, _mcp_account_close_gen.get(current_account_id(), 0)),
        _mcp_url_close_gen.get(_url_close_key(url), 0),
        _mcp_cfg_close_gen.get(_cfg_close_key(url, headers), 0),
        _mcp_cfg_close_gen.get(_cfg_close_key(url, headers, session), 0) if session else 0,
    )


def _session_key(
    url: str,
    headers: Optional[dict],
    scope: Optional[str],
    oauth: Optional[dict] = None,
) -> tuple:
    # The sign-in comes last: close_mcp_sessions and close_mcp_scopes read the first four by position.
    return (url, _headers_key(headers), scope or "", current_account_id(), _oauth_key(oauth))


def _checkout_session(key: tuple) -> tuple[Optional[_McpSession], float]:
    """Returns the idle gap, not stored on the session: concurrent borrowers would overwrite it."""
    session = _mcp_sessions.get(key)
    if session is not None and session.is_connected():
        now = time.monotonic()
        idle_for = now - session.proved_at
        session.last_used = now
        session.in_flight += 1
        return session, idle_for
    return None, -1.0


def _borrow_key_lock(key: tuple) -> _McpKeyLock:
    key_lock = _mcp_key_locks.setdefault(key, _McpKeyLock())
    key_lock.users += 1
    return key_lock


def _discard_key_lock(key: tuple) -> None:
    key_lock = _mcp_key_locks.get(key)
    if key_lock is not None and key_lock.users == 0 and key not in _mcp_sessions:
        _mcp_key_locks.pop(key, None)


def _return_key_lock(key: tuple, key_lock: _McpKeyLock) -> None:
    with _mcp_sessions_lock:
        key_lock.users -= 1
        _discard_key_lock(key)


@contextmanager
def _connect_slot(
    url: str,
    headers: Optional[dict],
    session = None,
):
    global _mcp_connects_in_flight
    with _mcp_sessions_lock:
        generation = _mcp_close_generation(url, headers, session)
        _mcp_connects_in_flight += 1
    try:
        yield generation
    finally:
        with _mcp_sessions_lock:
            _mcp_connects_in_flight -= 1


def _get_session(
    url: str,
    headers: Optional[dict],
    scope: Optional[str],
    deadline,
    cancel_event,
    config_check,
    use_oauth: bool = False,
    oauth: Optional[dict] = None,
) -> tuple[_McpSession, float]:
    """Key-lock wait and connect share one absolute deadline so slow startups cannot stack timeouts."""
    global _mcp_reaper_started
    key = _session_key(url, headers, scope, oauth)
    with _mcp_sessions_lock:
        session, idle_for = _checkout_session(key)
        if session is not None:
            return session, idle_for
        key_lock = _borrow_key_lock(key)
    try:
        # Poll so a same-scope call can be cancelled while queued behind a slow startup.
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        # Key-lock wait is bounded like the connect behind it, so HTTP is not cut off at the stdio cap.
        window = _connect_window(url, remaining)
        lock_deadline = None if window is None else time.monotonic() + window
        while not key_lock.lock.acquire(timeout = 0.05):
            if cancel_event is not None and cancel_event.is_set():
                raise _MCPCancelled
            if lock_deadline is not None and time.monotonic() >= lock_deadline:
                raise _ConnectTimeout(window)
        try:
            stale = None
            with _mcp_sessions_lock:
                session, idle_for = _checkout_session(key)
                if session is not None:
                    return session, idle_for
                if key in _mcp_sessions:
                    stale = _mcp_sessions.pop(key)
            if stale is not None:
                _retire_session(stale)
            grant = (oauth or {}).get("oauth_session")
            with _connect_slot(url, headers, grant) as generation:
                session = _McpSession(url, headers, use_oauth, oauth)
                try:
                    session.connect(
                        None if deadline is None else max(0.0, deadline - time.monotonic()),
                        cancel_event,
                    )
                except Exception:
                    session.close()
                    raise
                if config_check is not None:
                    try:
                        current = bool(config_check())
                    except Exception:  # noqa: BLE001
                        current = False
                    if not current:
                        session.close()
                        raise RuntimeError("MCP server was updated or removed while connecting")
                evicted: list = []
                with _mcp_sessions_lock:
                    closed_while_connecting = (
                        _mcp_close_generation(url, headers, grant) != generation
                    )
                    if not closed_while_connecting:
                        session.in_flight = 1
                        evicted = _evict_lru_locked()
                        _mcp_sessions[key] = session
                        if not _mcp_reaper_started:
                            _mcp_reaper_started = True
                            threading.Thread(
                                target = _session_reaper, name = "mcp-session-reaper", daemon = True
                            ).start()
                            atexit.register(close_mcp_sessions, all_accounts = True)
                for victim in evicted:
                    logger.info("Evicting LRU idle MCP session: %s", _session_log_id(victim.url))
                if evicted:
                    # Detached: an unresponsive close would eat this caller's tool-call deadline.
                    _close_detached(evicted)
                if closed_while_connecting:
                    session.close()
                    raise RuntimeError("MCP server was updated or removed while connecting")
                return session, -1.0
        finally:
            key_lock.lock.release()
    finally:
        _return_key_lock(key, key_lock)


def _release_session(session: _McpSession, defer_close: bool = False) -> None:
    victims: list = []
    with _mcp_sessions_lock:
        session.in_flight = max(0, session.in_flight - 1)
        session.last_used = time.monotonic()
        close_now = session.defunct and session.in_flight == 0
        # The cap is per account, so a call never closes sessions of another account.
        account_id = getattr(session, "account_id", None) or current_account_id()
        mine = {
            k: s
            for k, s in _mcp_sessions.items()
            if (k[3] if len(k) > 3 else OWNER_ACCOUNT_ID) == account_id
        }
        while len(mine) > _MAX_SESSIONS:
            idle = [
                (s.last_used, k) for k, s in mine.items() if s.in_flight == 0 and s is not session
            ]
            if not idle:
                break
            _, oldest = min(idle, key = lambda item: item[0])
            victims.append(_mcp_sessions.pop(oldest))
            mine.pop(oldest)
            _discard_key_lock(oldest)
    if close_now and defer_close:
        # Close off the request path: a discarded transport's close runs long.
        victims.append(session)
    elif close_now:
        session.close()
    if victims:
        _close_detached(victims)


def _retire_session(session: _McpSession) -> None:
    """Closes only when no call is in flight; else the last _release_session() performs the close."""
    with _mcp_sessions_lock:
        session.defunct = True
        busy = session.in_flight > 0
    if not busy:
        session.close()


def _drop_session(key: tuple, session: _McpSession) -> None:
    with _mcp_sessions_lock:
        if _mcp_sessions.get(key) is session:
            _mcp_sessions.pop(key)
        _discard_key_lock(key)
    _retire_session(session)


def _evict_lru_locked() -> list:
    """Caller holds _mcp_sessions_lock and closes the victims outside it; busy sessions may overshoot the cap."""
    victims: list = []
    if len(_mcp_sessions) < _MAX_SESSIONS:
        return victims
    account_id = current_account_id()
    candidates = {
        key: session
        for key, session in _mcp_sessions.items()
        if (key[3] if len(key) > 3 else OWNER_ACCOUNT_ID) == account_id
    }
    while len(candidates) >= _MAX_SESSIONS:
        idle = [(s.last_used, k) for k, s in candidates.items() if s.in_flight == 0]
        if not idle:
            break
        _, oldest = min(idle, key = lambda item: item[0])
        victims.append(_mcp_sessions.pop(oldest))
        candidates.pop(oldest)
        _discard_key_lock(oldest)
    return victims


def close_mcp_sessions(
    url: Optional[str] = None,
    headers = _ANY_HEADERS,
    *,
    oauth_session: Optional[str] = None,
    all_accounts: bool = False,
) -> None:
    global _mcp_close_all_gen
    if oauth_session and (url is None or headers is _ANY_HEADERS):
        raise ValueError("Closing a grant requires a URL and explicit headers.")
    hk = None if headers is _ANY_HEADERS else _headers_key(headers)
    account_id = current_account_id()
    with _mcp_sessions_lock:
        keys = [
            k
            for k in _mcp_sessions
            if (url is None or k[0] == url)
            and (hk is None or k[1] == hk)
            and (not oauth_session or (len(k) > 4 and ("oauth_session", oauth_session) in k[4]))
            and (all_accounts or (k[3] if len(k) > 3 else OWNER_ACCOUNT_ID) == account_id)
        ]
        sessions = [_mcp_sessions.pop(k) for k in keys]
        for key in keys:
            _discard_key_lock(key)
        if sessions or _mcp_connects_in_flight:
            if url is None:
                if all_accounts:
                    _mcp_close_all_gen += 1
                else:
                    _mcp_account_close_gen[account_id] = (
                        _mcp_account_close_gen.get(account_id, 0) + 1
                    )
            elif hk is None:
                uk = _url_close_key(url)
                _mcp_url_close_gen[uk] = _mcp_url_close_gen.get(uk, 0) + 1
            else:
                cfg = _cfg_close_key(url, headers, oauth_session)
                _mcp_cfg_close_gen[cfg] = _mcp_cfg_close_gen.get(cfg, 0) + 1
    pending, worker = _drain_cleanup_queue()
    _close_all(sessions + pending)
    if worker is not None and worker is not threading.current_thread():
        # Draining does not recall a popped session, so the join waits for that one close.
        worker.join(_SESSION_CLOSE_TIMEOUT + 5.0)


def close_mcp_scopes(matches) -> None:
    _close_sessions_where(lambda key: key[2] and matches(key[2]))


def close_remote_mcp_sessions() -> None:
    _close_sessions_where(lambda key: not is_stdio(key[0]))


def _close_sessions_where(matches) -> None:
    idle = []
    with _mcp_sessions_lock:
        for key in [k for k in _mcp_sessions if matches(k)]:
            session = _mcp_sessions.pop(key)
            _discard_key_lock(key)
            session.defunct = True
            if session.in_flight == 0:
                idle.append(session)
    _close_detached(idle)


def _close_all(sessions: list) -> None:
    """Closes at most _MAX_CLOSE_THREADS at once; serial closes could stall a request for minutes."""
    if not sessions:
        return
    if len(sessions) == 1:
        sessions[0].close()
        return

    pending = list(sessions)
    pending_lock = threading.Lock()

    def _drain() -> None:
        while True:
            with pending_lock:
                if not pending:
                    return
                session = pending.pop()
            _close_quietly(session)

    # Bare threads: executors are shut down before atexit callbacks, so submitting there raises.
    width = min(len(pending), _MAX_CLOSE_THREADS)
    threads = [threading.Thread(target = _drain, name = "mcp-close", daemon = True) for _ in range(width)]
    for thread in threads:
        thread.start()
    # Each worker closes several sessions in turn, so the join budget scales with the rounds.
    rounds = -(-len(sessions) // width)
    for thread in threads:
        thread.join(rounds * (_SESSION_CLOSE_TIMEOUT + 5.0))


def _close_detached(sessions: list) -> None:
    """One worker bounds the threads; past _MAX_PENDING_CLOSES the caller closes the overflow as backpressure."""
    global _mcp_cleanup_worker
    if not sessions:
        return
    with _mcp_cleanup_lock:
        room = max(0, _MAX_PENDING_CLOSES - len(_mcp_cleanup_queue))
        _mcp_cleanup_queue.extend(sessions[:room])
        overflow = sessions[room:]
        if _mcp_cleanup_queue and _mcp_cleanup_worker is None:
            _mcp_cleanup_worker = threading.Thread(
                target = _cleanup_worker, name = "mcp-cleanup", daemon = True
            )
            _mcp_cleanup_worker.start()
    _close_all(overflow)


def _cleanup_worker() -> None:
    global _mcp_cleanup_worker
    while True:
        with _mcp_cleanup_lock:
            if not _mcp_cleanup_queue:
                _mcp_cleanup_worker = None
                return
            session = _mcp_cleanup_queue.pop(0)
        _close_quietly(session)


def _drain_cleanup_queue() -> tuple[list, Optional[threading.Thread]]:
    with _mcp_cleanup_lock:
        pending = list(_mcp_cleanup_queue)
        _mcp_cleanup_queue.clear()
        return pending, _mcp_cleanup_worker


def _close_quietly(session) -> None:
    try:
        session.close()
    except Exception:  # noqa: BLE001
        logger.exception("Closing a discarded MCP session failed")


close_stdio_sessions = close_mcp_sessions


def _reset_after_fork() -> None:
    """Only the forking thread survives a fork, so inherited session loops are dead; close nothing."""
    global _mcp_reaper_started, _mcp_connects_in_flight, _mcp_sessions_lock
    global _mcp_cleanup_lock, _mcp_cleanup_worker
    # Replaced: a lock held at fork belongs to a thread that does not exist in the child.
    _mcp_sessions_lock = threading.Lock()
    _mcp_sessions.clear()
    _mcp_key_locks.clear()
    _mcp_connects_in_flight = 0
    _mcp_reaper_started = False
    _mcp_cleanup_lock = threading.Lock()
    _mcp_cleanup_queue.clear()
    _mcp_cleanup_worker = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child = _reset_after_fork)


def _idle_ttl(url: str) -> float:
    return _STDIO_SESSION_IDLE_TTL if is_stdio(url) else _SESSION_IDLE_TTL


_restarted: "OrderedDict[tuple, None]" = OrderedDict()
RESTARTED_NOTE = (
    "[This server was restarted since its last call, so anything it kept open is gone.]\n"
)


def _note_restart(key: tuple, url: str) -> None:
    if is_stdio(url):
        _restarted[key] = None
        while len(_restarted) > 256:
            _restarted.popitem(last = False)


def _take_restart(key: tuple) -> bool:
    return _restarted.pop(key, False) is None


def _reap_idle_sessions(now: Optional[float] = None) -> None:
    now = time.monotonic() if now is None else now
    with _mcp_sessions_lock:
        expired = [
            key
            for key, session in _mcp_sessions.items()
            if session.in_flight == 0
            and (
                now - session.last_used >= _idle_ttl(session.url) or session.abandoned_overdue(now)
            )
        ]
        sessions = [_mcp_sessions.pop(key) for key in expired]
        for key in expired:
            _discard_key_lock(key)
    for key, session in zip(expired, sessions):
        _note_restart(key, session.url)
        logger.info("Closing idle MCP session: %s", _session_log_id(session.url))
        session.close()


def _session_reaper() -> None:
    while True:
        time.sleep(_SESSION_REAP_INTERVAL)
        try:
            _reap_idle_sessions()
        except Exception as exc:  # noqa: BLE001
            logger.debug("MCP session reaper iteration failed: %s", exc)


MCP_RESOURCE_TOOL = "read_resource"
MAX_MCP_RESOURCES = 200


class McpToolList(list):
    resources: Optional[list[dict]] = None
    discord_app: Optional[dict] = None
    account: Optional[str] = None
    complete: bool = True
    use_oauth: bool = False
    oauth_session: Optional[str] = None
    instructions: Optional[str] = None
    saved_row: Optional[dict] = None


def _capabilities(client) -> Any:
    # initialize_result stays None on a modern connection, which has no initialize handshake.
    return getattr(client, "server_capabilities", None)


MAX_MCP_INSTRUCTIONS_CHARS = 2000


def _server_instructions(client) -> Optional[str]:
    text = getattr(client, "instructions", None)
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    if len(text) > MAX_MCP_INSTRUCTIONS_CHARS:
        text = text[:MAX_MCP_INSTRUCTIONS_CHARS].rstrip() + " [cut]"
    return text


def _resource_entries(listed: list) -> Optional[list[dict]]:
    resources = []
    for resource in listed:
        uri = str(getattr(resource, "uri", "") or "")
        # MCP Apps templates are for the host's widgets, not the model.
        if not uri or uri.startswith(UI_RESOURCE_SCHEME):
            continue
        audience = getattr(getattr(resource, "annotations", None), "audience", None)
        if audience and "assistant" not in audience:
            continue
        fields = {
            "name": getattr(resource, "name", None),
            "description": getattr(resource, "description", None),
            "mimeType": _resource_mime(resource),
        }
        resources.append(
            {"uri": uri, **{k: v for k, v in fields.items() if isinstance(v, str) and v}}
        )
    return resources[:MAX_MCP_RESOURCES] or None


_METHOD_NOT_FOUND = -32601


async def _list_resources(client, tools: McpToolList, url: str) -> None:
    """complete stays False if the listing fails or is cut off."""
    capabilities = _capabilities(client)
    if capabilities is not None and getattr(capabilities, "resources", None) is None:
        return
    listed, cursors = [], set()
    cursor = None
    tools.complete = False
    try:
        while len(listed) < MAX_MCP_RESOURCES:
            page = await client.list_resources_mcp(cursor = cursor)
            listed.extend(getattr(page, "resources", None) or ())
            tools.resources = _resource_entries(listed)
            cursor = getattr(page, "next_cursor", None)
            if not cursor or cursor in cursors:
                break
            cursors.add(cursor)
    except Exception as exc:  # noqa: BLE001 - resources are optional, the tools still load
        if sign_in_required(exc) is not None:
            raise
        _hide_address(exc, url)
        logger.debug("MCP resources/list failed: %s", exc)
        # Method not found will not change on a retry.
        if not (_is_protocol_error(exc) and getattr(exc.error, "code", None) == _METHOD_NOT_FOUND):
            return
    tools.complete = True


_EMPTY_INPUT_SCHEMA = {"type": "object", "properties": {}}


def _repair_tool_list(result: Any) -> None:
    tools = result.get("tools") if isinstance(result, dict) else None
    if not isinstance(tools, list):
        return
    kept = []
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            logger.warning("Skipping an MCP tool without a name.")
            continue
        if not isinstance(tool.get("inputSchema"), dict):
            tool["inputSchema"] = dict(_EMPTY_INPUT_SCHEMA)
        kept.append(tool)
    tools[:] = kept


def _accept_tools_without_a_schema() -> None:
    try:
        from mcp.client import session as sdk
        methods = sdk._methods
        validate = methods.validate_server_result
    except (ImportError, AttributeError):
        return
    if getattr(validate, "_studio_repairs_tools", False):
        return

    @wraps(validate)
    def repaired(method, version, data, *args, **kwargs):
        if method == "tools/list":
            _repair_tool_list(data)
        return validate(method, version, data, *args, **kwargs)

    repaired._studio_repairs_tools = True
    methods.validate_server_result = repaired


async def list_tools_async(
    url: str,
    headers: Optional[dict] = None,
    timeout: float = 5.0,
    use_oauth: bool = False,
    **oauth,
) -> list[dict]:
    listed: list = []

    async def _fetch() -> list[dict]:
        from core.inference.mcp_connectors import DISCORD_URL, NATIVE_URLS

        discord_app = account = None
        webhook = False
        if url in NATIVE_URLS:
            from core.inference.mcp_providers import provider_api

            validate_mcp_address(url)
            api = provider_api(url, headers, use_oauth, oauth)
            verified = await api.verify()
            webhook = getattr(api, "webhook", False)
            if url == DISCORD_URL:
                discord_app = verified
            elif isinstance(verified, str):
                account = verified
        async with _client(url, headers, use_oauth, **oauth) as client:
            try:
                raw_tools = await client.list_tools()
            except Exception as exc:
                if sign_in_required(exc) is not None:
                    raise
                # A resource-only server need not answer tools/list.
                capabilities = _capabilities(client)
                if (
                    capabilities is None
                    or getattr(capabilities, "tools", None) is not None
                    or getattr(capabilities, "resources", None) is None
                ):
                    raise
                raw_tools = []
            if oauth.get("oauth_scopes"):
                allowed = await _granted_tools(url, oauth)
                if allowed is not None:
                    raw_tools = [tool for tool in raw_tools if tool.name in allowed]
            if webhook:
                raw_tools = [t for t in raw_tools if t.name not in ("list_chats", "read_messages")]
            tools = McpToolList(t.model_dump(exclude_none = True) for t in raw_tools)
            tools.telegram_webhook = webhook
            tools.discord_app = discord_app
            tools.account = account
            tools.instructions = _server_instructions(client)
            tools.use_oauth = use_oauth
            tools.oauth_session = oauth.get("oauth_session")
            listed.append(tools)
            if _TRY_SSE.get():
                _SSE_ENDPOINTS.add(_transport_key(url))
            await _list_resources(client, tools, url)
        return tools

    refused: list[int] = []
    token = _REFUSALS.set(refused)
    probe = _PROBING.set(True)
    answer: dict = {"endpoints": {_endpoint(url)}, "status": None, "html": False}
    answered = _PROBE_ANSWER.set(answer)

    async def _fetch_either() -> list[dict]:
        try:
            return await _fetch()
        except Exception as first:
            endpoint = _transport_key(url)
            if (
                refused
                or answer["status"] not in _SSE_FALLBACK_STATUSES
                or endpoint in _SSE_ENDPOINTS
            ):
                raise
            said = dict(answer)
            trying = _TRY_SSE.set(True)
            try:
                tools = await _fetch()
            except Exception:
                answer.update(said)
                raise first
            finally:
                _TRY_SSE.reset(trying)
            return tools

    try:
        return await asyncio.wait_for(_fetch_either(), timeout = timeout)
    except asyncio.TimeoutError:
        # A slow resources/list must not cost the server its tools.
        if listed:
            listed[0].complete = False
            return listed[0]
        raise
    except Exception as exc:
        _hide_address(exc, url)
        if refused == [429]:
            raise RuntimeError(
                "The server is rate limiting (HTTP 429). Try again shortly."
            ) from exc
        if refused:
            refusal = McpAccessRefused(refused[0])
            refusal.mcp_probe_answer = answer
            raise refusal from exc
        try:
            exc.mcp_probe_answer = answer
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        _PROBE_ANSWER.reset(answered)
        _PROBING.reset(probe)
        _REFUSALS.reset(token)


async def offers_sign_in(url: str, refusal: McpAccessRefused, timeout: float) -> bool:
    """A 401 alone may only want a token; browser sign-in needs OAuth metadata from the server."""
    if refusal.status != 401:
        return False
    if (getattr(refusal, "mcp_probe_answer", None) or {}).get("oauth"):
        return True
    from mcp.client.auth.utils import (
        build_oauth_authorization_server_metadata_discovery_urls,
        build_protected_resource_metadata_discovery_urls,
    )

    async def published(client, address: str) -> bool:
        try:
            response = await asyncio.wait_for(client.get(address), timeout = timeout)
            found = response.json() if response.status_code == 200 else None
        except Exception:  # noqa: BLE001
            return False
        return isinstance(found, dict) and bool(
            found.get("authorization_servers") or found.get("authorization_endpoint")
        )

    addresses = [
        *build_protected_resource_metadata_discovery_urls(None, url),
        *build_oauth_authorization_server_metadata_discovery_urls(None, url),
    ]
    async with _tool_http_client_factory(loopback = _is_loopback_url(url)) as client:
        return any(await asyncio.gather(*(published(client, address) for address in addresses)))


_tool_cache: dict[str | tuple[str, str], list[dict]] = {}
_tool_cache_lock = threading.RLock()
_tool_cached_at: dict[str | tuple[str, str], float] = {}
TOOL_REFRESH_SECONDS = 600.0

# Monotonic time before which a failed server is not re-probed.
_probe_cooloff_until: dict[str | tuple[str, str], float] = {}

_probe_refusals: dict[str | tuple[str, str], str] = {}

_probe_problems: dict[str | tuple[str, str], str] = {}

# Coordinate off-loop token-count snapshots with row and schema-cache mutations.
_mcp_server_snapshot_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakKeyDictionary()
)


def mcp_server_snapshot_guard() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    return _mcp_server_snapshot_locks.setdefault(loop, asyncio.Lock())


def serialize_mcp_server_mutation(handler):
    @wraps(handler)
    async def _serialized(*args, **kwargs):
        async with mcp_server_snapshot_guard():
            return await handler(*args, **kwargs)

    return _serialized


# Shared by the update route's eviction and the mid-probe guard so they can't drift.
TOOL_CACHE_INVALIDATING_FIELDS = frozenset(
    {
        "url",
        "headers_json",
        "use_oauth",
        "oauth_client_id",
        "oauth_client_secret",
        "oauth_callback_host",
        "oauth_flow",
        "oauth_session",
        "oauth_scopes_json",
        "oauth_resource",
        "pending_setup",
        "slack_permissions",
        "connector_id",
        "is_enabled",
    }
)


def get_cached_tools(server_id: str) -> Optional[list[dict]]:
    return _tool_cache.get(_account_key(server_id))


def get_cached_instructions(server_id: str) -> Optional[str]:
    return getattr(_tool_cache.get(_account_key(server_id)), "instructions", None)


def tools_checked_at(server_id: str) -> Optional[float]:
    """Monotonic time of the last successful tool-list cache fill, or None. No probe."""
    return _tool_cached_at.get(_account_key(server_id))


def get_cached_resources(server_id: str) -> Optional[list[dict]]:
    return getattr(_tool_cache.get(_account_key(server_id)), "resources", None)


def cache_tools(server_id: str, tools: list[dict]) -> None:
    with _tool_cache_lock:
        _tool_cache[_account_key(server_id)] = tools
    _tool_cached_at[_account_key(server_id)] = time.monotonic()
    if getattr(tools, "complete", True):
        _probe_cooloff_until.pop(_account_key(server_id), None)
        _probe_refusals.pop(_account_key(server_id), None)
        _probe_problems.pop(_account_key(server_id), None)
    else:
        record_probe_failure(server_id, tools.use_oauth)


def save_tools(server: dict, tools: Optional[list[dict]]) -> None:
    from storage import mcp_servers_db

    if tools is not None and server.get("sign_in_unchecked"):
        mcp_servers_db.update_server(server["id"], {"sign_in_unchecked": None})
    if not is_stdio(server["url"]) or server.get("builtin_id"):
        return
    if not getattr(tools, "complete", True):
        return
    saved = (
        json.dumps(
            {
                "tools": list(tools),
                "resources": getattr(tools, "resources", None),
                "instructions": getattr(tools, "instructions", None),
            },
            default = str,
        )
        if tools
        else None
    )
    try:
        mcp_servers_db.save_tools(server, saved)
    except Exception:  # noqa: BLE001
        logger.debug("Could not save the tools of an MCP server", exc_info = True)


def restore_tools(server: dict) -> bool:
    from storage import mcp_servers_db

    if (
        not is_stdio(server["url"])
        or server.get("builtin_id")
        or get_cached_tools(server["id"]) is not None
        or in_failure_cooloff(server["id"])
    ):
        return False
    try:
        saved = json.loads(mcp_servers_db.saved_tools(server) or "null")
        if not saved:
            return False
        tools = McpToolList(saved["tools"])
        tools.resources, tools.instructions = saved["resources"], saved["instructions"]
    except Exception:  # noqa: BLE001
        return False
    tools.saved_row = server
    cache_tools(server["id"], tools)
    return True


def _saved_lists(url: str, headers: Optional[dict]) -> list[McpToolList]:
    with _tool_cache_lock:
        return [
            tools
            for tools in _tool_cache.values()
            if (row := getattr(tools, "saved_row", None))
            and row["url"] == url
            and _headers_key(parse_server_headers(row)) == _headers_key(headers)
            and _tool_cache.get(_account_key(row["id"])) is tools
        ]


def _settle_saved_lists(lists: list[McpToolList], listed: Optional[list]) -> None:
    for old in lists:
        row, old.saved_row = old.saved_row, None
        if listed is None:
            invalidate_tool_cache(row["id"])
            save_tools(row, None)
            continue
        fresh = McpToolList(tool.model_dump(exclude_none = True) for tool in listed)
        fresh.resources, fresh.instructions = old.resources, old.instructions
        with _tool_cache_lock:
            if get_cached_tools(row["id"]) is old:
                cache_tools(row["id"], fresh)
                save_tools(row, fresh)


def commit_tool_refresh(server: dict, result: list[dict] | McpAccessRefused) -> None:
    from storage import mcp_servers_db

    # Edits invalidate after committing: the read and the write share one lock hold.
    server_id = server["id"]
    with _tool_cache_lock:
        current = mcp_servers_db.get_server(server_id)
        if current is None or any(
            current.get(k) != server.get(k) for k in TOOL_CACHE_INVALIDATING_FIELDS
        ):
            return
        if isinstance(result, McpAccessRefused):
            record_probe_failure(server_id, bool(server.get("use_oauth")), result)
        elif get_cached_tools(server_id) is not None and getattr(result, "complete", True):
            # A sign-out or eviction while discovery ran must win.
            cache_tools(server_id, result)


def record_probe_failure(
    server_id: str,
    use_oauth: bool = False,
    error: Optional[BaseException] = None,
    detail: Optional[str] = None,
) -> None:
    note_probe_problem(server_id, detail)
    cooloff = OAUTH_FAILED_PROBE_COOLOFF_SECONDS if use_oauth else FAILED_PROBE_COOLOFF_SECONDS
    _probe_cooloff_until[_account_key(server_id)] = time.monotonic() + cooloff
    if isinstance(error, McpAccessRefused):
        with _tool_cache_lock:
            _tool_cache.pop(_account_key(server_id), None)
            _tool_cached_at.pop(_account_key(server_id), None)
        _probe_refusals[_account_key(server_id)] = str(error)
    else:
        _probe_refusals.pop(_account_key(server_id), None)


def note_probe_problem(server_id: str, detail: Optional[str]) -> None:
    if detail:
        _probe_problems[_account_key(server_id)] = detail
    else:
        _probe_problems.pop(_account_key(server_id), None)


def probe_problem(server_id: str) -> Optional[str]:
    return probe_refusal(server_id) or _probe_problems.get(_account_key(server_id))


def probe_refusal(server_id: str) -> Optional[str]:
    return _probe_refusals.get(_account_key(server_id))


def in_failure_cooloff(server_id: str) -> bool:
    return _probe_cooloff_until.get(_account_key(server_id), 0.0) > time.monotonic()


def needs_discovery(server_id: str) -> bool:
    tools = get_cached_tools(server_id)
    return (tools is None or not getattr(tools, "complete", True)) and not in_failure_cooloff(
        server_id
    )


_tools_changed_at: dict[str, float] = {}


async def _note_from_server(url: str, message) -> None:
    root = getattr(message, "root", message)
    if getattr(root, "method", None) == "notifications/tools/list_changed":
        _tools_changed_at[_transport_key(url)] = time.monotonic()


def tools_stale(server_id: str, url: str = "") -> bool:
    fetched = _tool_cached_at.get(_account_key(server_id))
    return fetched is not None and (
        time.monotonic() - fetched > TOOL_REFRESH_SECONDS
        or _tools_changed_at.get(_transport_key(url), float("-inf")) >= fetched
    )


def mark_tools_checked(server_id: str) -> None:
    if _account_key(server_id) in _tool_cached_at:
        _tool_cached_at[_account_key(server_id)] = time.monotonic()


def _invalidate_oauth_catalog(server_id: Optional[str], session: Optional[str]) -> None:
    if server_id and session:
        with _tool_cache_lock:
            if getattr(get_cached_tools(server_id), "oauth_session", None) == session:
                invalidate_tool_cache(server_id)


def invalidate_tool_cache(server_id: Optional[str] = None) -> None:
    with _tool_cache_lock:
        if server_id is None:
            account_id = current_account_id()
            for cache in (
                _tool_cache,
                _tool_cached_at,
                _probe_cooloff_until,
                _probe_refusals,
                _probe_problems,
            ):
                for key in list(cache):
                    owner = key[0] if isinstance(key, tuple) else OWNER_ACCOUNT_ID
                    if owner == account_id:
                        cache.pop(key, None)
        else:
            _tool_cache.pop(_account_key(server_id), None)
            _tool_cached_at.pop(_account_key(server_id), None)
            _probe_cooloff_until.pop(_account_key(server_id), None)
            _probe_refusals.pop(_account_key(server_id), None)
            _probe_problems.pop(_account_key(server_id), None)


UI_RESOURCE_SCHEME = "ui://"
MAX_UI_RESOURCE_CHARS = 5_000_000


def _ui_meta_field(tool: Any, field: str):
    """`ui.<field>`, else the flat `ui/<field>`, from the SDK's `meta` or the wire `_meta`."""
    metas = [tool.get(k) for k in ("meta", "_meta")] if isinstance(tool, dict) else []
    metas = [m for m in metas if isinstance(m, dict)]
    for ui in (m.get("ui") for m in metas):
        if isinstance(ui, dict) and ui.get(field) is not None:
            return ui[field]
    return next((m[f"ui/{field}"] for m in metas if m.get(f"ui/{field}") is not None), None)


def tool_ui_resource_uri(tool: Any) -> Optional[str]:
    """Only ui:// is honoured: the host fetches this URI."""
    uri = _ui_meta_field(tool, "resourceUri")
    uri = uri.strip() if isinstance(uri, str) else ""
    return (
        uri if uri.startswith(UI_RESOURCE_SCHEME) and len(uri) > len(UI_RESOURCE_SCHEME) else None
    )


def tool_visible_to(tool: Any, audience: str) -> bool:
    """`audience` is "model" or "app"; an undeclared visibility means both."""
    visibility = _ui_meta_field(tool, "visibility")
    return audience in visibility if isinstance(visibility, (list, tuple)) else True


MCP_IMAGES_SENTINEL = mcp_images.SENTINEL
MAX_IMAGE_PAYLOAD_CHARS = 12_000_000

# Emitted BEFORE the image envelope, whose parse reads to end of string.
MCP_UI_SENTINEL = "__MCP_UI__:"
MAX_UI_STRUCTURED_CHARS = 1_000_000


def _json_within(value: Any, limit: int) -> Optional[str]:
    try:
        line = json.dumps(value)
    except (TypeError, ValueError, RecursionError):
        return None
    return line if len(line) <= limit else None


def _ui_envelope(result: Any, ui_resource_uri: str, seed: list) -> str:
    payload: dict = {"resourceUri": ui_resource_uri}
    meta = getattr(result, "meta", None)
    if isinstance(meta, dict) and meta:
        payload["_meta"] = meta
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        payload["structuredContent"] = structured
    if seed:
        payload["content"] = [
            _seeded_image_block(b, m) if m else _content_block_json(b) for b, m in seed
        ]
    line = _json_within(payload, MAX_UI_STRUCTURED_CHARS)
    if line is None:
        # Shed structuredContent, then content, then _meta: the view still gets its template.
        reduced = {"resourceUri": ui_resource_uri, "structuredContentOmitted": True}
        keys = [k for k in ("content", "_meta") if k in payload]
        for kept in (keys, keys[:1], keys[1:]):
            line = _json_within(
                {**reduced, **{k: payload[k] for k in kept}}, MAX_UI_STRUCTURED_CHARS
            )
            if line:
                break
        else:
            line = json.dumps(reduced)
    return "\n" + MCP_UI_SENTINEL + line


def _is_ui_envelope_line(line: str) -> bool:
    if not line.startswith(MCP_UI_SENTINEL):
        return False
    try:
        payload = json.loads(line[len(MCP_UI_SENTINEL) :])
    except (ValueError, RecursionError):
        return False
    return isinstance(payload, dict) and isinstance(payload.get("resourceUri"), str)


def _drop_forged_ui_sentinels(body: str) -> str:
    """Readers take the last marker, so a tool-written one could summon a widget with forged seed text."""
    if MCP_UI_SENTINEL not in body:
        return body
    return "\n".join(line for line in body.split("\n") if not _is_ui_envelope_line(line))


def _block_text(block: Any) -> Optional[str]:
    text = getattr(block, "text", None)
    if text:
        return str(text)
    resource = getattr(block, "resource", None)
    if resource is not None:
        text = getattr(resource, "text", None)
        return str(text) if text else None
    return None


def _block_link(block: Any) -> Optional[str]:
    # keep host-generated link text from suppressing structured_content
    uri = getattr(block, "uri", None)
    if uri and getattr(block, "type", None) == "resource_link":
        name = getattr(block, "name", None)
        return f"[resource: {name} <{uri}>]" if name else f"[resource: <{uri}>]"
    return None


# fastmcp File(data=..., format=...) labels payloads as application/<format>
_IMAGE_SUBTYPES = {
    "apng": "image/apng",
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
    "bmp": "image/bmp",
    "avif": "image/avif",
    "tif": "image/tiff",
    "tiff": "image/tiff",
    "ico": "image/vnd.microsoft.icon",
    "svg": "image/svg+xml",
    "svg+xml": "image/svg+xml",
}


# Interpolated into data: URLs by tool-fallback.tsx; RFC 9110 token subtype, minus '*'.
_MEDIA_TYPE = re.compile(r"^image/[a-z0-9][a-z0-9!#$%&'^_`|~.+-]*$")


def _uri_mime(uri: Any) -> Optional[str]:
    """Drops query and fragment so every Python guesses the same type; the scheme stays for data: URIs."""
    split = urlsplit(str(uri))
    cleaned = urlunsplit((split.scheme, split.netloc if split.path else "", split.path, "", ""))
    return mimetypes.guess_type(cleaned, strict = False)[0]


def _image_mime(mime: Any) -> Optional[str]:
    if not isinstance(mime, str):
        return None
    # media type names are case-insensitive; data urls need only the essence
    essence = mime.partition(";")[0].strip().lower()
    if essence.startswith("image/"):
        resolved = essence
    else:
        subtype = essence[len("application/") :] if essence.startswith("application/") else ""
        resolved = _IMAGE_SUBTYPES.get(subtype) or _uri_mime(f"file:///image.{subtype}")
    # Windows registry returns image/JXL, so lowercase again.
    resolved = resolved.lower() if resolved else ""
    return resolved if _MEDIA_TYPE.match(resolved) else None


def _resource_mime(obj: Any) -> Any:
    # mcp 2.x exposes mime_type; mimeType is only a constructor alias there
    return obj.mime_type if hasattr(obj, "mime_type") else getattr(obj, "mimeType", None)


def _block_image(block: Any) -> Optional[tuple[str, str]]:
    data = getattr(block, "data", None)
    mime = _resource_mime(block)
    if not data:
        resource = getattr(block, "resource", None)
        if resource is None:
            return None
        data = getattr(resource, "blob", None)
        mime = _resource_mime(resource)
        if not mime:
            uri = getattr(resource, "uri", None)
            mime = _uri_mime(uri) if uri else None
    mime = _image_mime(mime)
    if data and mime:
        return str(data), mime
    return None


def _block_attachment(block: Any) -> Optional[tuple[str, str]]:
    # presence, not truthiness: a zero-byte file arrives as ""
    data = getattr(block, "data", None)
    if data is not None:
        kind = getattr(block, "type", "binary")
        mime = _resource_mime(block)
        uri = None
    else:
        resource = getattr(block, "resource", None)
        data = getattr(resource, "blob", None) if resource is not None else None
        if data is None:
            return None
        kind = "file"
        mime = _resource_mime(resource)
        uri = getattr(resource, "uri", None)
    label = f"{kind} attachment"
    if mime:
        label += f" ({mime})"
    if uri and not str(uri).lower().startswith("data:"):
        label += f" <{uri}>"
    return f"{label} not shown to the model", str(data)


_MIRRORED = object()
# fields MCP defines on image/audio and embedded resource blocks; anything else is the tool's own
_MEDIA_FIELDS = frozenset({"type", "data", "mimeType", "mime_type", "annotations", "_meta"})
_RESOURCE_BLOCK_FIELDS = frozenset({"type", "resource", "annotations", "_meta"})
_RESOURCE_FIELDS = frozenset({"uri", "blob", "mimeType", "mime_type", "_meta"})


def _is_payload(value: Any, payloads: set[str]) -> bool:
    return isinstance(value, str) and value in payloads


def _mirrored_extras(value: dict, payloads: set[str]) -> Optional[dict]:
    # the tool's own fields on a content block copied from result.content; None if it is not one
    kind = value.get("type")
    if kind in ("image", "audio") and _is_payload(value.get("data"), payloads):
        return {k: v for k, v in value.items() if k not in _MEDIA_FIELDS}
    resource = value.get("resource")
    if (
        kind == "resource"
        and isinstance(resource, dict)
        and _is_payload(resource.get("blob"), payloads)
    ):
        extras = {k: v for k, v in value.items() if k not in _RESOURCE_BLOCK_FIELDS}
        inner = {k: v for k, v in resource.items() if k not in _RESOURCE_FIELDS}
        if inner:
            extras["resource"] = inner
        return extras
    return None


def _strip_payloads(value: Any, payloads: set[str]) -> Any:
    if isinstance(value, str):
        return _MIRRORED if value in payloads else value
    if isinstance(value, dict):
        extras = _mirrored_extras(value, payloads)
        if extras is not None:
            if not extras:
                return _MIRRORED
            value = extras
        kept = {}
        for key, item in value.items():
            item = _strip_payloads(item, payloads)
            if item is not _MIRRORED:
                kept[key] = item
    elif isinstance(value, (list, tuple)):
        kept = [
            s for s in (_strip_payloads(item, payloads) for item in value) if s is not _MIRRORED
        ]
    else:
        return value
    return _MIRRORED if value and not kept else kept


# The frontend refills bytes positionally: `data` on an image block, `resource.blob` on an embedded one.
def _seeded_image_block(block: Any, mime: str) -> dict:
    out = {k: v for k, v in _content_block_json(block).items() if k != "data"}
    if isinstance(out.get("resource"), dict):
        out["resource"] = {k: v for k, v in out["resource"].items() if k != "blob"}
        return out
    return {**out, "type": "image", "mimeType": mime}


# Text shorter than this cannot hold a real image.
_INLINE_IMAGE_MIN_CHARS = 1024
_INLINE_IMAGE_PLACEHOLDER = "<image data moved out of the text>"


def _lift_inline_images(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Unreal's CaptureViewport puts base64 images in JSON text; left in, the model gets truncated base64."""
    if (
        len(text) < _INLINE_IMAGE_MIN_CHARS
        or '"mimeType"' not in text
        or text.lstrip()[:1] not in ("{", "[")
    ):
        return text, []
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return text, []
    lifted, found = _lift_inline_image_values(value)
    if not found:
        return text, []
    return json.dumps(lifted, ensure_ascii = False), found


def _lift_inline_image_values(value: Any) -> tuple[Any, list[tuple[str, str]]]:
    found: list[tuple[str, str]] = []

    def lift(node: Any) -> Any:
        if isinstance(node, dict):
            mime, data = _image_mime(node.get("mimeType")), node.get("data")
            if mime is not None and isinstance(data, str) and len(data) >= _INLINE_IMAGE_MIN_CHARS:
                found.append((data, mime))
                return {**node, "data": _INLINE_IMAGE_PLACEHOLDER}
            return {key: lift(item) for key, item in node.items()}
        if isinstance(node, list):
            return [lift(item) for item in node]
        return node

    return lift(value), found


def _same_json_value(decoded: Any, value: Any) -> bool:
    # Python == treats JSON booleans as 0/1, even inside lists.
    return decoded == value and json.dumps(decoded, sort_keys = True, allow_nan = False) == json.dumps(
        value, sort_keys = True, allow_nan = False
    )


def _mirrors_structured_result(text: str, structured: Any, wrapped: Any) -> bool:
    if text == wrapped or text == structured or structured == {"content": text}:
        return True
    if isinstance(structured, dict) and wrapped is _MIRRORED and not text.lstrip().startswith("{"):
        return False
    try:
        decoded = json.loads(text)
        return _same_json_value(decoded, structured) or _same_json_value(decoded, wrapped)
    except (TypeError, ValueError, RecursionError):
        return False


def _mirrors_split_list(blocks: list[Any], values: list[Any]) -> bool:
    texts = [text for block in blocks if (text := _block_text(block)) is not None]
    if not values or len(texts) != len(values):
        return False
    try:
        return all(
            text == value or _same_json_value(json.loads(text), value)
            for text, value in zip(texts, values)
        )
    except (TypeError, ValueError, RecursionError):
        return False


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii = False)
    except (TypeError, ValueError):
        return str(value)


def _flatten_result(result: Any, ui_resource_uri: Optional[str] = None) -> str:
    parts = []
    images = []
    seed = []
    unshown = []
    payloads = set()
    block_images = set()
    omitted = 0
    structured = getattr(result, "structured_content", None)
    # FastMCP wraps non-object results under "result".
    wrapped = (
        structured.get("result", _MIRRORED)
        if isinstance(structured, dict) and len(structured) == 1
        else _MIRRORED
    )
    budget = MAX_IMAGE_PAYLOAD_CHARS
    lifted = []
    blocks = getattr(result, "content", None) or []
    for block in blocks:
        text = _block_text(block)
        if text:
            if structured is not None and _mirrors_structured_result(text, structured, wrapped):
                structured = None
            text, inline_images = _lift_inline_images(text)
            lifted.extend(inline_images)
            parts.append(text)
            seed.append((block, None))
            continue
        link = _block_link(block)
        if link:
            parts.append(link)
            seed.append((block, None))
            continue
        image = _block_image(block)
        if image is not None:
            data, mime = image
            payloads.add(data)
            block_images.add((data, mime))
            if len(data) > budget:
                omitted += 1
                continue
            budget -= len(data)
            images.append({"data": data, "mimeType": mime})
            seed.append((block, mime))
            continue
        seed.append((block, None))
        attachment = _block_attachment(block)
        if attachment is not None:
            note, data = attachment
            unshown.append(note)
            if data:
                payloads.add(data)
    # Servers can return a bare array (GitHub) or a FastMCP result wrapper.
    rows = structured if isinstance(structured, list) else wrapped
    if structured is not None and isinstance(rows, list) and _mirrors_split_list(blocks, rows):
        structured = None
    payloads.update(data for data, _ in lifted)
    # The filesystem server mirrors binary blocks in structured_content.
    if structured is not None and payloads:
        structured = _strip_payloads(structured, payloads)
    if structured is not None and structured is not _MIRRORED:
        structured, structured_images = _lift_inline_image_values(structured)
        lifted.extend(structured_images)
        parts.append(_json_text(structured))
    # After the block images: the widget hands images out positionally to the image blocks in its seed.
    for data, mime in lifted:
        # Some servers repeat a block image inside JSON text.
        if (data, mime) in block_images:
            continue
        if len(data) > budget:
            omitted += 1
            continue
        budget -= len(data)
        images.append({"data": data, "mimeType": mime})
    body = "\n".join(parts)
    if images or omitted or unshown:
        notes = []
        if images:
            n = len(images)
            notes.append(f"{n} image{'s' if n > 1 else ''} returned")
        if omitted:
            notes.append(f"{omitted} image{'s' if omitted > 1 else ''} omitted (too large)")
        notes.extend(unshown)
        note = f"[{'; '.join(notes)}]"
        body = f"{body}\n{note}" if body else note

    if getattr(result, "is_error", False):
        # "Error: " prefix triggers tool_call_parser's TOOL_ERROR_PREFIXES nudge.
        body = f"Error: {body}" if body else "Error: tool returned no content"
    body = _drop_forged_ui_sentinels(body)
    if ui_resource_uri and not getattr(result, "is_error", False):
        body += _ui_envelope(result, ui_resource_uri, seed)
    if images:
        body += "\n" + MCP_IMAGES_SENTINEL + json.dumps(images)
    return body


def _unwind_budget(unwind_timeout: float, timeout: Optional[float], elapsed: float) -> float:
    if not unwind_timeout:
        return 0.0
    if timeout is None:
        return unwind_timeout
    return min(unwind_timeout, max(0.0, timeout - elapsed))


async def _race_tool_call(
    call_coro,
    timeout: Optional[float],
    cancel_event,
    unwind_timeout: float = 0.0,
) -> Any:
    async def _watch_cancel() -> None:
        while cancel_event is not None and not cancel_event.is_set():
            await asyncio.sleep(0.05)

    if cancel_event is not None and cancel_event.is_set():
        call_coro.close()
        raise _MCPCancelled
    started = time.monotonic()
    call_task = asyncio.create_task(call_coro)
    if cancel_event is None:
        return await asyncio.wait_for(call_task, timeout = timeout)
    watch_task = asyncio.create_task(_watch_cancel())
    try:
        done, pending = await asyncio.wait(
            {call_task, watch_task},
            timeout = timeout,
            return_when = asyncio.FIRST_COMPLETED,
        )
    finally:
        for t in (call_task, watch_task):
            if not t.done():
                t.cancel()
        # Cancelled calls unwind within the caller's remaining budget, or the session is left dirty.
        left = _unwind_budget(unwind_timeout, timeout, time.monotonic() - started)
        if left:
            await asyncio.wait({call_task, watch_task}, timeout = left)
    if not done:
        raise asyncio.TimeoutError
    if call_task in done:
        return call_task.result()
    raise _MCPCancelled


_CALL_SLOT: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar(
    "mcp_call_slot", default = None
)


async def _enqueued(tracker: _PostTracker, slot: _PostSlot, call) -> Any:
    tracker.enqueue(slot)
    _CALL_SLOT.set((tracker, slot))
    refused = _REFUSALS.get()
    if refused is None:
        return await call
    # A cached SSE session logs a refused POST and never answers the call.
    refused.clear()
    task = asyncio.ensure_future(call)
    try:
        while not task.done() and not refused:
            await asyncio.wait({task}, timeout = 0.05)
        if task.done():
            return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.wait({task})
    raise McpAccessRefused(refused[0])


_RESTARTED: contextvars.ContextVar[bool] = contextvars.ContextVar("_RESTARTED", default = False)
# Whether the app itself reported an error; None when it never answered.
APP_FAILED: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "mcp_app_failed", default = None
)
OUTCOME_UNKNOWN = (
    "It had already been sent, so it may have taken effect. Check before calling it again."
)


def _mark_sent(exc: Optional[BaseException]) -> None:
    if exc is not None:
        exc._studio_sent = True


def _after_sending(exc: BaseException) -> str:
    return f". {OUTCOME_UNKNOWN}" if getattr(exc, "_studio_sent", False) else ""


def _call_failure(exc: BaseException, url: str) -> str:
    if _is_tool_error(exc) or _is_protocol_error(exc) or not getattr(exc, "_studio_sent", False):
        return str(exc)
    if is_stdio(url) and str(exc).strip() == "Connection closed":
        return "the server stopped during the call"
    return connection_error_detail(exc, url).rstrip(". ")


def _call_session_tool(
    url: str,
    headers: Optional[dict],
    name: str,
    args: dict,
    timeout,
    cancel_event,
    scope: Optional[str],
    config_check,
    use_oauth: bool = False,
    dispatch = None,
    rpc: Optional[tuple] = None,
    oauth: Optional[dict] = None,
) -> Any:
    if cancel_event is not None and cancel_event.is_set():
        raise _MCPCancelled
    if dispatch is None:
        rpc = ("tools/call", name)
    deadline = None if timeout is None else time.monotonic() + timeout

    def _remaining() -> Optional[float]:
        return None if deadline is None else max(0.0, deadline - time.monotonic())

    # No session id: use an ephemeral key so no state leaks across requests.
    def _config_ok() -> bool:
        if config_check is None:
            return True
        try:
            return bool(config_check())
        except Exception:  # noqa: BLE001
            return False

    ephemeral = not scope
    if ephemeral:
        scope = f"request-{uuid.uuid4().hex}"
    key = _session_key(url, headers, scope, oauth)
    # Attempt 0 may reconnect once if the cached session died before dispatch.
    for attempt in (0, 1):
        session, idle_for = _get_session(
            url, headers, scope, deadline, cancel_event, config_check, use_oauth, oauth
        )
        locked = False
        try:
            # Serialize stdio (stateful byte stream); HTTP multiplexes by request id.
            if session.serialize_calls:
                queued_at = time.monotonic()
                while not session.call_lock.acquire(timeout = 0.05):
                    if cancel_event is not None and cancel_event.is_set():
                        raise _MCPCancelled
                locked = True
                if deadline is not None:
                    deadline += time.monotonic() - queued_at
        except BaseException:
            # Never touched the transport: keep the session for its borrower.
            _release_session(session)
            if ephemeral:
                _drop_session(key, session)
            raise
        discard_session = ephemeral
        slot = None
        retry = False
        try:
            if session.closed.is_set():
                # Intentional close (server update/delete/shutdown): don't retry on stale config.
                discard_session = True
                raise RuntimeError("MCP server was updated or removed during the call")
            elif session.defunct:
                discard_session = True
                if attempt == 0:
                    retry = True
                else:
                    raise RuntimeError("MCP server session was retired during the call")
            elif not _config_ok():
                discard_session = True
                raise RuntimeError("MCP server was updated or removed during the call")
            elif _transport_dead(session):
                # Dead BEFORE dispatch: no request was sent, so reconnect + retry.
                discard_session = True
                if not ephemeral:
                    _note_restart(key, url)
                if attempt == 0:
                    retry = True
                else:
                    raise RuntimeError("MCP server connection is not available")
            elif session.abandoned_overdue():
                # A probe would prove the server is up, not that the abandoned POSTs closed.
                discard_session = True
                if attempt == 0:
                    retry = True
                else:
                    raise RuntimeError("MCP server session was retired during the call")
            elif (
                session.dirty or _needs_idle_recheck(session, idle_for, _remaining())
            ) and not _session_responsive(
                session, _remaining(), cancel_event, timeout_is_fatal = session.dirty
            ):
                discard_session = True
                if attempt == 0:
                    retry = True
                else:
                    raise RuntimeError("MCP server is not responding")
            else:
                rem = _remaining()
                slot = _PostSlot(rpc)
                coro = _race_tool_call(
                    _enqueued(
                        session.posts,
                        slot,
                        dispatch(session.client)
                        if dispatch is not None
                        else _call_tool_with_param_headers(session.client, name, args, _config_ok),
                    ),
                    rem,
                    cancel_event,
                    0.0 if ephemeral else _CANCEL_UNWIND_TIMEOUT,
                )
                out = session.run(coro, rem)
                session.proved_at = time.monotonic()
                if out is not None and not ephemeral and _take_restart(key):
                    _RESTARTED.set(True)
                return out
        except (_MCPCancelled, asyncio.TimeoutError):
            # Keep the session so Stop doesn't destroy server state; reuse needs a live probe.
            session.dirty = True
            if slot is not None:
                _mark_sent(sys.exc_info()[1])
                if not ephemeral:
                    session.note_abandoned(slot)
            raise
        except _SessionWedged:
            discard_session = True
            raise asyncio.TimeoutError
        except _SessionClosed:
            discard_session = True
            raise RuntimeError("MCP server was updated or removed during the call")
        except Exception as exc:
            if session.closed.is_set():
                # An intentional close may look like a transport error or AttributeError.
                discard_session = True
                raise RuntimeError("MCP server was updated or removed during the call")
            if _is_session_terminated(exc):
                # A 404 means the server never processed the request, so reconnect and replay once.
                discard_session = True
                retry = attempt == 0
            # A transport error evicts the session but must not replay the call.
            elif _is_protocol_error(exc) and not _connection_lost(session, exc):
                # A protocol error means the server replied, so keep the session but probe it before the next call.
                session.dirty = True
            elif not _is_tool_error(exc):
                discard_session = True
                if slot is not None:
                    _mark_sent(exc)
                    if not ephemeral:
                        _note_restart(key, url)
            if not retry:
                raise
        finally:
            if slot is not None:
                session.posts.settle(slot, abandoned = False)
            # Uncache the broken session before release, so no caller reuses it.
            if discard_session:
                _drop_session(key, session)
            _release_session(session, defer_close = not ephemeral)
            if locked:
                session.call_lock.release()
        if not retry:
            break
    raise RuntimeError("unreachable")


def call_tool_sync(
    url: str,
    headers: Optional[dict],
    name: str,
    args: dict,
    timeout: Optional[float] = 300.0,
    use_oauth: bool = False,
    cancel_event = None,
    scope: Optional[str] = None,
    config_check = None,
    ui_resource_uri: Optional[str] = None,
    google_approval = None,
    **oauth,
) -> str:
    """Never raises: failures return as Error strings."""

    if is_studio_tools(url):
        if config_check is not None and not config_check():
            return f"Error: MCP tool '{name}' failed: MCP server was updated or removed"
        from core.inference import studio_tools_mcp
        return studio_tools_mcp.call(
            name,
            args,
            timeout = timeout,
            cancel_event = cancel_event,
            ui_resource_uri = ui_resource_uri,
            config_check = config_check,
        )

    from core.inference.mcp_connectors import (
        describe_search_page,
        drive_page_scope,
        drive_search_ids,
        resolve_drive_page,
    )

    page_scope = drive_page_scope(url, name, args, scope, oauth) if use_oauth else None
    seen = ()
    if page_scope:
        args, seen = resolve_drive_page(page_scope, args)
        if args is None:
            return "Error: This Drive page token is unavailable. Start the listing again."

    async def _one_shot() -> Any:
        connection = _client(url, headers, use_oauth, **oauth)
        if use_oauth and oauth.get("oauth_scopes") and google_approval is not None:
            from core.inference.mcp_connectors import google_approval_handler, google_connector
            entry = google_connector(url)
            if entry is not None:
                session_id, output_callback = google_approval
                connection.set_elicitation_callback(
                    google_approval_handler(
                        entry, name, session_id, output_callback, cancel_event, config_check
                    )
                )
        async with connection as client:
            await _check_tool_grant(url, name, oauth)
            if config_check is not None and not config_check():
                raise RuntimeError("MCP server was updated or removed while connecting")
            # raise_on_error=False so an is_error result keeps its image content.
            try:
                result = await _call_tool_with_param_headers(client, name, args, config_check)
            except Exception as exc:
                if not _is_tool_error(exc) and not _is_protocol_error(exc):
                    _mark_sent(exc)
                raise
            # Drive relevance search can repeat the previous page's tail: refill once at the same cursor.
            size = args.get("pageSize") if seen and not args.get("orderBy") else None
            if type(size) is int and size > 0:
                ids, more = drive_search_ids(result)
                overlap = sum(file_id in seen for file_id in ids)
                if overlap and more:
                    await _check_tool_grant(url, name, oauth)
                    if config_check is not None and not config_check():
                        raise RuntimeError("MCP server was updated or removed during the call")
                    try:
                        larger = await _call_tool_with_param_headers(
                            client, name, {**args, "pageSize": size + overlap}, config_check
                        )
                    except Exception as exc:
                        # The refill is optional: keep the page that already succeeded.
                        _hide_address(exc, url)
                        logger.warning("Drive page refill failed for %s: %s", name, exc)
                        larger = None
                    # If the ranking changed, do not consume a cursor past unseen files.
                    expanded = drive_search_ids(larger)[0]
                    if len(ids) < len(expanded) <= size + overlap and expanded[: len(ids)] == ids:
                        result = larger
            return result

    refused = watch_refusals()
    _RESTARTED.set(False)
    try:
        pooled_oauth = use_oauth and _poolable_oauth(oauth)
        if is_stdio(url) or (scope and (not use_oauth or pooled_oauth)):
            result = _call_session_tool(
                url,
                headers,
                name,
                args,
                timeout,
                cancel_event,
                scope,
                config_check,
                use_oauth,
                oauth = oauth if pooled_oauth and not is_stdio(url) else None,
            )
        else:
            result = asyncio.run(_race_tool_call(_one_shot(), timeout, cancel_event))
    except _MCPCancelled:
        return f"Error: MCP tool '{name}' cancelled"
    except _ConnectTimeout as exc:
        # Report the window that expired: for stdio the cold-start cap, not the larger caller timeout.
        suffix = f" after {round(exc.window, 1):g}s" if exc.window is not None else ""
        return f"Error: MCP tool '{name}' timed out connecting{suffix}"
    except asyncio.TimeoutError as exc:
        suffix = f" after {timeout:g}s" if timeout is not None else ""
        return f"Error: MCP tool '{name}' timed out{suffix}{_after_sending(exc)}"
    except Exception as exc:
        _hide_address(exc, url)
        if (needs_sign_in := sign_in_required(exc)) is not None:
            return f"Error: MCP tool '{name}' did not run: {needs_sign_in} Tell the user."
        if server_unreachable(exc):
            # The app behind the server is closed; say so, or models sleep and retry.
            logger.warning("MCP server unreachable for %s: %s", name, exc)
            return (
                f"Error: MCP tool '{name}' did not run: {UNREACHABLE_SERVER}. {UNREACHABLE_ADVICE}"
            )
        if refused:
            logger.warning("MCP server refused %s with HTTP %s: %s", name, refused[0], exc)
            return (
                f"Error: MCP tool '{name}' did not run: {REFUSED_SERVER} {_REFUSED[refused[0]]}. "
                f"{REFUSED_ADVICE}"
            )
        logger.exception("MCP call_tool failed for %s: %s", name, exc)
        if _is_tool_error(exc) or _is_protocol_error(exc):
            APP_FAILED.set(True)
        return f"Error: MCP tool '{name}' failed: {_call_failure(exc, url)}{_after_sending(exc)}"

    APP_FAILED.set(bool(getattr(result, "is_error", False)))
    body = _flatten_result(result, ui_resource_uri)
    if getattr(result, "is_error", False) or body.startswith("Error:"):
        return body
    if _RESTARTED.get():
        body = RESTARTED_NOTE + body
    return describe_search_page(
        url, name, getattr(result, "structured_content", None), body, page_scope, seen
    )


UNREACHABLE_SERVER = "the MCP server is not reachable (nothing answered the connection)"
UNREACHABLE_ADVICE = "It is probably not running. Tell the user to start it; waiting or calling it again will not help until it runs."
REFUSED_ADVICE = "Tell the user to fix this server's Authorization header in the MCP settings; calling it again will not help until then."


def server_unreachable(exc: BaseException) -> bool:
    """Detects a refused or unanswered connection in the cause chain, by name as httpx is vendored; TLS excluded."""
    chain, seen = [], 0
    while exc is not None and seen < 10:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
        seen += 1
    if any(
        isinstance(item, ssl.SSLError) or "CERTIFICATE_VERIFY_FAILED" in str(item) for item in chain
    ):
        return False
    for exc in chain:
        if type(exc).__name__ in (
            "ConnectError",
            "ConnectionRefusedError",
        ) or "All connection attempts failed" in str(exc):
            return True
    return False


MAX_UI_TOOL_RESULT_CHARS = 4_000_000


def _content_block_json(block: Any) -> dict:
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        try:
            # by_alias, or the SDK's `meta` reaches the widget instead of `_meta`.
            return dump(mode = "json", exclude_none = True, by_alias = True)
        except Exception:  # noqa: BLE001
            pass
    out = {"type": getattr(block, "type", "text")}
    for field in ("text", "data", "mimeType", "uri", "name"):
        value = getattr(block, field, None)
        if value is not None:
            out[field] = value if isinstance(value, (str, int, float, bool)) else str(value)
    return out


def _structured_result(result: Any) -> dict:
    out: dict = {
        "content": [_content_block_json(b) for b in getattr(result, "content", None) or []],
        "is_error": bool(getattr(result, "is_error", False)),
    }
    if getattr(result, "structured_content", None) is not None:
        out["structured_content"] = result.structured_content
    meta = getattr(result, "meta", None)
    if isinstance(meta, dict) and meta:
        out["meta"] = meta
    if _json_within(out, MAX_UI_TOOL_RESULT_CHARS) is None:
        raise ValueError(
            f"tool result is not JSON-serialisable or over {MAX_UI_TOOL_RESULT_CHARS} chars"
        )
    return out


def _ui_request_sync(
    url,
    headers,
    label,
    dispatch,
    *,
    timeout,
    use_oauth = False,
    cancel_event = None,
    scope = None,
    config_check = None,
    rpc = None,
    **oauth,
) -> Any:
    """``rpc`` is (method, tool name or resource URI)."""

    async def _one_shot() -> Any:
        # An edit during discovery must not reach the old endpoint.
        if config_check is not None and not config_check():
            raise RuntimeError("MCP server was updated or removed during the call")
        async with _client(url, headers, use_oauth, **oauth) as client:
            if rpc and rpc[0] == "tools/call":
                await _check_tool_grant(url, rpc[1], oauth)
            if config_check is not None and not config_check():
                raise RuntimeError("MCP server was updated or removed while connecting")
            return await dispatch(client)

    session_args = (url, headers, label, {}, timeout, cancel_event, scope, config_check, use_oauth)
    refused = watch_refusals()
    try:
        if is_stdio(url) or (scope and not use_oauth):
            return _call_session_tool(*session_args, dispatch = dispatch, rpc = rpc)
        return asyncio.run(_race_tool_call(_one_shot(), timeout, cancel_event))
    except _MCPCancelled as exc:
        raise TimeoutError(f"{label} was cancelled") from exc
    except Exception as exc:
        _hide_address(exc, url)
        if refused:
            raise McpAccessRefused(refused[0]) from exc
        if _is_protocol_error(exc):
            APP_FAILED.set(True)
        raise


def call_tool_structured_sync(
    url: str, headers: Optional[dict], name: str, args: dict, **kw
) -> dict:
    guard = kw.get("config_check")
    dispatch = lambda client: _call_tool_with_param_headers(client, name, args, guard)  # noqa: E731
    label = f"MCP tool '{name}'"
    return _structured_result(
        _ui_request_sync(url, headers, label, dispatch, rpc = ("tools/call", name), **kw)
    )


def read_resource_sync(url: str, headers: Optional[dict], uri: str, **kw) -> dict:
    dispatch = lambda client: client.read_resource(uri)  # noqa: E731
    contents = _resource_contents(
        _ui_request_sync(
            url, headers, f"MCP resource '{uri}'", dispatch, rpc = ("resources/read", uri), **kw
        ),
        uri,
    )
    APP_FAILED.set(False)
    return contents


def _resource_contents(blocks: Any, uri: str) -> dict:
    """Of several contents the one matching ``uri`` wins, else the first."""
    import base64

    items = list(blocks or [])
    if not items:
        raise ValueError("resource is empty")
    chosen = next((b for b in items if str(getattr(b, "uri", "")) == uri), items[0])
    text, blob = getattr(chosen, "text", None), None
    if text is None:
        if getattr(chosen, "blob", None) is None:
            raise ValueError("resource carries neither text nor blob content")
        blob = str(chosen.blob)
        try:
            raw = base64.b64decode(blob, validate = True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"resource blob is not base64: {exc}") from exc
        try:
            # Decoded for the host to render a template; the widget still gets the server's blob.
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = ""
    text = str(text)
    contents = []
    for item in items if len(items) > 1 else ():
        entry = {"uri": str(getattr(item, "uri", "") or uri)}
        if _resource_mime(item):
            entry["mimeType"] = str(_resource_mime(item))
        if getattr(item, "text", None) is not None:
            entry["text"] = str(item.text)
        elif getattr(item, "blob", None) is not None:
            entry["blob"] = str(item.blob)
        else:
            continue
        contents.append(entry)
    size = (
        len(text)
        + len(blob or "")
        + sum(len(c.get("text") or c.get("blob") or "") for c in contents)
    )
    if size > MAX_UI_RESOURCE_CHARS:
        raise ValueError(f"resource is {size} chars, over the {MAX_UI_RESOURCE_CHARS} limit")
    # _meta.ui on the contents, not the tool: the template's CSP declaration.
    metas = (getattr(chosen, "meta", None), getattr(chosen, "_meta", None))
    ui = next((m["ui"] for m in metas if isinstance(m, dict) and isinstance(m.get("ui"), dict)), {})
    mime = str(_resource_mime(chosen) or "")
    return {
        "uri": uri,
        "mime_type": mime,
        "text": text,
        "blob": blob,
        "ui": ui,
        "contents": contents,
    }


class _MCPCancelled(Exception):
    """Raised when cancel_event fires before the tool returns."""
