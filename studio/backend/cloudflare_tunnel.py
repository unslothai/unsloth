# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Best-effort cloudflared quick tunnel; stdlib only, lazy backend imports, safe to import early."""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional, Tuple

# The lookahead drops cloudflared's own api.trycloudflare.com host in failure lines.
_URL_RE = re.compile(r"https://(?!api\.)[A-Za-z0-9-]+\.trycloudflare\.com")

# Until an edge connection registers, the quick-tunnel URL returns error 1033 (HTTP 530).
_REGISTERED_MARKER = "Registered tunnel connection"

_RELEASE_BASE = "https://github.com/cloudflare/cloudflared/releases/latest/download"

_READY_TIMEOUT = 15.0
# A Restart response travels over the old connector, so it keeps serving this long after the swap.
_HANDOFF_CLOSE_GRACE = 20.0
_NO_URL_RETRY_DELAYS = (2.0, 5.0)
# run.py starts the tunnel before the CLI banner, so no-URL retries must end within this.
_NO_URL_RETRY_BUDGET = 30.0
_OUTPUT_TAIL_LINES = 8
_DOWNLOAD_TIMEOUT = 60

# A registered connection does not mean the hostname resolves; probe before advertising.
_PUBLIC_PROBE_PATH = "/api/health"
_PUBLIC_PROBE_MARKER = "Unsloth UI Backend"
_PUBLIC_PROBE_MARKER_RE = re.compile(
    rb'"service"\s*:\s*"' + re.escape(_PUBLIC_PROBE_MARKER.encode()) + rb'"'
)
_PUBLIC_PROBE_READ_LIMIT = 4096
_RATE_LIMITED_RE = re.compile(r"status 429|too many requests|rate.?limit", re.IGNORECASE)
RATE_LIMITED_ERROR = "Cloudflare rate limited the request"
# The edge can answer 530 for ~35s after registering (#23967); leave room for the fallback.
_PUBLIC_PROBE_TIMEOUT = 90.0
_PUBLIC_PROBE_ATTEMPT_TIMEOUT = 5.0
_PUBLIC_PROBE_RETRY_DELAY = 1.0
# Cloudflare can need many minutes to publish a new name (cloudflare/cloudflared#1835).
ADDRESS_WAIT = 30 * 60.0
_ADDRESS_POLL_DELAY = 10.0
_ADDRESS_MAX_UNREACHABLE = 6

# Resolve via DoH first: an early OS lookup negative-caches the NXDOMAIN for up to 30 min.
_DNS_POLL_DELAY = 2.0
# Retry transient DoH failures, but give up fast when DoH is blocked outright.
_DNS_MAX_DOH_ERRORS = 3
_DOH_URL = "https://cloudflare-dns.com/dns-query?name={host}&type=A"
# The resolver negative-caches early misses too, so hold off first.
_DNS_INITIAL_GRACE = 3.0
# A blinded poll cannot recover, so bound its share of the shared deadline.
_DNS_WAIT_MAX = 20.0

# Cloudflare's edge routes by TLS SNI, so it serves the tunnel before the hostname resolves.
_EDGE_HOST = "trycloudflare.com"
_EDGE_PROBE_RETRY_DELAY = 0.5
_EDGE_WAIT_MAX = 60.0
_EDGE_MAX_UNREACHABLE = 2

_probe_detail = threading.local()


def _note_probe(detail: str) -> None:
    _probe_detail.text = detail


def _last_probe() -> str:
    return getattr(_probe_detail, "text", None) or "no probe ran"


def _describe_error(exc: BaseException) -> str:
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _windows_hidden_kwargs() -> dict:
    if sys.platform != "win32":
        return {}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flags} if flags else {}


def _cloudflared_environment() -> dict:
    return {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("TUNNEL_", "CLOUDFLARED_", "CF_"))
    }


def _lifetime_kwargs() -> dict:
    """Lazy import so this module still loads standalone."""
    try:
        from utils.process_lifetime import child_popen_kwargs
        return child_popen_kwargs()
    except Exception:
        return {}


def _adopt_pid(pid: int) -> None:
    """macOS has no PDEATHSIG, so record the pid lest a force quit strand cloudflared."""
    try:
        from utils.process_lifetime import adopt_pid
        adopt_pid(pid)
    except Exception:
        pass


def _forget_pid(pid: int) -> None:
    try:
        from utils.process_lifetime import forget_pid
        forget_pid(pid)
    except Exception:
        pass


def _spawn_child(spawn):
    """Fork on a process-lifetime thread, or PDEATHSIG fires when the forking worker thread returns."""
    try:
        from utils.process_lifetime import spawn_on_lifetime_thread
    except Exception:
        return spawn()
    return spawn_on_lifetime_thread(spawn)


def _asset_name() -> Optional[Tuple[str, bool]]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    is_x64 = machine in ("x86_64", "amd64", "x64")
    is_arm64 = machine in ("aarch64", "arm64")
    is_x86 = machine in ("i386", "i686", "x86")
    if system == "linux":
        if is_x64:
            return ("cloudflared-linux-amd64", False)
        if is_arm64:
            return ("cloudflared-linux-arm64", False)
    elif system == "darwin":
        if is_arm64:
            return ("cloudflared-darwin-arm64.tgz", True)
        if is_x64:
            return ("cloudflared-darwin-amd64.tgz", True)
    elif system == "windows":
        if is_x64:
            return ("cloudflared-windows-amd64.exe", False)
        if is_x86:
            return ("cloudflared-windows-386.exe", False)
    return None


def _cache_path() -> Optional[Path]:
    try:
        from utils.paths.storage_roots import studio_bin_root
    except Exception:
        return None
    name = "cloudflared.exe" if sys.platform == "win32" else "cloudflared"
    return studio_bin_root() / name


def find_cloudflared() -> Optional[str]:
    on_path = shutil.which("cloudflared")
    if on_path:
        return on_path
    cached = _cache_path()
    if cached is not None and cached.is_file() and os.access(cached, os.X_OK):
        return str(cached)
    return None


_DOWNLOAD_ATTEMPTS = 3
_COPY_CHUNK = 1 << 16


def _download(
    url: str,
    dest: Path,
    *,
    attempts: int = _DOWNLOAD_ATTEMPTS,
    timeout: float = _DOWNLOAD_TIMEOUT,
) -> bool:
    import socket
    import ssl
    import tempfile
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout
    last_error: Optional[BaseException] = None
    for attempt in range(1, attempts + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        tmp_path: Optional[Path] = None
        # Set only for known transfer failures: ENOSPC and ENETUNREACH both arrive as bare OSError.
        transfer_exc: Optional[BaseException] = None
        try:
            dest.parent.mkdir(parents = True, exist_ok = True)
            with tempfile.NamedTemporaryFile(
                prefix = dest.name + ".tmp-", dir = dest.parent, delete = False
            ) as handle:
                tmp_path = Path(handle.name)
                # GitHub's CDN 403s the default Python-urllib User-Agent.
                req = urllib.request.Request(url, headers = {"User-Agent": "unsloth-studio"})
                try:
                    response = urllib.request.urlopen(req, timeout = remaining)
                except Exception as exc:
                    transfer_exc = exc
                    raise
                with response:
                    while True:
                        try:
                            chunk = response.read(_COPY_CHUNK)
                        except Exception as exc:
                            transfer_exc = exc
                            raise
                        if not chunk:
                            break
                        handle.write(chunk)
            if tmp_path.stat().st_size == 0:
                transfer_exc = RuntimeError("empty download")
                raise transfer_exc
            os.replace(tmp_path, dest)
            return True
        except Exception as exc:
            last_error = exc
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok = True)
                except Exception:
                    pass
            reason = getattr(exc, "reason", None)
            resolver = exc if isinstance(exc, socket.gaierror) else reason
            terminal = (
                exc is not transfer_exc
                or isinstance(exc, TimeoutError)
                or isinstance(reason, TimeoutError)
                # A verdict on the peer; its SSLError siblings are transfers that failed.
                or isinstance(exc, ssl.SSLCertVerificationError)
                or isinstance(reason, ssl.SSLCertVerificationError)
                # EAI_AGAIN asks for a retry; other resolver errors are final answers.
                or (isinstance(resolver, socket.gaierror) and resolver.errno != socket.EAI_AGAIN)
                or (
                    isinstance(exc, urllib.error.HTTPError)
                    and 400 <= exc.code < 500
                    and exc.code not in (408, 429)
                )
            )
            if terminal or attempt >= attempts:
                break
            pause = 1.5 * attempt
            if time.monotonic() + pause >= deadline:
                break
            time.sleep(pause)
    logging.getLogger(__name__).warning(
        "could not download cloudflared from %s (%s); install cloudflared on PATH "
        "to use a public tunnel",
        url,
        last_error,
    )
    return False


def _extract_tgz_member(tgz_path: Path, dest: Path) -> bool:
    """Rejects absolute and `..` paths so a hostile archive cannot write outside dest."""
    import tarfile
    try:
        with tarfile.open(tgz_path, "r:gz") as tar:
            member = None
            for m in tar.getmembers():
                if not m.isfile() or os.path.basename(m.name) != "cloudflared":
                    continue
                if m.name.startswith("/") or ".." in Path(m.name).parts:
                    continue
                member = m
                break
            if member is None:
                return False
            src = tar.extractfile(member)
            if src is None:
                return False
            with src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
        return True
    except Exception:
        return False


def ensure_cloudflared() -> Optional[str]:
    existing = find_cloudflared()
    if existing:
        return existing
    asset = _asset_name()
    cached = _cache_path()
    if asset is None or cached is None:
        return None
    name, is_tgz = asset
    url = f"{_RELEASE_BASE}/{name}"
    try:
        cached.parent.mkdir(parents = True, exist_ok = True)
        if is_tgz:
            tgz = cached.with_suffix(".tgz")
            if not _download(url, tgz) or not _extract_tgz_member(tgz, cached):
                tgz.unlink(missing_ok = True)
                return None
            tgz.unlink(missing_ok = True)
        elif not _download(url, cached):
            return None
        if sys.platform != "win32":
            os.chmod(cached, 0o755)
        return str(cached)
    except Exception:
        return None


def _name_exists(host: str) -> bool:
    import json
    import urllib.request

    req = urllib.request.Request(
        _DOH_URL.format(host = host),
        headers = {"Accept": "application/dns-json", "User-Agent": "unsloth-studio"},
    )
    with urllib.request.urlopen(req, timeout = 5) as response:
        return bool(json.loads(response.read(65536)).get("Answer"))


def _wait_for_dns(host: str, deadline: float) -> None:
    now = time.monotonic()
    deadline = min(deadline, now + _DNS_WAIT_MAX)
    if deadline > now:
        time.sleep(min(_DNS_INITIAL_GRACE, deadline - now))
    errors = 0
    while True:
        answered = False
        try:
            answered = _name_exists(host)
            errors = 0
        except Exception:
            errors += 1
            if errors >= _DNS_MAX_DOH_ERRORS:
                return
        if answered:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(_DNS_POLL_DELAY, remaining))


def _edge_addresses() -> list:
    import socket

    addresses = []
    try:
        resolved = socket.getaddrinfo(_EDGE_HOST, 443, type = socket.SOCK_STREAM)
    except Exception:
        return addresses
    families = set()
    for info in resolved:
        address = info[4][0]
        # macOS may report A records as IPv4-mapped under AF_INET6; both forms are one frontend.
        if address.startswith("::ffff:"):
            address = address[len("::ffff:") :]
        # One per family: with IPv6 listed first, a host without an IPv6 route must still try IPv4.
        family = ":" in address
        if family not in families:
            families.add(family)
            addresses.append(address)
    return addresses


def _is_studio_health(
    body: bytes,
    *,
    named: bool = False,
    expected_root_id: Optional[str] = None,
) -> bool:
    """Only /api/health may be truncated (ModelScope page map). Named tunnels require valid /api/liveness JSON."""
    import json
    try:
        health = json.loads(body)
        return health.get("service") == _PUBLIC_PROBE_MARKER and (
            expected_root_id is None or health.get("studio_root_id") == expected_root_id
        )
    except Exception:
        return not named and _PUBLIC_PROBE_MARKER_RE.search(body) is not None


def _probe_edge(
    address: str,
    host: str,
    timeout: float = _PUBLIC_PROBE_ATTEMPT_TIMEOUT,
) -> Optional[bool]:
    import http.client
    import json
    import socket
    import ssl

    request = (
        f"GET {_PUBLIC_PROBE_PATH} HTTP/1.1\r\nHost: {host}\r\n"
        "User-Agent: unsloth-studio\r\nConnection: close\r\n\r\n"
    ).encode()
    try:
        with socket.create_connection((address, 443), timeout = timeout) as raw:
            with ssl.create_default_context().wrap_socket(raw, server_hostname = host) as tls:
                tls.sendall(request)
                response = http.client.HTTPResponse(tls, method = "GET")
                response.begin()
                body = response.read(_PUBLIC_PROBE_READ_LIMIT)
    except Exception as exc:
        _note_probe(f"edge {address} unreachable ({_describe_error(exc)})")
        return None
    if _is_studio_health(body):
        return True
    _note_probe(f"edge {address} answered HTTP {response.status} without Studio's health reply")
    return False


def _verify_through_edge(host: str, deadline: float) -> bool:
    """Error 1033 and proxy pages also answer, so only the marker ends the wait."""
    addresses = _edge_addresses()
    if not addresses:
        _note_probe(f"could not resolve {_EDGE_HOST}")
        return False
    deadline = min(deadline, time.monotonic() + _EDGE_WAIT_MAX)
    unreachable = 0
    while True:
        for address in addresses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            answer = _probe_edge(address, host, min(_PUBLIC_PROBE_ATTEMPT_TIMEOUT, remaining))
            if answer:
                return True
            unreachable = unreachable + 1 if answer is None else 0
            if unreachable >= _EDGE_MAX_UNREACHABLE:
                return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(_EDGE_PROBE_RETRY_DELAY, remaining))


def _probe_hostname(
    url: str,
    *,
    named: bool = False,
    expected_root_id: Optional[str] = None,
) -> Tuple[Optional[bool], str]:
    import urllib.error
    import urllib.request

    # A custom domain must reach this installation. /api/liveness includes its ID without the large hub map.
    path = "/api/liveness" if named else _PUBLIC_PROBE_PATH
    try:
        req = urllib.request.Request(
            f"{url.rstrip('/')}{path}", headers = {"User-Agent": "unsloth-studio"}
        )
        with urllib.request.urlopen(req, timeout = _PUBLIC_PROBE_ATTEMPT_TIMEOUT) as response:
            body = response.read(_PUBLIC_PROBE_READ_LIMIT)
        if _is_studio_health(body, named = named, expected_root_id = expected_root_id):
            return True, ""
        return False, f"HTTP {response.status} without Studio's health reply"
    except Exception as exc:
        # A proxy reports a name it cannot resolve yet as a 5xx, and a blocked one as a 403.
        if isinstance(exc, urllib.error.HTTPError):
            waiting = exc.code >= 500
        else:
            waiting = "connection failed: 5" in str(exc)
        return (False if waiting else None), _describe_error(exc)


def _probe_through_proxy(url: str, host: str) -> Optional[bool]:
    """Only with a proxy: without one the lookup would cache the missing name locally."""
    import urllib.request

    if not urllib.request.getproxies().get("https") or urllib.request.proxy_bypass(host):
        return None
    return _probe_hostname(url)[0]


def verify_public_url(
    url: str,
    timeout: float = _PUBLIC_PROBE_TIMEOUT,
    *,
    named: bool = False,
    expected_root_id: Optional[str] = None,
) -> bool:
    from urllib.parse import urlsplit

    deadline = time.monotonic() + timeout
    host = urlsplit(url).hostname
    edge_detail = "skipped, the URL has no hostname"
    if host:
        _note_probe("skipped for a custom domain" if named else "")
        if not named and _verify_through_edge(host, deadline):
            return True
        edge_detail = _last_probe()
        # Edge never served the tunnel, so use the hostname and wait for DoH so the OS cannot cache a miss
        _wait_for_dns(host, deadline)

    while True:
        served, hostname_detail = _probe_hostname(
            url, named = named, expected_root_id = expected_root_id
        )
        if served:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logging.getLogger(__name__).warning(
                "Cloudflare URL %s did not verify within %.0fs: edge probe: %s; hostname probe: %s",
                url,
                timeout,
                edge_detail,
                hostname_detail,
            )
            return False
        time.sleep(min(_PUBLIC_PROBE_RETRY_DELAY, remaining))


def _process_exited(proc: subprocess.Popen) -> bool:
    try:
        return proc.poll() is not None
    except Exception:
        return False


def _origin_url(host: str, port: int) -> str:
    from utils.host_policy import published_url_host
    return f"http://{published_url_host(host)}:{port}"


class CloudflareTunnel:
    """Use a loopback origin_host for wildcard binds so cloudflared's upstream stays local-only."""

    def __init__(
        self,
        port: int,
        binary: str,
        protocol: Optional[str] = None,
        origin_host: str = "localhost",
        named_tunnel: Optional[dict] = None,
    ):
        self.port = port
        self.binary = binary
        self.origin_host = origin_host
        self.named_tunnel = named_tunnel
        self._named_cleanup: Optional[Callable[[], None]] = None
        # None lets cloudflared pick quic; set "http2" to force it when quic is blocked.
        self.protocol = protocol
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._stopped = False
        self._url_event = threading.Event()
        self._ready_event = threading.Event()
        self.url: Optional[str] = f"https://{named_tunnel['hostname']}" if named_tunnel else None
        self.ready = False
        self.error: Optional[str] = None
        self.on_exit: Optional[Callable[["CloudflareTunnel"], None]] = None
        self._reader_exited = False
        self._runtime_active = False
        self._tail: deque = deque(maxlen = _OUTPUT_TAIL_LINES)

    def output_tail(self) -> str:
        return "\n".join(self._tail)

    def start(self) -> None:
        cmd = [
            self.binary,
            "tunnel",
            "--url",
            _origin_url(self.origin_host, self.port),
            "--no-autoupdate",
        ]
        if self.protocol:
            cmd += ["--protocol", self.protocol]
        with self._lock:
            # After stop(), spawning would orphan a process nobody owns.
            if self._stopped:
                return
            spawn_kwargs = {"env": _cloudflared_environment()}
            if self.named_tunnel:
                from utils.cloudflare_named_tunnel import prepare_connector
                cmd, environment, self._named_cleanup = prepare_connector(
                    self.binary,
                    self.named_tunnel,
                    _origin_url(self.origin_host, self.port),
                    self.protocol,
                )
                spawn_kwargs["env"] = environment
            _set_studio_tunnel_runtime_active(self, True)
            try:
                # PDEATHSIG binds to the forking thread; spawning from the settings worker would kill cloudflared.
                proc = _spawn_child(
                    lambda: subprocess.Popen(
                        cmd,
                        stdout = subprocess.PIPE,
                        stderr = subprocess.STDOUT,
                        stdin = subprocess.DEVNULL,
                        text = True,
                        encoding = "utf-8",
                        errors = "replace",
                        bufsize = 1,
                        **spawn_kwargs,
                        **_windows_hidden_kwargs(),
                        **_lifetime_kwargs(),
                    )
                )
            except Exception:
                _set_studio_tunnel_runtime_active(self, False)
                if self._named_cleanup:
                    self._named_cleanup()
                    self._named_cleanup = None
                raise
            # Adopt before dropping the lock, or a racing stop() leaves a reused pid recorded.
            _adopt_pid(proc.pid)
            self._proc = proc
        threading.Thread(
            target = self._reader, args = (proc,), name = "cloudflared-reader", daemon = True
        ).start()

    def _reader(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    if not self.named_tunnel:
                        self._tail.append(line.rstrip())
                    if self.url is None:
                        match = _URL_RE.search(line)
                        if match:
                            self.url = match.group(0)
                            self._url_event.set()
                    if not self.ready and _REGISTERED_MARKER in line:
                        self.ready = True
                        self._ready_event.set()
        except Exception:
            pass
        finally:
            if self.url is None:
                self.error = "cloudflared exited before emitting a tunnel URL"
            elif not self.ready:
                self.error = "cloudflared exited before the tunnel connection registered"
            else:
                self.error = "cloudflared exited"
            self._url_event.set()
            self._ready_event.set()
            with self._lock:
                self._reader_exited = True
                callback = self.on_exit
            if _process_exited(proc):
                _forget_pid(proc.pid)
                _set_studio_tunnel_runtime_active(self, False)
                self._release_named()
            if callback is not None:
                callback(self)

    def wait_for_ready(self, timeout: float = _READY_TIMEOUT) -> Optional[str]:
        """Returns the URL only once an edge connection registers, to avoid Cloudflare 1033."""
        self._ready_event.wait(timeout)
        return self.url if self.ready else None

    def stop(self) -> bool:
        with self._lock:
            self._stopped = True
            proc, self._proc = self._proc, None
        if proc is None:
            active = _studio_tunnel_runtime_active(self)
            if active:
                _retain_studio_tunnel_for_stop(self)
            return not active
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout = 5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout = 5)
                    except Exception:
                        pass
        except Exception:
            pass
        if _process_exited(proc):
            _forget_pid(proc.pid)
            _set_studio_tunnel_runtime_active(self, False)
            self._release_named()
            return True
        else:
            # Keep the handle and fail-closed state when exit is unconfirmed, so a later stop retries.
            with self._lock:
                if self._proc is None:
                    self._proc = proc
            _retain_studio_tunnel_for_stop(self)
            return False

    def _release_named(self) -> None:
        with self._lock:
            cleanup, self._named_cleanup = self._named_cleanup, None
            if cleanup:
                # A concurrent stop must wait until the installation lease is released.
                cleanup()

    def is_running(self) -> bool:
        with self._lock:
            proc = self._proc
        try:
            return proc is not None and proc.poll() is None
        except Exception:
            return False

    def set_on_exit(self, callback: Callable[["CloudflareTunnel"], None]) -> None:
        with self._lock:
            self.on_exit = callback
            reader_exited = self._reader_exited
        if reader_exited:
            callback(self)

    def _publish_if_running(self, callback: Callable[[], None]) -> bool:
        with self._lock:
            try:
                running = (
                    not self._reader_exited and self._proc is not None and self._proc.poll() is None
                )
            except Exception:
                running = False
            if running:
                callback()
            return running


_active_tunnel: Optional[CloudflareTunnel] = None
_active_lock = threading.Lock()
_start_lock = threading.Lock()
# Latched on shutdown so a start between retries cannot create a tunnel nobody will stop.
_shutdown_requested = False
# Set on shutdown so a pending retry delay, which holds _start_lock, ends at once.
_cancel_retry = threading.Event()
_tunnel_generation = 0
_address_wait_generation: Optional[int] = None
_tunnel_lifecycle = 0
_accepting_starts = True
_tunnel_state = "off"
_tunnel_owner: Optional[str] = None
_tunnel_url: Optional[str] = None
_tunnel_error: Optional[str] = None
_tunnel_port: Optional[int] = None
_tunnel_url_callback: Optional[Callable[[Optional[str]], None]] = None
_tunnel_runtime_callback: Optional[Callable[[bool], None]] = None
_tunnel_runtime_lock = threading.Lock()
_tunnel_runtime_count = 0
_tunnels_pending_stop = set()
_detached_tunnels: list = []
_TUNNEL_OWNERS = frozenset({"launch", "settings", "colab"})


def _set_studio_tunnel_runtime_active(tunnel: CloudflareTunnel, active: bool) -> None:
    global _tunnel_runtime_count
    with _tunnel_runtime_lock:
        if not active:
            _tunnels_pending_stop.discard(tunnel)
        if tunnel._runtime_active == active:
            return
        tunnel._runtime_active = active
        _tunnel_runtime_count += 1 if active else -1
        if _tunnel_runtime_callback is not None:
            try:
                _tunnel_runtime_callback(_tunnel_runtime_count > 0)
            except Exception:
                pass


def _studio_tunnel_runtime_active(tunnel: CloudflareTunnel) -> bool:
    with _tunnel_runtime_lock:
        return tunnel._runtime_active


def _retain_studio_tunnel_for_stop(tunnel: CloudflareTunnel) -> None:
    with _tunnel_runtime_lock:
        if tunnel._runtime_active:
            _tunnels_pending_stop.add(tunnel)


def _tunnels_pending_stop_snapshot() -> tuple:
    with _tunnel_runtime_lock:
        return tuple(_tunnels_pending_stop)


def set_studio_tunnel_runtime_callback(callback: Optional[Callable[[bool], None]]) -> None:
    global _tunnel_runtime_callback
    with _tunnel_runtime_lock:
        _tunnel_runtime_callback = callback
        if callback is not None:
            try:
                callback(_tunnel_runtime_count > 0)
            except Exception:
                pass


def open_studio_tunnel_lifecycle() -> None:
    global _tunnel_lifecycle, _accepting_starts
    with _active_lock:
        _tunnel_lifecycle += 1
        _accepting_starts = True


def capture_studio_tunnel_start_admission() -> Optional[Tuple[int, int]]:
    with _active_lock:
        if not _accepting_starts:
            return None
        return (_tunnel_lifecycle, _tunnel_generation)


def get_studio_tunnel_control_token() -> Tuple[int, int]:
    with _active_lock:
        return (_tunnel_lifecycle, _tunnel_generation)


def _set_tunnel_url_locked(url: Optional[str]) -> None:
    global _tunnel_url
    _tunnel_url = url
    if _tunnel_url_callback is not None:
        try:
            _tunnel_url_callback(url)
        except Exception:
            pass


def set_studio_tunnel_url_callback(callback: Optional[Callable[[Optional[str]], None]]) -> None:
    global _tunnel_url_callback
    with _active_lock:
        _tunnel_url_callback = callback
        _set_tunnel_url_locked(_tunnel_url)


def get_studio_tunnel_status() -> dict:
    with _active_lock:
        return {
            "state": _tunnel_state,
            "managed_by": _tunnel_owner,
            "active_mode": ("named" if getattr(_active_tunnel, "named_tunnel", None) else "quick")
            if _tunnel_state == "online"
            else None,
            "url": _tunnel_url,
            "error": _tunnel_error,
            "port": _tunnel_port,
            "stop_pending": bool(_tunnels_pending_stop_snapshot()),
            "waiting_for_address": (
                _tunnel_state == "starting" and _address_wait_generation == _tunnel_generation
            ),
        }


def _set_failed(generation: int, owner: str, port: int, error: str) -> None:
    global _tunnel_state, _tunnel_owner, _tunnel_url, _tunnel_error, _tunnel_port
    with _active_lock:
        if generation != _tunnel_generation or _shutdown_requested:
            return
        _tunnel_state = "error"
        _tunnel_owner = owner
        _set_tunnel_url_locked(None)
        _tunnel_error = error
        _tunnel_port = port


def _active_tunnel_exited(tunnel: CloudflareTunnel) -> None:
    global _active_tunnel, _tunnel_state, _tunnel_owner
    global _tunnel_url, _tunnel_error, _tunnel_port
    with _active_lock:
        if _active_tunnel is not tunnel:
            return
        if _tunnel_state == "stopping":
            return
        generation = _tunnel_generation
        exit_owner, exit_port = _tunnel_owner, _tunnel_port
        exit_error = tunnel.error or "cloudflared exited"
        _tunnel_state = "stopping"
        _set_tunnel_url_locked(None)
        _tunnel_error = None
    stopped = tunnel.stop() is not False
    with _active_lock:
        stopped = stopped or not _studio_tunnel_runtime_active(tunnel)
        if not stopped and (_active_tunnel is None or _active_tunnel is tunnel):
            _active_tunnel = tunnel
            _tunnel_state = "error"
            _tunnel_owner = exit_owner
            _tunnel_error = "cloudflared could not be stopped"
            _tunnel_port = exit_port
        elif generation == _tunnel_generation:
            _active_tunnel = None
            _tunnel_state = "error"
            _tunnel_error = exit_error
        elif stopped and _active_tunnel is tunnel:
            _active_tunnel = None
            _tunnel_state = "off"
            _tunnel_owner = None
            _tunnel_error = None
            _tunnel_port = None


def _set_online_locked(url: str) -> None:
    global _tunnel_state, _tunnel_url, _tunnel_error
    _tunnel_state = "online"
    _set_tunnel_url_locked(url)
    _tunnel_error = None


def _wait_before_retry(delay: float) -> bool:
    """True if a stop cancelled the delay."""
    return _cancel_retry.wait(delay)


def _wait_for_address(
    tunnel: CloudflareTunnel,
    url: str,
    generation: int,
    seconds: float,
    on_wait: Optional[Callable[[], None]],
) -> Optional[bool]:
    global _address_wait_generation
    from urllib.parse import urlsplit

    host = urlsplit(url).hostname
    if seconds <= 0 or not host or not tunnel.is_running():
        return False
    with _active_lock:
        if _shutdown_requested or generation != _tunnel_generation:
            return False
        _address_wait_generation = generation
    logging.getLogger(__name__).warning(
        "Cloudflare has not published %s yet; keeping the tunnel open for up to %.0f minutes",
        url,
        seconds / 60,
    )
    if on_wait is not None:
        on_wait()
    deadline = time.monotonic() + seconds
    unreachable = 0
    served = False
    while time.monotonic() < deadline and unreachable < _ADDRESS_MAX_UNREACHABLE:
        _cancel_retry.wait(_ADDRESS_POLL_DELAY)
        with _active_lock:
            if generation != _tunnel_generation:
                return None
        if not tunnel.is_running():
            return False
        # Asking the edge for a name that does not exist yet makes it answer 530 for a while after it does.
        try:
            asked = host if _name_exists(host) else _EDGE_HOST
        except Exception:
            asked = host
        answers = [_probe_edge(address, asked) for address in _edge_addresses()]
        if True not in answers and False not in answers:
            answers = [_probe_through_proxy(url, host)]
        # A new name still answers 530 now and then for a few seconds, so one good answer is not enough.
        if served and True in answers:
            return True
        served = True in answers
        unreachable = 0 if served or False in answers else unreachable + 1
    return False


def start_studio_tunnel(
    port: int,
    timeout: float = _READY_TIMEOUT,
    *,
    managed_by: str = "launch",
    admission: Optional[Tuple[int, int]] = None,
    origin_host: str = "localhost",
    named_tunnel: Optional[dict] = None,
    address_wait: float = 0.0,
    on_address_wait: Optional[Callable[[], None]] = None,
) -> Optional[str]:
    """Returns the URL only after Studio answers over it, so no dead link is advertised."""
    global _active_tunnel, _shutdown_requested, _tunnel_generation
    global _tunnel_state, _tunnel_owner, _tunnel_url, _tunnel_error, _tunnel_port
    if managed_by not in _TUNNEL_OWNERS:
        raise ValueError(f"Unknown Cloudflare tunnel owner: {managed_by}")
    with _active_lock:
        if not _accepting_starts or _tunnel_state == "stopping" or _tunnels_pending_stop_snapshot():
            return None
        if admission is not None and admission != (_tunnel_lifecycle, _tunnel_generation):
            return None
        requested_generation = _tunnel_generation
    with _start_lock:
        with _active_lock:
            if (
                _tunnel_state == "online"
                and _tunnel_owner == managed_by
                and _tunnel_port == port
                and _active_tunnel is not None
                and getattr(_active_tunnel, "origin_host", "localhost") == origin_host
                and getattr(_active_tunnel, "named_tunnel", None) == named_tunnel
            ):
                return _tunnel_url
            if (
                not _accepting_starts
                or requested_generation != _tunnel_generation
                or _tunnel_state == "stopping"
                or _tunnels_pending_stop_snapshot()
                or (admission is not None and admission != (_tunnel_lifecycle, _tunnel_generation))
            ):
                return None
            _shutdown_requested = False
            _cancel_retry.clear()
            _tunnel_generation += 1
            generation = _tunnel_generation
            prior_at_start, _active_tunnel = _active_tunnel, None
            _tunnel_state = "starting"
            _tunnel_owner = managed_by
            _set_tunnel_url_locked(None)
            _tunnel_error = None
            _tunnel_port = port
        if prior_at_start is not None and prior_at_start.stop() is False:
            with _active_lock:
                if generation == _tunnel_generation:
                    _active_tunnel = prior_at_start
                    _tunnel_state = "error"
                    _tunnel_error = "cloudflared could not be stopped"
            return None

        binary = ensure_cloudflared()
        if not binary:
            _set_failed(generation, managed_by, port, "cloudflared is unavailable")
            return None

        protocols = [None, "http2"]
        no_url_delays = list(_NO_URL_RETRY_DELAYS)
        no_url_started = time.monotonic()
        while protocols:
            protocol = protocols[0]
            with _active_lock:
                if _shutdown_requested or generation != _tunnel_generation:
                    _active_tunnel = None
                    return None
                tunnel = CloudflareTunnel(
                    port,
                    binary,
                    protocol = protocol,
                    origin_host = origin_host,
                    **({"named_tunnel": named_tunnel} if named_tunnel else {}),
                )
                prior, _active_tunnel = _active_tunnel, tunnel
            if prior is not None and prior.stop() is False:
                with _active_lock:
                    if generation == _tunnel_generation and _active_tunnel is tunnel:
                        _active_tunnel = prior
                        _tunnel_state = "error"
                        _tunnel_error = "cloudflared could not be stopped"
                return None
            registered = False
            start_error = None
            try:
                tunnel.start()
                url = tunnel.wait_for_ready(timeout)
                registered = url is not None
                if url and named_tunnel:
                    from utils.cloudflare_named_tunnel import expected_root_id
                    if not verify_public_url(url, named = True, expected_root_id = expected_root_id()):
                        url = None
                elif url and not verify_public_url(url):
                    served = _wait_for_address(
                        tunnel, url, generation, address_wait, on_address_wait
                    )
                    if served is None:
                        return None
                    url = url if served else None
            except Exception as exc:
                url = None
                if named_tunnel and isinstance(exc, RuntimeError):
                    tunnel.error = start_error = str(exc)
            if url:
                if hasattr(tunnel, "set_on_exit"):
                    tunnel.set_on_exit(_active_tunnel_exited)
                else:
                    tunnel.on_exit = _active_tunnel_exited
                aborted = False
                with _active_lock:
                    if (
                        generation != _tunnel_generation
                        or _shutdown_requested
                        or _active_tunnel is not tunnel
                    ):
                        # Returning this URL would leave a live tunnel no stop_studio_tunnel() can reach.
                        aborted = True
                        was_active = False
                        if _active_tunnel is tunnel:
                            _active_tunnel = None
                    else:
                        if hasattr(tunnel, "_publish_if_running"):
                            running = tunnel._publish_if_running(lambda: _set_online_locked(url))
                        else:
                            _set_online_locked(url)
                            running = True
                        if running:
                            was_active = True
                        else:
                            _active_tunnel = None
                            _tunnel_state = "error"
                            _set_tunnel_url_locked(None)
                            _tunnel_error = tunnel.error or "cloudflared exited"
                            was_active = False
                if aborted or not was_active:
                    tunnel.stop()
                    return None
                if hasattr(tunnel, "is_running") and not tunnel.is_running():
                    _active_tunnel_exited(tunnel)
                    return None
                return url
            saw_url = tunnel.url is not None
            tail = tunnel.output_tail() if hasattr(tunnel, "output_tail") else ""
            rate_limited = not saw_url and _RATE_LIMITED_RE.search(tail) is not None
            retry_no_url = not saw_url and not rate_limited and bool(no_url_delays)
            logging.getLogger(__name__).warning(
                "cloudflared attempt failed (protocol=%s, url=%s, registered=%s)%s",
                protocol or "auto",
                saw_url,
                registered,
                f":\n{tail}" if tail else "",
            )
            with _active_lock:
                # A stop took over and closes the tunnel; a second closer would report a failed stop.
                if generation != _tunnel_generation:
                    return None
                was_active = _active_tunnel is tunnel
                if was_active:
                    _tunnel_state = "stopping"
            stopped = tunnel.stop() is not False
            with _active_lock:
                stopped = stopped or not _studio_tunnel_runtime_active(tunnel)
                if _shutdown_requested and _active_tunnel is tunnel:
                    if stopped:
                        _active_tunnel = None
                        _tunnel_state = "off"
                        _tunnel_owner = None
                        _tunnel_error = None
                        _tunnel_port = None
                    else:
                        _tunnel_state = "error"
                        _tunnel_error = "cloudflared could not be stopped"
                elif generation == _tunnel_generation and _active_tunnel is tunnel:
                    if stopped:
                        _active_tunnel = None
                        # Reset from "stopping" before a retry, or stop_studio_tunnel() early-returns.
                        if _tunnel_state == "stopping" and (protocol is None or retry_no_url):
                            _tunnel_state = "starting"
                    else:
                        _active_tunnel = tunnel
                        _tunnel_state = "error"
                        _tunnel_error = "cloudflared could not be stopped"
            if not was_active:
                return None
            if not stopped:
                return None
            if start_error:
                # No connector was spawned, so another protocol cannot help.
                _set_failed(generation, managed_by, port, start_error)
                return None
            if retry_no_url:
                spent = time.monotonic() - no_url_started
                if spent + no_url_delays[0] + timeout <= _NO_URL_RETRY_BUDGET:
                    if _wait_before_retry(no_url_delays.pop(0)):
                        return None
                    continue
            if rate_limited:
                _set_failed(generation, managed_by, port, RATE_LIMITED_ERROR)
                return None
            if not saw_url:
                _set_failed(generation, managed_by, port, "cloudflared did not produce a URL")
                return None
            if registered:
                _set_failed(generation, managed_by, port, "Cloudflare URL was not reachable")
                return None
            protocols.pop(0)
        _set_failed(generation, managed_by, port, "cloudflared did not register a connection")
        return None


def _take_detached_locked() -> tuple:
    found = tuple(_detached_tunnels)
    _detached_tunnels.clear()
    return found


def handoff_studio_tunnel(
    port: int, *, admission: Tuple[int, int], origin_host: str
) -> Optional[str]:
    global _active_tunnel

    with _active_lock:
        if (
            not _accepting_starts
            or _tunnel_state != "online"
            or _active_tunnel is None
            # Handoff issues a new temporary URL. A named connector holds its lease until Stop.
            or getattr(_active_tunnel, "named_tunnel", None) is not None
            or _tunnels_pending_stop_snapshot()
            # A previous old connector may still carry the tab issuing this Restart.
            or _detached_tunnels
            or admission != (_tunnel_lifecycle, _tunnel_generation)
        ):
            return None
        prior = _active_tunnel
        # start_studio_tunnel would otherwise kill the connector carrying this request
        _active_tunnel = None
        _detached_tunnels.append(prior)
    url = None
    try:
        url = start_studio_tunnel(
            port, managed_by = "settings", admission = admission, origin_host = origin_host
        )
    finally:
        if url:
            closer = threading.Timer(_HANDOFF_CLOSE_GRACE, _stop_detached_tunnel, (prior,))
            closer.daemon = True
            closer.start()
        else:
            _restore_detached_tunnel(prior)
    return url


def _stop_detached_tunnel(tunnel) -> None:
    with _active_lock:
        if tunnel not in _detached_tunnels:
            return
        _detached_tunnels.remove(tunnel)
    tunnel.stop()


def _restore_detached_tunnel(tunnel) -> None:
    global _active_tunnel, _tunnel_state, _tunnel_error

    with _active_lock:
        if tunnel not in _detached_tunnels:
            return
        _detached_tunnels.remove(tunnel)
        url = getattr(tunnel, "url", None)
        untouched = _tunnel_state == "online" and _tunnel_url == url
        if (
            _accepting_starts
            and not _shutdown_requested
            and _active_tunnel is None
            and (_tunnel_state in {"off", "error"} or untouched)
            and not _tunnels_pending_stop_snapshot()
            and url
            and tunnel.is_running()
        ):
            failure = _tunnel_error
            _active_tunnel = tunnel
            _set_online_locked(url)
            _tunnel_error = failure
            return
        if untouched:
            _set_tunnel_url_locked(None)
            _tunnel_state = "error"
            _tunnel_error = getattr(tunnel, "error", None) or "cloudflared exited"
    tunnel.stop()


def stop_studio_tunnel(*, admission: Optional[Tuple[int, int]] = None) -> None:
    global _active_tunnel, _shutdown_requested, _tunnel_generation
    global _tunnel_state, _tunnel_owner, _tunnel_url, _tunnel_error, _tunnel_port
    with _active_lock:
        if admission is not None and admission != (_tunnel_lifecycle, _tunnel_generation):
            return
        if _tunnel_state == "stopping":
            # Latch so an in-flight start cannot restart after teardown, e.g. its http2 retry.
            _shutdown_requested = True
            _cancel_retry.set()
            _tunnel_generation += 1
            for detached in _take_detached_locked():
                threading.Thread(target = detached.stop, daemon = True).start()
            return
        _shutdown_requested = True
        _cancel_retry.set()
        _tunnel_generation += 1
        stop_generation = _tunnel_generation
        tunnel = _active_tunnel
        pending = _tunnels_pending_stop_snapshot()
        detached = _take_detached_locked()
        tunnels = list(
            dict.fromkeys(((tunnel,) if tunnel is not None else ()) + pending + detached)
        )
        _tunnel_state = "stopping" if tunnels else "off"
        _set_tunnel_url_locked(None)
        _tunnel_error = None
    for candidate in tunnels:
        candidate.stop()
    with _active_lock:
        if stop_generation == _tunnel_generation or _tunnel_state == "stopping":
            pending = _tunnels_pending_stop_snapshot()
            if pending:
                _active_tunnel = pending[0]
                _tunnel_state = "error"
                _tunnel_error = "cloudflared could not be stopped"
            else:
                _active_tunnel = None
                _tunnel_state = "off"
                _tunnel_owner = None
                _tunnel_error = None
                _tunnel_port = None


def close_studio_tunnel_lifecycle() -> None:
    global _tunnel_lifecycle, _accepting_starts
    with _active_lock:
        _accepting_starts = False
        _tunnel_lifecycle += 1
    named = sys.modules.get("utils.cloudflare_named_tunnel")
    if named is not None:
        named.cancel_setup()
    stop_studio_tunnel()
