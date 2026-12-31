# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Loads cloudflare_tunnel.py without the venv; run.py defaults are read by AST, not imported."""

import ast
import errno
import importlib.util
import io
import logging
import os
import ssl
import sys
import tarfile
import tempfile
import threading as _real_threading
import time as _real_time
import types
from pathlib import Path
from typing import Optional

import pytest
from own_thread_sleep import own_thread_sleep

_BACKEND = Path(__file__).resolve().parent.parent
_CT_PY = _BACKEND / "cloudflare_tunnel.py"
_RUN_PY = _BACKEND / "run.py"


def _load_ct():
    spec = importlib.util.spec_from_file_location("cloudflare_tunnel", _CT_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ct = _load_ct()
_real_wait_before_retry = ct._wait_before_retry


def test_url_regex_extracts_and_ignores_noise():
    blob = (
        "2026-06-11T10:00:00Z INF Thank you for trying Cloudflare Tunnel.\n"
        "2026-06-11T10:00:01Z INF Requesting new quick Tunnel on trycloudflare.com...\n"
        "2026-06-11T10:00:01Z INF |  https://setting-democracy-gathering.trycloudflare.com  |\n"
        "2026-06-11T10:00:02Z INF Registered tunnel connection https://not-the-url.example.com\n"
    )
    m = ct._URL_RE.search(blob)
    assert m is not None
    assert m.group(0) == "https://setting-democracy-gathering.trycloudflare.com"


def test_url_regex_no_match_on_unrelated():
    assert ct._URL_RE.search("INF connecting to https://api.cloudflare.com/v4") is None


def test_url_regex_ignores_api_endpoint():
    # cloudflared's API host appears in failure lines; it is not a tunnel URL.
    line = (
        'failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": '
        "context deadline exceeded"
    )
    assert ct._URL_RE.search(line) is None


def test_url_regex_skips_api_host_but_matches_real_url():
    blob = (
        'ERR failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel"\n'
        "INF |  https://brave-mountain-river-clouds.trycloudflare.com  |\n"
    )
    m = ct._URL_RE.search(blob)
    assert m is not None
    assert m.group(0) == "https://brave-mountain-river-clouds.trycloudflare.com"


@pytest.mark.parametrize(
    "host,expected",
    [
        ("localhost", "http://localhost:8080"),
        ("127.0.0.1", "http://127.0.0.1:8080"),
        ("::1", "http://[::1]:8080"),
        ("fe80::1234%eth0", "http://[fe80::1234%25eth0]:8080"),
        ("fe80::1234%12", "http://[fe80::1234%2512]:8080"),
    ],
)
def test_origin_url_brackets_ipv6_hosts(host, expected):
    assert ct._origin_url(host, 8080) == expected


@pytest.mark.parametrize(
    "system,machine,expected",
    [
        ("Linux", "x86_64", ("cloudflared-linux-amd64", False)),
        ("Linux", "aarch64", ("cloudflared-linux-arm64", False)),
        ("Darwin", "arm64", ("cloudflared-darwin-arm64.tgz", True)),
        ("Darwin", "x86_64", ("cloudflared-darwin-amd64.tgz", True)),
        ("Windows", "AMD64", ("cloudflared-windows-amd64.exe", False)),
        ("Windows", "x86", ("cloudflared-windows-386.exe", False)),
        ("Linux", "mips", None),
        ("Plan9", "x86_64", None),
    ],
)
def test_asset_name(monkeypatch, system, machine, expected):
    monkeypatch.setattr(ct.platform, "system", lambda: system)
    monkeypatch.setattr(ct.platform, "machine", lambda: machine)
    assert ct._asset_name() == expected


def test_find_cloudflared_prefers_path(monkeypatch):
    monkeypatch.setattr(ct.shutil, "which", lambda name: "/usr/local/bin/cloudflared")
    assert ct.find_cloudflared() == "/usr/local/bin/cloudflared"


def test_find_cloudflared_falls_back_to_cache(monkeypatch, tmp_path):
    cached = tmp_path / "cloudflared"
    cached.write_text("#!/bin/sh\n")
    cached.chmod(0o755)
    monkeypatch.setattr(ct.shutil, "which", lambda name: None)
    monkeypatch.setattr(ct, "_cache_path", lambda: cached)
    assert ct.find_cloudflared() == str(cached)


def test_find_cloudflared_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(ct.shutil, "which", lambda name: None)
    monkeypatch.setattr(ct, "_cache_path", lambda: tmp_path / "absent")
    assert ct.find_cloudflared() is None


def test_ensure_downloads_and_chmods_when_missing(monkeypatch, tmp_path):
    cached = tmp_path / "cloudflared"
    monkeypatch.setattr(ct, "find_cloudflared", lambda: None)
    monkeypatch.setattr(ct, "_asset_name", lambda: ("cloudflared-linux-amd64", False))
    monkeypatch.setattr(ct, "_cache_path", lambda: cached)

    def fake_download(url, dest):
        assert url.endswith("/cloudflared-linux-amd64")
        dest.write_bytes(b"ELF-ish")
        return True

    monkeypatch.setattr(ct, "_download", fake_download)
    monkeypatch.setattr(ct.sys, "platform", "linux")
    path = ct.ensure_cloudflared()
    assert path == str(cached)
    assert cached.exists()
    if os.name != "nt":
        assert cached.stat().st_mode & 0o111


def test_ensure_returns_none_on_download_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(ct, "find_cloudflared", lambda: None)
    monkeypatch.setattr(ct, "_asset_name", lambda: ("cloudflared-linux-amd64", False))
    monkeypatch.setattr(ct, "_cache_path", lambda: tmp_path / "cloudflared")
    monkeypatch.setattr(ct, "_download", lambda url, dest: False)
    assert ct.ensure_cloudflared() is None


def test_ensure_returns_none_for_unsupported_arch(monkeypatch, tmp_path):
    monkeypatch.setattr(ct, "find_cloudflared", lambda: None)
    monkeypatch.setattr(ct, "_asset_name", lambda: None)
    monkeypatch.setattr(ct, "_cache_path", lambda: tmp_path / "cloudflared")
    assert ct.ensure_cloudflared() is None


def test_download_sets_user_agent(monkeypatch, tmp_path):
    import urllib.request

    captured = {}

    class _Resp:
        _sent = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n = -1):
            if self._sent:
                return b""
            self._sent = True
            return b"payload"

    def fake_urlopen(req, timeout = None):
        captured["ua"] = req.get_header("User-agent")
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "cloudflared"
    assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is True
    assert captured["ua"] == "unsloth-studio"  # GitHub CDN 403s the default UA
    assert dest.read_bytes() == b"payload"


def test_cache_path_uses_exe_on_windows(monkeypatch, tmp_path):
    import types

    fake_sr = types.ModuleType("utils.paths.storage_roots")
    fake_sr.studio_bin_root = lambda: tmp_path
    monkeypatch.setitem(sys.modules, "utils.paths.storage_roots", fake_sr)
    monkeypatch.setattr(ct.sys, "platform", "win32")
    assert ct._cache_path() == tmp_path / "cloudflared.exe"


def test_ensure_windows_downloads_exe(monkeypatch, tmp_path):
    cached = tmp_path / "cloudflared.exe"
    monkeypatch.setattr(ct, "find_cloudflared", lambda: None)
    monkeypatch.setattr(ct, "_asset_name", lambda: ("cloudflared-windows-amd64.exe", False))
    monkeypatch.setattr(ct, "_cache_path", lambda: cached)
    monkeypatch.setattr(ct.sys, "platform", "win32")

    def fake_download(url, dest):
        assert url.endswith("/cloudflared-windows-amd64.exe")
        dest.write_bytes(b"MZ")
        return True

    monkeypatch.setattr(ct, "_download", fake_download)
    monkeypatch.setattr(ct.os, "chmod", lambda *a, **k: pytest.fail("chmod called on win32"))
    assert ct.ensure_cloudflared() == str(cached)
    assert cached.read_bytes() == b"MZ"


def test_ensure_macos_extracts_tgz_and_chmods(monkeypatch, tmp_path):
    cached = tmp_path / "cloudflared"
    monkeypatch.setattr(ct, "find_cloudflared", lambda: None)
    monkeypatch.setattr(ct, "_asset_name", lambda: ("cloudflared-darwin-arm64.tgz", True))
    monkeypatch.setattr(ct, "_cache_path", lambda: cached)
    monkeypatch.setattr(ct.sys, "platform", "darwin")

    def fake_download(url, dest):
        assert url.endswith("/cloudflared-darwin-arm64.tgz")
        with tarfile.open(dest, "w:gz") as tar:
            data = b"mach-o"
            info = tarfile.TarInfo(name = "cloudflared")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        return True

    monkeypatch.setattr(ct, "_download", fake_download)
    path = ct.ensure_cloudflared()
    assert path == str(cached)
    assert cached.read_bytes() == b"mach-o"
    if os.name != "nt":
        assert cached.stat().st_mode & 0o111
    assert not cached.with_suffix(".tgz").exists()


def _make_tgz(
    tmp_path,
    member_name,
    data = b"bin",
):
    tgz = tmp_path / "cf.tgz"
    with tarfile.open(tgz, "w:gz") as tar:
        info = tarfile.TarInfo(name = member_name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return tgz


def test_tgz_extraction_extracts_clean_member(tmp_path):
    tgz = _make_tgz(tmp_path, "cloudflared")
    dest = tmp_path / "out"
    assert ct._extract_tgz_member(tgz, dest) is True
    assert dest.read_bytes() == b"bin"


def test_tgz_extraction_rejects_traversal(tmp_path):
    tgz = _make_tgz(tmp_path, "../cloudflared")
    dest = tmp_path / "out"
    assert ct._extract_tgz_member(tgz, dest) is False
    assert not dest.exists()


def test_tgz_extraction_missing_member(tmp_path):
    tgz = _make_tgz(tmp_path, "README")
    dest = tmp_path / "out"
    assert ct._extract_tgz_member(tgz, dest) is False


class _FakePopen:
    def __init__(self):
        self.terminated = False
        self.killed = False
        self._alive = True
        self.pid = 424243

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self.terminated = True
        self._alive = False

    def wait(self, timeout = None):
        if self._alive:
            raise ct.subprocess.TimeoutExpired(cmd = "cloudflared", timeout = timeout)
        return 0

    def kill(self):
        self.killed = True
        self._alive = False


def test_stop_terminates_process():
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    fake = _FakePopen()
    t._proc = fake
    t.stop()
    assert fake.terminated is True
    assert t._proc is None
    t.stop()


def test_named_connector_keeps_lease_until_process_exit(monkeypatch):
    from utils import cloudflare_named_tunnel as named

    releases, popen_calls = [], []
    bundle = {"hostname": "studio.example.com", "configuration_id": "configuration"}
    monkeypatch.setattr(
        named,
        "prepare_connector",
        lambda *args: (
            ["cloudflared", "tunnel", "run"],
            {"TUNNEL_TOKEN": "private"},
            lambda: releases.append(True),
        ),
    )
    proc = _FakePopen()
    monkeypatch.setattr(ct, "_spawn_child", lambda spawn: spawn())
    monkeypatch.setattr(ct, "_adopt_pid", lambda pid: None)
    monkeypatch.setattr(ct, "_forget_pid", lambda pid: None)
    monkeypatch.setattr(
        ct.subprocess, "Popen", lambda cmd, **kwargs: (popen_calls.append((cmd, kwargs)), proc)[1]
    )
    tunnel = ct.CloudflareTunnel(9123, "cloudflared", origin_host = "::1", named_tunnel = bundle)
    monkeypatch.setattr(tunnel, "_reader", lambda p: None)
    tunnel.start()
    assert tunnel.url == "https://studio.example.com"
    assert popen_calls[0][1]["env"] == {"TUNNEL_TOKEN": "private"}
    monkeypatch.setattr(proc, "terminate", lambda: (_ for _ in ()).throw(OSError()))
    assert tunnel.stop() is False
    assert releases == []
    proc._alive = False
    assert tunnel.stop() is True
    assert releases == [True]


def test_named_stop_waits_for_reader_cleanup_before_retry(monkeypatch):
    module = _load_ct()
    monkeypatch.setattr(module, "_forget_pid", lambda pid: None)
    tunnel = module.CloudflareTunnel(
        8888, "cloudflared", named_tunnel = {"hostname": "studio.example.com"}
    )
    proc = _FakePopen()
    proc._alive = False
    proc.stdout = io.StringIO("")
    tunnel._proc = proc
    cleanup_started, finish_cleanup, stop_started, stopped = (
        _real_threading.Event() for _ in range(4)
    )
    releases, results = [], []

    def cleanup():
        cleanup_started.set()
        assert finish_cleanup.wait(3)
        releases.append(True)

    def stop():
        stop_started.set()
        results.append(tunnel.stop())
        stopped.set()

    tunnel._named_cleanup = cleanup
    reader = _real_threading.Thread(target = tunnel._reader, args = (proc,))
    stopper = _real_threading.Thread(target = stop)
    reader.start()
    try:
        assert cleanup_started.wait(1)
        stopper.start()
        assert stop_started.wait(1)
        assert not stopped.wait(0.1), "stop returned while the named tunnel lease was still held"
    finally:
        finish_cleanup.set()
        reader.join(3)
        if stopper.ident is not None:
            stopper.join(3)
    assert not reader.is_alive() and not stopper.is_alive()
    assert results == [True]
    assert releases == [True]


def test_quick_connector_cannot_inherit_named_tunnel_options(monkeypatch):
    calls = []
    monkeypatch.setenv("TUNNEL_TOKEN", "parent-token")
    monkeypatch.setenv("TUNNEL_FORCE_PROVISIONING_DNS", "true")
    monkeypatch.setattr(ct, "_spawn_child", lambda spawn: spawn())
    monkeypatch.setattr(ct, "_adopt_pid", lambda pid: None)
    monkeypatch.setattr(ct, "_forget_pid", lambda pid: None)
    monkeypatch.setattr(
        ct.subprocess, "Popen", lambda cmd, **kwargs: (calls.append(kwargs), _FakePopen())[1]
    )
    tunnel = ct.CloudflareTunnel(8888, "cloudflared")
    monkeypatch.setattr(tunnel, "_reader", lambda proc: None)
    try:
        tunnel.start()
        assert "TUNNEL_TOKEN" not in calls[0]["env"]
        assert "TUNNEL_FORCE_PROVISIONING_DNS" not in calls[0]["env"]
    finally:
        tunnel.stop()


@pytest.mark.parametrize(
    "served_id,expected",
    [("local-installation", True), ("other-installation", False), (None, False)],
)
def test_verify_public_url_named_requires_same_installation(monkeypatch, served_id, expected):
    import json

    edges = []
    monkeypatch.setattr(ct, "_verify_through_edge", lambda *args: (edges.append(True), True)[1])

    def reply(req):
        body = {"service": ct._PUBLIC_PROBE_MARKER, "studio_root_id": served_id}
        if req.full_url.endswith("/api/health"):
            body["modelscope_pages"] = {"aliases": "x" * 20000}
        else:
            assert req.full_url == "https://studio.example.com/api/liveness"
        return _FakeResponse(json.dumps(body).encode()[: ct._PUBLIC_PROBE_READ_LIMIT])

    _patch_urlopen(monkeypatch, reply)
    assert (
        ct.verify_public_url(
            "https://studio.example.com",
            timeout = 0,
            expected_root_id = "local-installation",
            named = True,
        )
        is expected
    )
    assert edges == []


def test_verify_public_url_named_requires_valid_json_without_an_install_id(monkeypatch):
    _patch_urlopen(monkeypatch, lambda req: _FakeResponse(b'{"service":"Unsloth UI Backend",'))
    assert not ct.verify_public_url("https://studio.example.com", timeout = 0, named = True)


def test_runtime_callback_covers_process_start_through_stop(monkeypatch):
    events = []
    starts_admitted = []
    ct.set_studio_tunnel_runtime_callback(events.append)

    class _ObservedPopen(_FakePopen):
        stdout = None
        block_termination = True

        def terminate(self):
            assert events[-1] is True
            if self.block_termination:
                ct.start_studio_tunnel(8081, managed_by = "settings")
                raise OSError("termination unavailable")
            super().terminate()

    fake = _ObservedPopen()

    def fake_popen(*_args, **_kwargs):
        assert events[-1] is True
        return fake

    class _NoReaderThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

    # Patch Thread only on ct: a process-wide fake stalls process_lifetime's 5s spawner backstop.
    class _ThreadingShim:
        Thread = _NoReaderThread

        def __getattr__(self, name):
            return getattr(_real_threading, name)

    monkeypatch.setattr(ct.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(ct, "threading", _ThreadingShim())
    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: starts_admitted.append(True))
    try:
        tunnel = ct.CloudflareTunnel(8080, "/bin/cloudflared")
        tunnel.start()
        assert events[-1] is True
        ct._active_tunnel = tunnel
        ct._tunnel_state = "online"
        ct._tunnel_owner = "settings"
        ct._tunnel_port = 8080
        ct._tunnel_state = "stopping"
        ct._active_tunnel_exited(tunnel)
        assert ct.get_studio_tunnel_status()["state"] == "stopping"
        ct._tunnel_state = "online"
        ct._active_tunnel_exited(tunnel)
        assert events[-1] is True
        assert starts_admitted == []
        assert ct._active_tunnel is tunnel
        assert ct.get_studio_tunnel_status()["state"] == "error"
        assert ct.get_studio_tunnel_status()["stop_pending"] is True
        fake.block_termination = False
        ct.stop_studio_tunnel()
        assert events[-1] is False
        assert ct.get_studio_tunnel_status()["state"] == "off"
        ct._retain_studio_tunnel_for_stop(tunnel)
        assert ct._tunnels_pending_stop_snapshot() == ()
    finally:
        ct.set_studio_tunnel_runtime_callback(None)


def test_start_after_stop_does_not_spawn(monkeypatch):
    # stop() before start() must not spawn an orphaned cloudflared.
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    spawned = []

    class _FakeProc:
        stdout = None

        def poll(self):
            return 0

    monkeypatch.setattr(ct.subprocess, "Popen", lambda *a, **k: (spawned.append(a), _FakeProc())[1])
    t.stop()
    t.start()
    assert spawned == []
    assert t._proc is None


def test_wait_for_ready_times_out_without_blocking():
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    assert t.wait_for_ready(timeout = 0.05) is None


def _fake_proc(text):
    return types.SimpleNamespace(stdout = io.StringIO(text))


def test_reader_captures_url_and_registration():
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    exited = []
    t.set_on_exit(exited.append)
    t._reader(
        _fake_proc(
            "INF Requesting new quick Tunnel on trycloudflare.com...\n"
            "INF |  https://words-here-abc.trycloudflare.com  |\n"
            "INF Registered tunnel connection connIndex=0 protocol=http2\n"
        )
    )
    assert t.url == "https://words-here-abc.trycloudflare.com"
    assert t.ready is True
    assert t.wait_for_ready(0) == t.url
    assert t.error == "cloudflared exited"
    assert exited == [t]


def test_reader_keeps_the_output_tail():
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    lines = [f"ERR line {i}" for i in range(ct._OUTPUT_TAIL_LINES + 3)]
    t._reader(_fake_proc("".join(f"{line}\n" for line in lines)))
    assert t.output_tail() == "\n".join(lines[-ct._OUTPUT_TAIL_LINES :])


def test_reader_url_without_registration_is_not_ready():
    # A URL without a registered connection serves Cloudflare error 1033.
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    t._reader(
        _fake_proc(
            "INF |  https://words-here-abc.trycloudflare.com  |\n"
            'ERR failed to serve tunnel connection error="control stream failure"\n'
        )
    )
    assert t.url == "https://words-here-abc.trycloudflare.com"
    assert t.ready is False
    assert t.wait_for_ready(0) is None
    assert t.error == "cloudflared exited before the tunnel connection registered"


def test_reader_handles_none_stdout():
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    t._reader(types.SimpleNamespace(stdout = None))
    assert t.url is None
    assert t.ready is False
    assert t.wait_for_ready(0) is None
    assert t.error == "cloudflared exited before emitting a tunnel URL"


def test_reader_ignores_api_endpoint_failure_line():
    t = ct.CloudflareTunnel(8080, "/bin/cloudflared")
    t._reader(
        _fake_proc(
            "ERR failed to request quick Tunnel: Post "
            '"https://api.trycloudflare.com/tunnel": context deadline exceeded\n'
        )
    )
    assert t.url is None
    assert t.wait_for_ready(0) is None
    assert t.error == "cloudflared exited before emitting a tunnel URL"


class _FakeResponse:
    status = 200

    def __init__(self, body):
        self._body = body

    def read(self, size = -1):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_urlopen(monkeypatch, handler):
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout = None: handler(req))


@pytest.fixture(autouse = True)
def _stub_remote_lookups(monkeypatch, request):
    if request.node.name.startswith("test_verify_public_url"):
        monkeypatch.setattr(ct, "_wait_for_dns", lambda *a, **kw: None)
        monkeypatch.setattr(ct, "_edge_addresses", list)


def test_wait_for_dns_polls_until_answer(monkeypatch):
    calls = []

    def handler(req):
        calls.append(req.full_url)
        if len(calls) < 3:
            return _FakeResponse(b'{"Status":3}')
        return _FakeResponse(b'{"Status":0,"Answer":[{"data":"104.16.0.1"}]}')

    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    ct._wait_for_dns("words.trycloudflare.com", ct.time.monotonic() + 5)
    assert len(calls) == 3
    assert "name=words.trycloudflare.com" in calls[0]
    assert all("cloudflare-dns.com" in call for call in calls)


def test_wait_for_dns_gives_up_at_deadline(monkeypatch):
    _patch_urlopen(monkeypatch, lambda req: _FakeResponse(b'{"Status":3}'))
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    ct._wait_for_dns("words.trycloudflare.com", ct.time.monotonic() + 0.05)


def test_wait_for_dns_retries_transient_doh_error(monkeypatch):
    calls = []

    def handler(req):
        calls.append(req.full_url)
        if len(calls) < 3:
            raise OSError("transient")
        return _FakeResponse(b'{"Status":0,"Answer":[{"data":"104.16.0.1"}]}')

    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    ct._wait_for_dns("words.trycloudflare.com", ct.time.monotonic() + 5)
    assert len(calls) == 3


def test_wait_for_dns_bails_on_persistent_doh_errors(monkeypatch):
    calls = []

    def handler(req):
        calls.append(req.full_url)
        raise OSError("blocked")

    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    ct._wait_for_dns("words.trycloudflare.com", ct.time.monotonic() + 5)
    assert len(calls) == ct._DNS_MAX_DOH_ERRORS


def test_wait_for_dns_delays_first_query(monkeypatch):
    order = []

    def handler(req):
        order.append("query")
        return _FakeResponse(b'{"Status":0,"Answer":[{"data":"104.16.0.1"}]}')

    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "sleep", own_thread_sleep(lambda s: order.append(("sleep", s))))
    ct._wait_for_dns("words.trycloudflare.com", ct.time.monotonic() + 30)
    assert ct._DNS_INITIAL_GRACE >= 1.0
    assert order[0] == ("sleep", ct._DNS_INITIAL_GRACE)
    assert order[1] == "query"


def test_wait_for_dns_is_capped_below_the_probe_deadline(monkeypatch):
    clock = [0.0]
    calls = []

    def handler(req):
        calls.append(req.full_url)
        return _FakeResponse(b'{"Status":3}')

    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct.time, "sleep", own_thread_sleep(lambda s: clock.__setitem__(0, clock[0] + s))
    )
    ct._wait_for_dns("words.trycloudflare.com", 300.0)
    assert calls
    assert clock[0] <= ct._DNS_WAIT_MAX + ct._DNS_POLL_DELAY
    assert clock[0] < ct._PUBLIC_PROBE_TIMEOUT / 2


def test_verify_public_url_accepts_studio_marker(monkeypatch):
    seen = {}

    def handler(req):
        seen["url"] = req.full_url
        return _FakeResponse(b'{"status":"healthy","service":"Unsloth UI Backend"}')

    _patch_urlopen(monkeypatch, handler)
    assert ct.verify_public_url("https://words.trycloudflare.com") is True
    assert seen["url"] == "https://words.trycloudflare.com/api/health"


def test_verify_public_url_waits_for_dns_before_probing_the_hostname(monkeypatch):
    order = []
    monkeypatch.setattr(ct, "_wait_for_dns", lambda host, deadline: order.append(("dns", host)))

    def handler(req):
        order.append(("probe", req.full_url))
        return _FakeResponse(b'{"service":"Unsloth UI Backend"}')

    _patch_urlopen(monkeypatch, handler)
    assert ct.verify_public_url("https://words.trycloudflare.com") is True
    assert order[0] == ("dns", "words.trycloudflare.com")
    assert order[1][0] == "probe"


def test_verify_public_url_dns_wait_and_probe_share_deadline(monkeypatch):
    calls = []
    monkeypatch.setattr(ct, "_wait_for_dns", lambda host, deadline: None)

    def handler(req):
        calls.append(req.full_url)
        raise OSError("unreachable")

    _patch_urlopen(monkeypatch, handler)
    assert ct.verify_public_url("https://words.trycloudflare.com", timeout = 0) is False
    assert len(calls) == 1


def test_verify_public_url_retries_then_succeeds(monkeypatch):
    calls = []

    def handler(req):
        calls.append(req.full_url)
        if len(calls) < 3:
            raise OSError("Name or service not known")
        return _FakeResponse(b'{"service":"Unsloth UI Backend"}')

    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    assert ct.verify_public_url("https://words.trycloudflare.com") is True
    assert len(calls) == 3


def test_verify_public_url_rejects_unreachable_host(monkeypatch):
    def handler(req):
        raise OSError("Name or service not known")

    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    assert ct.verify_public_url("https://words.trycloudflare.com", timeout = 0.05) is False


def test_verify_public_url_rejects_foreign_responder(monkeypatch):
    _patch_urlopen(monkeypatch, lambda req: _FakeResponse(b"<html>error 1033</html>"))
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    assert ct.verify_public_url("https://words.trycloudflare.com", timeout = 0.05) is False


def _fake_edge(
    monkeypatch,
    payload: bytes,
    connect_error: Optional[str] = None,
) -> dict:
    """Stand in for the TLS hop so the probe's own parsing is under test."""
    import socket as socket_module
    import ssl as ssl_module

    seen: dict = {}

    class _Closeable:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _Tls(_Closeable):
        def sendall(self, data):
            seen["request"] = data

        def makefile(self, *_a, **_kw):
            return io.BytesIO(payload)

    class _Context:
        # The probe dials a bare address, so SNI hostname matching binds the answer to the tunnel.
        check_hostname = True
        verify_mode = ssl_module.CERT_REQUIRED

        def wrap_socket(
            self,
            _raw,
            server_hostname = None,
        ):
            seen["sni"] = server_hostname
            seen["verified"] = self.check_hostname and self.verify_mode == ssl_module.CERT_REQUIRED
            return _Tls()

    def connect(address, timeout = None):
        seen["timeout"] = timeout
        if connect_error is not None:
            raise OSError(connect_error)
        seen["address"] = address
        return _Closeable()

    monkeypatch.setattr(socket_module, "create_connection", connect)
    monkeypatch.setattr(ssl_module, "create_default_context", _Context)
    return seen


def _edge_response(status: bytes, body: bytes) -> bytes:
    return b"HTTP/1.1 %s\r\nContent-Length: %d\r\n\r\n%s" % (status, len(body), body)


def test_edge_probe_selects_the_tunnel_by_sni(monkeypatch):
    seen = _fake_edge(monkeypatch, _edge_response(b"200 OK", b'{"service":"Unsloth UI Backend"}'))
    assert ct._probe_edge("104.16.0.1", "words.trycloudflare.com") is True
    assert seen["address"] == ("104.16.0.1", 443)
    assert seen["sni"] == "words.trycloudflare.com"
    assert seen["verified"] is True
    assert seen["timeout"] == ct._PUBLIC_PROBE_ATTEMPT_TIMEOUT
    assert seen["request"].startswith(f"GET {ct._PUBLIC_PROBE_PATH} HTTP/1.1\r\n".encode())
    assert b"Host: words.trycloudflare.com\r\n" in seen["request"]


def _long_health_body() -> bytes:
    # ModelScope hub source: /api/health carries a ~20 KB page map after the leading fields.
    return (
        b'{"status":"healthy","service":"Unsloth UI Backend","modelscope_pages":{"aliases":"'
        + b"x" * 20000
        + b'"}}'
    )


def test_edge_probe_accepts_a_health_body_longer_than_the_read_limit(monkeypatch):
    _fake_edge(monkeypatch, _edge_response(b"200 OK", _long_health_body()))
    assert ct._probe_edge("104.16.0.1", "words.trycloudflare.com") is True


def test_the_marker_in_a_cut_off_body_is_not_taken_from_another_service():
    assert ct._is_studio_health(_long_health_body()[: ct._PUBLIC_PROBE_READ_LIMIT]) is True
    assert ct._is_studio_health(b'{"service":"something else","x":"' + b"y" * 5000) is False
    assert ct._is_studio_health(b"<html>error 1033</html>") is False
    assert ct._is_studio_health(b'{"service":"something else"}') is False


def test_verify_public_url_accepts_a_long_health_body(monkeypatch):
    _patch_urlopen(
        monkeypatch, lambda req: _FakeResponse(_long_health_body()[: ct._PUBLIC_PROBE_READ_LIMIT])
    )
    monkeypatch.setattr(ct, "_verify_through_edge", lambda *_a: False)
    monkeypatch.setattr(ct, "_wait_for_dns", lambda *_a: None)
    assert ct.verify_public_url("https://words.trycloudflare.com") is True


def test_edge_probe_rejects_the_cloudflare_error_page(monkeypatch):
    _fake_edge(monkeypatch, _edge_response(b"530 ", b"<html>error 1033</html>"))
    assert ct._probe_edge("104.16.0.1", "words.trycloudflare.com") is False


def test_edge_probe_rejects_a_foreign_responder(monkeypatch):
    _fake_edge(monkeypatch, _edge_response(b"200 OK", b'{"service":"something else"}'))
    assert ct._probe_edge("104.16.0.1", "words.trycloudflare.com") is False


def test_edge_addresses_keep_one_entry_per_frontend(monkeypatch):
    import socket as socket_module

    resolved = [
        (socket_module.AF_INET, 1, 6, "", ("104.16.230.132", 443)),
        (socket_module.AF_INET6, 1, 6, "", ("::ffff:104.16.230.132", 443, 0, 0)),
        (socket_module.AF_INET6, 1, 6, "", ("2606:4700::6810:e684", 443, 0, 0)),
    ]
    monkeypatch.setattr(socket_module, "getaddrinfo", lambda *_a, **_kw: resolved)
    assert ct._edge_addresses() == ["104.16.230.132", "2606:4700::6810:e684"]


def test_edge_probe_reports_an_unreachable_edge_apart_from_a_wrong_answer(monkeypatch):
    _fake_edge(monkeypatch, b"", connect_error = "blocked")
    assert ct._probe_edge("104.16.0.1", "words.trycloudflare.com") is None


def test_edge_verification_skips_the_hostname_entirely(monkeypatch):
    seen = {}

    def probe(
        address,
        host,
        _timeout = None,
    ):
        seen["probe"] = (address, host)
        return True

    def resolve(*_a, **_kw):
        seen["dns"] = True

    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["104.16.0.1"])
    monkeypatch.setattr(ct, "_probe_edge", probe)
    monkeypatch.setattr(ct, "_wait_for_dns", resolve)
    _patch_urlopen(monkeypatch, lambda req: pytest.fail("probed the hostname"))
    assert ct.verify_public_url("https://words.trycloudflare.com") is True
    assert seen["probe"] == ("104.16.0.1", "words.trycloudflare.com")
    assert "dns" not in seen


def test_edge_verification_polls_until_the_tunnel_answers(monkeypatch):
    # Error 1033 / proxy pages answer, so a markerless reply does not count towards giving up.
    answers = [False, None, False, None, True]
    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["104.16.0.1"])
    monkeypatch.setattr(ct, "_probe_edge", lambda *_a: answers.pop(0))
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    assert ct._verify_through_edge("words.trycloudflare.com", ct.time.monotonic() + 5) is True
    assert not answers


def test_edge_verification_stops_at_the_deadline_mid_pass(monkeypatch):
    clock = [0.0]
    timeouts = []

    def probe(_address, _host, timeout):
        timeouts.append(timeout)
        clock[0] += 6.0
        return False

    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["104.16.0.1", "104.16.0.2"])
    monkeypatch.setattr(ct, "_probe_edge", probe)
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct.time, "sleep", own_thread_sleep(lambda s: clock.__setitem__(0, clock[0] + s))
    )
    assert ct._verify_through_edge("words.trycloudflare.com", 3.0) is False
    assert timeouts == [3.0]


def test_edge_verification_leaves_the_fallback_room_in_the_deadline(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["104.16.0.1"])
    monkeypatch.setattr(ct, "_probe_edge", lambda *_a: False)
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct.time, "sleep", own_thread_sleep(lambda s: clock.__setitem__(0, clock[0] + s))
    )
    assert ct._verify_through_edge("words.trycloudflare.com", 300.0) is False
    assert clock[0] <= ct._EDGE_WAIT_MAX + ct._EDGE_PROBE_RETRY_DELAY
    left = ct._PUBLIC_PROBE_TIMEOUT - ct._EDGE_WAIT_MAX - ct._DNS_WAIT_MAX
    assert left >= 5 * ct._PUBLIC_PROBE_RETRY_DELAY


def test_edge_that_starts_serving_35s_after_registration_verifies(monkeypatch):
    clock = [0.0]

    def probe(
        _address,
        _host,
        _timeout = None,
    ):
        clock[0] += 0.2
        return clock[0] >= 35.0

    def dns(_host, deadline):
        clock[0] = min(deadline, clock[0] + ct._DNS_WAIT_MAX)

    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["104.16.0.1"])
    monkeypatch.setattr(ct, "_probe_edge", probe)
    monkeypatch.setattr(ct, "_wait_for_dns", dns)
    _patch_urlopen(
        monkeypatch, lambda req: (_ for _ in ()).throw(OSError("Name or service not known"))
    )
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct.time, "sleep", own_thread_sleep(lambda s: clock.__setitem__(0, clock[0] + s))
    )
    assert ct.verify_public_url("https://words.trycloudflare.com") is True


def test_blocked_edge_falls_back_to_the_hostname(monkeypatch):
    order = []

    def probe(*_a):
        order.append("edge")
        return None

    def handler(_req):
        order.append("hostname")
        return _FakeResponse(b'{"service":"Unsloth UI Backend"}')

    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["104.16.0.1"])
    monkeypatch.setattr(ct, "_probe_edge", probe)
    monkeypatch.setattr(ct, "_wait_for_dns", lambda *_a: order.append("dns"))
    _patch_urlopen(monkeypatch, handler)
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    assert ct.verify_public_url("https://words.trycloudflare.com") is True
    assert order == ["edge"] * ct._EDGE_MAX_UNREACHABLE + ["dns", "hostname"]


@pytest.fixture(autouse = True)
def _stub_public_probe(monkeypatch, request):
    if not request.node.name.startswith("test_start_studio_tunnel"):
        return
    monkeypatch.setattr(ct, "verify_public_url", lambda url, **kw: True)
    monkeypatch.setattr(ct, "_wait_before_retry", lambda _d: False)


def test_start_studio_tunnel_no_binary(monkeypatch):
    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: None)
    assert ct.start_studio_tunnel(8080) is None


def test_start_studio_tunnel_named_setup_error_fails_fast(monkeypatch):
    attempts = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
            **kw,
        ):
            self.url = "https://" + kw["named_tunnel"]["hostname"]
            self.error = None
            attempts.append(protocol)

        def start(self):
            raise RuntimeError("named_tunnel_busy")

        def wait_for_ready(self, timeout):
            return self.url

        def stop(self):
            pass

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    assert (
        ct.start_studio_tunnel(
            8080, managed_by = "settings", named_tunnel = {"hostname": "studio.example.com"}
        )
        is None
    )
    assert attempts == [None]
    assert ct.get_studio_tunnel_status()["error"] == "named_tunnel_busy"


def test_start_studio_tunnel_named_never_accepts_a_quick_tunnel_probe(monkeypatch):
    from unittest.mock import Mock

    from utils import cloudflare_named_tunnel as named

    verify = Mock(return_value = False)
    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct.CloudflareTunnel, "start", lambda self: None)
    monkeypatch.setattr(ct.CloudflareTunnel, "wait_for_ready", lambda self, timeout: self.url)
    monkeypatch.setattr(named, "expected_root_id", lambda: "local-installation")
    monkeypatch.setattr(ct, "verify_public_url", verify)
    monkeypatch.setattr(
        ct, "_wait_for_address", lambda *a: pytest.fail("skipped installation check")
    )
    url = ct.start_studio_tunnel(
        8080,
        managed_by = "settings",
        named_tunnel = {"hostname": "studio.example.com"},
        address_wait = ct.ADDRESS_WAIT,
    )
    verify.assert_called_once_with(
        "https://studio.example.com", named = True, expected_root_id = "local-installation"
    )
    assert url is None
    assert ct.get_studio_tunnel_status()["error"] == "Cloudflare URL was not reachable"


def test_start_studio_tunnel_drops_url_that_is_not_publicly_reachable(monkeypatch):
    attempts = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            attempts.append(protocol)

        def start(self):
            self.url = "https://words.trycloudflare.com"

        def wait_for_ready(self, timeout):
            return self.url

        def stop(self):
            pass

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    monkeypatch.setattr(ct, "verify_public_url", lambda url, **kw: False)
    assert ct.start_studio_tunnel(8080) is None
    assert attempts == [None]
    assert ct._active_tunnel is None


def test_start_studio_tunnel_returns_url_once_probe_passes(monkeypatch):
    probed = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            self.protocol = protocol
            self.origin_host = origin_host

        def start(self):
            self.url = "https://words.trycloudflare.com"

        def wait_for_ready(self, timeout):
            return self.url

        def stop(self):
            pass

    def _probe(url, **kw):
        probed.append(url)
        return True

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    monkeypatch.setattr(ct, "verify_public_url", _probe)
    try:
        assert ct.start_studio_tunnel(8080, origin_host = "::1") == "https://words.trycloudflare.com"
        assert probed == ["https://words.trycloudflare.com"]
        assert ct._active_tunnel.origin_host == "::1"
    finally:
        ct.stop_studio_tunnel()


def test_tunnel_status_tracks_owner_and_post_ready_exit(monkeypatch):
    instances = []

    class _Stub:
        late_exit = False

        def __init__(self, *_args, **_kwargs):
            self.url = "https://words.trycloudflare.com"
            self.error = None
            instances.append(self)

        start = stop = lambda self: None
        wait_for_ready = lambda self, timeout: self.url

        def set_on_exit(self, callback):
            self.on_exit = callback
            if self.late_exit:
                self.error = "cloudflared exited"

        def _publish_if_running(self, callback):
            if self.late_exit:
                return False
            callback()
            return True

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    monkeypatch.setattr(ct, "verify_public_url", lambda url, **kw: True)
    published = []
    ct.set_studio_tunnel_url_callback(published.append)
    assert ct.start_studio_tunnel(8087, managed_by = "settings") == instances[0].url
    status = ct.get_studio_tunnel_status()
    assert status["state"] == "online"
    assert status["managed_by"] == "settings"
    assert status["url"] == instances[0].url
    assert status["port"] == 8087
    instances[0].error = "cloudflared exited"
    instances[0].on_exit(instances[0])
    status = ct.get_studio_tunnel_status()
    assert status["state"] == "error"
    assert status["url"] is None
    assert status["error"] == "cloudflared exited"
    assert published[-1] is None
    ct.stop_studio_tunnel()
    _Stub.late_exit = True
    published.clear()
    assert ct.start_studio_tunnel(8087, managed_by = "settings") is None
    assert instances[-1].url not in published
    assert ct.get_studio_tunnel_status()["state"] == "error"
    ct.set_studio_tunnel_url_callback(None)


def test_start_studio_tunnel_registers_before_wait(monkeypatch):
    # Tunnel must be visible to stop_studio_tunnel() during the wait, else cloudflared is orphaned.
    seen = {}

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None

        def start(self):
            pass

        def wait_for_ready(self, timeout):
            seen["active_during_wait"] = ct._active_tunnel is self
            self.url = "https://x.trycloudflare.com"
            return self.url

        def stop(self):
            seen["stopped"] = True

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    try:
        assert ct.start_studio_tunnel(8080) == "https://x.trycloudflare.com"
        assert seen["active_during_wait"] is True
    finally:
        ct.stop_studio_tunnel()


def test_start_studio_tunnel_clears_and_stops_on_no_url(monkeypatch):
    seen = {}

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None

        def start(self):
            pass

        def wait_for_ready(self, timeout):
            return None

        def stop(self):
            seen["stopped"] = True

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    assert ct.start_studio_tunnel(8080) is None
    assert seen.get("stopped") is True
    assert ct._active_tunnel is None


def test_start_studio_tunnel_returns_url(monkeypatch):
    class _StubTunnel:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None

        def start(self):
            self.url = "https://stub-xyz.trycloudflare.com"

        def wait_for_ready(self, timeout):
            return self.url

        def stop(self):
            pass

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _StubTunnel)
    try:
        assert ct.start_studio_tunnel(8080) == "https://stub-xyz.trycloudflare.com"
    finally:
        ct.stop_studio_tunnel()


def test_start_studio_tunnel_falls_back_to_http2(monkeypatch):
    attempts = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.protocol = protocol
            self.url = None
            attempts.append(protocol)

        def start(self):
            self.url = "https://words.trycloudflare.com"

        def wait_for_ready(self, timeout):
            return self.url if self.protocol == "http2" else None

        def stop(self):
            pass

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    try:
        assert ct.start_studio_tunnel(8080) == "https://words.trycloudflare.com"
        assert attempts == [None, "http2"]
    finally:
        ct.stop_studio_tunnel()


def test_start_studio_tunnel_no_retry_when_shutdown_between_attempts(monkeypatch):
    # A stop() between the failed first attempt and the http2 retry must abort the retry.
    attempts = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            attempts.append(protocol)

        def start(self):
            self.url = "https://words.trycloudflare.com"

        def wait_for_ready(self, timeout):
            return None

        def stop(self):
            ct.stop_studio_tunnel()

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    assert ct.start_studio_tunnel(8080) is None
    assert attempts == [None]
    assert ct._active_tunnel is None


def test_start_studio_tunnel_no_http2_retry_when_no_url(monkeypatch):
    attempts = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            attempts.append(protocol)

        def start(self):
            pass

        def wait_for_ready(self, timeout):
            return None

        def stop(self):
            pass

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    assert ct.start_studio_tunnel(8080) is None
    assert attempts == [None] * (1 + len(ct._NO_URL_RETRY_DELAYS))


def _no_url_stub(
    attempts,
    succeed_on = None,
    fail_after = 0.0,
    clock = None,
):
    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            attempts.append(protocol)

        def start(self):
            if succeed_on is not None and len(attempts) >= succeed_on:
                self.url = "https://words.trycloudflare.com"

        def wait_for_ready(self, timeout):
            if clock is not None:
                clock[0] += min(fail_after, timeout)
            return self.url

        def stop(self):
            pass

    return _Stub


def _rate_limited_stub(attempts):
    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            attempts.append(protocol)

        def start(self):
            pass

        def wait_for_ready(self, timeout):
            return None

        def stop(self):
            pass

        def output_tail(self):
            return "quick tunnel provisioning failed with status 429: [10000] Tunnelstore request failed"

    return _Stub


def test_a_rate_limited_start_is_reported_as_such_and_not_retried(monkeypatch):
    attempts, slept = [], []
    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _rate_limited_stub(attempts))
    monkeypatch.setattr(ct, "_wait_before_retry", lambda d: slept.append(d) or False)
    try:
        assert ct.start_studio_tunnel(8080) is None
        assert attempts == [None]
        assert slept == []
        assert ct.get_studio_tunnel_status()["error"] == ct.RATE_LIMITED_ERROR
    finally:
        ct.stop_studio_tunnel()


def test_start_studio_tunnel_retries_when_no_url(monkeypatch):
    attempts, slept = [], []
    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _no_url_stub(attempts, succeed_on = 2))
    monkeypatch.setattr(ct, "_wait_before_retry", lambda d: slept.append(d) or False)
    try:
        assert ct.start_studio_tunnel(8080) == "https://words.trycloudflare.com"
        assert attempts == [None, None]
        assert slept == [2.0]
        assert ct.get_studio_tunnel_status()["state"] == "online"
    finally:
        ct.stop_studio_tunnel()


@pytest.mark.parametrize(
    # A retry is attempted only while its delay plus timeout still fits the budget.
    "fail_after, timeout, expected_attempts, expected_clock",
    [
        (0.0, 15.0, 3, 7.0),
        (5.0, 15.0, 2, 12.0),
        (15.0, 15.0, 1, 15.0),
        (0.0, 60.0, 1, 0.0),
    ],
)
def test_start_studio_tunnel_no_url_retries_stay_inside_the_budget(
    monkeypatch, fail_after, timeout, expected_attempts, expected_clock
):
    attempts, clock = [], [0.0]
    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(
        ct, "CloudflareTunnel", _no_url_stub(attempts, fail_after = fail_after, clock = clock)
    )
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct, "_wait_before_retry", lambda d: clock.__setitem__(0, clock[0] + d) or False
    )
    assert ct.start_studio_tunnel(8080, timeout) is None
    assert attempts == [None] * expected_attempts
    assert clock[0] == expected_clock
    status = ct.get_studio_tunnel_status()
    assert status["state"] == "error"
    assert status["error"] == "cloudflared did not produce a URL"


def test_start_studio_tunnel_no_url_retry_delay_ends_on_stop(monkeypatch):
    attempts = []

    def wait(delay):
        _real_threading.Timer(0.05, ct.stop_studio_tunnel).start()
        return _real_wait_before_retry(delay)

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _no_url_stub(attempts))
    monkeypatch.setattr(ct, "_NO_URL_RETRY_DELAYS", (5.0, 5.0))
    monkeypatch.setattr(ct, "_wait_before_retry", wait)
    t0 = _real_time.monotonic()
    assert ct.start_studio_tunnel(8080) is None
    assert _real_time.monotonic() - t0 < 2.0
    assert attempts == [None]
    assert ct.get_studio_tunnel_status()["state"] == "off"


def test_start_studio_tunnel_both_protocols_fail_registration(monkeypatch):
    attempts = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            attempts.append(protocol)

        def start(self):
            self.url = "https://words.trycloudflare.com"

        def wait_for_ready(self, timeout):
            return None

        def stop(self):
            pass

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    assert ct.start_studio_tunnel(8080) is None
    assert attempts == [None, "http2"]
    assert ct._active_tunnel is None


def test_start_studio_tunnel_aborts_retry_on_concurrent_shutdown(monkeypatch):
    attempts = []

    class _Stub:
        def __init__(
            self,
            port,
            binary,
            protocol = None,
            origin_host = "localhost",
        ):
            self.url = None
            attempts.append(protocol)

        def start(self):
            self.url = "https://words.trycloudflare.com"

        def wait_for_ready(self, timeout):
            with ct._active_lock:
                ct._active_tunnel = None
            return None

        def stop(self):
            pass

    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _Stub)
    assert ct.start_studio_tunnel(8080) is None
    assert attempts == [None]
    assert ct._active_tunnel is None


def _func_param_defaults(source, func_name):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            args = node.args.args
            defaults = node.args.defaults
            offset = len(args) - len(defaults)
            out = {}
            for i, d in enumerate(defaults):
                if isinstance(d, ast.Constant):
                    out[args[offset + i].arg] = d.value
            return out
    return {}


def _argparse_default(source, option):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument" and node.args:
                a0 = node.args[0]
                if isinstance(a0, ast.Constant) and a0.value == option:
                    for kw in node.keywords:
                        if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                            return kw.value.value
    return None


def test_run_server_cloudflare_default_off():
    defaults = _func_param_defaults(_RUN_PY.read_text(encoding = "utf-8"), "run_server")
    assert "cloudflare" in defaults
    assert defaults["cloudflare"] is None


def test_argparse_cloudflare_default_off():
    assert _argparse_default(_RUN_PY.read_text(encoding = "utf-8"), "--cloudflare") is None


def test_verify_global_reachability_marks_private_address_unreachable():
    src = _RUN_PY.read_text(encoding = "utf-8")
    tree = ast.parse(src)
    func_src = next(
        ast.get_source_segment(src, n)
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_verify_global_reachability"
    )
    captured = []
    ns = {
        "_public_reachable": None,
        "_url_scheme": "http",
        "_stdout_color_ok": lambda: False,
        "is_wildcard_host": lambda _host: False,
        "_url_host": lambda host: host,
        "print": lambda *a, **k: captured.append(" ".join(str(x) for x in a)),
    }
    exec(compile(func_src, "<verify_global_reachability>", "exec"), ns)
    ns["_verify_global_reachability"]("192.168.1.10", 8888)

    assert ns["_public_reachable"] is False
    assert "private/LAN address" in "\n".join(captured)


def test_run_server_registers_tunnel_atexit_backstop():
    src = _RUN_PY.read_text(encoding = "utf-8")
    assert "atexit.register(close_studio_tunnel_lifecycle)" in src


def _run_print_cloudflare_line(
    monkeypatch,
    *,
    cloudflare_url,
    public_reachable,
    cloudflare_requested = False,
    cloudflare_flag = True,
    secure = False,
    loopback_host = "127.0.0.1",
    color = False,
):
    """Exec _print_cloudflare_line without importing run.py's heavy deps."""
    src = _RUN_PY.read_text(encoding = "utf-8")
    tree = ast.parse(src)
    func_src = next(
        ast.get_source_segment(src, n)
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_print_cloudflare_line"
    )
    stub = types.ModuleType("startup_banner")
    stub.stdout_supports_color = lambda: color
    monkeypatch.setitem(sys.modules, "startup_banner", stub)
    captured: list[str] = []
    ns = {
        "_cloudflare_url": cloudflare_url,
        "_public_reachable": public_reachable,
        "_cloudflare_requested": cloudflare_requested,
        "_cloudflare_pending": False,
        "_cloudflare_flag": cloudflare_flag,
        "print": lambda *a, **k: captured.append(" ".join(str(x) for x in a)),
    }
    exec(compile(func_src, "<print_cloudflare_line>", "exec"), ns)
    ns["_print_cloudflare_line"](secure = secure, loopback_host = loopback_host)
    return "\n".join(captured)


def test_cloudflare_line_reworded_when_public_unreachable(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch, cloudflare_url = "https://x.trycloudflare.com", public_reachable = False
    )
    assert "Use the secure link access via Cloudflare instead: https://x.trycloudflare.com" in out


def test_cloudflare_line_default_wording_when_reachable(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch, cloudflare_url = "https://x.trycloudflare.com", public_reachable = True
    )
    assert "Secure link access via Cloudflare: https://x.trycloudflare.com" in out
    assert "Use the secure link" not in out


def test_cloudflare_line_default_wording_when_unknown(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch, cloudflare_url = "https://x.trycloudflare.com", public_reachable = None
    )
    assert "Secure link access via Cloudflare: https://x.trycloudflare.com" in out
    assert "Use the secure link" not in out


def test_cloudflare_line_states_inactive_when_enabled_but_not_requested(monkeypatch):
    out = _run_print_cloudflare_line(monkeypatch, cloudflare_url = None, public_reachable = False)
    assert "Cloudflare tunnel: OFF for this mode" in out
    assert "local network only" in out


def test_cloudflare_line_warns_when_public_url_up(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = "https://x.trycloudflare.com",
        public_reachable = True,
        cloudflare_requested = True,
    )
    assert "Secure link access via Cloudflare: https://x.trycloudflare.com" in out
    assert "Cloudflare tunnel: ON" in out
    assert "PUBLIC" in out
    assert "--no-cloudflare" in out
    assert "raw port is also publicly reachable" in out
    assert "local network only" not in out


def test_cloudflare_line_secure_mode_suppresses_public_warning(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = "https://x.trycloudflare.com",
        public_reachable = True,
        cloudflare_requested = True,
        secure = True,
    )
    assert "Secure link access via Cloudflare: https://x.trycloudflare.com" in out
    assert "Cloudflare tunnel: ON" not in out


def test_cloudflare_line_states_disabled_when_off(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = False,
        cloudflare_requested = False,
        cloudflare_flag = False,
    )
    assert "Cloudflare tunnel: OFF" in out
    assert "local network only" in out


def test_cloudflare_line_labels_unset_as_default(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = False,
        cloudflare_requested = False,
        cloudflare_flag = None,
    )
    assert "Cloudflare tunnel: OFF (default)" in out
    assert "--no-cloudflare" not in out


def test_cloudflare_line_labels_explicit_no_cloudflare(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = False,
        cloudflare_requested = False,
        cloudflare_flag = False,
    )
    assert "Cloudflare tunnel: OFF (--no-cloudflare)" in out


def test_cloudflare_line_states_failed_when_requested_but_no_url(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = False,
        cloudflare_requested = True,
        cloudflare_flag = True,
    )
    assert "requested but failed to start" in out
    assert "local network only" in out


def test_cloudflare_line_off_does_not_claim_local_only_when_unknown(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = None,
        cloudflare_requested = False,
        cloudflare_flag = False,
    )
    assert "Cloudflare tunnel: OFF" in out
    assert "Raw port reachability was not verified" in out
    assert "local network only" not in out


def test_cloudflare_line_failed_does_not_claim_local_only_when_unknown(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = None,
        cloudflare_requested = True,
        cloudflare_flag = True,
    )
    assert "requested but failed to start" in out
    assert "Raw port reachability was not verified" in out
    assert "local network only" not in out


@pytest.mark.parametrize(
    "cloudflare_requested,cloudflare_flag,expected",
    [
        (True, True, "requested but failed to start"),
        (False, True, "Cloudflare tunnel: OFF for this mode"),
        (False, False, "Cloudflare tunnel: OFF"),
    ],
)
def test_cloudflare_line_unknown_warns_with_loopback_host(
    monkeypatch, cloudflare_requested, cloudflare_flag, expected
):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = None,
        cloudflare_requested = cloudflare_requested,
        cloudflare_flag = cloudflare_flag,
        loopback_host = "::1",
        color = True,
    )
    assert expected in out
    assert "bind ::1" in out
    assert "bind 127.0.0.1" not in out
    assert "\033[38;5;215;1m" in out


def test_cloudflare_line_off_does_not_claim_local_only_when_publicly_reachable(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = True,
        cloudflare_requested = False,
        cloudflare_flag = False,
    )
    assert "Cloudflare tunnel: OFF" in out
    assert "reachable from the public internet" in out
    assert "local network only" not in out


def test_cloudflare_line_failed_does_not_claim_local_only_when_publicly_reachable(monkeypatch):
    out = _run_print_cloudflare_line(
        monkeypatch,
        cloudflare_url = None,
        public_reachable = True,
        cloudflare_requested = True,
        cloudflare_flag = True,
    )
    assert "requested but failed to start" in out
    assert "reachable from the public internet" in out
    assert "local network only" not in out


def test_download_retries_a_transient_failure(monkeypatch, tmp_path):
    import urllib.error
    import urllib.request

    attempts = []

    class _Resp:
        _sent = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n = -1):
            if self._sent:
                return b""
            self._sent = True
            return b"payload"

    def flaky_urlopen(req, timeout = None):
        attempts.append(req.full_url)
        if len(attempts) < 3:
            raise urllib.error.URLError("connection reset")
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    dest = tmp_path / "cloudflared"
    assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is True
    assert len(attempts) == 3
    assert dest.read_bytes() == b"payload"


def test_download_gives_up_and_says_so(monkeypatch, tmp_path, caplog):
    import logging
    import urllib.error
    import urllib.request

    def refused(req, timeout = None):
        raise urllib.error.HTTPError(req.full_url, 503, "unavailable", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    dest = tmp_path / "cloudflared"
    with caplog.at_level(logging.WARNING, logger = ct.__name__):
        assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is False
    assert not dest.exists() and not list(tmp_path.glob("cloudflared.tmp-*"))
    assert "could not download cloudflared" in caplog.text


def test_download_does_not_retry_a_timeout(monkeypatch, tmp_path):
    import urllib.error
    import urllib.request

    attempts = []

    def slow(req, timeout = None):
        attempts.append(req.full_url)
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr(urllib.request, "urlopen", slow)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    assert ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf") is False
    assert len(attempts) == 1


def test_download_does_not_retry_a_permanent_4xx(monkeypatch, tmp_path):
    """A 404 for this platform's asset repeats on retry, so retrying only delays the launch."""
    import urllib.error
    import urllib.request

    calls = []
    slept = []

    def missing(req, timeout = None):
        calls.append(timeout)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", missing)
    monkeypatch.setattr(ct.time, "sleep", own_thread_sleep(slept.append))
    assert ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf") is False
    assert len(calls) == 1
    assert slept == []


def test_download_still_retries_a_5xx(monkeypatch, tmp_path):
    import io
    import urllib.error
    import urllib.request

    calls = []

    def flaky(req, timeout = None):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", None, None)
        return io.BytesIO(b"cloudflared-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    dest = tmp_path / "cf"
    assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is True
    assert dest.read_bytes() == b"cloudflared-bytes"
    assert len(calls) == 2


def test_download_retries_a_429(monkeypatch, tmp_path):
    import io
    import urllib.error
    import urllib.request

    calls = []

    def throttled(req, timeout = None):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", None, None)
        return io.BytesIO(b"cloudflared-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", throttled)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    dest = tmp_path / "cf"
    assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is True
    assert dest.read_bytes() == b"cloudflared-bytes"
    assert len(calls) == 2


def test_download_does_not_retry_an_unresolvable_host(monkeypatch, tmp_path):
    import socket
    import urllib.error
    import urllib.request

    calls = []
    slept = []

    def offline(req, timeout = None):
        calls.append(timeout)
        raise urllib.error.URLError(
            socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided")
        )

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    monkeypatch.setattr(ct.time, "sleep", own_thread_sleep(slept.append))
    assert ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf") is False
    assert len(calls) == 1
    assert slept == []


def test_download_retries_a_temporary_resolver_failure(monkeypatch, tmp_path):
    import io
    import socket
    import urllib.error
    import urllib.request

    calls = []

    def resolving(req, timeout = None):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.URLError(
                socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
            )
        return io.BytesIO(b"cloudflared-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", resolving)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    dest = tmp_path / "cf"
    assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is True
    assert dest.read_bytes() == b"cloudflared-bytes"
    assert len(calls) == 2


def test_download_does_not_retry_a_chain_it_cannot_verify(monkeypatch, tmp_path):
    """A stale CA bundle, wrong clock or TLS proxy is configuration that retrying cannot fix."""
    import urllib.error
    import urllib.request

    calls = []
    slept = []

    def unverifiable(req, timeout = None):
        calls.append(timeout)
        raise urllib.error.URLError(
            ssl.SSLCertVerificationError(
                1, "[SSL: CERTIFICATE_VERIFY_FAILED] self-signed certificate"
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", unverifiable)
    monkeypatch.setattr(ct.time, "sleep", own_thread_sleep(slept.append))
    assert ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf") is False
    assert len(calls) == 1
    assert slept == []


def test_download_retries_a_tls_stream_that_broke_mid_body(monkeypatch, tmp_path):
    """A TLS stream broken mid-body is a dead transfer; its partial file must not be published."""
    import io
    import urllib.request

    calls = []

    class Truncated(io.BytesIO):
        def read(self, size = -1):
            if not self.tell():
                return super().read(size)
            raise ssl.SSLError(1, "[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] bad record mac")

    def flaky(req, timeout = None):
        calls.append(timeout)
        return Truncated(b"half-a-") if len(calls) == 1 else io.BytesIO(b"cloudflared-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    dest = tmp_path / "cf"
    assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is True
    assert dest.read_bytes() == b"cloudflared-bytes"
    assert len(calls) == 2
    assert list(tmp_path.glob("cf.tmp-*")) == []


def test_download_does_not_retry_an_unwritable_cache(monkeypatch, tmp_path):
    import tempfile
    import urllib.request

    slept = []
    opened = []
    monkeypatch.setattr(ct.time, "sleep", own_thread_sleep(slept.append))
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: opened.append(1))

    # Raised rather than chmod'd: a read-only directory still accepts writes on Windows.
    def denied(*a, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", denied)
    assert ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf") is False
    assert slept == []
    assert opened == []


@pytest.mark.parametrize("fails_on", ["write", "close", "publish"])
def test_download_does_not_retry_a_disk_that_fills_mid_transfer(monkeypatch, tmp_path, fails_on):
    """Full-disk errors surface at write, close or rename; a retry gains no space."""
    import io
    import pathlib
    import urllib.request

    calls = []
    slept = []

    def responding(req, timeout = None):
        calls.append(timeout)
        return io.BytesIO(b"cloudflared-bytes")

    class _FullDisk:
        name = str(tmp_path / "cf.tmp-full")

        def __enter__(self):
            pathlib.Path(self.name).write_bytes(b"cloudflared-bytes")
            return self

        def __exit__(self, *a):
            self.close()
            return False

        def _no_space(self):
            raise OSError(errno.ENOSPC, "No space left on device")

        def write(self, data):
            if fails_on == "write":
                self._no_space()

        def close(self):
            if fails_on == "close":
                self._no_space()

    monkeypatch.setattr(urllib.request, "urlopen", responding)
    monkeypatch.setattr(ct.time, "sleep", own_thread_sleep(slept.append))
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", lambda **k: _FullDisk())
    if fails_on == "publish":

        def full_rename(src, dst):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(ct.os, "replace", full_rename)
    assert ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf") is False
    assert len(calls) == 1
    assert slept == []


def test_download_retries_an_empty_body(monkeypatch, tmp_path):
    import io
    import urllib.request

    calls = []

    def truncated(req, timeout = None):
        calls.append(timeout)
        return io.BytesIO(b"" if len(calls) == 1 else b"cloudflared-bytes")

    monkeypatch.setattr(urllib.request, "urlopen", truncated)
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    dest = tmp_path / "cf"
    assert ct._download("https://github.com/cloudflare/cloudflared/x", dest) is True
    assert dest.read_bytes() == b"cloudflared-bytes"
    assert len(calls) == 2


def test_download_does_not_retry_when_a_reset_unwinds_into_a_full_disk(monkeypatch, tmp_path):
    """The disk is still full on retry, so the full-disk error must not be retried."""
    import pathlib
    import tempfile
    import urllib.request

    calls = []
    slept = []

    class _Reset:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n = -1):
            raise ConnectionResetError(errno.ECONNRESET, "Connection reset by peer")

    class _FullOnClose:
        name = str(tmp_path / "cf.tmp-reset")

        def __enter__(self):
            pathlib.Path(self.name).write_bytes(b"partial")
            return self

        def __exit__(self, *a):
            raise OSError(errno.ENOSPC, "No space left on device")

        def write(self, data):
            pass

    def responding(req, timeout = None):
        calls.append(timeout)
        return _Reset()

    monkeypatch.setattr(urllib.request, "urlopen", responding)
    monkeypatch.setattr(ct.time, "sleep", own_thread_sleep(slept.append))
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", lambda **k: _FullOnClose())
    assert ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf") is False
    assert len(calls) == 1
    assert slept == []


def test_download_retries_share_one_deadline(monkeypatch, tmp_path):
    import urllib.request

    clock = [1000.0]
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct.time, "sleep", own_thread_sleep(lambda s: clock.__setitem__(0, clock[0] + s))
    )
    timeouts = []

    def stalls_then_resets(req, timeout = None):
        timeouts.append(timeout)
        clock[0] += 59.0
        raise ConnectionResetError("peer reset")

    monkeypatch.setattr(urllib.request, "urlopen", stalls_then_resets)
    assert (
        ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf", timeout = 60)
        is False
    )
    assert timeouts == [60.0]


def test_download_later_attempts_get_only_the_remaining_time(monkeypatch, tmp_path):
    import urllib.request

    clock = [1000.0]
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct.time, "sleep", own_thread_sleep(lambda s: clock.__setitem__(0, clock[0] + s))
    )
    timeouts = []

    def quick_resets(req, timeout = None):
        timeouts.append(round(timeout, 1))
        clock[0] += 10.0
        raise ConnectionResetError("peer reset")

    monkeypatch.setattr(urllib.request, "urlopen", quick_resets)
    assert (
        ct._download("https://github.com/cloudflare/cloudflared/x", tmp_path / "cf", timeout = 60)
        is False
    )
    assert timeouts == [60.0, 48.5, 35.5]


def test_edge_addresses_try_ipv4_when_ipv6_records_come_first(monkeypatch):
    import socket as socket_module

    resolved = [
        (socket_module.AF_INET6, 1, 6, "", ("2606:4700::6810:e684", 443, 0, 0)),
        (socket_module.AF_INET6, 1, 6, "", ("2606:4700::6810:e784", 443, 0, 0)),
        (socket_module.AF_INET, 1, 6, "", ("104.16.230.132", 443)),
        (socket_module.AF_INET, 1, 6, "", ("104.16.231.132", 443)),
    ]
    monkeypatch.setattr(socket_module, "getaddrinfo", lambda *_a, **_kw: resolved)
    assert ct._edge_addresses() == ["2606:4700::6810:e684", "104.16.230.132"]


def test_edge_addresses_keep_one_frontend_when_only_ipv4_resolves(monkeypatch):
    import socket as socket_module

    resolved = [
        (socket_module.AF_INET, 1, 6, "", ("104.16.230.132", 443)),
        (socket_module.AF_INET, 1, 6, "", ("104.16.231.132", 443)),
    ]
    monkeypatch.setattr(socket_module, "getaddrinfo", lambda *_a, **_kw: resolved)
    assert ct._edge_addresses() == ["104.16.230.132"]


def test_edge_probe_notes_why_the_edge_did_not_answer(monkeypatch):
    _fake_edge(monkeypatch, b"", connect_error = "Network is unreachable")
    assert ct._probe_edge("2606:4700::6810:e684", "words.trycloudflare.com") is None
    assert ct._last_probe() == (
        "edge 2606:4700::6810:e684 unreachable (OSError: Network is unreachable)"
    )

    _fake_edge(monkeypatch, _edge_response(b"530 Origin Unreachable", b"error code: 1033"))
    assert ct._probe_edge("104.16.0.1", "words.trycloudflare.com") is False
    assert ct._last_probe() == "edge 104.16.0.1 answered HTTP 530 without Studio's health reply"


def test_verify_public_url_logs_why_it_failed(monkeypatch, caplog):
    def probe(
        address,
        host,
        _timeout = None,
    ):
        ct._note_probe(f"edge {address} unreachable (OSError: Network is unreachable)")
        return None

    def handler(req):
        raise OSError("Temporary failure in name resolution")

    clock = [0.0]
    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["104.16.0.1"])
    monkeypatch.setattr(ct, "_probe_edge", probe)
    monkeypatch.setattr(ct, "_wait_for_dns", lambda *a, **kw: None)
    monkeypatch.setattr(ct.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        ct.time, "sleep", own_thread_sleep(lambda s: clock.__setitem__(0, clock[0] + s))
    )
    _patch_urlopen(monkeypatch, handler)
    with caplog.at_level(logging.WARNING, logger = ct.__name__):
        assert ct.verify_public_url("https://words.trycloudflare.com", timeout = 3) is False
    messages = [r.getMessage() for r in caplog.records if "did not verify" in r.getMessage()]
    assert messages == [
        "Cloudflare URL https://words.trycloudflare.com did not verify within 3s: "
        "edge probe: edge 104.16.0.1 unreachable (OSError: Network is unreachable); "
        "hostname probe: OSError: Temporary failure in name resolution"
    ]


def test_verify_public_url_logs_a_wrong_answer_from_the_hostname(monkeypatch, caplog):
    _patch_urlopen(monkeypatch, lambda req: _FakeResponse(b"<html>error 1033</html>"))
    monkeypatch.setattr(ct.time, "sleep", lambda _s: None)
    with caplog.at_level(logging.WARNING, logger = ct.__name__):
        assert ct.verify_public_url("https://words.trycloudflare.com", timeout = 0.05) is False
    messages = [r.getMessage() for r in caplog.records if "did not verify" in r.getMessage()]
    assert len(messages) == 1
    assert "edge probe: could not resolve trycloudflare.com" in messages[0]
    assert "hostname probe: HTTP 200 without Studio's health reply" in messages[0]


class _SlowNameTunnel:
    made: list = []

    def __init__(self, *_args, **_kwargs):
        self.url, self.error, self.running = "https://words.trycloudflare.com", None, True
        self.made.append(self)

    def start(self):
        pass

    def wait_for_ready(self, _timeout):
        return self.url

    def is_running(self):
        return self.running

    def stop(self):
        self.running = False
        return True

    def set_on_exit(self, _callback):
        pass

    def _publish_if_running(self, callback):
        callback()
        return True


@pytest.fixture
def slow_name(monkeypatch):
    monkeypatch.setattr(_SlowNameTunnel, "made", [])
    monkeypatch.setattr(ct, "ensure_cloudflared", lambda: "/bin/cloudflared")
    monkeypatch.setattr(ct, "CloudflareTunnel", _SlowNameTunnel)
    monkeypatch.setattr(ct, "verify_public_url", lambda _url: False)
    monkeypatch.setattr(ct, "_edge_addresses", lambda: ["2606:4700::1", "104.16.0.1"])
    monkeypatch.setattr(ct, "_ADDRESS_POLL_DELAY", 0.0)
    monkeypatch.setattr(ct, "_name_exists", lambda _host: True)
    yield _SlowNameTunnel.made
    ct.stop_studio_tunnel()


def test_a_slow_name_keeps_the_same_tunnel_until_it_answers(monkeypatch, slow_name):
    # One good answer, then an error again: only two good ones in a row count.
    answers = iter([None, False, None, True, None, False, None, True, None, True])
    seen, waits = [], []

    def _probe(_address, host, *_a):
        seen.append((host, ct.get_studio_tunnel_status()))
        return next(answers)

    monkeypatch.setattr(ct, "_probe_edge", _probe)
    url = ct.start_studio_tunnel(8080, address_wait = 60, on_address_wait = lambda: waits.append(1))
    assert url == "https://words.trycloudflare.com"
    assert next(answers, "all asked") == "all asked"
    assert len(slow_name) == 1 and slow_name[0].running and waits == [1]
    assert {host for host, _status in seen} == {"words.trycloudflare.com"}
    assert all(
        s["state"] == "starting" and s["waiting_for_address"] and s["url"] is None for _h, s in seen
    )
    status = ct.get_studio_tunnel_status()
    assert (status["state"], status["waiting_for_address"]) == ("online", False)


@pytest.mark.parametrize("doh", ["answers", "blocked"])
def test_the_edge_is_not_asked_for_a_name_that_does_not_exist_yet(monkeypatch, slow_name, doh):
    exists, asked = iter([False, False, True, True]), []

    def _name_exists(_host):
        if doh == "blocked":
            raise OSError("no route")
        return next(exists)

    def _probe(_address, host, *_a):
        asked.append(host)
        return host == "words.trycloudflare.com"

    monkeypatch.setattr(ct, "_name_exists", _name_exists)
    monkeypatch.setattr(ct, "_probe_edge", _probe)
    assert ct.start_studio_tunnel(8080, address_wait = 60) == "https://words.trycloudflare.com"
    early = [] if doh == "blocked" else ["trycloudflare.com"] * 4
    assert asked == early + ["words.trycloudflare.com"] * 4


def test_a_stop_ends_the_wait_for_a_slow_name(monkeypatch, slow_name):
    monkeypatch.setattr(ct, "_ADDRESS_POLL_DELAY", 60.0)
    monkeypatch.setattr(ct, "_probe_edge", lambda *_a: pytest.fail("asked after a stop"))
    waiting, result = _real_threading.Event(), []
    worker = _real_threading.Thread(
        target = lambda: result.append(
            ct.start_studio_tunnel(8080, address_wait = 600, on_address_wait = waiting.set)
        )
    )
    worker.start()
    assert waiting.wait(10)

    def _slow_stop():
        worker.join(10)
        slow_name[0].running = False
        return True

    slow_name[0].stop = _slow_stop
    ct.stop_studio_tunnel()
    assert not worker.is_alive() and result == [None] and not slow_name[0].running
    status = ct.get_studio_tunnel_status()
    assert (status["state"], status["error"], status["waiting_for_address"]) == ("off", None, False)


@pytest.mark.parametrize("reason", ["deadline", "blocked", "exited"])
def test_the_wait_for_a_slow_name_ends_as_an_error(monkeypatch, slow_name, reason):
    asked = []

    def _probe(*_a):
        asked.append(1)
        slow_name[0].running = reason != "exited"
        return None if reason == "blocked" else False

    monkeypatch.setattr(ct, "_probe_edge", _probe)
    wait = 0.2 if reason == "deadline" else 600
    assert ct.start_studio_tunnel(8080, address_wait = wait) is None
    status = ct.get_studio_tunnel_status()
    assert (status["state"], status["error"]) == ("error", "Cloudflare URL was not reachable")
    assert status["waiting_for_address"] is False and len(slow_name) == 1
    if reason == "blocked":
        assert len(asked) == 2 * ct._ADDRESS_MAX_UNREACHABLE


def test_a_stop_during_the_wait_is_the_only_one_that_closes_the_tunnel(monkeypatch, slow_name):
    monkeypatch.setattr(ct, "_ADDRESS_POLL_DELAY", 60.0)
    waiting, closers = _real_threading.Event(), []
    worker = _real_threading.Thread(
        target = lambda: ct.start_studio_tunnel(8080, address_wait = 600, on_address_wait = waiting.set)
    )
    worker.start()
    assert waiting.wait(10)
    slow_name[0].stop = lambda: closers.append(_real_threading.current_thread()) or True
    ct.stop_studio_tunnel()
    worker.join(10)
    assert closers == [_real_threading.current_thread()]


def test_a_stop_while_the_url_is_checked_is_the_only_one_that_closes_the_tunnel(
    monkeypatch, slow_name
):
    checking, closers = _real_threading.Event(), []

    def _verify(_url):
        checking.set()
        ct._cancel_retry.wait(10)
        return False

    monkeypatch.setattr(ct, "verify_public_url", _verify)
    worker = _real_threading.Thread(target = lambda: ct.start_studio_tunnel(8080, address_wait = 600))
    worker.start()
    assert checking.wait(10)

    def _stop():
        closers.append(_real_threading.current_thread())
        worker.join(10)
        return True

    slow_name[0].stop = _stop
    ct.stop_studio_tunnel()
    worker.join(10)
    assert closers == [_real_threading.current_thread()]


@pytest.mark.parametrize("refusal", ["502 Bad Gateway", "403 Forbidden"])
def test_the_wait_goes_through_the_proxy_when_the_edge_is_not_reachable(
    monkeypatch, slow_name, refusal
):
    import http.server
    import urllib.request

    asked = []

    class _Proxy(http.server.BaseHTTPRequestHandler):
        def do_CONNECT(self):
            asked.append(self.path)
            code, reason = refusal.split(" ", 1)
            self.send_response(int(code), reason)
            self.end_headers()

        def log_message(self, *_a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Proxy)
    _real_threading.Thread(target = server.serve_forever, daemon = True).start()
    proxy = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"https": proxy})
    monkeypatch.setattr(urllib.request, "_opener", None)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)
    monkeypatch.setattr(ct, "_probe_edge", lambda *_a: None)
    real_probe = ct._probe_hostname
    monkeypatch.setattr(
        ct, "_probe_hostname", lambda url: (True, "") if len(asked) >= 9 else real_probe(url)
    )
    try:
        url = ct.start_studio_tunnel(8080, address_wait = 60)
    finally:
        server.shutdown()
        server.server_close()
    blocked = refusal.startswith("403")
    assert url == (None if blocked else "https://words.trycloudflare.com")
    assert len(asked) == (ct._ADDRESS_MAX_UNREACHABLE if blocked else 9)


@pytest.mark.parametrize("code, expected", [(530, False), (502, False), (403, None), (407, None)])
def test_a_proxy_block_page_is_not_a_slow_name(monkeypatch, code, expected):
    import urllib.error
    import urllib.request

    def _open(req, **_kw):
        raise urllib.error.HTTPError(req.full_url, code, "answer", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", _open)
    assert ct._probe_hostname("https://words.trycloudflare.com")[0] is expected


def test_without_a_wait_a_slow_name_still_fails_at_once(monkeypatch, slow_name):
    monkeypatch.setattr(ct, "_probe_edge", lambda *_a: pytest.fail("waited"))
    assert ct.start_studio_tunnel(8080) is None
    assert ct.get_studio_tunnel_status()["error"] == "Cloudflare URL was not reachable"
