# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One GitHub CDN 504 once made a CUDA host install the CPU build."""

from __future__ import annotations

import io
import sys
import threading
import urllib.error
from pathlib import Path

import pytest

_STUDIO = Path(__file__).resolve().parents[2]
if str(_STUDIO) not in sys.path:
    sys.path.insert(0, str(_STUDIO))

import install_sd_cpp_prebuilt as sdmod  # noqa: E402


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake(monkeypatch, outcomes):
    calls = []

    def urlopen(req, timeout = 300.0):
        url = getattr(req, "full_url", req)
        calls.append(url)
        out = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if isinstance(out, BaseException):
            raise out
        return _Resp(out)

    monkeypatch.setattr(sdmod.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return calls


def _http(code):
    return urllib.error.HTTPError("https://example.invalid/a.zip", code, "x", None, None)


def test_transient_504_is_retried_then_succeeds(tmp_path, monkeypatch):
    calls = _fake(monkeypatch, [_http(504), _http(502), b"payload"])
    dest = tmp_path / "a.zip"
    sdmod._download("https://example.invalid/a.zip", dest)
    assert dest.read_bytes() == b"payload"
    assert len(calls) == 3


def test_socket_error_and_429_are_retried(tmp_path, monkeypatch):
    calls = _fake(monkeypatch, [urllib.error.URLError("reset"), _http(429), b"ok"])
    dest = tmp_path / "a.zip"
    sdmod._download("https://example.invalid/a.zip", dest)
    assert dest.read_bytes() == b"ok" and len(calls) == 3


@pytest.mark.parametrize("code", [403, 404])
def test_permanent_4xx_is_raised_without_retry(tmp_path, monkeypatch, code):
    calls = _fake(monkeypatch, [_http(code), b"never"])
    with pytest.raises(urllib.error.HTTPError) as err:
        sdmod._download("https://example.invalid/a.zip", tmp_path / "a.zip")
    assert err.value.code == code and len(calls) == 1


def test_persistent_5xx_raises_after_all_attempts(tmp_path, monkeypatch):
    calls = _fake(monkeypatch, [_http(504)])
    with pytest.raises(urllib.error.HTTPError) as err:
        sdmod._download("https://example.invalid/a.zip", tmp_path / "a.zip")
    assert err.value.code == 504 and len(calls) == sdmod._DOWNLOAD_ATTEMPTS


def test_a_stall_that_used_the_whole_timeout_is_not_retried(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    calls = []

    def urlopen(req, timeout = 300.0):
        calls.append(req)
        clock[0] += timeout
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr(sdmod.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(urllib.error.URLError):
        sdmod._download("https://example.invalid/a.zip", tmp_path / "a.zip", timeout = 30.0)
    assert len(calls) == 1


class _Line(_Resp):
    """Sends a little per read, as a slow line does."""

    def __init__(
        self,
        data,
        on_read = lambda: None,
    ):
        super().__init__(data)
        self.on_read = on_read

    def read1(self, n = -1):
        self.on_read()
        return super().read1(min(n, 64 * 1024))


@pytest.fixture
def first_install(tmp_path, monkeypatch):
    """No engine yet; the release offers one archive that arrives through ``serve``."""
    from core.inference import sd_cpp_backend as bk

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(bk, "find_sd_cpp_binary", lambda: None)
    monkeypatch.setattr(bk, "find_sd_server_binary", lambda: None)
    monkeypatch.setattr(bk, "refused_build_reason", lambda *a: None)
    monkeypatch.setattr(bk, "_native_start_failure", None)
    asset = {"name": "bundle.zip", "browser_download_url": "https://example.invalid/bundle.zip"}
    release = {"assets": [asset], sdmod._SHIPPED_KEY: True}
    monkeypatch.setattr(
        sdmod, "_resolve_with_fallback", lambda *a, **kw: ("test", release, asset["name"])
    )
    replies = []

    def serve(on_read):
        def urlopen(req, timeout):
            replies.append(_Line(bytes(2 * 1024 * 1024), on_read))
            return replies[-1]

        monkeypatch.setattr(sdmod.urllib.request, "urlopen", urlopen)

    def stopped_cleanly():
        assert len(replies) == 1 and 0 < replies[0].tell() < 2 * 1024 * 1024
        folder = sdmod.default_install_dir()
        assert [p.name for p in folder.iterdir()] == [sdmod.OWNERSHIP_MARKER]
        assert bk.last_native_start_failure() is None and not bk._tree_installing
        return True

    return bk, serve, stopped_cleanly


@pytest.mark.parametrize("ensure", ["ensure_sd_server_binary", "ensure_sd_cpp_binary"])
def test_cancel_on_the_images_page_stops_the_first_engine_download(first_install, ensure):
    from core.inference import chat_swap_kv

    bk, serve, stopped_cleanly = first_install
    serve(
        lambda: chat_swap_kv.cancel_preparing_loads("image", None, any_account = True, load_token = "a")
    )
    with chat_swap_kv.preparing_load("image", "b") as other:
        with chat_swap_kv.preparing_load("image", "a"):
            with pytest.raises(bk.SdCppCancelled, match = "^Diffusion load was cancelled.$"):
                getattr(bk, ensure)()
        assert not other.cancelled
    assert stopped_cleanly()


def test_a_cancelled_video_load_stops_the_engine_download(first_install):
    from core.inference import video_sd_cpp

    bk, serve, stopped_cleanly = first_install
    cancel = threading.Event()
    serve(cancel.set)
    with pytest.raises(bk.SdCppCancelled), bk.install_stops_when(cancel.is_set):
        video_sd_cpp._find_binary(None, allow_install = True, card = None)
    assert stopped_cleanly()


def test_a_cancelled_restyle_setup_stops_the_engine_download(first_install, monkeypatch):
    from core.inference import video_restyle_setup

    bk, serve, stopped_cleanly = first_install
    monkeypatch.setattr(bk, "_install_allowed", lambda: True)
    cancel = threading.Event()
    serve(cancel.set)
    with pytest.raises(bk.SdCppCancelled):
        video_restyle_setup._ensure_engine(cancel)
    assert stopped_cleanly()


@pytest.mark.parametrize("server", ["not runnable", "fails to start", "lost after the download"])
def test_cancel_stops_the_engine_download_of_a_load_whose_server_failed(
    first_install, monkeypatch, server
):
    from core.inference.diffusion_families import detect_family

    bk, serve, stopped_cleanly = first_install
    cancel = threading.Event()
    serve(cancel.set)

    class BadServer:
        def __init__(self, binary):
            pass

        def start(self, *a, **k):
            raise RuntimeError("sd-server broken")

        def stop(self):
            pass

    fetched = []
    runnable = {
        "not runnable": lambda: False,
        "fails to start": lambda: True,
        "lost after the download": lambda: not fetched,
    }[server]
    monkeypatch.setattr(bk, "_server_binary_runnable", lambda *a, **k: runnable())
    monkeypatch.setattr(bk, "find_sd_server_binary", lambda: "/x/sd-server")
    monkeypatch.setattr(bk, "_install_allowed", lambda: True)
    monkeypatch.setattr(bk, "SdCppServer", BadServer)
    strikes = []
    monkeypatch.setattr(
        bk, "note_unlaunchable_accelerator_build", lambda *a, **k: strikes.append(a)
    )
    b = bk.SdCppDiffusionBackend()
    monkeypatch.setattr(b, "_asset_specs", lambda *a, **k: [])
    monkeypatch.setattr(b, "_set_expected_bytes", lambda *a, **k: None)
    monkeypatch.setattr(
        b, "_fetch_assets", lambda *a, **k: fetched.append(1) or {"diffusion_model": "/m/z.gguf"}
    )
    fam = detect_family("z-image")
    repo = "unsloth/Z-Image-Turbo-GGUF"
    b._load_token = 1
    b._loading = bk._SdLoading(repo_id = repo, base_repo = fam.base_repo)
    b._run_load(
        repo_id = repo,
        gguf_filename = "z.gguf",
        base = fam.base_repo,
        fam = fam,
        hf_token = None,
        _load_token = 1,
        _cancel_event = cancel,
    )
    assert stopped_cleanly()
    assert bool(fetched) == (server != "not runnable")
    assert not strikes and b._loading.error is None and b._pending_server is None


def test_a_cancelled_load_does_not_wait_for_the_install_of_another_one(first_install):
    bk, _serve, _stopped = first_install
    cancel, held, done = threading.Event(), threading.Event(), threading.Event()

    def other():
        with bk._install_lock:
            held.set()
            done.wait(20)

    thread = threading.Thread(target = other)
    thread.start()
    try:
        held.wait(5)
        threading.Timer(0.1, cancel.set).start()
        with pytest.raises(bk.SdCppCancelled), bk.install_stops_when(cancel.is_set):
            bk.ensure_sd_server_binary()
        assert not done.is_set()
    finally:
        done.set()
        thread.join()


def test_an_install_without_a_load_reads_the_whole_archive(tmp_path, monkeypatch):
    _fake(monkeypatch, [b"payload" * 1000])
    checks = []
    sdmod._download("https://example.invalid/a.zip", tmp_path / "a.zip")
    sdmod._download(
        "https://example.invalid/a.zip",
        tmp_path / "b.zip",
        check_cancelled = lambda: checks.append(1),
    )
    assert (
        (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes() == b"payload" * 1000
    )
    assert checks
