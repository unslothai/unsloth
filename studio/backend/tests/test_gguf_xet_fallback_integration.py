# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF chat downloads go through the Xet-to-HTTP helper; companions stay best-effort."""

from __future__ import annotations

import sys
import threading
import types as _types
from pathlib import Path
from unittest.mock import patch

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

# Prefer the real structlog so a bare stub never leaks to modules that log at import.
_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)
try:
    import structlog  # noqa: F401
except ImportError:
    sys.modules["structlog"] = _types.ModuleType("structlog")
try:
    import httpx  # noqa: F401
except ImportError:
    _httpx_stub = _types.ModuleType("httpx")
    for _exc in (
        "ConnectError",
        "TimeoutException",
        "ReadTimeout",
        "ReadError",
        "RemoteProtocolError",
        "CloseError",
        "HTTPError",
        "RequestError",
        "HTTPStatusError",
    ):
        setattr(_httpx_stub, _exc, type(_exc, (Exception,), {}))
    _httpx_stub.Response = type("Response", (), {})
    _httpx_stub.Request = type("Request", (), {})
    _httpx_stub.Timeout = type("Timeout", (), {"__init__": lambda self, *a, **k: None})
    _httpx_stub.Client = type(
        "Client",
        (),
        {
            "__init__": lambda self, **k: None,
            "__enter__": lambda self: self,
            "__exit__": lambda self, *a: None,
        },
    )
    sys.modules.setdefault("httpx", _httpx_stub)

from huggingface_hub import constants as hf_constants

from core.inference.llama_cpp import LlamaCppBackend
from utils.hf_xet_fallback import DownloadStallError

REPO = "unsloth/vision-GGUF"


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    return tmp_path


def _build_cache(
    root: Path,
    repo_id: str,
    files: dict[str, int],
    sha: str = "a" * 40,
) -> Path:
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    (repo_dir / "blobs").mkdir(parents = True, exist_ok = True)
    snap = repo_dir / "snapshots" / sha
    snap.mkdir(parents = True, exist_ok = True)
    for rel, size in files.items():
        (snap / rel).write_bytes(b"\0" * size)
    return snap


def test_companion_routes_through_helper(hf_cache):
    _build_cache(hf_cache, REPO, {"mmproj-vision-F16.gguf": 1})
    backend = LlamaCppBackend()
    captured = {}

    def fake_helper(
        repo_id,
        filename,
        token = None,
        **kwargs,
    ):
        captured["filename"] = filename
        captured["cancel_event"] = kwargs.get("cancel_event")
        return f"/fake/{filename}"

    with (
        patch("huggingface_hub.list_repo_files", lambda *a, **k: ["mmproj-vision-F16.gguf"]),
        patch("core.inference.llama_cpp.hf_hub_download_with_xet_fallback", fake_helper),
    ):
        out = backend._download_mmproj(hf_repo = REPO, hf_token = None)

    assert out == "/fake/mmproj-vision-F16.gguf"
    # _cancel_event lets /unload abort the download.
    assert captured["cancel_event"] is backend._cancel_event


def test_companion_swallows_terminal_stall_to_none(hf_cache):
    _build_cache(hf_cache, REPO, {"mmproj-vision-F16.gguf": 1})
    backend = LlamaCppBackend()

    def stalling_helper(
        repo_id,
        filename,
        token = None,
        **kwargs,
    ):
        raise DownloadStallError("both transports stalled")

    with (
        patch("huggingface_hub.list_repo_files", lambda *a, **k: ["mmproj-vision-F16.gguf"]),
        patch("core.inference.llama_cpp.hf_hub_download_with_xet_fallback", stalling_helper),
    ):
        out = backend._download_mmproj(hf_repo = REPO, hf_token = None)

    assert out is None, "a companion download is best-effort; a terminal stall must not raise"


def test_companion_cancelled_skips_download(hf_cache):
    _build_cache(hf_cache, REPO, {"mmproj-vision-F16.gguf": 1})
    backend = LlamaCppBackend()
    backend._cancel_event.set()
    called = {"n": 0}

    def helper(
        repo_id,
        filename,
        token = None,
        **kwargs,
    ):
        called["n"] += 1
        return "/should-not-happen"

    with (
        patch("huggingface_hub.list_repo_files", lambda *a, **k: ["mmproj-vision-F16.gguf"]),
        patch("core.inference.llama_cpp.hf_hub_download_with_xet_fallback", helper),
    ):
        out = backend._download_mmproj(hf_repo = REPO, hf_token = None)

    assert out is None
    assert called["n"] == 0, "a cancelled load must not start a companion download"


def test_a_chat_gguf_download_waits_out_a_network_blip(tmp_path, monkeypatch):
    import utils.hf_xet_fallback as shim

    monkeypatch.delenv("UNSLOTH_XET_STALL_TIMEOUT", raising = False)
    monkeypatch.setattr(
        "utils.hf_cache_settings.get_hf_cache_paths",
        lambda: _types.SimpleNamespace(hub_cache = tmp_path),
    )
    files = ["Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", "Q4_K_M/m-Q4_K_M-00002-of-00002.gguf"]
    stall_timeouts = {}

    def seam(repo_id, filename, token, **kwargs):
        stall_timeouts[filename] = kwargs.get("stall_timeout")
        return str(tmp_path / filename)

    with (
        patch("huggingface_hub.list_repo_files", lambda *a, **k: files),
        patch(
            "huggingface_hub.get_paths_info",
            lambda _repo, paths, **_k: [_types.SimpleNamespace(path = p, size = 4) for p in paths],
        ),
        patch("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None),
        patch("core.inference.llama_cpp.download_free_bytes", lambda _path: 1 << 40),
        patch.object(shim, "_shared_hf_hub_download_with_xet_fallback", seam),
    ):
        LlamaCppBackend()._download_gguf(hf_repo = "unsloth/m-GGUF", hf_variant = "Q4_K_M")

    assert stall_timeouts == dict.fromkeys(files, 300.0)


def test_every_download_entry_point_shares_the_data_patience(tmp_path, monkeypatch):
    import utils.hf_xet_fallback as shim
    from utils.hf_cache_settings import get_hf_cache_paths

    monkeypatch.delenv("UNSLOTH_XET_STALL_TIMEOUT", raising = False)
    seen = {}
    monkeypatch.setattr(
        shim,
        "_shared_snapshot_download_with_xet_fallback",
        lambda repo_id, **kw: seen.setdefault("snapshot", kw.get("stall_timeout")),
    )
    monkeypatch.setattr(shim, "_load_shared", lambda: False)
    monkeypatch.setattr(
        shim,
        "_degraded_start_watchdog",
        lambda **kw: seen.setdefault("watchdog", kw.get("stall_timeout")),
    )
    shim.snapshot_download_with_xet_fallback("unsloth/m", cache_dir = str(tmp_path))
    shim.start_watchdog(repo_ids = ["unsloth/m"], on_stall = print)
    seen["worker env"] = float(get_hf_cache_paths().child_env({})["UNSLOTH_XET_STALL_TIMEOUT"])
    assert seen == dict.fromkeys(["snapshot", "watchdog", "worker env"], 300.0)

    monkeypatch.setenv("UNSLOTH_XET_STALL_TIMEOUT", "900")
    assert float(get_hf_cache_paths().child_env({})["UNSLOTH_XET_STALL_TIMEOUT"]) == 900.0
