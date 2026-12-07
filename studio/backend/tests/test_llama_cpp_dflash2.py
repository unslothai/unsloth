# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pins dflash2 -> --spec-type draft-dflash2: probing, canonicalization and launch flags."""

from __future__ import annotations

import sys
import types as _types
from importlib.util import find_spec as _find_spec
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)

_structlog_stub = _types.ModuleType("structlog")
_structlog_stub.get_logger = lambda *a, **k: __import__("logging").getLogger("stub")
sys.modules.setdefault("structlog", _structlog_stub)

if "httpx" not in sys.modules and _find_spec("httpx") is None:
    _httpx_stub = _types.ModuleType("httpx")
    for _exc in (
        "ConnectError",
        "TimeoutException",
        "ReadTimeout",
        "ReadError",
        "RemoteProtocolError",
        "CloseError",
    ):
        setattr(_httpx_stub, _exc, type(_exc, (Exception,), {}))
    _httpx_stub.Timeout = type("T", (), {"__init__": lambda s, *a, **k: None})
    _httpx_stub.Response = type("Response", (), {})
    _httpx_stub.Client = type(
        "C",
        (),
        {
            "__init__": lambda s, **kw: None,
            "__enter__": lambda s: s,
            "__exit__": lambda s, *a: None,
        },
    )
    sys.modules["httpx"] = _httpx_stub

import pytest

from core.inference.llama_cpp import (
    LlamaCppBackend,
    _TARGET_ROLLBACK_SPEC_TYPES,
    _canonicalize_spec_mode,
    _dflash_capability,
    _dflash_spec_type,
    _extra_args_requests_dflash,
    _extra_args_requests_separate_draft,
)


def _clear_caps_cache():
    with LlamaCppBackend._capability_cache_lock:
        LlamaCppBackend._capability_cache.clear()
        LlamaCppBackend._capability_retry_after.clear()
        LlamaCppBackend._reasoning_budget_value_cache.clear()


def _probe(tmp_path, monkeypatch, help_text):
    """Probe a real file whose --help is answered by a patched subprocess.run (works on Windows)."""
    name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    binary = tmp_path / name
    binary.write_bytes(help_text.encode())

    def fake_run(cmd, **kwargs):
        return _types.SimpleNamespace(stdout = help_text, stderr = "", returncode = 0)

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", fake_run)
    _clear_caps_cache()
    try:
        return LlamaCppBackend.probe_server_capabilities(str(binary))
    finally:
        _clear_caps_cache()


class TestDflash2CapabilityProbe:
    def test_detects_draft_dflash2(self, tmp_path, monkeypatch):
        caps = _probe(
            tmp_path,
            monkeypatch,
            "--spec-type none,draft-mtp,draft-dflash,draft-dflash2,ngram-mod\n",
        )
        assert caps["supports_dflash"] is True
        assert caps["supports_dflash2"] is True

    def test_draft_dflash_alone_does_not_imply_dflash2(self, tmp_path, monkeypatch):
        caps = _probe(tmp_path, monkeypatch, "--spec-type none,draft-mtp,draft-dflash,ngram-mod\n")
        assert caps["supports_dflash"] is True
        assert caps["supports_dflash2"] is False

    def test_draft_dflash2_alone_does_not_imply_dflash(self, tmp_path, monkeypatch):
        # The draft-dflash boundary must not match inside draft-dflash2.
        caps = _probe(tmp_path, monkeypatch, "--spec-type none,draft-mtp,draft-dflash2,ngram-mod\n")
        assert caps["supports_dflash"] is False
        assert caps["supports_dflash2"] is True

    def test_missing_binary_reports_no_dflash2(self, tmp_path):
        _clear_caps_cache()
        caps = LlamaCppBackend.probe_server_capabilities(str(tmp_path / "absent-llama-server"))
        assert caps["found"] is False
        assert caps["supports_dflash2"] is False


class TestDflash2Canonicalization:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ("dflash2", "dflash2"),
            ("DFlash2", "dflash2"),
            ("draft-dflash2", "dflash2"),
            (" draft-dflash2 ", "dflash2"),
            ("draft-dflash", "dflash"),
            ("dflash", "dflash"),
        ],
    )
    def test_canonicalize(self, value, expected):
        assert _canonicalize_spec_mode(value) == expected

    def test_mode_helpers(self):
        assert _dflash_spec_type("dflash2") == "draft-dflash2"
        assert _dflash_spec_type("dflash") == "draft-dflash"
        assert _dflash_capability("dflash2") == "supports_dflash2"
        assert _dflash_capability("dflash") == "supports_dflash"

    def test_extra_args_draft_dflash2_counts_as_dflash_sidecar(self):
        extras = ["--spec-type", "draft-dflash2", "-md", "dflash-model.gguf"]
        assert _extra_args_requests_dflash(extras, env = {})
        assert _extra_args_requests_separate_draft(extras, env = {})
        assert "draft-dflash2" in _TARGET_ROLLBACK_SPEC_TYPES

    def test_settings_accept_dflash2(self):
        from utils.openai_auto_switch_settings import (
            DRAFT_N_MAX_SPEC_TYPES,
            SEPARATE_DRAFT_MODEL_SPEC_TYPES,
            VALID_SPECULATIVE_TYPES,
        )

        for value in ("dflash2", "draft-dflash2"):
            assert value in VALID_SPECULATIVE_TYPES
            assert value in DRAFT_N_MAX_SPEC_TYPES
            assert value in SEPARATE_DRAFT_MODEL_SPEC_TYPES


def _resolver_backend(monkeypatch, **caps_overrides):
    """Backend with a deterministic probe so the resolver is hermetic."""
    fake = {
        "found": True,
        "mtp_token": "draft-mtp",
        "supports_mtp": True,
        "supports_dspark": False,
        "supports_dflash": True,
        "supports_dflash2": True,
        "mtp_probe_inconclusive": False,
        "ngram_mod_flavor": "new",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    fake.update(caps_overrides)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: fake),
    )
    backend = LlamaCppBackend()
    backend._nextn_predict_layers = None
    return backend


def _build(backend, mode, sidecar, **kw):
    return backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = kw.pop("spec_draft_n_max", None),
        extra_args = kw.pop("extra_args", None),
        model_identifier = "unsloth/Qwen3.8-27B-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dflash_draft_path = sidecar,
        **kw,
    )


def _value_after(flags, name):
    return flags[flags.index(name) + 1]


class TestDflash2LaunchFlags:
    @pytest.mark.parametrize("mode", ["dflash2", "draft-dflash2"])
    def test_emits_model_draft_and_draft_dflash2(self, monkeypatch, tmp_path, mode):
        sidecar = tmp_path / "dflash-Qwen3.8-27B-Q8_0.gguf"
        sidecar.write_bytes(b"draft")
        backend = _resolver_backend(monkeypatch)
        flags = _build(backend, mode, str(sidecar))
        assert _value_after(flags, "--model-draft") == str(sidecar)
        assert flags.count("--spec-type") == 1
        assert _value_after(flags, "--spec-type") == "draft-dflash2"
        assert "--spec-draft-n-max" in flags
        assert backend.speculative_type == "draft-dflash2"
        assert backend.spec_drafter_kind == "dflash2"
        assert backend.requested_spec_mode == "dflash2"

    def test_explicit_depth_and_draft_device_pass_through(self, monkeypatch, tmp_path):
        sidecar = tmp_path / "dflash-model.gguf"
        sidecar.write_bytes(b"draft")
        backend = _resolver_backend(monkeypatch)
        flags = _build(backend, "dflash2", str(sidecar), spec_draft_n_max = 5, draft_device = "CUDA1")
        assert _value_after(flags, "--spec-draft-n-max") == "5"
        assert _value_after(flags, "--spec-draft-device") == "CUDA1"

    def test_dflash_still_emits_draft_dflash(self, monkeypatch, tmp_path):
        sidecar = tmp_path / "dflash-model.gguf"
        sidecar.write_bytes(b"draft")
        backend = _resolver_backend(monkeypatch)
        flags = _build(backend, "dflash", str(sidecar))
        assert _value_after(flags, "--spec-type") == "draft-dflash"
        assert backend.spec_drafter_kind == "dflash"

    def test_binary_without_draft_dflash2_falls_back(self, monkeypatch, tmp_path):
        sidecar = tmp_path / "dflash-model.gguf"
        sidecar.write_bytes(b"draft")
        # draft-dflash alone must not be used to satisfy a dflash2 request.
        backend = _resolver_backend(monkeypatch, supports_dflash2 = False)
        flags = _build(backend, "dflash2", str(sidecar))
        assert "--model-draft" not in flags
        assert "draft-dflash2" not in flags
        assert "--spec-default" in flags
        assert backend._spec_fallback_reason == "binary_no_mtp"
        assert backend.spec_drafter_kind == "dflash2"

    def test_missing_sidecar_falls_back(self, monkeypatch):
        backend = _resolver_backend(monkeypatch)
        flags = _build(backend, "dflash2", None)
        assert "--model-draft" not in flags
        assert "--spec-default" in flags
        assert backend._spec_fallback_reason == "drafter_not_found"

    def test_auto_keeps_draft_dflash(self, monkeypatch, tmp_path):
        sidecar = tmp_path / "dflash-model.gguf"
        sidecar.write_bytes(b"draft")
        backend = _resolver_backend(monkeypatch)
        flags = _build(backend, "auto", str(sidecar))
        assert _value_after(flags, "--spec-type") == "draft-dflash"

    def test_user_spec_type_in_extras_wins(self, monkeypatch, tmp_path):
        sidecar = tmp_path / "dflash-model.gguf"
        sidecar.write_bytes(b"draft")
        backend = _resolver_backend(monkeypatch)
        flags = _build(
            backend,
            "dflash2",
            str(sidecar),
            extra_args = ["--spec-type", "draft-dflash2", "-md", str(sidecar)],
        )
        assert flags == []
