# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import sys
import types

import pytest
import structlog

from loggers.config import _CurrentStdoutLogger
from loggers.stream_encoding import encodable, make_std_streams_encoding_safe

TEXT = "diffusion.load_failed: weights \u2192 cache \u2713 \U0001f680 C:\\Users\\J\u00f6rg"


def _cp1252():
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(
        raw, encoding = "cp1252", errors = "strict", newline = "\n", write_through = True
    )


class _NoReconfigure:
    encoding = "cp1252"
    errors = "strict"

    def __init__(self):
        self.out = []

    def write(self, s):
        s.encode(self.encoding)
        self.out.append(s)

    def flush(self):
        pass


def test_a_cp1252_stdout_escapes_instead_of_raising(monkeypatch):
    raw, stream = _cp1252()
    monkeypatch.setattr(sys, "stdout", stream)
    with pytest.raises(UnicodeEncodeError):
        print(TEXT, file = stream)
    make_std_streams_encoding_safe()
    assert stream.encoding == "cp1252" and stream.errors == "backslashreplace"
    print(TEXT, file = stream)
    out = raw.getvalue().decode("cp1252")
    assert "\\u2192" in out and "\\U0001f680" in out
    assert "J\u00f6rg" in out


def test_structlogs_default_print_logger_survives(monkeypatch):
    raw, stream = _cp1252()
    monkeypatch.setattr(sys, "stdout", stream)
    make_std_streams_encoding_safe()
    structlog.PrintLogger(file = stream).msg(TEXT)
    assert b"diffusion.load_failed" in raw.getvalue()


def test_the_studio_logger_escapes_on_a_stream_it_cannot_reconfigure(monkeypatch):
    stream = _NoReconfigure()
    monkeypatch.setattr(sys, "stdout", stream)
    make_std_streams_encoding_safe()
    _CurrentStdoutLogger().error(TEXT)
    assert "\\u2192" in "".join(stream.out)


def test_utf8_streams_are_left_alone(monkeypatch):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(
        raw, encoding = "utf-8", errors = "strict", newline = "\n", write_through = True
    )
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    make_std_streams_encoding_safe()
    assert stream.encoding == "utf-8" and stream.errors == "strict"
    _CurrentStdoutLogger().info(TEXT)
    assert raw.getvalue().decode("utf-8") == TEXT + "\n"
    assert encodable(TEXT, stream) == TEXT


def test_a_load_failure_is_stamped_even_when_its_log_line_cannot_print(monkeypatch):
    from core.inference import diffusion as D

    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    backend = D.DiffusionBackend()
    monkeypatch.setattr(
        backend, "validate_load_request", lambda *a, **k: types.SimpleNamespace(name = "flux.1")
    )
    monkeypatch.setattr(
        D,
        "detect_family_for_pick",
        lambda *a, **k: types.SimpleNamespace(name = "flux.1", single_file_is_pipeline = False),
    )
    monkeypatch.setattr(D, "_assert_base_repo_accessible", lambda *a, **k: None)
    monkeypatch.setattr(
        D.DiffusionBackend, "_estimate_download_bytes", staticmethod(lambda *a, **k: (0, []))
    )

    def _fail(*a, **k):
        raise RuntimeError("weights \u2192 gone")

    monkeypatch.setattr(D.DiffusionBackend, "_prefetch_files", _fail)

    class _Cp1252Logger:
        def error(self, *a, **k):
            "\u2192".encode("cp1252")

        def __getattr__(self, name):
            return lambda *a, **k: None

    monkeypatch.setattr(D, "logger", _Cp1252Logger())
    backend._loading = D._LoadingState(repo_id = "org/model", base_repo = "")
    backend._run_load(
        repo_id = "org/model", gguf_filename = None, hf_token = None, _load_token = backend._load_token
    )
    assert "gone" in (backend.load_progress().get("error") or "")


def test_a_c_locale_surrogateescape_stdout_is_made_safe(monkeypatch):
    """ascii with surrogateescape still raises on ordinary non-ASCII text."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(
        raw, encoding = "ascii", errors = "surrogateescape", newline = "\n", write_through = True
    )
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    make_std_streams_encoding_safe()
    assert stream.errors == "backslashreplace"
    structlog.PrintLogger(file = stream).msg(TEXT)
    assert "\\u2192" in raw.getvalue().decode("ascii")


def test_a_wrapper_reporting_utf8_over_a_narrow_stream_still_escapes(monkeypatch):
    """The stream claims utf-8 over cp1252, so the retry must fall back to ASCII."""
    stream = _NoReconfigure()
    stream.encoding = "utf-8"
    stream.write = lambda s, _out = stream.out: (s.encode("cp1252"), _out.append(s))
    monkeypatch.setattr(sys, "stdout", stream)
    _CurrentStdoutLogger().info(TEXT)
    assert "\\u2192" in "".join(stream.out)


def test_a_partly_escapable_message_on_a_mislabelled_stream_still_prints(monkeypatch):
    """cp1252 over cp437: the euro sign passes the cp1252 escape but not cp437."""
    stream = _NoReconfigure()
    stream.write = lambda s, _out = stream.out: (s.encode("cp437"), _out.append(s))
    monkeypatch.setattr(sys, "stdout", stream)
    _CurrentStdoutLogger().info("price \u20ac \u2192 0")
    assert "".join(stream.out) == "price \\u20ac \\u2192 0\n"
