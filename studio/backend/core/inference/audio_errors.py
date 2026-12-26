# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re


AUDIO_UNSUPPORTED_CODE = "audio_unsupported_backend"
AUDIO_RUNTIME_ERROR_CODE = "audio_runtime_error"

_MAX_RUNTIME_DETAIL_CHARS = 300
# Keeps URLs for redact_log_text; must not match family:name.
_ABSOLUTE_PATH_RE = re.compile(
    r"(?P<url>\b(?:https?|wss?|ftp)://[^\s\"'`,;]+)"
    r"|(?<![\w/])(?:file://)?(?:/|[A-Za-z]:[\\/]|\\\\)[^\s\"'`,;]+"
)


class AudioGenerationCancelledError(RuntimeError):
    """A retryable cancellation, not HTTP 500."""


class AudioBackendUnsupportedError(RuntimeError):
    def __init__(
        self,
        detail: str,
        *,
        hint: str | None = None,
    ):
        self.detail = detail
        self.hint = hint
        super().__init__(detail if not hint else f"{detail} {hint}")

    @property
    def message(self) -> str:
        return self.args[0] if self.args else self.detail


class AudioRuntimeError(RuntimeError):
    """The runtime's text may name a path or token: send it to clients only via audio_runtime_http_error."""

    def __init__(
        self,
        detail: str,
        *,
        status: int | None = None,
    ):
        self.detail = detail
        self.status = status
        super().__init__(detail)


def _redacted_line(text: str) -> str:
    from utils.log_redaction import redact_log_text

    cleaned = redact_log_text(str(text or ""))
    cleaned = _ABSOLUTE_PATH_RE.sub(_path_tail, cleaned)
    return " ".join(cleaned.split())


def sanitize_runtime_detail(text: str) -> str:
    cleaned = _redacted_line(text)
    if len(cleaned) > _MAX_RUNTIME_DETAIL_CHARS:
        cleaned = cleaned[: _MAX_RUNTIME_DETAIL_CHARS - 3].rstrip() + "..."
    return cleaned


def sanitize_runtime_tail(text: str, limit: int = 280) -> str:
    """Redacts before the cut, so nothing is left half-redacted."""
    cleaned = _redacted_line(text)
    if len(cleaned) > limit:
        cleaned = "..." + cleaned[-(limit - 3) :].split(" ", 1)[-1]
    return cleaned


def _path_tail(match: "re.Match[str]") -> str:
    if match.group("url"):
        return match.group("url")
    tail = match.group(0).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return tail or "..."


def audio_runtime_http_error(
    error: AudioRuntimeError, fallback: str = "An internal error occurred"
) -> tuple[int, str]:
    status = error.status
    if status == 503:
        code = 503
    elif status is not None and 400 <= status < 500:
        code = 400
    else:
        code = 500
    return code, sanitize_runtime_detail(error.detail) or fallback
