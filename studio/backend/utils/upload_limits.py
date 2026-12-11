# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared Unsloth upload/request size limits."""

from __future__ import annotations

import os
from typing import Any

UPLOAD_LIMIT_SETTING_KEY = "max_upload_size_mb"
DEFAULT_UPLOAD_LIMIT_MB = 500
MIN_UPLOAD_LIMIT_MB = 1
MAX_UPLOAD_LIMIT_MB = 8192
_BYTES_PER_MB = 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 10 * _BYTES_PER_MB
STT_AUDIO_RAW_MAX_BYTES = 25 * _BYTES_PER_MB
AUDIO_INPUT_MAX_BYTES = 200 * _BYTES_PER_MB
VIDEO_INPUT_REFERENCE_MAX_BYTES = 32 * _BYTES_PER_MB
# One input photo for image-to-3D; the mesh output is never uploaded, only generated.
THREE_D_INPUT_IMAGE_MAX_BYTES = 32 * _BYTES_PER_MB
STT_AUDIO_B64_MAX_CHARS = ((STT_AUDIO_RAW_MAX_BYTES + 2) // 3) * 4
STT_AUDIO_JSON_MAX_BYTES = STT_AUDIO_B64_MAX_CHARS + 64 * 1024
VIDEO_INPUT_REFERENCE_B64_MAX_CHARS = ((VIDEO_INPUT_REFERENCE_MAX_BYTES + 2) // 3) * 4
VIDEO_INPUT_REFERENCE_JSON_MAX_BYTES = VIDEO_INPUT_REFERENCE_B64_MAX_CHARS + 64 * 1024

LIBRARY_UPLOAD_MAX_BYTES = 512 * _BYTES_PER_MB
# One clip or up to 121 frames for the video restyle workflow.
VIDEO_RESTYLE_UPLOAD_MAX_BYTES = 512 * _BYTES_PER_MB
# One file into a chat's sandbox folder, the Library's per-file cap.
SANDBOX_UPLOAD_MAX_BYTES = LIBRARY_UPLOAD_MAX_BYTES

LOCAL_SEED_UPLOAD_MAX_BYTES = 100 * _BYTES_PER_MB
LOCAL_SEED_UPLOAD_MAX_LABEL = "100MB"
UNSTRUCTURED_RECIPE_UPLOAD_MAX_BYTES = 500 * _BYTES_PER_MB
UNSTRUCTURED_RECIPE_UPLOAD_MAX_LABEL = "500MB"
UNSTRUCTURED_RECIPE_UPLOAD_TOTAL_MAX_BYTES = 1024 * _BYTES_PER_MB
UNSTRUCTURED_RECIPE_UPLOAD_TOTAL_MAX_LABEL = "1GB"


def _coerce_upload_limit_mb(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed < MIN_UPLOAD_LIMIT_MB or parsed > MAX_UPLOAD_LIMIT_MB:
        return None
    return parsed


def default_upload_limit_mb() -> int:
    env_value = _coerce_upload_limit_mb(os.environ.get("UNSLOTH_STUDIO_MAX_BODY_MB"))
    return env_value or DEFAULT_UPLOAD_LIMIT_MB


def validate_upload_limit_mb(value: Any) -> int:
    parsed = _coerce_upload_limit_mb(value)
    if parsed is None:
        raise ValueError(
            f"Upload limit must be a whole number from {MIN_UPLOAD_LIMIT_MB} to {MAX_UPLOAD_LIMIT_MB} MB."
        )
    return parsed


def get_upload_limit_mb() -> int:
    try:
        from storage.studio_db import get_app_setting
        from utils.account_context import OWNER, run_as
        stored = run_as(OWNER, get_app_setting, UPLOAD_LIMIT_SETTING_KEY, None)
    except Exception:
        stored = None
    return _coerce_upload_limit_mb(stored) or default_upload_limit_mb()


def set_upload_limit_mb(value: Any) -> int:
    parsed = validate_upload_limit_mb(value)
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({UPLOAD_LIMIT_SETTING_KEY: parsed})
    return parsed


def upload_limit_bytes(limit_mb: int | None = None) -> int:
    return (limit_mb if limit_mb is not None else get_upload_limit_mb()) * _BYTES_PER_MB


def get_upload_limit_bytes() -> int:
    return upload_limit_bytes()


AUDIO_INPUT_MAX_UPLOAD_MB_ENV = "UNSLOTH_STUDIO_AUDIO_MAX_UPLOAD_MB"


def audio_input_max_bytes(limit_mb: int | None = None) -> int | None:
    """Audio page upload cap: the upload setting, never under AUDIO_INPUT_MAX_BYTES.
    UNSLOTH_STUDIO_AUDIO_MAX_UPLOAD_MB sets it exactly; 0 means no cap (None)."""
    raw = os.environ.get(AUDIO_INPUT_MAX_UPLOAD_MB_ENV, "").strip()
    try:
        env_mb = int(raw) if raw else None
    except ValueError:
        env_mb = None
    if env_mb == 0:
        return None
    if env_mb is not None and env_mb > 0:
        return env_mb * _BYTES_PER_MB
    return max(AUDIO_INPUT_MAX_BYTES, upload_limit_bytes(limit_mb))


def upload_limit_label(limit_mb: int | None = None) -> str:
    return f"{limit_mb if limit_mb is not None else get_upload_limit_mb()}MB"


def get_upload_limit_label() -> str:
    return upload_limit_label()


def default_request_body_limit_bytes() -> int:
    """Default protected-route body cap for non-upload requests."""

    return default_upload_limit_mb() * _BYTES_PER_MB


def upload_request_limit_bytes(file_limit_bytes: int | None = None) -> int:
    """Request cap for upload routes, including multipart field overhead."""

    return (
        file_limit_bytes if file_limit_bytes is not None else get_upload_limit_bytes()
    ) + MULTIPART_OVERHEAD_BYTES
