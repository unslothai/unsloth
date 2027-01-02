# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from auth.authentication import get_current_subject
from core.inference.api_monitor import api_monitor
from routes import auth
from storage.usage_report import usage_csv, usage_report
from storage.profile_stats_db import MAX_TZ_OFFSET_MINUTES

# Keyless callers must not learn key names.
router = APIRouter(
    dependencies = [Depends(auth._require_a_credential_of_its_own("Reading token usage"))]
)

UsageRange = Literal["24h", "7d", "30d", "90d"]
UsageSource = Literal["", "chats", "api", "unsloth"]


def _options(
    source: UsageSource = "",
    provider: str = Query("", max_length = 256),
    tz_offset_minutes: int = Query(0, ge = -MAX_TZ_OFFSET_MINUTES, le = MAX_TZ_OFFSET_MINUTES),
    tz: str = Query("", max_length = 64),
) -> dict[str, Any]:
    return {
        "source": source,
        "provider": provider,
        "tz_offset_minutes": tz_offset_minutes,
        "tz_name": tz,
    }


@router.get("")
def get_usage(
    range: UsageRange = "30d",
    options: dict[str, Any] = Depends(_options),
    current_subject: str = Depends(get_current_subject),
) -> dict[str, Any]:
    return {
        **usage_report(range, subject = current_subject, **options),
        "recording": api_monitor.enabled,
    }


@router.get("/export")
def export_usage(
    range: UsageRange = "30d",
    options: dict[str, Any] = Depends(_options),
    current_subject: str = Depends(get_current_subject),
) -> Response:
    return Response(
        content = usage_csv(range, subject = current_subject, **options),
        media_type = "text/csv; charset=utf-8",
        headers = {"Content-Disposition": f'attachment; filename="unsloth-token-usage-{range}.csv"'},
    )
