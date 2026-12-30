# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from auth.authentication import get_current_subject
from core.inference.api_monitor import api_monitor
from routes import auth
from storage.api_usage_report import usage_csv, usage_report
from storage.profile_stats_db import MAX_TZ_OFFSET_MINUTES

# As the key list itself: a keyless caller must not learn the names of the keys.
router = APIRouter(
    dependencies = [Depends(auth._require_a_credential_of_its_own("Reading API usage"))]
)

UsageRange = Literal["24h", "7d", "30d", "90d"]


def _zone(
    tz_offset_minutes: int = Query(0, ge = -MAX_TZ_OFFSET_MINUTES, le = MAX_TZ_OFFSET_MINUTES),
    tz: str = Query("", max_length = 64),
) -> dict[str, Any]:
    return {"tz_offset_minutes": tz_offset_minutes, "tz_name": tz}


@router.get("")
def get_api_usage(
    range: UsageRange = "30d",
    zone: dict[str, Any] = Depends(_zone),
    current_subject: str = Depends(get_current_subject),
) -> dict[str, Any]:
    """The caller's API token usage, bucketed in the caller's timezone."""
    return {
        **usage_report(range, subject = current_subject, **zone),
        "recording": api_monitor.enabled,
    }


@router.get("/export")
def export_api_usage(
    range: UsageRange = "30d",
    zone: dict[str, Any] = Depends(_zone),
    current_subject: str = Depends(get_current_subject),
) -> Response:
    return Response(
        content = usage_csv(range, subject = current_subject, **zone),
        media_type = "text/csv; charset=utf-8",
        headers = {"Content-Disposition": f'attachment; filename="unsloth-api-usage-{range}.csv"'},
    )
