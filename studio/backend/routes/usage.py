# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from pydantic import Field

from auth.authentication import get_current_subject
from core.inference.api_monitor import api_monitor
from routes import auth
from routes.providers import cached_catalog_prices
from storage.usage_report import save_model_price, usage_csv, usage_report
from storage.profile_stats_db import MAX_TZ_OFFSET_MINUTES
from utils.lazy_model import BaseModel

# Keyless callers must not learn key names.
router = APIRouter(
    dependencies = [Depends(auth._require_a_credential_of_its_own("Reading token usage"))]
)

UsageRange = Literal["24h", "7d", "30d", "90d"]
UsageSource = Literal["", "chats", "api", "unsloth"]
UsdPerMillion = Annotated[float, Field(ge = 0, le = 1_000_000, allow_inf_nan = False)]


class ModelPriceUpdate(BaseModel):
    input: UsdPerMillion
    output: UsdPerMillion
    cache_read: Optional[UsdPerMillion] = None


class ModelPriceRequest(BaseModel):
    model: str = Field(min_length = 1, max_length = 1024)
    price: Optional[ModelPriceUpdate]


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
        "catalog": cached_catalog_prices()[0],
    }


@router.get("")
def get_usage(
    range: UsageRange = "30d",
    options: dict[str, Any] = Depends(_options),
    current_subject: str = Depends(get_current_subject),
) -> dict[str, Any]:
    updated = cached_catalog_prices()[1]
    return {
        **usage_report(range, subject = current_subject, **options),
        "recording": api_monitor.enabled,
        "pricesUpdatedAt": int(updated * 1000) if updated else None,
    }


@router.put("/price", status_code = 204)
def set_model_price(
    payload: ModelPriceRequest, _current_subject: str = Depends(get_current_subject)
) -> None:
    price = payload.price
    save_model_price(payload.model, price.model_dump(exclude_none = True) if price else None)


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
