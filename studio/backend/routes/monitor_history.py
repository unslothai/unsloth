# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import StrictBool

from auth import policy
from auth.authentication import get_current_subject
from core import monitor_history
from storage.monitor_history_db import DETAIL_STEP_S, SUMMARY_KEEP_S
from utils.lazy_model import BaseModel


async def _require_owner(current_subject: str = Depends(get_current_subject)) -> None:
    # Speeds cover every account's requests, so only the owner reads them.
    await policy.require_owner()


router = APIRouter(dependencies = [Depends(_require_owner)])


class MonitorHistoryPayload(BaseModel):
    enabled: StrictBool


@router.get("/settings")
def get_history_settings() -> dict[str, Any]:
    return monitor_history.status()


@router.put("/settings")
def update_history_settings(payload: MonitorHistoryPayload) -> dict[str, Any]:
    monitor_history.set_history_enabled(payload.enabled)
    return monitor_history.status()


@router.get("")
def get_history(
    window_s: int = Query(3600, ge = DETAIL_STEP_S, le = SUMMARY_KEEP_S),
    points: int = Query(400, ge = 10, le = 1000),
) -> dict[str, Any]:
    return monitor_history.load_history(window_s, points)


@router.delete("")
def delete_history() -> dict[str, Any]:
    monitor_history.clear_history()
    return monitor_history.status()
