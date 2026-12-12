# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth claw` controller routes: status, start, stop and the activity event stream."""

from __future__ import annotations

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import authenticated_via_api_key, get_current_subject

router = APIRouter()

_PING_S = 15.0


class StartRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    lease_id: str = Field(min_length = 8, max_length = 64)
    model: Optional[str] = Field(default = None, max_length = 512)
    full_access: bool = False


class StopRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    lease_id: Optional[str] = Field(default = None, max_length = 64)


def _require_owner(via_api_key: bool) -> None:
    """The claw acts as the owner with tools and the owner's bot: signed-in owner only, no API keys."""
    from utils.account_context import is_owner_context

    if via_api_key:
        raise HTTPException(
            status_code = 403, detail = "The claw can only be controlled from the Unsloth CLI or app."
        )
    if not is_owner_context():
        raise HTTPException(status_code = 403, detail = "Only the owner account can run the claw.")


def _service(request: Request):
    from core.claw.service import get_service
    return get_service(request.app)


@router.get("/status")
async def claw_status(
    request: Request,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _require_owner(via_api_key)
    return await asyncio.to_thread(_service(request).status)


@router.post("/start")
async def claw_start(
    payload: StartRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    from core.claw.service import ClawConflict, ClawNotConfigured

    _require_owner(via_api_key)
    if payload.full_access:
        from auth.policy import full_access_permitted
        if not full_access_permitted():
            raise HTTPException(
                status_code = 403, detail = "Full access is not allowed on this Studio."
            )
    try:
        return await _service(request).start(
            lease_id = payload.lease_id,
            owner_subject = current_subject,
            base_url = str(request.base_url),
            model = payload.model,
            full_access = payload.full_access,
        )
    except ClawConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    except ClawNotConfigured as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None


@router.post("/stop")
async def claw_stop(
    payload: StopRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    from core.claw.service import ClawConflict
    _require_owner(via_api_key)
    try:
        return await _service(request).stop(payload.lease_id)
    except ClawConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@router.get("/events")
async def claw_events(
    request: Request,
    lease_id: Optional[str] = Query(default = None, max_length = 64),
    after: int = Query(default = 0, ge = 0),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _require_owner(via_api_key)
    service = _service(request)
    queue = service.subscribe()
    backlog = service.recent_events(after)

    async def stream():
        try:
            for event in backlog:
                yield f"data: {json.dumps(event)}\n\n"
            while True:
                if await request.is_disconnected():
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout = _PING_S)
                except asyncio.TimeoutError:
                    event = {"type": "ping", "running": service.running}
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            service.unsubscribe(queue)

    return StreamingResponse(
        stream(),
        media_type = "text/event-stream",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
