# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Launch a Colab GPU and link it. Owner-only, UI session only."""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from core import colab_launcher
from models.colab_launch import ColabCapability, ColabLaunchJob, ColabLaunchRequest, ColabSession
from routes.linked_instances import _require_owner_ui

router = APIRouter(dependencies = [Depends(_require_owner_ui)])


@router.get("/capability", response_model = ColabCapability)
async def colab_capability():
    return await asyncio.to_thread(colab_launcher.capability)


@router.get(
    "/launch",
    response_model = Optional[ColabLaunchJob],
)
async def colab_launch_status():
    return colab_launcher.current_job()


@router.post("/launch", response_model = ColabLaunchJob)
async def colab_launch(payload: ColabLaunchRequest):
    try:
        return await asyncio.to_thread(colab_launcher.start_launch, payload.gpu, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.post(
    "/launch/cancel",
    response_model = Optional[ColabLaunchJob],
)
async def colab_launch_cancel():
    return colab_launcher.cancel_launch()


@router.get("/sessions", response_model = list[ColabSession])
async def colab_sessions():
    return await asyncio.to_thread(colab_launcher.list_sessions)


@router.post("/sessions/{session}/stop")
async def colab_stop(session: str):
    try:
        await asyncio.to_thread(colab_launcher.stop_session, session)
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = "Colab session not found") from exc
    except colab_launcher.LaunchError as exc:
        raise HTTPException(status_code = 502, detail = str(exc)) from exc
    return {"stopped": True}
