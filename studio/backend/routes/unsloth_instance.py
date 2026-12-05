# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from auth.authentication import get_current_subject
from core.inference.remote_unsloth import build_handshake

router = APIRouter()


@router.get("/capabilities")
async def read_instance_capabilities(
    response: Response, current_subject: str = Depends(get_current_subject)
):
    from main import STUDIO_VERSION
    from state.tool_policy import get_tool_policy

    # Never cache: a stale "tools on" reply would keep handing tools to a peer after --disable-tools.
    response.headers["Cache-Control"] = "no-store"

    return build_handshake(studio_version = str(STUDIO_VERSION), tools = get_tool_policy() is not False)
