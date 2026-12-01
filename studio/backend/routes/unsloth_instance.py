# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``GET /v1/unsloth/capabilities``: tells a peer Unsloth whether it may hand this instance its tools."""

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

    # Whether this reply is cached decides where tools run: a peer that picks up a stale answer
    # after the host started with --disable-tools would still hand its tools over. Nothing between
    # here and that peer can tell how old the answer is, so nothing may keep one.
    response.headers["Cache-Control"] = "no-store"

    # --disable-tools vetoes enable_tools, so the peer must keep running its own.
    return build_handshake(studio_version = str(STUDIO_VERSION), tools = get_tool_policy() is not False)
