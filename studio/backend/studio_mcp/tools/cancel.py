# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Literal, Optional

from studio_mcp import profile
from studio_mcp import jobs
from studio_mcp.caller import current_caller
from studio_mcp.outputs import CancelResult
from studio_mcp.tools import DESTRUCTIVE

CancelKind = Literal[
    "training",
    "training_start",
    "diffusion_training",
    "export",
    "recipe",
    "image",
    "video",
    "audio",
    "chat",
    "dataset_download",
    "model_download",
    "load",
]


async def cancel(
    kind: CancelKind,
    id: Optional[str] = None,
    save: bool = True,
) -> CancelResult:
    """Stop work, such as kind "image" or "training": ``id``, or the current one."""
    return await jobs.cancel(current_caller(), kind, id, save)


FACTS = {"cancel": {profile.STOPS_WORK}}

TOOLS = ((cancel, DESTRUCTIVE),)
