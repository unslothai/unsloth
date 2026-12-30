# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import Field

from studio_mcp import profile
from studio_mcp import jobs, loading
from studio_mcp.caller import current_caller
from studio_mcp.job_kinds import RECIPE_ROUTES
from studio_mcp.media import ReturnMedia
from studio_mcp.outputs import JobStatus, RecipeError, RecipeResult
from studio_mcp.tools import READ_ONLY, WRITES, as_dict, opt_text, route_json


async def get_job(
    kind: Literal[
        "video", "recipe", "export", "training", "diffusion_training", "load", "download"
    ],
    id: Optional[str] = None,
    wait_s: Annotated[
        int,
        Field(
            ge = 0,
            le = loading.WAIT_S_LIMIT,
            description = (
                "Seconds to wait for the job to finish or move on, 0 to 240. "
                "50 stays under Codex's 60 s default tool timeout; above that, raise the client's timeout."
            ),
        ),
    ] = 0,
    ctx: Optional[Context] = None,
    rows: Annotated[Optional[int], Field(ge = 1, le = 500)] = None,
    offset: Annotated[int, Field(ge = 0)] = 0,
    return_media: Annotated[
        ReturnMedia,
        Field(
            description = 'For a completed video: "inline" (default) its thumbnail; "preview" its first frame '
            'at preview_px; "link" no picture. The MP4 itself is always a link.'
        ),
    ] = "inline",
    preview_px: Annotated[
        Optional[int],
        Field(ge = 32, le = 1024, description = "Long side of a video preview in pixels; default 1024."),
    ] = None,
) -> ToolResult:
    """State of a job: give ``wait_s`` instead of polling. Without ``id``: the current or recent ones. ``rows`` and ``offset`` show a recipe's rows."""
    return await jobs.follow(
        current_caller(),
        kind,
        id,
        wait_s = wait_s,
        ctx = ctx,
        rows = rows,
        offset = offset,
        return_media = return_media,
        preview_px = preview_px,
    )


async def run_recipe(
    recipe: dict[str, Any],
    mode: Literal["validate", "preview", "full"] = "validate",
    rows: Annotated[
        Optional[int],
        Field(
            ge = 1,
            le = 200_000,
            description = "Rows to generate; default 5 for a preview, 1000 for a full run.",
        ),
    ] = None,
) -> RecipeResult:
    """Check a Data Recipe ("validate"), try it ("preview": a few rows) or run it ("full"); follow it with get_job(kind="recipe"). Recipes with a local MCP server or api_key_env run only in the UI."""
    if mode == "validate":
        payload = await route_json(
            "POST", f"{RECIPE_ROUTES}/validate", json_body = {"recipe": recipe}
        )
        payload = as_dict(payload)
        errors = [
            RecipeError.from_route(e, message = opt_text(e.get("message")) or "invalid")
            for e in payload.get("errors") or []
            if isinstance(e, dict)
        ]
        return RecipeResult(mode = mode, valid = payload.get("valid") is True, errors = errors)
    if rows is None:
        rows = 5 if mode == "preview" else 1000
    run = {"execution_type": mode, "rows": rows, "run_config": {"buffer_size": rows}}
    created = await route_json(
        "POST",
        f"{RECIPE_ROUTES}/jobs",
        json_body = {"recipe": recipe, "run": run},
    )
    job_id = opt_text(created.get("job_id")) if isinstance(created, dict) else None
    if job_id is None:
        raise ToolError("Unsloth Studio did not start the recipe")
    return RecipeResult(mode = mode, job_id = job_id)


# A recipe can send host secrets.
FACTS = {"run_recipe": {profile.SENDS_HOST_SECRETS}}

TOOLS = ((run_recipe, WRITES), (get_job, READ_ONLY, JobStatus.model_json_schema()))
