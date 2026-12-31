# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
from typing import Any, Literal, Optional, Union

from fastmcp.exceptions import ToolError

from studio_mcp import profile
from studio_mcp import checkpoints, export_jobs
from studio_mcp.caller import Caller, current_caller
from studio_mcp.errors import tool_error
from studio_mcp.outputs import ExportJobRef
from studio_mcp.tools import EXPORT_STATUS, PUBLISHES, present, route_json

RUNNING = (
    "Another export is running. Unsloth Studio exports one at a time, so try again when it ends."
)


def checked_save_directory(value: str) -> str:
    """Only a folder under the exports folder; the route alone takes any host path."""
    text = value.strip()
    if not text:
        raise ToolError("save_directory must name a folder.")
    if text.startswith(("/", "\\", "~")) or re.match(r"^[A-Za-z]:", text):
        raise ToolError(
            "save_directory must be relative to Unsloth Studio's exports folder, not an absolute path."
        )
    if ".." in re.split(r"[\\/]", text):
        raise ToolError("save_directory must not contain '..'.")
    return text


async def _op(caller: Caller, path: str, body: dict[str, Any]) -> Any:
    result = await route_json("POST", path, caller = caller, json_body = body)
    if isinstance(result, dict) and result.get("success") is False:
        raise tool_error(result.get("message") or "The export step failed")
    return result


def _same_checkpoint(status: Any, path: str) -> bool:
    loaded = status.get("current_checkpoint") if isinstance(status, dict) else None
    if not isinstance(loaded, str) or not loaded:
        return False
    return os.path.realpath(loaded) == os.path.realpath(path)


async def export_model(
    checkpoint: str,
    format: Literal["gguf", "merged", "lora", "base"],
    save_directory: str,
    quantization_method: Union[str, list[str]] = "Q4_K_M",
    push_to_hub: bool = False,
    repo_id: Optional[str] = None,
    hf_token: Optional[str] = None,
    private: bool = True,
    max_seq_length: int = 2048,
    load_in_4bit: Optional[bool] = None,
    imatrix: bool = False,
) -> ExportJobRef:
    """Export a checkpoint named by list_training_runs(include_checkpoints=true); follow it with get_job(kind="export"). ``format``: "gguf" (``quantization_method``: one or a list; IQ quants need ``imatrix`` true), "merged" (16-bit), "lora" (adapter) or "base". ``save_directory``: a folder name. ``push_to_hub`` needs ``repo_id`` and ``hf_token``. One export at a time."""
    caller = current_caller()
    save_directory = checked_save_directory(save_directory)
    running = await route_json("GET", EXPORT_STATUS, caller = caller)
    if (isinstance(running, dict) and running.get("is_export_active")) or export_jobs.any_running():
        raise ToolError(RUNNING)
    found = await checkpoints.resolve(caller, checkpoint)
    token = hf_token or caller.hf_token or None
    load = {
        "checkpoint_path": found.path,
        "max_seq_length": max_seq_length,
        **present(load_in_4bit = load_in_4bit, hf_token = token),
    }
    body = {
        "save_directory": save_directory,
        "push_to_hub": push_to_hub,
        "private": private,
        **present(repo_id = repo_id or None, hf_token = token),
        **({"quantization_method": quantization_method} if format == "gguf" else {}),
        **({"imatrix": True} if format == "gguf" and imatrix else {}),
    }

    async def run(job: export_jobs.ExportJob) -> None:
        job.phase, job.op_id = "loading", f"mcp-{job.job_id}-load"
        await _op(caller, "/api/export/load-checkpoint", {**load, "op_id": job.op_id})
        before = await route_json("GET", EXPORT_STATUS, caller = caller)
        if not _same_checkpoint(before, found.path):
            raise ToolError(
                "Another checkpoint was loaded for export before this job's export began; nothing was exported."
            )
        job.phase, job.op_id = "exporting", f"mcp-{job.job_id}-export"
        result = await _op(
            caller,
            f"/api/export/export/{format}",
            {**body, "expected_checkpoint": found.path, "op_id": job.op_id},
        )
        details = result.get("details") if isinstance(result, dict) else None
        if isinstance(details, dict):
            job.output = export_jobs.output_name(details.get("output_path")) or job.output

    if export_jobs.any_running():
        raise ToolError(RUNNING)
    job = export_jobs.start(caller.account_id, format, run)
    return ExportJobRef(job_id = job.job_id)


FACTS = {"export_model": {profile.OUTLIVES_CALL, profile.SWAPS_MODELS}}

TOOLS = ((export_model, PUBLISHES),)
