# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What OS sandbox the Python and Terminal tools get here, for any signed-in user."""

import asyncio
import sys
from typing import Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from auth.authentication import get_current_subject

router = APIRouter()


class SandboxCapabilityResponse(BaseModel):
    platform: str
    python_os_isolated: bool
    terminal_os_isolated: bool
    backend: str
    reason: str
    setup_action: Optional[str] = None
    manual_command: str = ""
    can_run_setup: bool = False
    setup_blocked: Optional[str] = None
    needs_consent: bool = False
    # Set when a Windows update brings the sandbox and the fallback is off: this PC's build, the first with it.
    windows_build: Optional[str] = None
    builtin_container_build: Optional[str] = None


def _setup_fields_for(request: Request, isolated: bool) -> dict:
    from core.inference import sandbox_setup_plan

    try:
        fields = sandbox_setup_plan.setup_fields_for(request, available = isolated)
    except Exception:  # noqa: BLE001 - the capability stays useful without the setup hint
        return {}
    fields["setup_reason"] = fields.pop("reason", None) or ""
    return fields


def _windows_update() -> Optional[tuple[str, str]]:
    from core.inference.sandbox_setup_plan import windows_builtin_container_update
    try:
        update = windows_builtin_container_update()
        if update is None:
            return None
        from core.inference import mxc_policy

        # With the fallback on, its administrator step is what is missing, and the hint says to turn it on.
        return None if mxc_policy.dacl_fallback_enabled() else update
    except Exception:  # noqa: BLE001 - the capability stays useful without the update hint
        return None


def _refresh(force: bool) -> None:
    from core.inference import os_sandbox

    if os_sandbox._background_probes_disabled():
        return  # UNSLOTH_DISABLE_SANDBOX_WARMUP=1: answers come only from real launches
    probe_force = force
    for tool in os_sandbox.ISOLATED_TOOLS:
        if force or not os_sandbox.has_tool_isolation_answer(tool):
            available = os_sandbox.refresh_tool_isolation(tool, force = probe_force)
            if available and sys.platform in ("linux", "darwin"):
                # POSIX tools share a probe. An undecided check can leave an older cached pass.
                probe_force = False


def _capability() -> dict:
    from core.inference.os_sandbox import cached_tool_capability

    python = cached_tool_capability("python")
    terminal = cached_tool_capability("terminal")
    if python is None or terminal is None:
        # "unknown" keeps the client waiting: one tool's answer says nothing about the other.
        backend, reason = "unknown", "The sandbox check has not finished yet."
    else:
        isolated = [item for item in (python, terminal) if item[0]]
        backend = (isolated or [python])[0][1]
        reason = python[2] if not python[0] else terminal[2]
    return {
        "platform": sys.platform,
        "python_os_isolated": bool(python and python[0]),
        "terminal_os_isolated": bool(terminal and terminal[0]),
        "backend": backend,
        "reason": reason,
    }


@router.get("/capability", response_model = SandboxCapabilityResponse)
async def sandbox_capability(
    request: Request,
    refresh: bool = False,
    current_subject: str = Depends(get_current_subject),
) -> SandboxCapabilityResponse:
    """Probe when the cached answer is missing, so "not isolated" is never a guess. Force: owner only."""
    from utils.account_context import is_owner_context

    force = bool(refresh) and is_owner_context()
    await asyncio.to_thread(_refresh, force)
    capability = _capability()
    isolated = capability["python_os_isolated"] and capability["terminal_os_isolated"]
    setup = await asyncio.to_thread(_setup_fields_for, request, isolated)
    # The dialog shows the command on its own; the probe reason would repeat it inside a sentence.
    short_reason = setup.pop("setup_reason", "")
    if short_reason and setup.get("manual_command"):
        capability["reason"] = short_reason
    update = None if isolated else await asyncio.to_thread(_windows_update)
    if update:
        capability.update(windows_build = update[0], builtin_container_build = update[1])
    return SandboxCapabilityResponse(**capability, **setup)
