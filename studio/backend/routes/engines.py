# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Owner-controlled installation of optional local serving engines."""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from auth import policy
from auth.authentication import get_current_subject
from core.inference import engine_install
from core.inference.engine_specs import (
    EngineName,
    managed_engine_ids,
    server_engine,
)

Engine = EngineName
router = APIRouter(dependencies = [Depends(get_current_subject)])


def _reap_crashed_engine() -> None:
    """A crashed engine holds its lease until reaped, blocking repair and removal."""
    from routes.inference import _peek_inference_backend, reap_dead_managed_engine

    backend = _peek_inference_backend()
    if getattr(backend, "_managed_engine", None) is not None:
        reap_dead_managed_engine(backend)


class HubRepoHint(BaseModel):
    id: str = Field(max_length = 256)
    is_gguf: bool = False
    quant_method: Optional[str] = Field(default = None, max_length = 64)


class HubAcceptsRequest(BaseModel):
    repos: list[HubRepoHint] = Field(max_length = 200)


@router.post("/hub-accepts")
async def hub_accepts(payload: HubAcceptsRequest):
    """Per-engine Hub verdicts for one page of rows (#23159): true/false/null per repo.

    Every managed engine reports every requested repo: an explicit null means
    "looked up, no opinion" (the row stays unfiltered), which the client must
    be able to tell apart from "not looked up yet" so completed no-opinion
    pages settle instead of freezing pagination progress. Pure metadata —
    no downloads, no installs.
    """
    verdicts: dict[str, dict[str, Optional[bool]]] = {}
    for engine_id in managed_engine_ids():
        engine = server_engine(engine_id)
        if engine is None:
            continue
        verdicts[engine_id] = {
            repo.id: engine.accepts_hub_repo(
                repo.id, is_gguf = repo.is_gguf, quant_method = repo.quant_method
            )
            for repo in payload.repos
        }
    return verdicts


@router.get("")
async def list_engines():
    def rows():
        _reap_crashed_engine()
        return [engine_install.status(name) for name in managed_engine_ids()]

    return await asyncio.to_thread(rows)


@router.post("/{engine}/install", dependencies = [Depends(policy.require_owner)])
async def install(engine: Engine, repair: bool = True):
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.start_install, engine, repair = repair)
    except RuntimeError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.post("/{engine}/cancel", dependencies = [Depends(policy.require_owner)])
async def cancel(engine: Engine):
    return await asyncio.to_thread(engine_install.cancel_install, engine)


@router.delete("/{engine}", dependencies = [Depends(policy.require_owner)])
async def remove(engine: Engine):
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.remove, engine)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code = 409,
            detail = "Unload the engine and wait for installation to finish before removing it.",
        ) from exc


@router.post("/{engine}/rollback", dependencies = [Depends(policy.require_owner)])
async def rollback(engine: Engine):
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.rollback, engine)
    except RuntimeError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.delete("/wsl/environment", dependencies = [Depends(policy.require_owner)])
async def remove_wsl_environment():
    """Windows only: delete Unsloth's private WSL distro with every engine inside it."""
    try:
        await asyncio.to_thread(_reap_crashed_engine)
        return await asyncio.to_thread(engine_install.remove_wsl_environment)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
