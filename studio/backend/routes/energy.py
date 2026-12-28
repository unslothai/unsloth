# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Authenticated, account-local aggregate snapshots and revision-checked edits."""

from __future__ import annotations

import asyncio
import json
import logging
from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from auth.authentication import get_current_subject
from utils.account_context import current_account
from utils.energy_service import EnergyService, MeterCurrency, hardware_sample
from utils.energy_store import Conflict, EnergyStore

router = APIRouter()
_log = logging.getLogger(__name__)


def start_service(monitor, read_gpus):
    from utils.paths import studio_root
    try:
        service = EnergyService(
            EnergyStore(studio_root() / "energy" / "electricity.sqlite3"),
            monitor,
            lambda: hardware_sample(read_gpus),
            loop = asyncio.get_running_loop(),
            final_sampler = lambda: hardware_sample(read_gpus, settle = True),
        )
        service.start()
        return service
    except Exception as exc:
        # Never bring down inference or silently switch back to billing in each tab.
        _log.warning("Electricity service unavailable (%s)", type(exc).__name__)
        return None


def _access(request: Request, subject: str = Depends(get_current_subject)):
    account = current_account()
    if account.via_api_key or account.credential_gen is None or account.username != subject:
        raise HTTPException(403, "Sign in to manage electricity tracking")
    service = getattr(request.app.state, "energy", None)
    if service is None:
        raise HTTPException(503, "Electricity service unavailable")
    return service, (account.account_id, subject), account.is_owner


async def _body(request, limit = 256 * 1024):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Expected JSON")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "Electricity request too large")
        data.extend(chunk)
    try:
        # Multi-year imports can be tens of MiB. Keep their decoding off the
        # inference event loop without a second thread hop for small edits.
        obj = await run_in_threadpool(json.loads, data) if len(data) > 65536 else json.loads(data)
    except (ValueError, RecursionError):
        obj = None
    if not isinstance(obj, dict):
        raise HTTPException(422, "Invalid electricity data")
    return obj


def _response(access, action, *args):
    service, scope, owner = access
    try:
        data = getattr(service, action)(scope, *args)
        data["canImport"] = owner and not data["initialized"]
        return JSONResponse(data, headers = {"Cache-Control": "no-store"})
    except Conflict as exc:
        raise HTTPException(409, "Reload electricity settings") from exc
    except MeterCurrency as exc:
        raise HTTPException(400, "currency") from exc
    except (ValueError, TypeError, OverflowError, KeyError) as exc:
        raise HTTPException(422, "Invalid electricity data") from exc
    except Exception as exc:
        _log.warning("Electricity operation failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Unable to access electricity data") from exc


@router.get("")
def snapshot(access = Depends(_access)):
    return _response(access, "view")


@router.put("/settings")
async def configure(request: Request, access = Depends(_access)):
    obj = await _body(request)
    return await run_in_threadpool(
        _response, access, "configure", obj.get("plan"), obj.get("timezone"), obj.get("expected")
    )


@router.post("/delete")
async def remove(request: Request, access = Depends(_access)):
    obj = await _body(request)
    return await run_in_threadpool(
        _response, access, "delete", obj.get("from"), obj.get("to"), obj.get("expected")
    )


@router.post("/import")
async def migrate(request: Request, access = Depends(_access)):
    if not access[2]:
        raise HTTPException(403, "Only the signed-in owner can import a desktop archive")
    obj = await _body(request, 32 * 1024 * 1024)
    return await run_in_threadpool(_response, access, "migrate", obj)
