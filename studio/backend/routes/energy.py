# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Authenticated, account-local aggregate snapshots and revision-checked edits."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from auth.authentication import get_current_subject
from storage.sqlite_gate import is_busy_error
from utils.account_context import OWNER_ACCOUNT_ID, current_account
from utils.energy_archives import ArchiveNotFound
from utils.energy_service import EnergyService, MeterCurrency, hardware_sample
from utils.energy_store import Conflict, EnergyStore

router = APIRouter()
_log = logging.getLogger(__name__)


def _directory():
    from auth.storage import get_connection
    conn = get_connection()
    try:
        rows = conn.execute("SELECT account_id, username, is_active FROM auth_user")
        return {key: (name, bool(active)) for key, name, active in rows}
    finally:
        conn.close()


class _RetryStartup:
    """Keep inference available during temporary SQLite writer contention."""

    def __init__(self, start):
        self.service = None
        self.closed = threading.Event()
        self.thread = threading.Thread(
            target = self._run, args = (start,), name = "studio-energy-start", daemon = True
        )
        self.thread.start()

    def _run(self, start):
        delay = 0.25
        while not self.closed.wait(delay):
            try:
                self.service = start()
                return
            except sqlite3.OperationalError as exc:
                if is_busy_error(exc):
                    delay = min(delay * 2, 15)
                    continue
                _log.warning("Electricity database unavailable (%s)", type(exc).__name__)
            except Exception as exc:
                _log.warning("Electricity startup failed (%s)", type(exc).__name__)
            return

    def stop(self):
        self.closed.set()
        self.thread.join()
        if self.service is not None:
            self.service.stop()

    def retire_account(self, account_id):
        # Before startup, open_ledgers reads the current directory itself.
        if self.service is not None:
            self.service.retire_account(account_id)


def start_service(monitor, read_gpus):
    from utils.paths import studio_root

    loop = asyncio.get_running_loop()

    def start():
        service = EnergyService(
            EnergyStore(studio_root() / "energy" / "electricity.sqlite3"),
            monitor,
            lambda: hardware_sample(read_gpus),
            loop = loop,
            directory = _directory,
            final_sampler = lambda: hardware_sample(read_gpus, settle = True),
        )
        service.start()
        return service

    try:
        return start()
    except Exception as exc:
        if isinstance(exc, sqlite3.OperationalError) and is_busy_error(exc):
            _log.warning("Electricity database busy, retrying in background")
            return _RetryStartup(start)
        # Never bring down inference or silently switch back to billing in each tab.
        _log.warning("Electricity service unavailable (%s)", type(exc).__name__)
        return None


def _access(request: Request, subject: str = Depends(get_current_subject)):
    account = current_account()
    if account.via_api_key or account.credential_gen is None or account.username != subject:
        raise HTTPException(403, "Sign in to manage electricity tracking")
    service = getattr(request.app.state, "energy", None)
    if isinstance(service, _RetryStartup):
        service = service.service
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
        if action not in ("usage", "gaps"):
            if not owner:
                data.pop("host", None)
                data.pop("activity", None)
                data.pop("health", None)
                data["ownerOnly"] = True
            data["canImport"] = owner and not data["initialized"]
        return JSONResponse(data, headers = {"Cache-Control": "no-store"})
    except Conflict as exc:
        raise HTTPException(409, "Reload electricity settings") from exc
    except MeterCurrency as exc:
        raise HTTPException(400, "currency") from exc
    except (ValueError, TypeError, OverflowError, KeyError) as exc:
        raise HTTPException(422, "Invalid electricity data") from exc
    except ArchiveNotFound as exc:
        raise HTTPException(404, "Electricity archive not found") from exc
    except Exception as exc:
        _log.warning("Electricity operation failed (%s)", type(exc).__name__)
        raise HTTPException(503, "Unable to access electricity data") from exc


@router.get("")
def snapshot(access = Depends(_access), compact: str | None = None):
    return _response(access, "view", compact)


@router.get("/gaps")
def gaps(
    day: str,
    expected: int = Query(..., ge = 0, le = 2**53 - 1),
    access = Depends(_access),
):
    _, scope, owner = access
    if not owner or scope[0] != OWNER_ACCOUNT_ID:
        raise HTTPException(403, "Only the owner can inspect missing measurements")
    return _response(access, "gaps", day, expected)


@router.get("/usage")
def usage(
    period: str = "all",
    first: str | None = None,
    last: str | None = None,
    expected: int | None = Query(None, ge = 0, le = 2**53 - 1),
    access = Depends(_access),
):
    _, scope, owner = access
    if not owner or scope[0] != OWNER_ACCOUNT_ID:
        raise HTTPException(403, "Only the owner can view host usage")
    return _response(access, "usage", period, first, last, expected)


@router.put("/settings")
async def configure(request: Request, access = Depends(_access)):
    obj = await _body(request)
    if not access[2] and isinstance(obj.get("plan"), dict) and obj["plan"].get("enabled") is True:
        raise HTTPException(403, "Only the owner can enable host metering")
    return await run_in_threadpool(
        _response,
        access,
        "configure",
        obj.get("plan"),
        obj.get("timezone"),
        obj.get("expected"),
        obj.get("archiveOnChange", False),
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


@router.get("/archive/{archive_id}")
def archive_page(
    archive_id: str,
    first: str = "0001-01-01",
    last: str = "9999-12-31",
    offset: int = 0,
    limit: int = 100,
    access = Depends(_access),
    detail: bool = True,
):
    service, scope, owner = access
    try:
        people = service.directory if owner and detail else None
        data = service.store.archive_page(
            scope[0], archive_id, first, last, offset, limit, people = people
        )
    except ArchiveNotFound as exc:
        raise HTTPException(404, "Electricity archive not found") from exc
    except ValueError as exc:
        raise HTTPException(422, "Invalid archive selection") from exc
    return JSONResponse(data, headers = {"Cache-Control": "no-store"})


@router.post("/archive/{archive_id}/delete")
async def delete_archive(
    archive_id: str,
    request: Request,
    access = Depends(_access),
):
    obj = await _body(request)
    return await run_in_threadpool(
        _response,
        access,
        "delete_archive",
        archive_id,
        obj.get("from"),
        obj.get("to"),
        obj.get("expected"),
    )
