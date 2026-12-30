# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Private account roots are retired, never erased."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from auth import policy, storage
from auth.authentication import authenticated_via_api_key, get_current_subject
from models.auth import (
    AccountActiveRequest,
    AccountListResponse,
    AccountModelAccessRequest,
    AccountPermissionsRequest,
    AccountResponse,
    AccountSetupResponse,
    CreateAccountRequest,
    OwnerLoginAliasRequest,
)
from hub.services.models import account_access
from loggers import get_logger
from state import active_generations
from storage import sqlite_gate
from storage.api_usage_db import rename_usage_subject
from utils.account_context import OWNER, AccountContext, run_as
from utils.personalization_settings import PERSONALIZATION_SETTING_KEY
from utils.paths import storage_roots

logger = get_logger(__name__)


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    # A setup code signs in as the account, so an API key or keyless caller must not mint one.
    if via_api_key:
        raise HTTPException(status_code = 403, detail = "Account management requires a UI session.")


router = APIRouter(
    dependencies = [
        Depends(get_current_subject),
        Depends(policy.require_owner),
        Depends(_require_ui_session),
    ]
)


@contextmanager
def _account_errors():
    try:
        yield
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Account not found")
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except sqlite3.IntegrityError:
        raise HTTPException(status_code = 409, detail = "Username is unavailable")


def retire_account_roots(account: AccountContext):
    """Returns a callable that restores the roots if a later step fails."""
    if account.is_owner or account.account_id == "owner":
        raise ValueError("The installation owner cannot be retired")
    active_generations.fence(account.account_id)
    active_generations.cancel_all(account.account_id)
    from core.inference import hosted_video_jobs
    from core.inference.tool_tasks import stop_account

    stop_account(account.account_id)
    cloud_active = hosted_video_jobs.stop_account(account.account_id)
    account_access.retire_resident_shares(account.account_id)
    from core.inference.external_provider import retire_account_clients

    # Clients are cached by account, so nothing else would drop them.
    retire_account_clients(account.account_id)
    from core.inference.mcp_client import close_mcp_sessions, invalidate_tool_cache
    from core.training.account_jobs import retire_account_jobs

    retire_account_jobs(account)
    from core.inference.video import (
        encode_account_in_flight,
        generation_account_in_flight,
        generation_accounts_in_flight,
        get_video_backend,
    )
    from core.training.account_jobs import AccountRetirementError

    from core.inference.diffusion_engine_router import cancel_generation_for_account

    # Signal both media generations before raising, so one delete retry stops them all.
    video_active = (
        account.account_id
        in (
            generation_account_in_flight(),
            encode_account_in_flight(),
        )
        or account.account_id in generation_accounts_in_flight()
    )
    if video_active:
        get_video_backend().cancel_generate(expected_account = account.account_id)
    from routes.inference import retire_account_image_jobs

    retire_account_image_jobs(account.account_id)
    image_active = cancel_generation_for_account(account.account_id)
    from core.inference import video_restyle

    restyle_active = video_restyle.runner.retire(account.account_id)
    if video_active or image_active or restyle_active or cloud_active:
        raise AccountRetirementError("Media generation is still active; retry deletion")
    from core.inference import video as video_module
    from core.inference.diffusion_engine_router import retire_load_for_account
    from routes.inference import retire_account_loads

    retire_load_for_account(account.account_id)
    video_module.retire_load_for_account(account.account_id)
    retire_account_loads(account.account_id)
    from core.inference import page_read_ahead

    page_read_ahead.forget(account.account_id)
    from core.inference.llama_cpp import forget_chats

    # None: replies without a chat id. Each one still ending would put its prompt back.
    running = [None, *active_generations.active_thread_ids(account.account_id)]
    run_as(
        account,
        active_generations.when_idle,
        running,
        lambda _ids: forget_chats(account.account_id),
    )
    run_as(account, close_mcp_sessions)
    run_as(account, invalidate_tool_cache)
    from storage.studio_db import close_wal_keeper_for

    close_wal_keeper_for(run_as(account, storage_roots.workspace_root) / "studio.db")
    from storage import rag_db

    # Not rag_db_path(): it refuses an escaping link, which must not block deletion.
    rag_db.close_wal_keeper_for(run_as(account, storage_roots.workspace_root) / "rag" / "rag.db")
    from core.inference import file_history

    file_history.close_store(run_as(account, storage_roots.account_path, "file_history"))
    roots = {root.absolute() for root in run_as(account, storage_roots.managed_account_roots)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    moved: list[tuple[Path, Path]] = []

    def restore() -> None:
        stranded: list[tuple[Path, Path, OSError]] = []
        with storage_roots.root_retirement_lock:
            for root, destination in reversed(moved):
                try:
                    Path.rename(destination, root)
                except OSError as exc:
                    stranded.append((root, destination, exc))
            moved[:] = [(root, destination) for root, destination, _ in stranded]
        if stranded:
            raise AccountRetirementError(
                "Could not restore retired directories; the data remains at "
                + ", ".join(str(destination) for _, destination, _ in stranded)
            ) from stranded[0][2]

    # Same lock as ensure_account_dir: no rename between its check and mkdir.
    with storage_roots.root_retirement_lock:
        try:
            for root in sorted(roots, key = lambda path: len(path.parts), reverse = True):
                # Rename a symlink itself; never resolve it into another account's data.
                if not root.exists() and not root.is_symlink():
                    continue
                destination = root.with_name(f"{root.name}-deleted-{stamp}")
                suffix = 0
                while destination.exists() or destination.is_symlink():
                    suffix += 1
                    destination = root.with_name(f"{root.name}-deleted-{stamp}-{suffix}")
                Path.rename(root, destination)
                moved.append((root, destination))
        except OSError:
            # All or nothing: reactivation restores no roots.
            restore()
            raise
    return restore


def _profile_of(account: dict) -> dict:
    """Read-only: get_connection would create and migrate a studio.db per listed account."""
    context = (
        OWNER
        if account["role"] == "owner"
        else AccountContext(account["account_id"], account["username"], account["role"])
    )
    try:
        path = run_as(context, storage_roots.studio_db_path)
        if not path.is_file():
            return {}
        with closing(sqlite_gate.connect(f"{path.resolve().as_uri()}?mode=ro", uri = True)) as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?", (PERSONALIZATION_SETTING_KEY,)
            ).fetchone()
        profile = json.loads(row[0]).get("profile") if row else None
    except Exception:  # noqa: BLE001 - a missing or unreadable profile just shows the username
        return {}
    if not isinstance(profile, dict):
        return {}
    name, avatar = profile.get("displayName"), profile.get("avatarDataUrl")
    return {
        "display_name": name.strip() if isinstance(name, str) and name.strip() else None,
        "avatar_url": avatar if isinstance(avatar, str) and avatar else None,
    }


@router.get("", response_model = AccountListResponse)
def list_accounts():
    return {
        "accounts": [{**account, **_profile_of(account)} for account in storage.list_accounts()]
    }


@router.put("/owner/login-alias", response_model = OwnerLoginAliasRequest)
def set_owner_login_alias(payload: OwnerLoginAliasRequest):
    with _account_errors():
        return {"login_alias": storage.set_owner_login_alias(payload.login_alias)}


@router.post("", response_model = AccountSetupResponse, status_code = status.HTTP_201_CREATED)
def create_account(payload: CreateAccountRequest):
    with _account_errors():
        return storage.issue_account_setup_code(username = payload.username)


@router.post("/{account_id}/setup-code", response_model = AccountSetupResponse)
def regenerate_setup_code(account_id: str):
    with _account_errors():
        return storage.issue_account_setup_code(account_id = account_id)


@router.patch("/{account_id}", response_model = AccountResponse)
def set_account_active(
    account_id: str,
    payload: AccountActiveRequest,
    request: Request = None,
):
    with _account_errors():
        result = storage.set_account_active(account_id, payload.is_active)
        if payload.is_active:
            # A delete that failed after retiring jobs leaves the id tombstoned in-process.
            from core.inference.external_provider import restore_account_clients
            from core.training.account_jobs import restore_account_jobs

            restore_account_jobs(account_id)
            restore_account_clients(account_id)
            active_generations.lift_fence(account_id)
        else:
            from core.scheduled_tasks.scheduler import cancel_account_runs
            from routes.inference import retire_account_loads

            # Fence first, so a request registering after the sweep is cancelled too.
            active_generations.fence(account_id)
            active_generations.cancel_all(account_id)
            from core.inference import hosted_video_jobs
            from core.inference.tool_tasks import stop_account

            stop_account(account_id)
            hosted_video_jobs.stop_account(account_id, keep = True)
            from routes.inference import retire_account_image_jobs

            retire_account_image_jobs(account_id)
            # A scheduled run waiting for the model gate has not registered yet.
            cancel_account_runs(account_id)
            retire_account_loads(account_id)
            account_access.retire_resident_shares(account_id)
            if request is not None and (energy := getattr(request.app.state, "energy", None)):
                energy.retire_account(account_id)
        return result


@router.put("/{account_id}/username", response_model = AccountResponse)
def rename_account(account_id: str, payload: CreateAccountRequest):
    with _account_errors():
        result = storage.rename_account(account_id, payload.username)
    account = AccountContext(result["account_id"], result["username"], result["role"])
    try:
        run_as(account, rename_usage_subject, result["username"])
    except sqlite3.Error as exc:
        logger.warning("usage of a renamed account keeps its old name: %s", exc)
    return result


@router.put("/{account_id}/model-access", response_model = AccountResponse)
def set_account_model_access(account_id: str, payload: AccountModelAccessRequest):
    with _account_errors():
        result = storage.set_account_model_allowlist(account_id, payload.model_allowlist)
    # A shared resident it may no longer use needs a fresh, gated load to join again.
    account_access.retire_resident_shares(account_id)
    return result


@router.put("/{account_id}/permissions", response_model = AccountResponse)
def set_account_permissions(account_id: str, payload: AccountPermissionsRequest):
    with _account_errors():
        result = storage.set_account_permissions(account_id, payload.permissions)
    if payload.permissions.get("mcp") is False:
        from core.inference.mcp_client import close_mcp_sessions, invalidate_tool_cache

        account = AccountContext(result["account_id"], result["username"], result["role"])
        run_as(account, close_mcp_sessions)
        run_as(account, invalidate_tool_cache)
    return result


@router.delete("/{account_id}", status_code = status.HTTP_204_NO_CONTENT)
def delete_account(account_id: str, request: Request = None):
    from core.training.account_jobs import AccountRetirementError
    with _account_errors():
        try:
            storage.delete_account(account_id, retire_account_roots)
            if request is not None and (energy := getattr(request.app.state, "energy", None)):
                energy.retire_account(account_id)
        except (OSError, AccountRetirementError) as exc:
            detail = "Could not retire account files. The account is disabled; retry deletion."
            if isinstance(exc, AccountRetirementError):
                detail = f"{detail} {exc}"
            raise HTTPException(status_code = 409, detail = detail)
    return Response(status_code = status.HTTP_204_NO_CONTENT)
