# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The caller's own token limit. API keys can read it; only a signed-in person can change it."""

from typing import Annotated, Any, Callable, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import usage_cap
from core.scheduled_tasks.schedule import InvalidSchedule
from routes import auth
from utils.account_context import current_account_id

router = APIRouter(dependencies = [Depends(get_current_subject)])

Cap = Optional[Annotated[int, Field(strict = True, ge = 1, le = usage_cap.MAX_CAP)]]
Password = Optional[Annotated[str, Field(max_length = 256)]]


def _signed_in(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    if via_api_key:
        raise HTTPException(403, "Only a signed-in person can change the token limit.")


class PlanChange(BaseModel):
    """Fields left out keep their value."""

    model_config = ConfigDict(extra = "forbid", hide_input_in_errors = True)

    enabled: Optional[bool] = None
    period: Optional[Literal["daily", "weekly", "monthly"]] = None
    time_zone: Optional[str] = None
    counting: Optional[Literal["all", "new"]] = None
    separate: Optional[bool] = None
    tokens: Cap = None
    local_tokens: Cap = None
    cloud_tokens: Cap = None
    password: Password = None


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra = "forbid", hide_input_in_errors = True)

    new_password: Optional[
        Annotated[str, Field(min_length = usage_cap.MIN_PASSWORD_CHARS, max_length = 256)]
    ] = None
    password: Password = None


class ExtraReply(BaseModel):
    model_config = ConfigDict(extra = "forbid", hide_input_in_errors = True)

    password: Password = None


_FIELDS = {
    "enabled": "active",
    "period": "period",
    "time_zone": "zone",
    "counting": "counting",
    "separate": "separate",
    "tokens": "total_cap",
    "local_tokens": "local_cap",
    "cloud_tokens": "cloud_cap",
}
_CAPS = {"tokens", "local_tokens", "cloud_tokens"}


def _describe(standing: usage_cap.Standing) -> dict[str, Any]:
    return {
        **{name: getattr(standing.plan, field) for name, field in _FIELDS.items()},
        "meters": [
            {"scope": m.scope, "used": m.used, "limit": m.cap, "reached": m.reached}
            for m in standing.meters
        ],
        "starts_at": int(standing.starts_at.timestamp() * 1000),
        "resets_at": int(standing.resets_at.timestamp() * 1000),
        "extra_reply": standing.extra,
        "has_password": standing.has_password,
    }


async def _change(
    password: Optional[str], action: Callable[..., Any], *args: Any
) -> dict[str, Any]:
    # The login limiter in a bucket of its own, so wrong tries here never block signing in.
    tries = (f"token-limit:{current_account_id()}", "")
    if password:
        if wait := auth._login_blocked(tries):
            raise HTTPException(
                429, f"Too many tries. Wait {wait} seconds.", headers = {"Retry-After": str(wait)}
            )
        # Counted before the check, so a burst cannot all pass.
        auth._record_login_failure(tries)
    try:
        standing = await usage_cap.on_ledger(action, *args)
    except usage_cap.WrongPassword:
        raise HTTPException(403, "The token limit password is missing or wrong.") from None
    except usage_cap.ExtraReplyUnavailable:
        raise HTTPException(409, "No extra reply is available right now.") from None
    except (InvalidSchedule, ValueError) as exc:
        raise HTTPException(422, str(exc)) from None
    if password:
        auth._clear_login_bucket(tries)
    return _describe(standing)


@router.get("")
async def get_token_limit() -> dict[str, Any]:
    return _describe(await usage_cap.on_ledger(usage_cap.standing))


@router.put("", dependencies = [Depends(_signed_in)])
async def change_token_limit(payload: PlanChange) -> dict[str, Any]:
    changes = {
        _FIELDS[name]: value
        for name, value in payload.model_dump(exclude_unset = True, exclude = {"password"}).items()
        if value is not None or name in _CAPS
    }
    return await _change(payload.password, usage_cap.change_plan, changes, payload.password)


@router.put("/password", dependencies = [Depends(_signed_in)])
async def change_token_limit_password(payload: PasswordChange) -> dict[str, Any]:
    """An empty ``new_password`` removes it."""
    return await _change(
        payload.password,
        usage_cap.set_password,
        payload.new_password,
        payload.password,
    )


@router.post("/extra-reply", dependencies = [Depends(_signed_in)])
async def allow_extra_reply(payload: ExtraReply) -> dict[str, Any]:
    return await _change(payload.password, usage_cap.allow_extra_reply, payload.password)
