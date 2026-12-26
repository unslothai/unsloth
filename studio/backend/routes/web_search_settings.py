# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from auth import policy
from auth.authentication import authenticated_via_api_key, get_current_subject
from loggers import get_logger
from routes.provider_credentials import require_ui_session
from utils import web_search_settings
from utils.account_context import current_account

logger = get_logger(__name__)


async def _require_owner(current_subject: str = Depends(get_current_subject)) -> None:
    await policy.require_owner()


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    require_ui_session(via_api_key)


router = APIRouter()
_owner_only = [Depends(_require_owner), Depends(_require_ui_session)]


class WebSearchSettingsPayload(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    max_results: StrictInt = web_search_settings.DEFAULT_MAX_RESULTS
    blocked_sites: list[StrictStr] = []


class WebSearchSettingsResponse(BaseModel):
    max_results: int
    default_max_results: int = web_search_settings.DEFAULT_MAX_RESULTS
    blocked_sites: list[str]
    can_edit: bool


def _response(via_api_key: bool) -> WebSearchSettingsResponse:
    saved = web_search_settings.load()
    return WebSearchSettingsResponse(
        max_results = saved.max_results,
        blocked_sites = list(saved.blocked_sites),
        can_edit = current_account().is_owner and not via_api_key,
    )


@router.get("", response_model = WebSearchSettingsResponse)
def get_web_search_settings(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> WebSearchSettingsResponse:
    return _response(via_api_key)


@router.put("", response_model = WebSearchSettingsResponse, dependencies = _owner_only)
def update_web_search_settings(
    payload: WebSearchSettingsPayload, current_subject: str = Depends(get_current_subject)
) -> WebSearchSettingsResponse:
    changes = payload.model_dump(exclude_unset = True)
    try:
        web_search_settings.update(changes)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    logger.info(
        "settings.web_search_updated subject=%s fields=%s",
        current_subject,
        ",".join(sorted(changes)),
    )
    return _response(False)
