# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import re
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from auth import policy
from auth.authentication import authenticated_via_api_key, get_current_subject
from loggers import get_logger
from routes.provider_credentials import require_ui_session
from utils import web_search_settings
from utils.account_context import current_account

logger = get_logger(__name__)

_TEST_QUERY = "open source software"
_TEST_TIMEOUT_S = 30


async def _require_owner(current_subject: str = Depends(get_current_subject)) -> None:
    await policy.require_owner()


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    require_ui_session(via_api_key)


router = APIRouter()
_owner_only = [Depends(_require_owner), Depends(_require_ui_session)]


class WebSearchSettingsPayload(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    provider: StrictStr = web_search_settings.AUTO
    searxng_url: Optional[StrictStr] = None
    max_results: StrictInt = web_search_settings.DEFAULT_MAX_RESULTS
    blocked_sites: list[StrictStr] = []
    # Untyped on purpose: a validation error would quote the key back.
    api_keys: Any = None


class WebSearchSettingsResponse(BaseModel):
    provider: str
    searxng_url: str
    max_results: int
    default_max_results: int = web_search_settings.DEFAULT_MAX_RESULTS
    blocked_sites: list[str]
    saved_keys: dict[str, bool]
    can_edit: bool


class WebSearchTestResponse(BaseModel):
    ok: bool
    result_count: int
    error: Optional[str] = None


def _response(via_api_key: bool) -> WebSearchSettingsResponse:
    saved = web_search_settings.load()
    return WebSearchSettingsResponse(
        provider = saved.provider,
        searxng_url = saved.searxng_url,
        max_results = saved.max_results,
        blocked_sites = list(saved.blocked_sites),
        saved_keys = web_search_settings.saved_keys(),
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


@router.post("/test", response_model = WebSearchTestResponse, dependencies = _owner_only)
def try_web_search() -> WebSearchTestResponse:
    from core.inference.tools import WIKIPEDIA_ONLY_NOTICE, _web_search

    text = _web_search(_TEST_QUERY, timeout = _TEST_TIMEOUT_S)
    count = len(re.findall(r"^URL: ", text, re.MULTILINE))
    if text.startswith(WIKIPEDIA_ONLY_NOTICE):
        error = "The public search engines did not answer. Only Wikipedia did."
    elif count:
        return WebSearchTestResponse(ok = True, result_count = count)
    else:
        error = text.removeprefix("Search failed: ")
        if web_search_settings.load().provider == web_search_settings.AUTO:
            error = re.split(r"(?<=\.)\s", error)[0]
        error = error[:1].upper() + error[1:]
    return WebSearchTestResponse(ok = False, result_count = count, error = error)
