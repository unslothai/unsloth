# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Literal, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from auth import policy
from auth.authentication import authenticated_via_api_key, get_current_subject
from loggers import get_logger
from routes.provider_credentials import require_ui_session
from utils import network_settings
from utils.utils import log_and_http_error

logger = get_logger(__name__)


async def _require_owner(current_subject: str = Depends(get_current_subject)) -> None:
    await policy.require_owner()


# A proxy sees where every request goes, so an API key may not set one.
def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    require_ui_session(via_api_key)


router = APIRouter(dependencies = [Depends(_require_owner)])


class NetworkSettingsResponse(BaseModel):
    proxy_mode: Literal["system", "custom", "none"]
    proxy_url: str
    proxy_bypass: list[str]
    inherited_proxy: bool
    restart_required: bool


class NetworkSettingsPayload(BaseModel):
    model_config = ConfigDict(extra = "forbid", hide_input_in_errors = True)

    proxy_mode: Optional[str] = None
    proxy_url: Optional[str] = None
    proxy_bypass: Optional[list[str]] = None


class NetworkTestResponse(BaseModel):
    ok: bool
    via: Literal["proxy", "direct"]
    milliseconds: Optional[int] = None
    error: Optional[str] = None


@router.get("", response_model = NetworkSettingsResponse)
def get_network_settings():
    return network_settings.describe_network_settings()


@router.put("", response_model = NetworkSettingsResponse, dependencies = [Depends(_require_ui_session)])
def update_network_settings(payload: NetworkSettingsPayload):
    try:
        return network_settings.update_network_settings(payload.model_dump(exclude_none = True))
    except network_settings.NetworkSettingsError as exc:
        raise log_and_http_error(
            exc, 400, str(exc), event = "network_settings.update_failed", log = logger
        ) from exc


@router.post(
    "/test", response_model = NetworkTestResponse, dependencies = [Depends(_require_ui_session)]
)
def test_network():
    return network_settings.test_connection()
