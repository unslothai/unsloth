# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextvars
import threading
import time
from typing import Any, Optional

TTL_SECONDS = 300.0
METADATA_TIMEOUT_SECONDS = 10.0

_UNREACHABLE: dict[str, float] = {}
_lock = threading.Lock()
# Set while a question is asked whose answer decides what loads.
answer_decides: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "hub_answer_decides", default = False
)
# Set while a question only looks at a file that the load can do without.
only_looks: contextvars.ContextVar[bool] = contextvars.ContextVar("hub_only_looks", default = False)


class HubUnreachableError(ConnectionError):
    """Subclassed so transport-failure handling catches it."""


def httpx_modules() -> tuple:
    """huggingface_hub 1.x raises httpx errors, 2.x httpx2 errors."""
    found = []
    try:
        import httpx
        found.append(httpx)
    except ImportError:
        pass
    try:
        import httpx2
        found.append(httpx2)
    except ImportError:
        pass
    return tuple(found)


def connection_failed(exc: BaseException) -> bool:
    """Not proxy errors: huggingface_hub raises those without falling back to cache."""
    if isinstance(exc, HubUnreachableError):
        return True
    for httpx in httpx_modules():
        if isinstance(exc, httpx.ProxyError):
            return False
        if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException)):
            return True
    try:
        import requests
        if isinstance(exc, requests.exceptions.ProxyError):
            return False
        if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
            return True
    except ImportError:
        pass
    return isinstance(exc, (OSError, TimeoutError)) and not hasattr(exc, "response")


def _status(exc: BaseException) -> Optional[int]:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def hub_unanswered(exc: BaseException) -> bool:
    """No usable Hub answer (includes 429 and 5xx); 401/403/404 are real answers and stay fatal."""
    if connection_failed(exc):
        return True
    for httpx in httpx_modules():
        if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError)):
            return True
    try:
        import requests
        if isinstance(exc, requests.exceptions.ChunkedEncodingError):
            return True
    except ImportError:
        pass
    try:
        from huggingface_hub.errors import OfflineModeIsEnabled
        if isinstance(exc, OfflineModeIsEnabled):
            return True
    except ImportError:
        pass
    status = _status(exc)
    return status is not None and (status == 429 or 500 <= status < 600)


def endpoint() -> str:
    try:
        from huggingface_hub import constants
        return str(constants.ENDPOINT)
    except Exception:  # noqa: BLE001
        return ""


def offline_mode() -> bool:
    """A temporary force_hf_offline window doesn't count: the load couldn't fetch a missing file."""
    try:
        from utils.utils import force_hf_offline_active, hf_user_offline
        if hf_user_offline():
            return True
        if force_hf_offline_active():
            return False
    except Exception:  # noqa: BLE001
        pass
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:  # noqa: BLE001
        return False


def hub_unreachable(at: Optional[str] = None) -> bool:
    key = endpoint() if at is None else at
    with _lock:
        down_at = _UNREACHABLE.get(key)
    return down_at is not None and time.monotonic() - down_at < TTL_SECONDS


def note_hub_failure(exc: BaseException, at: Optional[str] = None) -> bool:
    if not connection_failed(exc):
        return False
    if isinstance(exc, HubUnreachableError):
        return True  # A skipped call must not refresh the failure time.
    key = endpoint() if at is None else at
    with _lock:
        _UNREACHABLE[key] = time.monotonic()
    return True


def note_hub_success(at: Optional[str] = None) -> None:
    key = endpoint() if at is None else at
    with _lock:
        _UNREACHABLE.pop(key, None)


def _answered(exc: BaseException) -> bool:
    return getattr(exc, "response", None) is not None


def model_info(
    api: Any,
    repo_id: str,
    *,
    skip_when_unreachable: bool = True,
    **kwargs: Any,
) -> Any:
    """Pass skip_when_unreachable=False when the answer decides what loads."""
    at = endpoint()
    if skip_when_unreachable and hub_unreachable(at):
        raise HubUnreachableError(
            f"{at or 'the Hub'} did not connect within the last {int(TTL_SECONDS)} s"
        )
    if _is_hf_api(api):
        kwargs.setdefault("timeout", METADATA_TIMEOUT_SECONDS)
    decides = answer_decides.set(not skip_when_unreachable)
    try:
        info = api.model_info(repo_id, **kwargs)
    except Exception as exc:
        if not note_hub_failure(exc, at) and _answered(exc):
            note_hub_success(at)
        raise
    finally:
        answer_decides.reset(decides)
    note_hub_success(at)
    return info


def _is_hf_api(api: Any) -> bool:
    try:
        from huggingface_hub.hf_api import HfApi
        return isinstance(api, HfApi)
    except Exception:  # noqa: BLE001
        return False


class GuardedApi:
    def __init__(
        self,
        api: Any,
        skip_when_unreachable: bool = True,
    ):
        self._api = api
        self._skip = skip_when_unreachable

    def model_info(self, repo_id: str, *args: Any, **kwargs: Any) -> Any:
        if args:
            return self._api.model_info(repo_id, *args, **kwargs)
        return model_info(self._api, repo_id, skip_when_unreachable = self._skip, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._api, name)


def guarded(api: Any, *, skip_when_unreachable: bool = True) -> Any:
    if api is None or isinstance(api, GuardedApi):
        return api
    return GuardedApi(api, skip_when_unreachable)


def always_asked(api: Any) -> Any:
    if api is None:
        return None
    return GuardedApi(api._api if isinstance(api, GuardedApi) else api, skip_when_unreachable = False)
