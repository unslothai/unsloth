# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import contextvars
import functools
import threading
import time
from typing import Any, Callable, Iterator, Optional

TTL_SECONDS = 300.0
METADATA_TIMEOUT_SECONDS = 10.0
# Together longer than a minute of server errors.
PAUSES_SECONDS = (2.0, 4.0, 8.0, 16.0, 32.0)
PATIENCE_SECONDS = 90.0
PATIENT_TIMEOUT_SECONDS = 30.0

_UNREACHABLE: dict[str, float] = {}
_lock = threading.Lock()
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


class HubSilentError(RuntimeError):
    def __init__(
        self,
        repo_id: str,
        has_larger: bool = True,
    ) -> None:
        super().__init__(
            f"{repo_id} could not be downloaded: Hugging Face does not answer now, so try again later."
            + " The larger 16-bit files were not downloaded in its place." * has_larger
        )


def download_unanswered(exc: BaseException) -> bool:
    """As hub_unanswered for a failed download, whose cause can be wrapped and can also be this computer."""
    from .diffusion_component_fetch import _exception_chain, fetch_failure_kind

    kind, links = fetch_failure_kind(exc), list(_exception_chain(exc))
    if kind in ("disk_full", "not_found", "access") or any(
        type(link).__name__ == "OfflineModeIsEnabled" for link in links
    ):
        return False
    return kind in ("offline", "network") or any(
        # unsloth_zoo's downloader, after every transport failed.
        any(cls.__name__ == "DownloadStallError" for cls in type(link).__mro__)
        or (_status(link) or 0) == 429
        or (_status(link) or 0) >= 500
        for link in links
    )


_waiting: dict[threading.Event, int] = {}


def waiting_for_answer(cancel: threading.Event) -> bool:
    """Whether the load that ``cancel`` stops waits for the Hub now, for the page."""
    return cancel in _waiting


@contextlib.contextmanager
def _shown(cancel: threading.Event) -> Iterator[None]:
    # Parallel downloads stop on an event of their own.
    load = _load.get()
    cancel = cancel if load is None else load.cancel
    with _lock:
        _waiting[cancel] = _waiting.get(cancel, 0) + 1
    try:
        yield
    finally:
        with _lock:
            _waiting[cancel] -= 1
            if not _waiting[cancel]:
                del _waiting[cancel]


def until_answered(
    ask: Callable[[], Any],
    cancel: threading.Event,
    unanswered: Callable[[BaseException], bool],
    download: bool = True,
) -> Any:
    """Asks again after growing pauses while ``unanswered``; raises the last failure."""
    started = time.monotonic()

    def asked_again() -> Any:
        # A download that started again shows its own progress.
        with contextlib.nullcontext() if download else _shown(cancel):
            return ask()

    for n, pause in enumerate(PAUSES_SECONDS):
        try:
            return asked_again() if n else ask()
        except Exception as exc:
            if download and not n:
                started = time.monotonic()  # minutes of downloading were no wait
            if not unanswered(exc) or time.monotonic() + pause > started + PATIENCE_SECONDS:
                raise
            with _shown(cancel):
                if cancel.wait(pause):
                    raise
    return asked_again()


class _Load:
    """The questions of one load whose files replace the larger 16-bit ones."""

    def __init__(self, asks_again: bool) -> None:
        self.asks_again = asks_again
        self.cancel = threading.Event()
        self.full_size_here: Optional[Callable[[], bool]] = None
        self.silent: Optional[str] = None

    def missed(self, unanswered: bool, here: Optional[Callable[[], Any]]) -> bool:
        return (
            unanswered
            and self.silent is None
            and self.full_size_here is not None
            and not (here is not None and here())
            and not self.full_size_here()
        )


_load: contextvars.ContextVar[Optional[_Load]] = contextvars.ContextVar(
    "hub_patient_load", default = None
)


@contextlib.contextmanager
def no_answer_is_no_file(asks_again: bool = True) -> Iterator[None]:
    """For a load or its plan (which does not ask again): a missing answer does not mean "there is no such file".

    ``silence`` then keeps the 16-bit files from being downloaded instead. Without the Hub on purpose: as ever."""
    from .diffusion_prequant import _LOCAL_FILES_ONLY

    stays_here = _LOCAL_FILES_ONLY.get() or offline_mode()
    token = _load.set(None if stays_here else _Load(asks_again))
    try:
        yield
    finally:
        _load.reset(token)


def needs_answer_unless(
    full_size_here: Callable[[], bool], cancel: Optional[threading.Event] = None
) -> None:
    """From here on the questions are about files that the 16-bit ones on this computer can stand in for."""
    load = _load.get()
    if load is not None:
        load.full_size_here = functools.lru_cache(maxsize = 1)(full_size_here)
        load.cancel = cancel or load.cancel


def asks_again() -> bool:
    """Not a plan, and not a load that stays off the Hub."""
    load = _load.get()
    return load is not None and load.asks_again


def still_unanswered(repo_id: str) -> bool:
    """An earlier question had no answer: whether to ask it again. A plan only notes it."""
    load = _load.get()
    if load is not None and not load.asks_again and load.missed(True, None):
        load.silent = repo_id
    return asks_again()


def silence() -> Optional[HubSilentError]:
    load = _load.get()
    return HubSilentError(load.silent) if load is not None and load.silent is not None else None


def stop_if_silent() -> None:
    error = silence()
    if error is not None:
        raise error


def ask_patiently(
    ask: Callable[[], Any],
    repo_id: str,
    here: Optional[Callable[[], Any]] = None,
    unanswered: Callable[[BaseException], bool] = hub_unanswered,
    cancel: Optional[threading.Event] = None,
) -> Any:
    """``here``: the file is on this computer, so the load needs no answer."""
    load = _load.get()
    if load is None:
        return ask()
    cancel = cancel or load.cancel

    def again(exc: BaseException) -> bool:
        return load.asks_again and load.missed(unanswered(exc), here)

    try:
        return until_answered(ask, cancel, again, unanswered is not hub_unanswered)
    except Exception as exc:
        if not cancel.is_set() and load.missed(unanswered(exc), here):
            load.silent = repo_id
        raise


def fetch_patiently(fetch: Callable[[], Any], repo_id: str, cancel: threading.Event) -> Any:
    """A file that every way of loading needs."""
    if not asks_again():
        return fetch()
    try:
        return until_answered(fetch, cancel, download_unanswered)
    except Exception as exc:
        if cancel.is_set() or not download_unanswered(exc):
            raise
        raise HubSilentError(repo_id, has_larger = False) from exc


def or_cached(fetch: Callable[[], str], cached: Callable[[], Optional[str]]) -> str:
    """huggingface_hub reads its cache without an answer, but not after a dropped connection."""
    try:
        return fetch()
    except Exception as exc:
        path = cached() if download_unanswered(exc) else None
        if path is None:
            raise
        return path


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
    here: Optional[Callable[[], Any]] = None,
    **kwargs: Any,
) -> Any:
    """Pass skip_when_unreachable=False when the answer decides what loads; ``here`` as in ask_patiently."""
    if skip_when_unreachable:
        return _ask_model_info(api, repo_id, True, kwargs)
    if here is not None:
        from .hub_pause import no_answer_lately
        if no_answer_lately() and here():
            silent = ConnectionError(f"{endpoint()} gave no answer a moment ago")
            note_hub_failure(silent)
            raise HubUnreachableError(str(silent))
    later = {"timeout": PATIENT_TIMEOUT_SECONDS, **kwargs} if _is_hf_api(api) else kwargs
    tries = iter((kwargs,))
    return ask_patiently(
        lambda: _ask_model_info(api, repo_id, False, dict(next(tries, later))), repo_id, here
    )


def _ask_model_info(api: Any, repo_id: str, skip_when_unreachable: bool, kwargs: dict) -> Any:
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
