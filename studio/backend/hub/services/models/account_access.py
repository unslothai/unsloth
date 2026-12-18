# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Account boundaries shared by model services and inference routes."""

from __future__ import annotations

import re
import json
import os
from fnmatch import fnmatchcase
import sqlite3
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from datetime import datetime, timezone
from contextlib import closing, contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Callable, Iterable, Optional

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from huggingface_hub import constants as hf_constants

from auth import policy
from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
from storage.studio_db import connect_studio_db
from utils.paths import storage_roots
from utils.paths.path_utils import normalize_path
from utils.paths.storage_roots import project_workspaces_root, studio_db_path, workspace_root

from utils.account_context import (
    OWNER,
    AccountContext,
    account_thread,
    current_account,
    current_account_id,
    is_owner_context,
)


def __getattr__(name):
    # Lazy (~0.2 s at boot); from the submodule so a patched huggingface_hub.HfApi is never cached.
    if name == "HfApi":
        from huggingface_hub.hf_api import HfApi
        globals()["HfApi"] = HfApi
        return HfApi
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _hf_api(*args, **kwargs):
    return (globals().get("HfApi") or __getattr__("HfApi"))(*args, **kwargs)


_ACCOUNT_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def media_link_target(media_id: str) -> str:
    if is_owner_context():
        return media_id
    return f"{current_account().account_id}:{media_id}"


_link_accounts: dict[str, tuple[int, AccountContext | None]] = {}
_link_accounts_lock = threading.Lock()


def _signed_link_account(account_id: str) -> AccountContext | None:
    """Keyed on policy generation so deactivation revokes links at once, not at TTL."""
    generation = policy.account_generation()
    with _link_accounts_lock:
        cached = _link_accounts.get(account_id)
        if cached is not None and cached[0] == generation:
            return cached[1]
    from auth.storage import get_account_by_id

    account = get_account_by_id(account_id)
    with _link_accounts_lock:
        if len(_link_accounts) >= 256:
            _link_accounts.clear()
        _link_accounts[account_id] = (generation, account)
    return account


def media_link_account(target: str | None, media_id: str) -> AccountContext | None:
    if target == media_id:
        return OWNER
    if not target:
        return None
    account_id, sep, signed_id = target.partition(":")
    if not sep or signed_id != media_id or not _ACCOUNT_ID.fullmatch(account_id):
        return None
    if account_id == OWNER.account_id:
        return OWNER
    account = _signed_link_account(account_id)
    return None if account is None or account.is_owner else account


def managed_account() -> bool:
    return not is_owner_context()


def account_scope() -> str | None:
    """None keeps legacy install-wide scope; any managed-account record scopes owner work too."""
    if not is_owner_context():
        return current_account_id()
    return current_account_id() if policy.installation_has_managed_accounts() else None


_resident_accounts: dict[str, tuple[str, frozenset[str]]] = {}

_generation_accounts: dict[str, dict[str, int]] = {}
_generation_lock = threading.Lock()


@contextmanager
def media_generation(modality: str):
    """Recorded even on one-account installs: an account created mid-generation sees it foreign."""
    account_id = current_account_id()
    with _generation_lock:
        counts = _generation_accounts.setdefault(modality, {})
        counts[account_id] = counts.get(account_id, 0) + 1
    try:
        yield
    finally:
        with _generation_lock:
            counts = _generation_accounts.get(modality) or {}
            remaining = counts.get(account_id, 0) - 1
            if remaining > 0:
                counts[account_id] = remaining
            else:
                counts.pop(account_id, None)
            if not counts:
                _generation_accounts.pop(modality, None)


_generation_holders: dict[str, list[str]] = {}
# Requests sharing a slot holder's call (a coalesced image batch renders every member under the leader's slot):
# (account, stopped) per member, counted as holders until stopped, so the leader cannot unload or evict under them.
_generation_riders: dict[str, list[tuple[str, Callable[[], bool]]]] = {}
_slot_riders: ContextVar[tuple] = ContextVar("media_slot_riders", default = ())


@contextmanager
def slot_riders(riders: Iterable[tuple[Optional[str], Callable[[], bool]]]):
    """Bind the members of the call about to take a generation slot; ``media_generation_slot`` registers them."""
    token = _slot_riders.set(tuple(riders))
    try:
        yield
    finally:
        _slot_riders.reset(token)


def _holders_locked(modality: str) -> list[str]:
    """Call with ``_generation_lock`` held: the slot holders and the live riders of their calls."""
    holders = _generation_holders.get(modality)
    if not holders:
        return []
    riders = [account for account, stopped in _generation_riders.get(modality, ()) if not stopped()]
    return holders + riders


@contextmanager
def media_generation_slot(modality: str):
    """Entered only with the slot held, so a queued request is not the running one."""
    account_id = current_account_id()
    riders = []
    if os.environ.get("UNSLOTH_IMAGE_BATCH_RIDER_GUARD", "1") != "0":
        riders = [
            (account, stopped)
            for account, stopped in _slot_riders.get()
            if account is not None and account != account_id
        ]
    with _generation_lock:
        _generation_holders.setdefault(modality, []).append(account_id)
        _generation_riders.setdefault(modality, []).extend(riders)
    try:
        yield
    finally:
        with _generation_lock:
            holders = _generation_holders.get(modality) or []
            if account_id in holders:
                holders.remove(account_id)
            if not holders:
                _generation_holders.pop(modality, None)
            tracked = _generation_riders.get(modality) or []
            for rider in riders:
                if rider in tracked:
                    tracked.remove(rider)
            if not tracked:
                _generation_riders.pop(modality, None)


def foreign_slot_holders(modality: str, account_id: Optional[str]) -> bool:
    """Another account holds ``modality``'s slot or rides the call holding it."""
    with _generation_lock:
        return any(holder != account_id for holder in _holders_locked(modality))


def tracked_generation_account() -> Optional[str]:
    return account_scope()


def generation_is_mine(modality: str) -> bool:
    if account_scope() is None:
        return False
    account_id = current_account_id()
    with _generation_lock:
        holders = _generation_holders.get(modality)
        if holders:
            return account_id in holders
        return bool(_generation_accounts.get(modality, {}).get(account_id))


def generation_is_foreign(modality: str, riders: bool = False) -> bool:
    # account_scope, not login mode: a deactivated account's job keeps running and stays foreign.
    # ``riders``: eviction guards only; Stop and progress still key on the slot holder (a leader keeps its own view).
    if account_scope() is None:
        return False
    account_id = current_account_id()
    with _generation_lock:
        holders = _holders_locked(modality) if riders else _generation_holders.get(modality)
        if holders:
            return any(holder != account_id for holder in holders)
        return any(
            account != account_id and count
            for account, count in _generation_accounts.get(modality, {}).items()
        )


def foreign_media_generations(account_id: str) -> int:
    """Other accounts' image and video work, tracked outside ``active_generations``."""
    total = 0
    with _generation_lock:
        for modality, counts in _generation_accounts.items():
            if _generation_holders.get(modality):
                continue
            total += sum(count for account, count in counts.items() if account != account_id)
        for modality in _generation_holders:
            total += sum(1 for holder in _holders_locked(modality) if holder != account_id)
    # sys.modules, not an import: no job is in flight before (or while) its module loads.
    video = sys.modules.get("core.inference.video")
    total += sum(1 for holder in _video_holders(video) if holder != account_id)
    return total


def _video_holders(video: object) -> set:
    """Accounts with a clip in the running video job: its own, and those riding its shared denoise."""
    holders: set = set()
    if video is None:
        return holders
    single = getattr(video, "generation_account_in_flight", None)
    reserved = single() if callable(single) else None
    if reserved is not None:
        holders.add(reserved)
    several = getattr(video, "generation_accounts_in_flight", None)
    if callable(several):
        holders.update(holder for holder in several() if holder is not None)
    return holders


# A failed load leaves the previous model resident, still owned by its account.
_prior_resident_accounts: dict[str, tuple[str, frozenset[str]]] = {}
# What each publish displaced, so a load that never commits can restore it.
_uncommitted_resident: dict[str, tuple] = {}
_uncommitted_components: dict[str, tuple] = {}


def note_resident_account(modality: str, *references: str) -> None:
    """CPU residents have no GPU lease, so record load provenance at the route boundary."""
    if policy.installation_has_managed_accounts():
        previous = _resident_accounts.get(modality)
        _uncommitted_resident[modality] = (
            current_account_id(),
            previous,
            _prior_resident_accounts.get(modality),
        )
        if previous is not None and previous[1] != frozenset(references):
            _prior_resident_accounts[modality] = previous
        _resident_accounts[modality] = (current_account_id(), frozenset(references))


# Admits a media load and scans for one at retirement, so neither slips between the other's steps.
media_load_lock = threading.Lock()


def require_live_account() -> None:
    """A tombstoned or disabled account starts nothing and shares nothing."""
    if managed_account():
        from core.training.account_jobs import account_is_retired
        from state import active_generations

        if account_is_retired():
            raise HTTPException(status_code = 403, detail = "Account is retired")
        if active_generations.fenced(current_account_id()):
            raise HTTPException(status_code = 403, detail = "Account is disabled")


def admit_media_load(modality: str, start, *references: str):
    """Start a load under the retirement scan's lock, so a tombstoned account starts none."""
    with media_load_lock:
        require_live_account()
        result = start()
        note_resident_account(modality, *references)
        return result


def retire_media_load(modality: str, account_id: str, engine) -> bool:
    """Tear down ``engine``'s in-flight load when ``account_id`` started it; True when one was."""
    with media_load_lock:
        resident = _resident_accounts.get(modality)
        if engine is None or resident is None or resident[0] != account_id:
            return False
        if not engine.loading_repo_ids():
            return False
        engine.unload()
        return True


# Accounts sharing the resident: its loader plus every account whose matching load reused it.
_resident_sharers: dict[str, set[str]] = {}
_sharers_lock = threading.Lock()


def publish_resident(modality: str, *references: str) -> None:
    """A new resident: recorded as before, with its loader as the only sharer."""
    if not policy.installation_has_managed_accounts():
        return
    require_live_account()
    note_resident_account(modality, *references)
    with _sharers_lock:
        _resident_sharers[modality] = {current_account_id()}


def join_resident(modality: str) -> None:
    """A matching load reused the resident: the caller shares it from now on."""
    if not policy.installation_has_managed_accounts():
        return
    require_live_account()
    # Seed the loader only with no record (pre-accounts); an empty one means it was retired.
    loader = _resident_loader(modality)
    with _sharers_lock:
        if modality not in _resident_sharers and loader is not None:
            _resident_sharers[modality] = {loader}
        _resident_sharers.setdefault(modality, set()).add(current_account_id())


def _resident_loader(modality: str) -> str | None:
    """The publish record (zero-VRAM residents drop the GPU claim), else the GPU claim."""
    recorded = _resident_accounts.get(modality)
    if recorded is not None:
        return recorded[0]
    from core.inference import gpu_arbiter

    return gpu_arbiter.owner_account(modality) if gpu_arbiter.holds(modality) else None


def shares_resident_with_others(modality: str) -> bool:
    """Whether release_shared_resident would drop the caller's share, without dropping it."""
    if not policy.installation_has_managed_accounts():
        return False
    account_id = current_account_id()
    with _sharers_lock:
        sharers = _resident_sharers.get(modality)
        return bool(sharers) and account_id in sharers and len(sharers) > 1


def release_shared_resident(modality: str) -> bool:
    """Drop the caller's share while others keep the model; False leaves the share for a real unload."""
    if not policy.installation_has_managed_accounts():
        return False
    account_id = current_account_id()
    with _sharers_lock:
        sharers = _resident_sharers.get(modality)
        if not sharers or account_id not in sharers or len(sharers) == 1:
            return False
        sharers.discard(account_id)
        return True


def clear_resident(modality: str) -> None:
    """The backend was torn down; the next load publishes afresh."""
    with _sharers_lock:
        _resident_sharers.pop(modality, None)


def retire_resident_shares(account_id: str) -> None:
    """A deactivated or deleted account shares nothing; other sharers keep the model."""
    with _sharers_lock:
        for sharers in _resident_sharers.values():
            sharers.discard(account_id)


def resident_shared_with(modality: str, account_id: str) -> bool:
    with _sharers_lock:
        return account_id in _resident_sharers.get(modality, ())


_resident_components: dict[str, tuple[str, frozenset[str]]] = {}


def note_resident_components(modality: str, primary: str, *references: str) -> None:
    """A generation on a shared resident must clear its base repo and baked adapters too."""
    if policy.installation_has_managed_accounts():
        _uncommitted_components[modality] = (
            current_account_id(),
            _resident_components.get(modality),
            None,
        )
        _resident_components[modality] = (
            str(primary or ""),
            frozenset(r for r in references if isinstance(r, str) and r),
        )


def restore_resident_metadata(modality: str) -> bool:
    """Undo a failed load's records; no-op once another load took residency."""
    if not policy.installation_has_managed_accounts():
        return False
    account_id = current_account_id()
    restored = False
    for published, live in (
        (_uncommitted_resident, _resident_accounts),
        (_uncommitted_components, _resident_components),
    ):
        entry = published.get(modality)
        if entry is None or entry[0] != account_id:
            continue
        del published[modality]
        _, previous, prior = entry
        if previous is None:
            live.pop(modality, None)
        else:
            live[modality] = previous
        if live is _resident_accounts:
            if prior is None:
                _prior_resident_accounts.pop(modality, None)
            else:
                _prior_resident_accounts[modality] = prior
        restored = True
    return restored


def _resident_outside_allowlist(modality: str | None) -> bool:
    """A resident the owner has since taken off the caller's list is no longer the caller's."""
    if modality is None or model_allowlist() is None:
        return False
    recorded = _resident_accounts.get(modality)
    for reference in recorded[1] if recorded is not None else ():
        # Labels without a slash name a native local file, not a Hub repo.
        if isinstance(reference, str) and "/" in reference:
            repo_id = _reference_repo_id(reference.strip())
            if repo_id is not None and not model_allowed(repo_id):
                return True
    return False


def resident_hidden(modality: str | None = None, reference: str | None = None) -> bool:
    if not managed_account():
        return False
    if _resident_outside_allowlist(modality):
        return True
    if modality is not None and resident_shared_with(modality, current_account_id()):
        return False
    from core.inference import gpu_arbiter

    if modality is None:
        resident = gpu_arbiter.residents()
        if resident:
            return any(
                gpu_arbiter.owner_account(owner) != current_account_id() for owner in resident
            )
    elif gpu_arbiter.holds(modality):
        return gpu_arbiter.owner_account(modality) != current_account_id()
    if reference:
        account, references = _resident_accounts.get(modality, (OWNER.account_id, frozenset()))
        if reference not in references:
            prior = _prior_resident_accounts.get(modality)
            if prior is not None and reference in prior[1]:
                account, references = prior
        return account != current_account_id() or reference not in references
    return False


def joins_resident_runtime(modality: str, reference: str | None = None) -> bool:
    """A managed caller that did not load the resident: an ordinary load joins it (#12365)."""
    if resident_hidden(modality, reference):
        return True
    if not managed_account() or not resident_shared_with(modality, current_account_id()):
        return False
    return _resident_loader(modality) != current_account_id()


def hidden_resident_response():
    return JSONResponse(content = {"loaded": True, "yours": False})


def hidden_chat_status_response():
    """The chat status shape (``loaded`` is a list there), with nothing of the resident."""
    return JSONResponse(content = {"loaded": [], "loading": [], "yours": False})


def hidden_generate_progress_response(response_model):
    """Idle model defaults as JSON, not a bare Response; they reveal nothing resident."""
    return JSONResponse(
        content = {**response_model().model_dump(mode = "json"), "loaded": True, "yours": False}
    )


def gpu_busy_error(path: str | None = None) -> HTTPException:
    from core.inference import gpu_arbiter
    from state import active_generations

    account_id = current_account_id()
    error = gpu_arbiter.GpuBusyForAnotherAccountError(
        gpu_arbiter.current_owner() or gpu_arbiter.CHAT,
        active_generations.foreign_count(account_id),
    )
    return error.as_http_exception(path)


def require_idle_other_accounts(path: str | None = None) -> None:
    # Managed accounts, not login mode: deactivating the last drops the count mid-generation.
    if policy.installation_has_managed_accounts():
        from core.inference.gpu_arbiter import require_no_foreign_generations
        require_no_foreign_generations(current_account_id(), path = path)


def require_resident_control(modality: str, reference: str | None = None) -> None:
    require_idle_other_accounts()
    if resident_hidden(modality, reference):
        raise HTTPException(status_code = 404, detail = "Model not found")


def gpu_busy_route(handler):
    @wraps(handler)
    async def wrapped(*args, **kwargs):
        try:
            return await handler(*args, **kwargs)
        except GpuBusyForAnotherAccountError:
            error = gpu_busy_error()
            return JSONResponse(status_code = 409, content = error.detail, headers = error.headers)
        except HTTPException as exc:
            if isinstance(exc.detail, dict) and exc.detail.get("error") == "gpu_busy":
                return JSONResponse(status_code = 409, content = exc.detail, headers = exc.headers)
            raise

    return wrapped


def ambient_hf_token():
    return False if managed_account() else os.environ.get("HF_TOKEN")


def account_hf_token(token):
    """Resolve a request token without ever borrowing another account's credential.

    Managed-account requests may omit ``X-Unsloth-HF-Token`` when the account has already
    saved its own Hugging Face token in Settings.  The encrypted credential store is scoped
    by ``studio_db_path()`` under the current account context, so reading it here is safe and
    fixes download/load flows that do not echo the token in their request body.  ``False``
    remains the Hub's anonymous sentinel when no account-scoped token exists; returning
    ``None`` would allow the Hub client to fall back to the installation owner's token.
    """
    if not managed_account():
        return token
    if isinstance(token, str) and token.strip():
        return token
    try:
        from storage import credential_secrets
        saved = credential_secrets.get_hf_token()
    except Exception:  # noqa: BLE001 - an unreadable credential must fail closed
        saved = None
    return saved.strip() if isinstance(saved, str) and saved.strip() else False


def require_installation_owner() -> None:
    if managed_account():
        raise HTTPException(status_code = 403, detail = "Only the installation owner can do this")


_PUBLIC_TTL = 300.0
_PRIVATE_TTL = 30.0
_public_repos: dict[tuple[str, str, str], tuple[float, bool]] = {}
_public_lock = threading.Lock()
_public_flights: dict[tuple[str, str, str], Future] = {}
_PROBE_FANOUT = 8


_UNKNOWN_TTL = 30.0
_PROOF_TTL = 7 * 24 * 3600.0
_DEFINITIVE_HUB_STATUSES = (401, 403, 404)


def _public_verdicts_path() -> Path:
    from utils.paths.storage_roots import cache_root
    return cache_root() / "public_repos.json"


def _load_public_verdicts() -> dict[str, float]:
    try:
        data = json.loads(_public_verdicts_path().read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    oldest = time.time() - _PROOF_TTL
    return {
        name: float(stamp)
        for name, stamp in data.items()
        if isinstance(name, str) and isinstance(stamp, (int, float)) and float(stamp) > oldest
    }


def _remember_public_verdict(name: str, public: bool) -> None:
    verdicts = _load_public_verdicts()
    if public:
        verdicts[name] = time.time()
    elif name in verdicts:
        del verdicts[name]
    else:
        return
    _write_public_verdicts(verdicts)


def adopt_unnamed_public_proofs(endpoint: str) -> None:
    """Name proofs recorded before proofs carried their endpoint after the one that recorded them."""
    with _public_lock:
        verdicts = _load_public_verdicts()
        unnamed = [name for name in verdicts if "|" not in name]
        if not unnamed:
            return
        for name in unnamed:
            verdicts.setdefault(f"{endpoint.rstrip('/')}|{name}", verdicts.pop(name))
        _write_public_verdicts(verdicts)


def _write_public_verdicts(verdicts: dict[str, float]) -> None:
    path = _public_verdicts_path()
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        staging = path.with_name(path.name + ".tmp")
        staging.write_text(json.dumps(verdicts, sort_keys = True), encoding = "utf-8")
        os.replace(staging, path)
    except OSError:
        pass


def _hub_public_answer(
    repo_id: str,
    repo_type: str,
    *,
    endpoint: str | None = None,
) -> bool | None:
    """True when the Hub says public, False for private/gated/missing, None when unaskable."""
    try:
        info = _hf_api(endpoint = endpoint).repo_info(
            repo_id, repo_type = repo_type, token = False, timeout = 5.0
        )
    except Exception as exc:  # noqa: BLE001 - classified below, never trusted as public
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in _DEFINITIVE_HUB_STATUSES:
            return False
        return None
    return getattr(info, "private", None) is False and not getattr(info, "gated", False)


def _public_key(repo_id: str, repo_type: str) -> tuple[str, str, str]:
    # A repo public on one Hub may be private, or someone else's, on another.
    return (hf_constants.ENDPOINT.rstrip("/"), repo_type, repo_id.lower())


def _source_speaks_for_the_cache() -> bool:
    from utils.hub_settings import MODELSCOPE, active_source
    return active_source() != MODELSCOPE


def repo_is_public(
    repo_id: str,
    repo_type: str = "model",
    *,
    offline: bool = False,
) -> bool:
    """Only an anonymous Hub answer proves a shared-cache repo public."""
    if not _source_speaks_for_the_cache():
        return False
    key = _public_key(repo_id, repo_type)
    name = f"{key[0]}|{repo_type}:{repo_id.lower()}"
    with _public_lock:
        cached = _public_repos.get(key)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]
        if offline:
            return name in _load_public_verdicts()
        flight = _public_flights.get(key)
        leading = flight is None
        if leading:
            flight = _public_flights[key] = Future()
    if not leading:
        return flight.result()
    try:
        answer = _hub_public_answer(repo_id, repo_type, endpoint = key[0])
        with _public_lock:
            if answer is None:
                public = name in _load_public_verdicts()
                ttl = _UNKNOWN_TTL
            else:
                public = answer
                _remember_public_verdict(name, public)
                ttl = _PUBLIC_TTL if public else _PRIVATE_TTL
            if len(_public_repos) >= 4096:
                _public_repos.clear()
            _public_repos[key] = (time.monotonic() + ttl, public)
    except BaseException as exc:
        flight.set_exception(exc)
        raise
    else:
        flight.set_result(public)
        return public
    finally:
        with _public_lock:
            _public_flights.pop(key, None)


def _hub_probe_targets(references, repo_type: str, grants: set[str]) -> set[str]:
    """Distinct repo ids ``model_visible`` would ask the Hub about, cheapest checks first."""
    candidates = {}
    for reference in references:
        if not isinstance(reference, str) or not reference:
            continue
        reference = reference.strip()
        if reference.startswith(("./", "../", "~")):
            continue
        cached = _cached_repo(Path(reference))
        if cached is not None and cached[1] == repo_type:
            repo_id = cached[0]
            if _grant_key(repo_id, repo_type) not in grants:
                candidates.setdefault(repo_id, repo_id)
            continue
        parts = reference.split(":", 1)[0].split("/")
        if len(parts) < 2 or not all(parts[:2]):
            continue
        repo_id = "/".join(parts[:2])
        if _grant_key(repo_id, repo_type) not in grants:
            candidates.setdefault(repo_id, reference)
            # _model_visible falls back to the mirror of a refused upstream.
            mirror = _served_mirror(repo_id) if repo_type == "model" else None
            if mirror and _grant_key(mirror, repo_type) not in grants:
                candidates.setdefault(mirror, mirror)
    if not candidates:
        return set()
    now = time.monotonic()
    with _public_lock:
        unknown = {
            repo_id: reference
            for repo_id, reference in candidates.items()
            if (entry := _public_repos.get(_public_key(repo_id, repo_type))) is None
            or entry[0] <= now
        }
    # A local path that happens to spell a repo id resolves against the cache, not the Hub.
    return {
        repo_id
        for repo_id, reference in unknown.items()
        if not Path(reference).expanduser().exists()
    }


def _warm_public_repos(repo_ids: set[str], repo_type: str) -> None:
    """Probe unknown repos concurrently; helpers are joined so none outlives the request."""
    if len(repo_ids) < 2:
        return
    pending = deque(repo_ids)

    def drain() -> None:
        while True:
            try:
                repo_id = pending.popleft()
            except IndexError:
                return
            try:
                repo_is_public(repo_id, repo_type)
            except Exception:  # noqa: BLE001 - the serial pass below asks again and decides
                pass

    helpers = [
        account_thread(target = drain, daemon = True, name = "studio-repo-probe")
        for _ in range(min(_PROBE_FANOUT, len(pending)) - 1)
    ]
    for helper in helpers:
        helper.start()
    try:
        drain()
    finally:
        for helper in helpers:
            helper.join()


def _grant_key(repo_id: str, repo_type: str) -> str:
    return f"{repo_type}:{repo_id.strip().lower()}"


def model_grants() -> set[str]:
    """This account's grants only; absent or malformed records confer no access."""
    path = studio_db_path()
    if not path.is_file():
        return set()
    try:
        with closing(connect_studio_db(path)) as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = 'model_grants'"
            ).fetchone()
        grants = json.loads(row[0]) if row else []
        return (
            {key for key in grants if isinstance(key, str)} if isinstance(grants, list) else set()
        )
    except (sqlite3.Error, ValueError, TypeError):
        return set()


def record_model_grant(repo_id: str, repo_type: str = "model") -> None:
    """Record a grant in the initiating account's studio.db; transactional for concurrent writes."""
    if not managed_account() or not repo_id:
        return
    from core.training.account_jobs import account_is_retired

    if account_is_retired():
        return
    # Held across the write so a late completion cannot recreate a retired account's workspace.
    with storage_roots.root_retirement_lock:
        path = studio_db_path()
        try:
            storage_roots.ensure_account_dir(path.parent)
        except storage_roots.RetiredAccountError:
            return
        _write_grant(path, _grant_key(repo_id, repo_type))


def _write_grant(path: Path, key: str) -> None:
    with closing(connect_studio_db(path, timeout = 5.0)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS app_settings (key TEXT NOT NULL PRIMARY KEY, value_json TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT value_json FROM app_settings WHERE key = 'model_grants'"
        ).fetchone()
        try:
            prior = json.loads(row[0]) if row else []
        except (ValueError, TypeError):
            prior = []
        grants = (
            {key for key in prior if isinstance(key, str)} if isinstance(prior, list) else set()
        )
        grants.add(key)
        conn.execute(
            "INSERT INTO app_settings (key, value_json, updated_at) VALUES ('model_grants', ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
            (json.dumps(sorted(grants)), datetime.now(timezone.utc).isoformat()),
        )


MODEL_NOT_ALLOWED = "This model is not enabled for your account. Ask the Unsloth owner to allow it."

_allowlists: dict[str, tuple[int, tuple[str, ...] | None]] = {}
_allowlists_lock = threading.Lock()


def model_allowlist() -> tuple[str, ...] | None:
    """The caller's owner-set allowlist (#11650); ``None`` = every model, as before."""
    if not managed_account():
        return None
    account_id = current_account_id()
    generation = policy.account_generation()
    with _allowlists_lock:
        cached = _allowlists.get(account_id)
        if cached is not None and cached[0] == generation:
            return cached[1]
    from auth import storage

    try:
        allowlist = storage.account_model_allowlist(account_id)
    except Exception:  # noqa: BLE001 - never cached, so a transient error does not stick
        return ()
    with _allowlists_lock:
        if len(_allowlists) >= 256:
            _allowlists.clear()
        _allowlists[account_id] = (generation, allowlist)
    return allowlist


def model_allowed(repo_id: str) -> bool:
    allowlist = model_allowlist()
    if allowlist is None:
        return True
    repo_id = repo_id.strip().lower()
    return any(fnmatchcase(repo_id, pattern) for pattern in allowlist)


def connection_model_allowed(model_id: str) -> bool:
    allowlist = model_allowlist()
    if allowlist is None:
        return True
    model_id = (model_id or "").strip().lower()
    untagged = model_id.split(":", 1)[0]
    # OpenRouter's "latest" aliases carry a leading "~", which an allowlist entry cannot.
    candidates = {model_id, untagged, untagged.lstrip("~")}
    return any(fnmatchcase(candidate, pattern) for candidate in candidates for pattern in allowlist)


def shared_connection_view(row: dict) -> dict | None:
    from core.inference.providers import get_provider_info, provider_default_models

    view = {**row, "shared": True, "shared_by_owner": True}
    models = row.get("models") or []
    provider_type = row.get("provider_type") or ""
    if not models and get_provider_info(provider_type) is not None:
        from routes.providers import cached_catalog_models
        models = list(provider_default_models(provider_type, cached_catalog_models()))
    view["models"] = [model for model in models if connection_model_allowed(model)]
    view["available_models"] = [
        model for model in row.get("available_models") or [] if model in view["models"]
    ]
    view["manual_models"] = [
        model for model in row.get("manual_models") or [] if model in view["models"]
    ]
    return view if view["models"] else None


def require_connection_model_allowed(config: dict | None, model) -> None:
    if not config or not config.get("shared_by_owner"):
        return
    if not isinstance(model, str) or model not in (config.get("models") or []):
        raise HTTPException(status_code = 403, detail = MODEL_NOT_ALLOWED)


def _reference_repo_id(reference: str) -> str | None:
    path = Path(reference).expanduser()
    if path.is_absolute() or reference.startswith(("./", "../", "~")) or path.exists():
        cached = _cached_repo(path)
        return cached[0] if cached is not None and cached[1] == "model" else None
    parts = reference.split(":", 1)[0].split("/")
    return "/".join(parts[:2]) if all(parts[:2]) else None


def repo_visible(
    repo_id: str,
    repo_type: str = "model",
    *,
    grants: set[str] | None = None,
    offline: bool = False,
) -> bool:
    if not managed_account():
        return True
    if not repo_id:
        return False
    if repo_type == "model" and not model_allowed(repo_id):
        return False
    granted = model_grants() if grants is None else grants
    return _grant_key(repo_id, repo_type) in granted or (
        repo_is_public(repo_id, repo_type, offline = True)
        if offline
        else repo_is_public(repo_id, repo_type)
    )


def _cached_repo(path: Path) -> tuple[str, str] | None:
    for part in reversed(path.parts):
        for prefix, repo_type in (("models--", "model"), ("datasets--", "dataset")):
            if part.startswith(prefix):
                pieces = part[len(prefix) :].split("--")
                if len(pieces) in (1, 2) and all(pieces):
                    return "/".join(pieces), repo_type
    return None


def _is_own_shared_blob(path: Path, cached: tuple[str, str], resolved: Path) -> bool:
    """Hub >= 1.32 stores Xet files once per cache: snapshot -> repo blob -> <cache>/blobs/<hash[:2]>/<hash>."""
    hop, last_in_repo = path, None
    for _ in range(8):
        if not hop.is_symlink():
            break
        hop = Path(os.path.normpath(hop.parent.resolve() / os.readlink(hop)))
        if _cached_repo(hop) != cached:
            break
        last_in_repo = hop
    if last_in_repo is None or hop != resolved or not resolved.is_file() or hop.is_symlink():
        return False
    repo_blobs = last_in_repo.parent
    repo_dir = repo_blobs.parent
    return (
        repo_blobs.name == "blobs"
        and repo_dir.name == f"models--{cached[0].replace('/', '--')}"
        and resolved.parent.parent == repo_dir.parent / "blobs"
        and re.fullmatch(r"[0-9a-f]{64}", resolved.name) is not None
        and resolved.parent.name == resolved.name[:2]
    )


def cached_model_repo(reference: str) -> str | None:
    """Recover a resident's Hub identity only from a verified model-cache path."""
    from utils.hf_cache_settings import known_hf_hub_caches
    from utils.paths.path_utils import is_network_or_device_path

    if not reference or is_network_or_device_path(reference):
        return None
    try:
        path = Path(reference).expanduser()
        cached = _cached_repo(path)
        if cached is None or cached[1] != "model":
            return None
        resolved = path.resolve()
        if _cached_repo(resolved) != cached and not _is_own_shared_blob(path, cached, resolved):
            return None
        if Path(normalize_path(reference)).expanduser().resolve() != resolved:
            return None
        if any(resolved.is_relative_to(root.resolve()) for root in known_hf_hub_caches()):
            return cached[0]
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def model_visible(
    reference: str,
    *,
    grants: set[str] | None = None,
    repo_type: str = "model",
    offline: bool = False,
) -> bool:
    """Grants cover repo ids and cache snapshot/file spellings; other local paths stay private."""
    if not managed_account():
        return True
    if not isinstance(reference, str) or not reference:
        return False
    reference = reference.strip()
    normalized = normalize_path(reference)
    if normalized != reference:
        # Loaders open the forward-slash spelling, so both must be visible.
        return _model_visible(reference, grants, repo_type, offline) and _model_visible(
            normalized, grants, repo_type, offline
        )
    return _model_visible(reference, grants, repo_type, offline)


def _model_visible(reference: str, grants, repo_type: str, offline: bool) -> bool:
    access_options = {"offline": True} if offline else {}
    from utils.paths.path_utils import is_network_or_device_path

    # Before any exists()/resolve(): touching a share path is already an outbound SMB sign-in.
    if is_network_or_device_path(reference):
        return False
    path = Path(reference).expanduser()
    if path.is_absolute() or reference.startswith(("./", "../", "~")) or path.exists():
        try:
            resolved = path.resolve()
            own_roots = (workspace_root(), project_workspaces_root())
            if any(resolved.is_relative_to(root.resolve()) for root in own_roots):
                return True
            from utils.hf_cache_settings import known_hf_hub_caches

            if not any(resolved.is_relative_to(root.resolve()) for root in known_hf_hub_caches()):
                return False
            cached = _cached_repo(path)
            if cached is not None:
                # Snapshots point at their own repo's blobs; cross-repo links are refused.
                actual = _cached_repo(resolved)
                own = actual == cached or (
                    cached[1] == "model" and _is_own_shared_blob(path, cached, resolved)
                )
                return own and repo_visible(cached[0], cached[1], grants = grants, **access_options)
        except (OSError, RuntimeError, ValueError):
            return False
        return False
    repo_id = reference.split(":", 1)[0]
    parts = repo_id.split("/")
    if not all(parts[:2]):
        return False
    repo_id = "/".join(parts[:2])
    if repo_visible(repo_id, repo_type, grants = grants, **access_options):
        return True
    # A mirrored upstream loads from its byte-identical public mirror, so it is as visible as that mirror.
    mirror = _served_mirror(repo_id) if repo_type == "model" else None
    return bool(mirror) and repo_visible(mirror, repo_type, grants = grants, **access_options)


def _served_mirror(repo_id: str) -> Optional[str]:
    try:
        from core.inference.diffusion_families import mirror_repo
    except Exception:  # noqa: BLE001 - no diffusion stack, no mirrors
        return None
    return mirror_repo(repo_id)


def listed_adapters(identifier) -> list[str]:
    """The adapters an X-LoRA adapter_config.json lists: PEFT opens each by path or Hub id, past the
    checks that cover only the adapter and its base."""
    config = None
    try:
        path = Path(str(identifier)).expanduser()
        if path.is_dir():
            config = json.loads((path / "adapter_config.json").read_text(encoding = "utf-8-sig"))
        else:
            from huggingface_hub import try_to_load_from_cache
            from utils.hf_cache_settings import active_hf_hub_cache

            cached = try_to_load_from_cache(
                str(identifier), "adapter_config.json", cache_dir = active_hf_hub_cache()
            )
            if isinstance(cached, str):
                config = json.loads(Path(cached).read_text(encoding = "utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return []
    if not isinstance(config, dict) or str(config.get("peft_type") or "").upper() != "XLORA":
        return []
    adapters = config.get("adapters")
    entries = (
        adapters.values()
        if isinstance(adapters, dict)
        else adapters
        if isinstance(adapters, list)
        else ()
    )
    return [entry.strip() for entry in entries if isinstance(entry, str) and entry.strip()]


def require_listed_adapters_access(identifier) -> None:
    """A managed account may load an X-LoRA adapter only if it may load every adapter it lists."""
    if managed_account():
        for entry in listed_adapters(identifier):
            require_model_access(entry)


_MAX_ADAPTER_CHAIN = 4


def require_adapter_chain_access(base) -> None:
    """A base that carries its own adapter_config.json makes transformers load the model named there:
    a managed account must be allowed every model along that chain, not only the first base."""
    if not managed_account() or not isinstance(base, str) or not base.strip():
        return
    from utils.models.model_config import get_base_model_from_lora_identifier

    seen = {base.strip()}
    current = base.strip()
    for _ in range(_MAX_ADAPTER_CHAIN):
        try:
            # False: the account's lookup never borrows the operator's token.
            nxt = get_base_model_from_lora_identifier(current, False)
        except Exception:
            return
        if not isinstance(nxt, str) or not nxt.strip() or nxt.strip() in seen:
            return
        current = nxt.strip()
        seen.add(current)
        require_model_access(current)


def require_model_access(
    reference: str,
    repo_type: str = "model",
    *,
    offline: bool = False,
    hf_token = None,
) -> None:
    access_options = {"offline": True} if offline else {}
    if not model_visible(reference, repo_type = repo_type, **access_options):
        from utils.paths.path_utils import is_network_or_device_path

        # The allowlist check below resolves the reference on disk: not for a share path.
        if isinstance(reference, str) and is_network_or_device_path(reference):
            raise HTTPException(status_code = 404, detail = "Model not found")
        if repo_type == "model":
            require_model_allowed(reference)
        if not offline and _grant_with_token(reference, repo_type, hf_token):
            return
        raise HTTPException(status_code = 404, detail = "Model not found")


def _grant_with_token(reference, repo_type: str, hf_token) -> bool:
    token = account_hf_token(hf_token)
    if not isinstance(reference, str) or not token:
        return False
    repo_id = _reference_repo_id(reference.strip())
    if repo_id is None or not _source_speaks_for_the_cache():
        return False
    if repo_type == "model" and not model_allowed(repo_id):
        return False
    from hub.utils.hf_tokens import _explicit_token_reaches_repo

    # HfApi.auth_check has no timeout; this probe is bounded.
    if _explicit_token_reaches_repo(repo_id, token, repo_type) is not True:
        return False
    record_model_grant(repo_id, repo_type)
    return model_visible(reference, repo_type = repo_type)


def require_media_model_access(request) -> None:
    require_model_access(request.model_path, hf_token = request.hf_token)
    if request.base_repo:
        require_model_access(request.base_repo, hf_token = request.hf_token)


def require_model_allowed(reference) -> None:
    """The allowlist alone, for routes that fetch a Hub model without the visibility gate."""
    if not isinstance(reference, str) or model_allowlist() is None:
        return
    reference = reference.strip()
    # Loaders open the forward-slash spelling, so both must be allowed.
    for spelling in dict.fromkeys((reference, normalize_path(reference))):
        repo_id = _reference_repo_id(spelling)
        if repo_id is not None and not model_allowed(repo_id):
            raise HTTPException(status_code = 403, detail = MODEL_NOT_ALLOWED)


def _row_reference(row):
    get = row.get if isinstance(row, dict) else lambda key, default = None: getattr(row, key, default)
    return get("path") or get("local_path") or get("repo_id") or get("model_id") or get("id")


def filter_model_rows(rows, *, repo_type: str = "model"):
    """Filter after shared scans/caches; never store a caller's filtered catalog globally."""
    if not managed_account():
        return rows
    grants = model_grants()
    rows = list(rows)
    references = [_row_reference(row) for row in rows]
    _warm_public_repos(_hub_probe_targets(references, repo_type, grants), repo_type)
    return [
        row
        for row, reference in zip(rows, references)
        if model_visible(reference, grants = grants, repo_type = repo_type)
    ]


def private_directory(path: str, folder: str) -> str:
    """Rebase import-time owner defaults; refuse account-external scans."""
    if not managed_account():
        return path
    from utils.paths.path_utils import is_network_or_device_path
    from utils.paths.storage_roots import studio_root

    # Before resolve(): touching a share path is already an outbound SMB sign-in.
    if is_network_or_device_path(path):
        raise HTTPException(status_code = 404, detail = "Directory not found")

    normalized = normalize_path(path)
    if normalized != path:
        # Scanners open the forward-slash spelling, so it must be the account's own too.
        private_directory(normalized, folder)
    legacy = studio_root() / folder
    target = workspace_root() / folder if Path(path).resolve() == legacy.resolve() else Path(path)
    # The project workspace counts as the account's own, matching within_account().
    own_roots = (workspace_root(), project_workspaces_root())
    resolved = target.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in own_roots):
        raise HTTPException(status_code = 404, detail = "Directory not found")
    return str(target)


def authorize_download(repo_id: str, repo_type: str, hf_token) -> None:
    """A cache hit is not proof the requester may read private Hub content."""
    if not managed_account():
        return
    if repo_type == "model" and not model_allowed(repo_id or ""):
        raise HTTPException(status_code = 403, detail = MODEL_NOT_ALLOWED)
    if not _source_speaks_for_the_cache():
        raise HTTPException(
            status_code = 403,
            detail = "Only the installation owner can download while ModelScope is the model source",
        )
    try:
        api = _hf_api()
        token = account_hf_token(hf_token)
        info = api.repo_info(repo_id, repo_type = repo_type, token = token, timeout = 5.0)
        if getattr(info, "gated", False):
            # Gated repo metadata is public even when the caller cannot read its files.
            api.auth_check(repo_id, repo_type = repo_type, token = token)
    except Exception as exc:  # noqa: BLE001 - a cached file is never a grant
        raise HTTPException(status_code = 404, detail = "Repository not found") from exc


def require_media_references(request) -> None:
    from utils.paths.path_utils import is_network_or_device_path

    # Before the resolve()/is_dir() calls below: touching a share path is already an outbound SMB sign-in.
    fields = (
        "model_path",
        "gguf_filename",
        "transformer_prequant_path",
        "text_encoder_file",
        "vae_file",
    )
    for name in fields:
        value = getattr(request, name, None)
        for item in value if isinstance(value, (list, tuple)) else [value]:
            if isinstance(item, str) and is_network_or_device_path(item):
                raise HTTPException(status_code = 404, detail = "Model not found")
    require_media_adapters(request)
    for name in ("gguf_filename", "transformer_prequant_path"):
        reference = getattr(request, name, None)
        if not isinstance(reference, str) or not reference:
            continue
        path = Path(reference).expanduser()
        if name == "transformer_prequant_path":
            require_model_access(str(path.resolve()))
        elif path.is_absolute():
            require_model_access(reference)
        elif ".." in path.parts:
            raise HTTPException(status_code = 404, detail = "Model not found")
        elif Path(request.model_path).is_absolute():
            require_model_access(str(Path(request.model_path) / path))
    for reference in media_component_file_references(request):
        if reference is None:
            raise HTTPException(status_code = 404, detail = "Model not found")
        require_model_access(reference)


def media_component_file_references(request) -> list[str | None]:
    """What each supplied text-encoder / VAE file loads: a resolved local path or the Hub ``owner/repo``. None for a
    relative path with no local ``model_path`` to resolve against. Mirrors ``parse_component_file``."""
    supplied = getattr(request, "text_encoder_file", None)
    supplied = [supplied] if isinstance(supplied, str) else list(supplied or ())
    vae_file = getattr(request, "vae_file", None)
    if isinstance(vae_file, str) and vae_file:
        supplied.append(vae_file)
    root = None
    raw_model_path = str(getattr(request, "model_path", "") or "")
    try:
        model_path = Path(raw_model_path).expanduser()
        # The loader roots at any model_path that exists, relative to the server's folder too.
        if model_path.is_absolute() or (raw_model_path and model_path.exists()):
            root = model_path if model_path.is_dir() else model_path.parent
    except OSError:
        root = None
    references: list[str | None] = []
    for reference in supplied:
        if not isinstance(reference, str) or not reference.strip():
            continue
        spec = reference.strip()
        path = Path(spec).expanduser()
        if path.is_absolute():
            references.append(str(path.resolve()))
            continue
        local = root / path if root is not None else None
        if local is not None and (
            spec.startswith(".") or "\\" in spec or len(path.parts) < 3 or local.is_file()
        ):
            references.append(str(local.resolve()))
        elif local is None and (spec.startswith(".") or "\\" in spec or len(path.parts) < 3):
            references.append(None)
        elif ".." in path.parts:
            # No Hub file is named so; the loader would open it as a local path.
            references.append(None)
        else:
            references.append("/".join(spec.replace("\\", "/").split("/")[:2]))
    return references


def resident_components(status: dict, modality: str | None = None) -> list[str]:
    repo_id = status.get("repo_id")
    references = [repo_id, status.get("base_repo")]
    primary, components = _resident_components.get(modality, ("", frozenset()))
    # Baked adapters are absent from status(), so the load's authorized list stands in.
    if primary and repo_id and primary == repo_id:
        references.extend(sorted(components))
    return [ref for ref in references if isinstance(ref, str) and ref]


def require_media_generation_access(status: dict, modality: str | None = None) -> None:
    """Recheck the actual resident before a cache-only generation reuses it."""
    if managed_account() and status.get("loaded"):
        for reference in resident_components(status, modality):
            require_model_access(reference)


def foreign_work_active() -> bool:
    if not policy.installation_has_managed_accounts():
        return False
    from state import active_generations
    return bool(active_generations.foreign_count(current_account_id()))


def require_download_progress_access(
    registry,
    repo_id: str,
    repo_type: str = "model",
) -> None:
    if not managed_account():
        return
    from hub.services import download_lifecycle
    if not any(
        download_lifecycle.download_belongs_to_account(registry, ref.key)
        for ref in registry.active_job_refs(repo_id)
    ):
        require_model_access(repo_id, repo_type)


def require_media_adapters(request) -> None:
    if not managed_account():
        return
    for reference in media_adapter_references(request):
        require_model_access(reference)


def media_adapter_references(request) -> list[str]:
    """Resolve catalog aliases to the repo or path each adapter loads."""
    references: list[str] = []
    loras = getattr(request, "loras", None)
    controlnet = getattr(request, "controlnet", None)
    groups = []
    if loras:
        from core.inference import diffusion_lora

        # Copies are hidden from the listing but resolve by id, so they must authorize by their path.
        groups.append((loras, diffusion_lora.list_loras(include_copies = True)))
    if controlnet:
        from core.inference import diffusion_controlnet
        groups.append(([controlnet], diffusion_controlnet.list_controlnets()))
    for selections, entries in groups:
        by_id = {entry.id: entry for entry in entries}
        for selection in selections:
            entry = by_id.get(selection.id)
            references.append(
                (entry.local_path or entry.repo_id) if entry is not None else selection.id
            )
    return references
