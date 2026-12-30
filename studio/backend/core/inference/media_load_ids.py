# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time
import uuid
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

_CANCELLED_TTL_S = 24 * 3600.0
# Per (slot, account): a newer token evicts only its own account's entries.
_PER_ACCOUNT = 4096
_now = time.monotonic
# Bumped under _lock on each admission and token unload, so a status read can spot a change.
_generation = 0
_SNAPSHOT_TRIES = 3
MAX_TOKEN_LEN = 128


class LoadCancelledError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("This load was cancelled by an unload before it started.")


@dataclass
class _Record:
    token: Optional[str]
    engine: Any
    epoch: Any
    prior: Callable[[], Any]
    key: Any = None
    # The accounts that loaded or rejoined this load, and those of the model it replaces (None: unknown).
    accounts: frozenset = frozenset()
    prior_accounts: Optional[frozenset] = None


def _weak(state: Any) -> Callable[[], Any]:
    if state is None:
        return lambda: None
    try:
        return weakref.ref(state)
    except TypeError:
        return lambda: state


_lock = threading.Lock()
_current: dict[str, _Record] = {}
# Previous publisher (token, engine, state, accounts) of the resident state; a failed load keeps it.
_published: dict[str, tuple[str, Any, Any, Optional[frozenset]]] = {}
_seen: dict[tuple[str, str], "OrderedDict[str, None]"] = {}
_cancelled: dict[tuple[str, str], "OrderedDict[str, float]"] = {}


def _account() -> str:
    from utils.account_context import current_account_id
    return current_account_id()


def _remember(
    table: dict,
    modality: str,
    token: str,
    value: Any = None,
) -> None:
    tokens = table.setdefault((modality, _account()), OrderedDict())
    tokens[token] = value
    tokens.move_to_end(token)
    while len(tokens) > _PER_ACCOUNT:
        tokens.popitem(last = False)


def _cancel(modality: str, token: str) -> None:
    now = _now()
    tokens = _cancelled.get((modality, _account()))
    while tokens and next(iter(tokens.values())) <= now:
        tokens.popitem(last = False)
    _remember(_cancelled, modality, token, now + _CANCELLED_TTL_S)


def _media_lock():
    from hub.services.models.account_access import media_load_lock
    return media_load_lock


def refuse_cancelled(modality: str, load_token: Optional[str]) -> None:
    if load_token:
        with _lock:
            tokens = _cancelled.get((modality, _account()), {})
            expiry = tokens.pop(load_token, None)
            if expiry is not None and expiry > _now():
                raise LoadCancelledError()


def admitting(modality: str, engine: Any, load_token: Optional[str]) -> Any:
    """Call under media_load_lock before begin_load, for every load, with or without a token."""
    refuse_cancelled(modality, load_token)
    with _lock:
        record = _current.get(modality)
        state = getattr(engine, "_state", None)
        loading = getattr(engine, "loading_repo_ids", None)
        in_flight = callable(loading) and bool(loading())
        if (
            record is not None
            and state is not None
            and not in_flight
            and _describes(record, engine)
        ):
            # After a failed load the engine can still swap the state of the model that stayed.
            failed = getattr(getattr(engine, "_loading", None), "error", None) is not None
            accounts = record.prior_accounts if failed else record.accounts
            _published[modality] = (record.token, engine, _weak(state), accounts)
    # A cached load can publish its state before begin_load returns.
    return state


def keeps_loaded(modality: str, engine: Any, same: Callable[[Any, Any], bool]) -> bool:
    """Whether ``rejoin`` would keep the loaded model, without joining it."""
    with _lock:
        record = _current.get(modality)
        state = getattr(engine, "_state", None)
        if record is None or record.key is None or state is None or not _describes(record, engine):
            return False
        return same(record.key, state)


def rejoin(
    modality: str, engine: Any, load_token: Optional[str], same: Callable[[Any, Any], bool]
) -> bool:
    """Call under media_load_lock."""
    global _generation
    refuse_cancelled(modality, load_token)
    with _lock:
        record = _current.get(modality)
        state = getattr(engine, "_state", None)
        if record is None or record.key is None or state is None:
            return False
        loading = getattr(engine, "loading_repo_ids", None)
        if (callable(loading) and loading()) or not _describes(record, engine):
            return False
        if not same(record.key, state):
            return False
        _generation += 1
        token = load_token or f"studio-{uuid.uuid4().hex}"
        _current[modality] = replace(record, token = token, accounts = record.accounts | {_account()})
        _remember(_seen, modality, token)
        return True


def forget_key(modality: str) -> None:
    """After a failed render, or one that left the model on a slower path, the next load is a real one."""
    with _lock:
        record = _current.get(modality)
        if record is not None:
            record.key = None


def admitted(
    modality: str,
    engine: Any,
    load_token: Optional[str],
    prior: Any,
    key: Any = None,
) -> None:
    global _generation
    with _lock:
        _generation += 1
        token = load_token or f"studio-{uuid.uuid4().hex}"
        published = _published.get(modality)
        replaced = published is not None and published[1] is engine and published[2]() is prior
        _current[modality] = _Record(
            token,
            engine,
            getattr(engine, "_load_token", None),
            _weak(prior),
            key,
            frozenset({_account()}),
            published[3] if replaced else None,
        )
        _remember(_seen, modality, token)


def _describes(record: _Record, engine: Any) -> bool:
    if record.engine is not engine or getattr(engine, "_load_token", None) != record.epoch:
        return False
    loading = getattr(engine, "loading_repo_ids", None)
    if callable(loading) and loading():
        return True
    state = getattr(engine, "_state", None)
    return state is not None and state is not record.prior()


def _anothers_model(modality: str, engine: Any) -> Any:
    """The state that the newest load replaces, if this managed account neither loaded nor rejoined it."""
    from hub.services.models.account_access import managed_account

    if not managed_account():
        return None
    with _lock:
        record = _current.get(modality)
        if record is None or record.engine is not engine:
            return None
        if record.prior_accounts is not None and _account() in record.prior_accounts:
            return None
        return record.prior()


def replaces_anothers_model(modality: str, engine: Any) -> bool:
    return _anothers_model(modality, engine) is not None


def holds_anothers_model(modality: str, engine: Any) -> bool:
    """That model is still in the engine, so its status describes it although this account holds the card."""
    state = _anothers_model(modality, engine)
    return state is not None and getattr(engine, "_state", None) is state


def own_load_id(modality: str, engine: Any) -> Optional[str]:
    with _lock:
        record = _current.get(modality)
        if record is None or _account() not in record.accounts or not _describes(record, engine):
            return None
        return record.token


def _slot_token(modality: str, engine: Any) -> Optional[str]:
    # Call under _lock.
    record = _current.get(modality)
    if record is not None and _describes(record, engine):
        return record.token
    loading = getattr(engine, "loading_repo_ids", None)
    if callable(loading) and loading():
        return None
    published = _published.get(modality)
    state = getattr(engine, "_state", None)
    if published is not None and published[1] is engine and state is not None:
        if published[2]() is state:
            return published[0]
    return None


def _resident_token(modality: str, engine: Any) -> Optional[str]:
    # Call under _lock; a load in flight does not hide the resident token.
    state = getattr(engine, "_state", None)
    if state is None:
        return None
    record = _current.get(modality)
    loading = getattr(engine, "loading_repo_ids", None)
    in_flight = callable(loading) and bool(loading())
    if record is not None and not in_flight and _describes(record, engine):
        return record.token
    published = _published.get(modality)
    if published is not None and published[1] is engine and published[2]() is state:
        return published[0]
    return None


def snapshot(
    modality: str, engine: Any, read_status: Callable[[], Any]
) -> tuple[Any, Optional[str]]:
    """load_id is None when an admission or token unload landed during every read."""
    status, load_id, _ = snapshot_ids(modality, engine, read_status)
    return status, load_id


def snapshot_ids(
    modality: str, engine: Any, read_status: Callable[[], Any]
) -> tuple[Any, Optional[str], Optional[str]]:
    status = None
    for _ in range(_SNAPSHOT_TRIES):
        with _lock:
            generation = _generation
        status = read_status()
        with _lock:
            if _generation == generation:
                return status, _slot_token(modality, engine), _resident_token(modality, engine)
    return status, None, None


def current_id(modality: str, engine: Any) -> Optional[str]:
    with _lock:
        return _slot_token(modality, engine)


def _in_flight_unlocked(engine: Any) -> bool:
    # Runs inside the engine's own lock, which loading_repo_ids() would take again.
    if not hasattr(engine, "_loading"):
        loading = getattr(engine, "loading_repo_ids", None)
        return bool(callable(loading) and loading())
    loading = engine._loading
    return loading is not None and getattr(loading, "error", None) is None


def _still_named(record: Optional[_Record], published: Any, engine: Any) -> Callable[[], bool]:
    if record is not None:

        def guard() -> bool:
            if getattr(engine, "_load_token", None) != record.epoch:
                return False
            if _in_flight_unlocked(engine):
                return True
            state = getattr(engine, "_state", None)
            return state is not None and state is not record.prior()

        return guard
    # Weak, so this recheck does not keep alive the model the unload tears down.
    resident = published[2]

    def guard_resident() -> bool:
        state = getattr(engine, "_state", None)
        return state is not None and state is resident() and not _in_flight_unlocked(engine)

    return guard_resident


def unload_if_current(
    modality: str, engine: Any, load_token: str, unload: Callable[[Callable[[], bool]], Any]
) -> tuple[str, Any]:
    global _generation
    with _media_lock():
        with _lock:
            record = _current.get(modality)
            if _slot_token(modality, engine) != load_token:
                if load_token in _seen.get((modality, _account()), ()):
                    return "superseded", None
                _cancel(modality, load_token)
                return "cancelled", None
            named = record if record is not None and record.token == load_token else None
            only_if = _still_named(named, _published.get(modality), engine)
        # Under media_load_lock, so no load is admitted before this unload runs.
        status = unload(only_if)
        if status is None:
            return "superseded", None
        with _lock:
            _generation += 1
            if _current.get(modality) is record:
                del _current[modality]
            _published.pop(modality, None)
        return "unloaded", status


def _reset_for_tests() -> None:
    with _lock:
        _current.clear()
        _published.clear()
        _seen.clear()
        _cancelled.clear()
