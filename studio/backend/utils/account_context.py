# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""New threads must rebind the account via run_as; asyncio tasks inherit it."""

from __future__ import annotations

import sys
import threading
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Optional, TypeVar

OWNER_ACCOUNT_ID = "owner"
OWNER_USERNAME = "unsloth"
ROLE_OWNER = "owner"
ROLE_USER = "user"

T = TypeVar("T")
_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(frozen = True, **_SLOTS)
class AccountContext:
    """account_id is the storage key; username is not."""

    account_id: str
    username: str
    role: str = ROLE_USER
    credential_gen: Optional[str] = field(default = None, compare = False, repr = False)
    via_api_key: bool = field(default = False, compare = False)
    # A core.inference.load_policy.LoadPolicy value.
    load_policy: str = field(default = "any", compare = False)
    ui_chat: bool = field(default = False, compare = False)
    key_id: Optional[int] = field(default = None, compare = False)
    model_switch: bool = field(default = False, compare = False)
    # Lowercased model names an API key is limited to; None is every model.
    allowed_models: Optional[frozenset[str]] = field(default = None, compare = False)

    @property
    def is_owner(self) -> bool:
        return self.role == ROLE_OWNER

    @property
    def is_signed_in_owner(self) -> bool:
        """No credential_gen: keyless or background, not a UI session."""
        return self.is_owner and self.credential_gen is not None and not self.via_api_key


OWNER = AccountContext(OWNER_ACCOUNT_ID, OWNER_USERNAME, ROLE_OWNER)

_current: ContextVar[AccountContext] = ContextVar("unsloth_account", default = OWNER)


def current_account() -> AccountContext:
    return _current.get()


def current_account_id() -> str:
    return _current.get().account_id


def context_is_bound() -> bool:
    return _current.get(None) is not None


def is_owner_context() -> bool:
    return _current.get().is_owner


def via_api_key_context() -> bool:
    return _current.get().via_api_key


def as_api_caller(account: AccountContext) -> AccountContext:
    return replace(account, via_api_key = True)


def bind_account(account: AccountContext) -> Token[AccountContext]:
    if not isinstance(account, AccountContext) or not account.account_id:
        raise ValueError("bind_account needs an AccountContext with an account_id")
    return _current.set(account)


def reset_account(token: Token[AccountContext]) -> None:
    _current.reset(token)


def run_as(account: AccountContext, target: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Synchronous only; use arun_as for coroutines."""
    token = bind_account(account)
    try:
        result = target(*args, **kwargs)
    finally:
        reset_account(token)
    if hasattr(result, "__await__"):
        raise TypeError(
            "run_as was given an awaitable; use arun_as so the binding outlives the await"
        )
    return result


async def arun_as(account: AccountContext, awaitable: Awaitable[T]) -> T:
    token = bind_account(account)
    try:
        return await awaitable
    finally:
        reset_account(token)


def account_thread(
    *,
    target: Callable[..., Any],
    account: AccountContext | None = None,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    **thread_kwargs: Any,
) -> threading.Thread:
    """Captures the account at thread creation, not start."""
    bound = account or current_account()
    return threading.Thread(
        target = run_as,
        args = (bound, target, *args),
        kwargs = kwargs or {},
        **thread_kwargs,
    )
