# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from enum import Enum


class LoadPolicy(str, Enum):
    ANY = "any"
    # Only a load that cannot unload the chat model.
    BESIDE_ONLY = "beside_only"
    NEVER = "never"


def policy_for_credential(
    *,
    internal: bool,
    key_name: object,
    access: object = None,
) -> LoadPolicy:
    from auth.storage import (
        API_KEY_ACCESS_INFERENCE,
        STUDIO_CHAT_TOOLS_API_KEY_NAME,
        STUDIO_CHAT_TOOLS_KEY_NAME,
    )

    if access == API_KEY_ACCESS_INFERENCE:
        return LoadPolicy.NEVER
    if internal and key_name in (STUDIO_CHAT_TOOLS_KEY_NAME, STUDIO_CHAT_TOOLS_API_KEY_NAME):
        return LoadPolicy.BESIDE_ONLY
    return LoadPolicy.ANY


def may_switch_chat_model() -> bool:
    """An opted-in inference-only key stays LoadPolicy.NEVER."""
    from utils.account_context import current_account
    return current_load_policy() is LoadPolicy.ANY or current_account().model_switch


def owner_chat_loads_beside() -> bool:
    """Allowed without "Switch model by request": it never unloads the chat model."""
    from utils.account_context import current_account, is_owner_context
    return (
        current_load_policy() is LoadPolicy.BESIDE_ONLY
        and current_account().ui_chat
        and is_owner_context()
    )


_counted_parents: set[int] = set()


def note_counted_parent(key_id: int) -> None:
    _counted_parents.add(key_id)


def forget_counted_parent(key_id: int) -> None:
    _counted_parents.discard(key_id)


def parent_chat_counted() -> bool:
    from utils.account_context import current_account
    account = current_account()
    return account.key_id in _counted_parents and current_load_policy() is LoadPolicy.BESIDE_ONLY


def current_load_policy() -> LoadPolicy:
    from utils.account_context import current_account
    try:
        return LoadPolicy(current_account().load_policy)
    except ValueError:
        return LoadPolicy.NEVER
