# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in chat models for ordinary API keys. The existing external:: ids used by
Studio and coding agents never confer permission to spend a saved credential."""

from __future__ import annotations

import hashlib
import json
import re

from fastapi import HTTPException

from auth import storage
from core.inference.providers import answers_decisions_only, get_provider_info
from storage import providers_db
from utils.account_context import current_account

PREFIX = "connection::"


def is_published_id(model: object) -> bool:
    return isinstance(model, str) and model.startswith(PREFIX)


def uses_grant(payload) -> bool:
    """Whether a chat names an id published here. A connected Unsloth publishes the same kind of id;
    a chat routed to it names that id as the provider's own model."""
    routed = payload.provider_id or payload.provider_type
    return is_published_id(payload.model) and not (
        routed and payload.external_model == payload.model
    )


def _eligible(row: dict) -> bool:
    kind = row["provider_type"]
    info = get_provider_info(kind)
    return bool(
        row["is_enabled"]
        and not row.get("shared_by_owner")
        and info
        and not info.get("managed")
        and info.get("auth_kind", "api_key") == "api_key"
        and kind not in ("claude_agent", "opencode_go")
        and not answers_decisions_only(kind, row.get("api_type"))
        and not providers_db.base_url_carries_credential(row.get("base_url"))
    )


def _public_id(row: dict, model: str) -> str:
    # Stable across renames and key rotation. Editing the destination requires
    # fresh consent. The readable part is safe in a /models/{id} URL.
    target = [row["id"], row["provider_type"], row.get("base_url"), row.get("api_type"), model]
    suffix = hashlib.sha256(json.dumps(target).encode()).hexdigest()[:24]
    label = re.sub(r"[^a-zA-Z0-9._-]+", "-", model).strip("-")[:80] or "model"
    return f"{PREFIX}{label}-{suffix}"


def available_models() -> dict[str, dict]:
    return {
        _public_id(row, model): {
            "provider_id": row["id"],
            "connection": row["display_name"],
            "model": model,
        }
        for row in providers_db.list_providers()
        if _eligible(row)
        for model in row["models"]
        if model and model != "default"
    }


def _grants() -> set[str]:
    account = current_account()
    if not (account.is_owner and account.via_api_key and account.key_id is not None):
        return set()
    keys = storage.connection_api_keys(account.username, account.key_id)
    return set(keys[0]["models"]) if keys else set()


def catalog() -> list[dict]:
    granted = _grants()
    if not granted:
        return []
    return [
        {
            "id": name,
            "object": "model",
            "created": 0,
            "owned_by": "unsloth-connection",
            "display_name": entry["model"],
        }
        for name, entry in available_models().items()
        if name in granted
    ]


def resolve(name: str) -> tuple[str, str]:
    if name in _grants():
        entry = available_models().get(name)
        if entry:
            return entry["provider_id"], entry["model"]
    raise HTTPException(status_code = 404, detail = "Connected model unavailable for this API key.")


def require_grant(name: str, row: dict, model: str) -> None:
    """Recheck inside the provider lock immediately before resolving its credential."""
    if not (
        _eligible(row)
        and model in row["models"]
        and name == _public_id(row, model)
        and name in _grants()
    ):
        raise HTTPException(status_code = 403, detail = "Connected model access changed.")
