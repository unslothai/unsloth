# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The models an API key is limited to, by the ids /v1/models lists. An alias never stands for its model."""

from __future__ import annotations

from typing import Any, Optional

from utils.account_context import current_account

NAME_A_MODEL = (
    "This API key is limited to selected models, so each request must name one of them in 'model'."
)
NO_PROVIDERS = "This API key is limited to selected models, so it cannot pick a provider."


def limited() -> bool:
    return current_account().allowed_models is not None


def refusal(name: object) -> str:
    return f"This API key may not use the model '{name}'. The Unsloth owner can allow it in Settings > API."


def permits(name: object) -> bool:
    allowed = current_account().allowed_models
    if allowed is None:
        return True
    return isinstance(name, str) and name.strip().lower() in allowed


def _granted_connection(name: object) -> bool:
    # Connected models have their own switch per key, which connection_api checks.
    from core.inference.connection_api import is_published_id
    return is_published_id(name)


def permits_request(name: object) -> bool:
    return permits(name) or _granted_connection(name)


def visible(rows: list[dict]) -> list[dict]:
    """Rows this key may see. Connected rows are listed only once granted."""
    if not limited():
        return rows
    shown = []
    for row in rows:
        if not permits_request(row.get("id")):
            continue
        if "alias_for" in row and not permits(row["alias_for"]):
            row = {k: v for k, v in row.items() if k != "alias_for"}
        shown.append(row)
    return shown


def resident_name(public_id: Optional[str], quant: Optional[str] = None) -> Optional[str]:
    """The name this key may know the loaded model by, or None to hide it."""
    if not public_id or not limited():
        return public_id
    names = [public_id, f"{public_id}:{quant}"] if quant else [public_id]
    for name in names:
        if permits(name):
            return name
    from utils.model_aliases import get_model_aliases

    targets = {name.lower() for name in names}
    return next(
        (
            alias["name"]
            for alias in get_model_aliases()
            if alias["model"].lower() in targets and permits(alias["name"])
        ),
        None,
    )


def visible_loaded(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Loaded rows carry no aliases, so a key that may only use an alias sees the row under it."""
    if not limited():
        return entries
    shown = []
    for entry in entries:
        name = resident_name(entry.get("id"), entry.get("quant"))
        if name == entry.get("id"):
            shown.append(entry)
        elif name:
            shown.append({**{k: v for k, v in entry.items() if k != "display_name"}, "id": name})
    return shown
