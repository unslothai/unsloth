# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Preference-pair dataset handling for DPO training."""

PREFERENCE_ROLES = ("prompt", "chosen", "rejected")
_PREFERENCE_ALIASES = {
    "prompt": ("prompt", "question", "query", "instruction", "input", "context"),
    "chosen": ("chosen", "chosen_response", "accepted", "positive", "preferred", "winner"),
    "rejected": (
        "rejected",
        "rejected_response",
        "unaccepted",
        "negative",
        "dispreferred",
        "loser",
    ),
}


def _dataset_columns(dataset) -> list[str]:
    columns = getattr(dataset, "column_names", None)
    if columns is not None:
        return list(columns)
    try:
        return list(next(iter(dataset)).keys())
    except (StopIteration, TypeError, AttributeError):
        return []


def resolve_preference_mapping(dataset, custom_mapping=None) -> tuple[dict[str, str], list[str]]:
    """Resolve column-to-role mappings to the canonical TRL preference columns."""
    columns = _dataset_columns(dataset)
    column_set = set(columns)
    mapping: dict[str, str] = {}

    if custom_mapping:
        for column, role in custom_mapping.items():
            if str(column).startswith("__") or role not in PREFERENCE_ROLES:
                continue
            if column not in column_set:
                raise ValueError(f"Preference mapping references missing column '{column}'.")
            if role in mapping and mapping[role] != column:
                raise ValueError(
                    f"Preference role '{role}' is mapped more than once; choose one column."
                )
            mapping[role] = column

    for role in PREFERENCE_ROLES:
        if role in mapping:
            continue
        for alias in _PREFERENCE_ALIASES[role]:
            if alias in column_set:
                mapping[role] = alias
                break

    missing = [role for role in PREFERENCE_ROLES if role not in mapping]
    if not missing and len(set(mapping.values())) != len(PREFERENCE_ROLES):
        raise ValueError("Each DPO role must use a different dataset column.")
    return mapping, missing


def check_preference_dataset_format(dataset, custom_mapping=None) -> dict:
    """Describe whether a dataset can be used for DPO and which columns map to each role."""
    columns = _dataset_columns(dataset)
    try:
        mapping, missing = resolve_preference_mapping(dataset, custom_mapping)
    except ValueError as exc:
        return {
            "requires_manual_mapping": True,
            "detected_format": "preference",
            "columns": columns,
            "suggested_mapping": None,
            "is_image": False,
            "multimodal_columns": None,
            "warning": str(exc),
        }

    warning = None
    if missing:
        warning = (
            f"DPO requires prompt, chosen, and rejected columns. Missing: {', '.join(missing)}."
        )
    return {
        "requires_manual_mapping": bool(missing),
        "detected_format": "preference",
        "columns": columns,
        "suggested_mapping": mapping or None,
        "is_image": False,
        "multimodal_columns": None,
        "warning": warning,
    }


def _validate_preference_value(value, role: str) -> str:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"DPO column '{role}' contains an empty string.")
        return "text"
    if isinstance(value, list):
        if not value or not all(isinstance(message, dict) for message in value):
            raise ValueError(
                f"DPO column '{role}' must contain non-empty text or chat messages."
            )
        for message in value:
            role_value = message.get("role")
            if not isinstance(role_value, str) or not role_value.strip():
                raise ValueError(
                    f"DPO column '{role}' chat messages must include a non-empty role."
                )
            content = message.get("content")
            if isinstance(content, str):
                if content.strip():
                    continue
            elif isinstance(content, list) and content:
                if all(
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                    and part["text"].strip()
                    for part in content
                ):
                    continue
            raise ValueError(
                f"DPO column '{role}' must contain text-only chat content."
            )
        return "chat"
    raise ValueError(
        f"DPO column '{role}' must contain text or chat messages, got {type(value).__name__}."
    )


def format_preference_dataset(dataset, custom_mapping=None, batch_size: int = 1000) -> dict:
    """Map a dataset to TRL's ``prompt``, ``chosen``, and ``rejected`` schema."""
    mapping, missing = resolve_preference_mapping(dataset, custom_mapping)
    if missing:
        raise ValueError(
            "DPO requires prompt, chosen, and rejected columns. "
            f"Missing: {', '.join(missing)}. Available columns: {_dataset_columns(dataset)}."
        )

    columns = _dataset_columns(dataset)
    source_columns = [mapping[role] for role in PREFERENCE_ROLES]
    if len(set(source_columns)) != len(PREFERENCE_ROLES):
        raise ValueError("Each DPO role must use a different dataset column.")

    def validate_batch(examples):
        for index in range(len(next(iter(examples.values())))):
            representations = {
                role: _validate_preference_value(examples[column][index], role)
                for role, column in mapping.items()
            }
            if len(set(representations.values())) != 1:
                raise ValueError(
                    "DPO prompt, chosen, and rejected must use the same representation: "
                    "either all text or all chat messages."
                )
        return {}

    dataset = dataset.map(validate_batch, batched = True, batch_size = batch_size)
    dataset = dataset.select_columns(source_columns).rename_columns(
        {column: role for role, column in mapping.items()}
    )
    return {
        "dataset": dataset,
        "detected_format": "preference",
        "final_format": "preference",
        "chat_column": None,
        "is_standardized": True,
        "requires_manual_mapping": False,
        "is_image": False,
        "multimodal_info": {"is_image": False, "multimodal_columns": None},
        "custom_format_mapping": mapping,
        "warnings": [],
    }
