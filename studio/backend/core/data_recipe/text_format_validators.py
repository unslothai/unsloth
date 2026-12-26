# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

JSON_VALIDATION_FN_MARKER = "unsloth_json_validator"
MARKDOWN_VALIDATION_FN_MARKER = "unsloth_markdown_validator"

# CommonMark fenced code blocks: https://spec.commonmark.org/0.31.2/#fenced-code-blocks
_MARKDOWN_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}(?=[^`]*$)|~{3,})")
_MARKDOWN_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")


@dataclass(frozen = True)
class TextFormatLocalCallableValidatorSpec:
    name: str
    drop: bool
    target_columns: list[str]
    batch_size: int
    format_kind: str


def split_text_format_local_callable_validators(
    recipe_core: dict[str, Any],
) -> tuple[dict[str, Any], list[TextFormatLocalCallableValidatorSpec]]:
    columns = recipe_core.get("columns")
    if not isinstance(columns, list):
        return recipe_core, []

    sanitized = deepcopy(recipe_core)
    sanitized_columns = sanitized.get("columns")
    if not isinstance(sanitized_columns, list):
        return sanitized, []

    kept_columns: list[Any] = []
    specs: list[TextFormatLocalCallableValidatorSpec] = []

    for column in sanitized_columns:
        if not isinstance(column, dict):
            kept_columns.append(column)
            continue

        maybe_spec = _parse_text_format_spec(column = column)
        if maybe_spec is None:
            kept_columns.append(column)
            continue
        specs.append(maybe_spec)

    sanitized["columns"] = kept_columns
    return sanitized, specs


def register_text_format_local_callable_validators(
    *, builder, specs: list[TextFormatLocalCallableValidatorSpec]
) -> None:
    if not specs:
        return

    from data_designer.config.column_configs import ValidationColumnConfig
    from data_designer.config.validator_params import (
        LocalCallableValidatorParams,
        ValidatorType,
    )

    for spec in specs:
        validation_function = _build_text_format_validation_function(spec.format_kind)
        builder.add_column(
            ValidationColumnConfig(
                name = spec.name,
                drop = spec.drop,
                target_columns = spec.target_columns,
                validator_type = ValidatorType.LOCAL_CALLABLE,
                validator_params = LocalCallableValidatorParams(
                    validation_function = validation_function,
                ),
                batch_size = spec.batch_size,
            )
        )


def _parse_text_format_spec(
    *, column: dict[str, Any]
) -> TextFormatLocalCallableValidatorSpec | None:
    if str(column.get("column_type") or "").strip() != "validation":
        return None
    if str(column.get("validator_type") or "").strip() != "local_callable":
        return None

    params = column.get("validator_params")
    if not isinstance(params, dict):
        return None

    fn_raw = params.get("validation_function")
    fn_name = fn_raw.strip() if isinstance(fn_raw, str) else ""
    format_kind = _text_format_kind_from_marker(fn_name)
    if format_kind is None:
        return None

    name = str(column.get("name") or "").strip()
    if not name:
        return None

    target_columns_raw = column.get("target_columns")
    target_columns = (
        [value.strip() for value in target_columns_raw if isinstance(value, str) and value.strip()]
        if isinstance(target_columns_raw, list)
        else []
    )
    if not target_columns:
        return None

    return TextFormatLocalCallableValidatorSpec(
        name = name,
        drop = bool(column.get("drop") is True),
        target_columns = target_columns,
        batch_size = _parse_batch_size(column.get("batch_size")),
        format_kind = format_kind,
    )


def _text_format_kind_from_marker(fn_name: str) -> str | None:
    if fn_name == JSON_VALIDATION_FN_MARKER:
        return "json"
    if fn_name == MARKDOWN_VALIDATION_FN_MARKER:
        return "markdown"
    return None


def _parse_batch_size(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 10
    return parsed if parsed >= 1 else 10


@lru_cache(maxsize = 4)
def _build_text_format_validation_function(format_kind: str):
    def _validator(df):
        import pandas as pd

        row_count = int(len(df.index))
        if row_count == 0:
            return pd.DataFrame({"is_valid": []})

        if len(df.columns) == 0:
            return pd.DataFrame(
                [_validate_text_format(value = "", format_kind = format_kind) for _ in range(row_count)]
            )

        # data_designer passes every target column in one frame; the first failure per row wins.
        multi = len(df.columns) > 1
        results = [_valid_result() for _ in range(row_count)]
        for col in df.columns:
            for i, value in enumerate(df[col].tolist()):
                if not results[i]["is_valid"]:
                    continue
                res = _validate_text_format(
                    value = _coerce_validation_value(value), format_kind = format_kind
                )
                if not res["is_valid"]:
                    if multi:
                        res["error_message"] = f"{col}: {res['error_message']}"
                    results[i] = res
        return pd.DataFrame(results)

    _validator.__name__ = f"{format_kind}_format_validator"
    return _validator


def _coerce_validation_value(value: Any) -> Any:
    import pandas as pd

    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, bytearray)):
        converted = value.tolist()
        if isinstance(converted, list):
            return converted
        value = converted
    if value is None:
        return ""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return ""
    if isinstance(value, (bool, int, float)):
        return value
    return str(value)


def _reject_json_constant(constant: str) -> float:
    raise ValueError(f"Invalid JSON constant: {constant}")


def _json_numpy_default(value: Any) -> Any:
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        if isinstance(value, (np.ndarray, np.generic)):
            converted = value.tolist()
            # Extended-precision scalars can stay NumPy scalars after conversion.
            if not isinstance(converted, np.generic):
                return converted
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _validate_text_format(*, value: Any, format_kind: str) -> dict[str, Any]:
    if format_kind == "json":
        return _validate_json_text(value)
    return _validate_markdown_text(value)


def _validate_json_text(value: Any) -> dict[str, Any]:
    if isinstance(value, (dict, list, bool, int, float)):
        payload = value
    else:
        stripped = str(value).strip()
        if not stripped:
            return _invalid_result("JSON value is empty.")
        try:
            payload = json.loads(stripped, parse_constant = _reject_json_constant)
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            return _invalid_result(str(exc))
    try:
        json.dumps(payload, allow_nan = False, default = _json_numpy_default)
    except (TypeError, ValueError) as exc:
        return _invalid_result(str(exc))
    return _valid_result()


# Markdown accepts unmatched brackets as text; only an unclosed fence is structural.
def _has_unclosed_markdown_fence(text: str) -> bool:
    fence = ""
    for line in text.splitlines():
        if not fence:
            match = _MARKDOWN_FENCE_OPEN_RE.match(line)
            if match:
                fence = match.group(1)
            continue
        match = _MARKDOWN_FENCE_CLOSE_RE.match(line)
        if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
            fence = ""
    return bool(fence)


def _validate_markdown_text(value: Any) -> dict[str, Any]:
    text = str(value)
    if not text.strip():
        return _invalid_result("Markdown value is empty.")
    if _has_unclosed_markdown_fence(text):
        return _invalid_result("Markdown has an unclosed code fence.")
    return _valid_result()


def _valid_result() -> dict[str, Any]:
    return {
        "is_valid": True,
        "error_count": 0,
        "error_message": "",
        "severity": None,
        "code": None,
        "labels": [],
        "codeframe": None,
        "warning_count": 0,
    }


def _invalid_result(message: str) -> dict[str, Any]:
    return {
        "is_valid": False,
        "error_count": 1,
        "error_message": message,
        "severity": None,
        "code": None,
        "labels": [],
        "codeframe": None,
        "warning_count": 0,
    }
