# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.data_recipe.text_format_validators import (
    JSON_VALIDATION_FN_MARKER,
    _build_text_format_validation_function,
    MARKDOWN_VALIDATION_FN_MARKER,
    _validate_json_text,
    _validate_markdown_text,
    split_text_format_local_callable_validators,
)


def test_validate_json_text_accepts_object_payload():
    result = _validate_json_text('{"answer": "ok"}')
    assert result["is_valid"] is True


def test_validate_json_text_rejects_invalid_payload():
    result = _validate_json_text("{not json")
    assert result["is_valid"] is False
    assert result["error_message"]


def test_validate_markdown_text_rejects_unclosed_fence():
    result = _validate_markdown_text("```python\nprint('hi')")
    assert result["is_valid"] is False
    assert "fence" in result["error_message"].lower()


def test_validate_markdown_text_accepts_simple_markdown():
    result = _validate_markdown_text("# Title\n\nSome **bold** text.")
    assert result["is_valid"] is True


def test_split_text_format_local_callable_validators_extracts_json_and_markdown_specs():
    recipe = {
        "columns": [
            {
                "column_type": "validation",
                "name": "json_check",
                "target_columns": ["payload"],
                "validator_type": "local_callable",
                "validator_params": {
                    "validation_function": JSON_VALIDATION_FN_MARKER,
                },
            },
            {
                "column_type": "validation",
                "name": "md_check",
                "target_columns": ["body"],
                "validator_type": "local_callable",
                "validator_params": {
                    "validation_function": MARKDOWN_VALIDATION_FN_MARKER,
                },
            },
            {"column_type": "llm-text", "name": "payload"},
        ],
    }

    sanitized, specs = split_text_format_local_callable_validators(recipe)

    assert len(sanitized["columns"]) == 1
    assert [spec.format_kind for spec in specs] == ["json", "markdown"]


def test_validate_markdown_text_accepts_unmatched_brackets_and_parens():
    for text in ("1) first\n2) second", "Status (draft", "Smile :)", "see arr[0 here"):
        assert _validate_markdown_text(text)["is_valid"] is True, text


def test_validate_json_text_rejects_nan_and_accepts_native_values():
    assert _validate_json_text("NaN")["is_valid"] is False
    assert _validate_json_text({"a": True})["is_valid"] is True


def test_validate_markdown_text_follows_commonmark_fences():
    for text in (
        "````md\nuse ```python\n````",
        "Wrap code in ``` fences.",
        "```markdown\n# T\n```python\nx = 1\n```",
    ):
        assert _validate_markdown_text(text)["is_valid"] is True, text
    for text in ("```python\nprint(1)", "~~~\nx", "````\nx\n```"):
        assert _validate_markdown_text(text)["is_valid"] is False, text


def test_validate_json_text_accepts_native_scalars():
    for value in (True, False, 0, 2.5):
        assert _validate_json_text(value)["is_valid"] is True, value
    assert _validate_json_text(float("nan"))["is_valid"] is False


def test_validate_markdown_text_keeps_leading_indented_code_block():
    assert _validate_markdown_text("    ```\n    literal backticks")["is_valid"] is True


def test_missing_values_fail_both_checks():
    import math

    import pandas as pd

    from core.data_recipe.text_format_validators import _build_text_format_validation_function

    df = pd.DataFrame({"x": [math.nan, pd.NA, None, "# ok"]}, dtype = object)
    for kind, expected in (("markdown", [False, False, False, True]), ("json", [False] * 4)):
        result = _build_text_format_validation_function(kind)(df)
        assert result["is_valid"].tolist() == expected, kind


def test_json_validator_accepts_numpy_arrays_and_tuples_without_isna_crash():
    import numpy as np
    import pandas as pd

    validator = _build_text_format_validation_function("json")
    df = pd.DataFrame({"value": [np.array([1, 2, 3]), np.array([]), (1, 2)]})

    result = validator(df)

    assert result["is_valid"].tolist() == [True, True, True]


def test_json_validator_rejects_nan_inside_numpy_array_without_raising():
    import numpy as np
    import pandas as pd

    validator = _build_text_format_validation_function("json")
    df = pd.DataFrame({"value": [np.array([1.0, float("nan")])]})

    result = validator(df)

    assert result["is_valid"].tolist() == [False]
    assert result["error_message"].iloc[0]


def test_json_validator_accepts_nested_parquet_values(tmp_path):
    import pandas as pd

    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    path = tmp_path / "nested.parquet"
    pq.write_table(
        pa.table(
            {
                "matrix": pa.array(
                    [[[1.0, 2.0], [3.0, 4.0]], [[float("nan")]], [[]], []],
                    type = pa.list_(pa.list_(pa.float64())),
                ),
                "record": pa.array(
                    [
                        {"scores": [1.0]},
                        {"scores": [2.0]},
                        {"scores": [float("inf")]},
                        {"scores": []},
                    ],
                    type = pa.struct([pa.field("scores", pa.list_(pa.float64()))]),
                ),
            }
        ),
        path,
    )
    frame = pd.read_parquet(path)
    result = _build_text_format_validation_function("json")(frame)

    assert result["is_valid"].tolist() == [True, False, False, True]
    assert result["error_message"].iloc[1].startswith("matrix:")
    assert result["error_message"].iloc[2].startswith("record:")
    for index in (1, 2):
        assert "Out of range float" in result["error_message"].iloc[index]


def test_json_validator_accepts_nested_numpy_scalars_but_rejects_non_json_values():
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(
        {
            "value": [
                {"items": [np.int64(7), np.bool_(True), np.float32(0.5), None]},
                {"items": [np.float32("nan")]},
                {"items": [np.array([1 + 2j])]},
            ]
        }
    )
    result = _build_text_format_validation_function("json")(frame)

    assert result["is_valid"].tolist() == [True, False, False]


def test_json_validator_checks_every_target_column():
    import pandas as pd

    validator = _build_text_format_validation_function("json")
    df = pd.DataFrame({"a": ['{"ok": 1}', '{"ok": 2}'], "b": ['{"ok": 3}', "{bad"]})

    result = validator(df)

    assert result["is_valid"].tolist() == [True, False]
    assert "b" in result["error_message"].iloc[1]


def test_validate_markdown_text_reads_fences_inside_lists_and_quotes():
    for text in (
        "- ```python\n  x = 1\n  ```",
        "1. ```bash\n   ls\n   ```\n2. Done",
        "10. ```bash\n    ls\n    ```",
        "- a\n  - ```\n    x\n    ```",
        "> - ```\n>   x\n>   ```",
        "> ~~~\r\n> x\r\n> ~~~~",
        "1. Run:\n\n   ```bash\n   ls\n   ```",
    ):
        assert _validate_markdown_text(text)["is_valid"] is True, text
    for text in (
        "- ```python\n  x = 1",
        "> ```\n> x",
        "> ~~~\n> x\n\nDone",
        "- ```\n  x\n  ```\n\n```\ny",
    ):
        assert _validate_markdown_text(text)["is_valid"] is False, text
