# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The CLI formats alpaca-style rows even when the dataset also carries its own 'text' column."""

import importlib.util
from pathlib import Path

import pytest

_CLI = Path(__file__).resolve().parents[1] / "unsloth-cli.py"


def _cli():
    spec = importlib.util.spec_from_file_location("unsloth_cli_format_under_test", _CLI)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "columns, formats",
    [
        (["instruction", "input", "output"], True),
        # tatsu-lab/alpaca ships its own text without the EOS the template appends.
        (["instruction", "input", "output", "text"], True),
        (["text"], False),
        (["text", "source"], False),
    ],
)
def test_alpaca_rows_get_the_template(columns, formats):
    assert _cli()._needs_alpaca_format(columns) is formats
