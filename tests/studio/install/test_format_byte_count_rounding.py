# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "studio"))

import prebuilt_core  # noqa: E402


@pytest.mark.parametrize(
    "num_bytes, expected",
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.0 KiB"),
        (1536, "1.5 KiB"),
        # Just under the next unit, the one decimal rounds up to 1024.0.
        (1024**2 - 1, "1.0 MiB"),
        (1024**2 - 40, "1.0 MiB"),
        (1024**2 - 60, "1023.9 KiB"),
        (1024**3 - 1, "1.0 GiB"),
        (1024**4 - 1, "1.0 TiB"),
        (-(1024**2 - 1), "-1.0 MiB"),
        (5 * 1024**5, "5120.0 TiB"),
    ],
)
def test_format_byte_count_moves_up_when_rounding_reaches_1024(num_bytes, expected):
    assert prebuilt_core.format_byte_count(num_bytes) == expected
