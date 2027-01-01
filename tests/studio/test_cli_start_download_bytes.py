# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

import unsloth_cli.commands.start as start_cli


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1 KiB"),
        # KiB has no decimals, so 1023.5 KiB and up rounded to "1024 KiB".
        (1024 * 1023 + 511, "1023 KiB"),
        (1024 * 1023 + 512, "1.0 MiB"),
        (1024**2 - 1, "1.0 MiB"),
        (1024**3 - 1, "1.0 GiB"),
        (1024**4 - 1, "1.0 TiB"),
        (20 * 1024**2, "20.0 MiB"),
    ],
)
def test_format_download_bytes_moves_up_when_rounding_reaches_1024(value, expected):
    assert start_cli._format_download_bytes(value) == expected
