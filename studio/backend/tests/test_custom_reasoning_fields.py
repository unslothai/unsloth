# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Custom reasoning serializer (#23337 review): wider advertised levels forward verbatim."""

import pytest

from core.inference.external_provider import custom_reasoning_fields


@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh", "max"])
@pytest.mark.parametrize(
    "style,expected",
    [
        ("reasoning_effort", {"reasoning_effort": None}),
        ("reasoning", {"reasoning": {"effort": None}}),
    ],
)
def test_wider_levels_forward(style, expected, effort):
    fields = custom_reasoning_fields({"enabled": True, "style": style}, True, effort)
    if style == "reasoning_effort":
        expected = {"reasoning_effort": effort}
    else:
        expected = {"reasoning": {"effort": effort}}
    assert fields == expected


def test_unknown_level_still_emits_nothing():
    assert (
        custom_reasoning_fields({"enabled": True, "style": "reasoning_effort"}, True, "turbo") == {}
    )


def test_off_still_wins_over_wider_level():
    assert custom_reasoning_fields(
        {"enabled": True, "style": "reasoning_effort"}, False, "xhigh"
    ) == {"reasoning_effort": "none"}
