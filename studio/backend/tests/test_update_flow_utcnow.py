# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Job stamps are identity keys (#23334 review): every utcnow() must be unique."""

from utils.prebuilt.update_flow import utcnow


def test_utcnow_stamps_are_unique_and_ordered():
    stamps = [utcnow() for _ in range(200)]
    assert len(set(stamps)) == len(stamps)
    assert stamps == sorted(stamps)
    assert all("." in stamp and "#" in stamp for stamp in stamps)
