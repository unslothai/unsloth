# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A test whose fake torch breaks the unsloth_zoo import must not turn Studio's patches off for the tests after it."""

from __future__ import annotations

import sys

import core.inference.diffusion_patch_backend as pb


def test_a_failed_lookup_is_remembered_within_a_test(monkeypatch):
    monkeypatch.setitem(sys.modules, "unsloth_zoo.temporary_patches.utils", None)
    pb._HELPERS = None
    assert pb._helpers() is None
    assert pb._HELPERS == {}


def test_the_next_test_looks_again():
    assert pb._HELPERS != {}
