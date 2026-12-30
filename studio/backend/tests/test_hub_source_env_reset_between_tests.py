# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os

import pytest

from utils import hub_settings

pytestmark = pytest.mark.xdist_group("hub_source_env_reset_between_tests")

# Importing the app writes the variable.
_SEEN: dict = {}


def test_a_test_leaves_another_source_selected():
    _SEEN["inherited"] = os.environ.get(hub_settings.SOURCE_ENV)
    _SEEN["other"] = (
        hub_settings.HUGGINGFACE
        if hub_settings.active_source() == hub_settings.MODELSCOPE
        else hub_settings.MODELSCOPE
    )
    os.environ[hub_settings.SOURCE_ENV] = _SEEN["other"]
    assert hub_settings.active_source() == _SEEN["other"]


def test_the_next_test_starts_on_the_source_it_inherited():
    assert _SEEN, "test_a_test_leaves_another_source_selected must run first, on this worker"
    assert os.environ.get(hub_settings.SOURCE_ENV) == _SEEN["inherited"]
    assert hub_settings.active_source() != _SEEN["other"]
