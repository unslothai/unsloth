# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""tests/conftest.py: a test hands no UNSLOTH variable on to the tests after it."""

import os

import pytest

_NAME = "UNSLOTH_ENV_GUARD_PROBE"


@pytest.fixture
def written_back():
    """monkeypatch puts back what it deleted: a value the test wrote around it comes back after the test."""
    yield
    os.environ[_NAME] = "2"


@pytest.mark.filterwarnings(f"ignore:.*{_NAME}")
def test_1_a_test_leaves_a_variable(monkeypatch, written_back):
    os.environ[_NAME] = "2"
    monkeypatch.delenv(_NAME)


def test_2_the_next_test_does_not_see_it():
    assert _NAME not in os.environ
