# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from concurrent.futures import ThreadPoolExecutor

import pytest

from core.inference import hub_reachability


@pytest.fixture(scope = "module")
def left_running():
    with ThreadPoolExecutor(max_workers = 1) as pool:
        pool.submit(int).result()
        yield pool


def _note():
    return hub_reachability.note_hub_failure(ConnectionError("refused"))


def test_a_thread_from_before_the_test_cannot_note_the_hub_as_away(left_running):
    assert left_running.submit(_note).result()
    assert not hub_reachability.hub_unreachable()


def test_a_thread_the_test_starts_still_can():
    with ThreadPoolExecutor(max_workers = 1) as pool:
        assert pool.submit(_note).result()
    assert hub_reachability.hub_unreachable()
