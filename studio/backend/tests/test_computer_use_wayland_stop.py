# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A stopped chat does not wait for the answer to the Wayland screen sharing prompt."""

import threading
import time

import pytest

from core.inference.computer_use.backends import BackendError

from .test_computer_use_wayland import _backend, bus  # noqa: F401


def test_stop_ends_the_wait_for_the_sharing_prompt(bus, tmp_path):  # noqa: F811
    bus.answer, bus.answer_delay = 2, 20.0
    backend = _backend(tmp_path)
    stopped = threading.Event()
    backend.cancelled = stopped.is_set
    threading.Timer(0.5, stopped.set).start()
    began = time.monotonic()
    with pytest.raises(BackendError, match = "it was stopped"):
        backend.displays()
    assert 0.4 < time.monotonic() - began < 5
    # Nothing is left half open, so the next run asks afresh.
    assert backend._session is None
