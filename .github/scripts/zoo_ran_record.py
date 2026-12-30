# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""pytest plugin (-p zoo_ran_record): tests/_shared/ran_record.py for test files outside the recorded checkout."""

import ran_record
from ran_record import *  # noqa: F403 - its other hooks


def pytest_collectstart(collector):
    ran_record.pytest_collectstart(collector)
    path = collector.nodeid.split("::", 1)[0]
    if ran_record.OUT and not ran_record._outer and path.endswith(".py"):
        ran_record._collecting = path  # it finds None for a file it does not record
