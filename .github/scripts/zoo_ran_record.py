# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import re

import ran_record
from ran_record import *  # noqa: F403 - its other hooks

HOST = re.compile(
    r"offline|cached|download|network|bf16|bfloat16|AMX|AVX|on this CPU|CPU kernel|CPUs", re.I
)
NEVER = re.compile(r"CUDA|GPU|Triton|UNSLOTH_")
MARK = "skipped on this host"


def pytest_collectstart(collector):
    ran_record.pytest_collectstart(collector)
    path = collector.nodeid.split("::", 1)[0]
    if ran_record.OUT and not ran_record._outer and path.endswith(".py"):
        ran_record._collecting = path


def pytest_collectreport(report):
    ran_record.pytest_collectreport(report)
    _mark(report)


def pytest_runtest_logreport(report):
    ran_record.pytest_runtest_logreport(report)
    _mark(report)


def _mark(report):
    if (
        not ran_record.OUT
        or ran_record._outer
        or getattr(report, "node", None)
        or not report.skipped
    ):
        return
    reason = str(report.longrepr[-1] if isinstance(report.longrepr, tuple) else report.longrepr)
    if HOST.search(reason) and not NEVER.search(reason):
        # The planner always runs a file that starts a program; zoo_ci_plan.py reads this name.
        ran_record._write(f"K\t{report.nodeid.split('::', 1)[0]}\nX\t{MARK}\n")
        ran_record._key = None
