#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Fail a sandbox leg whose live confinement tests never ran.

Reads pytest JUnit XML. A leg passes only when at least --min-live tests matching --live passed and no
test skipped with a reason matching --forbid-skip (the "backend missing on this host" reasons). A leg
documented as unable to host the backend passes --unavailable REASON instead: then no live pass is
required, but the reason is printed so the summary says what was not proven.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET


def _cases(paths):
    for path in paths:
        root = ET.parse(path).getroot()
        for case in root.iter("testcase"):
            test_id = f"{case.get('classname', '')}::{case.get('name', '')}"
            outcome, message = "passed", ""
            for child in case:
                if child.tag in ("failure", "error"):
                    outcome, message = "failed", child.get("message") or ""
                    break
                if child.tag == "skipped":
                    outcome, message = "skipped", child.get("message") or ""
            yield test_id, outcome, message


def main(argv = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--junit", action = "append", required = True)
    parser.add_argument("--leg", required = True)
    parser.add_argument("--live", required = True, help = "regex over classname::name of live tests")
    parser.add_argument("--min-live", type = int, default = 1)
    parser.add_argument("--forbid-skip", default = "", help = "regex over skip reasons")
    parser.add_argument("--unavailable", default = "", help = "why this leg cannot host the backend")
    args = parser.parse_args(argv)

    live = re.compile(args.live)
    forbid = re.compile(args.forbid_skip) if args.forbid_skip else None
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    live_passed, live_skipped, forbidden = [], [], []
    for path in args.junit:
        if not os.path.isfile(path):
            print(f"::error::{args.leg}: no JUnit report at {path}; pytest never ran")
            return 1
    for test_id, outcome, message in _cases(args.junit):
        counts[outcome] += 1
        if live.search(test_id):
            if outcome == "passed":
                live_passed.append(test_id)
            elif outcome == "skipped":
                live_skipped.append((test_id, message))
        if outcome == "skipped" and forbid is not None and forbid.search(message):
            forbidden.append((test_id, message))

    lines = [
        f"### Sandbox live gate: {args.leg}",
        f"- tests: {counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped",
        f"- live confinement tests passed: {len(live_passed)}",
    ]
    lines += [f"  - {test_id}" for test_id in live_passed]
    lines += [f"- live test skipped: {test_id}: {message}" for test_id, message in live_skipped]

    failures = []
    if sum(counts.values()) == 0:
        failures.append("the JUnit report holds no test cases")
    if args.unavailable:
        lines.append(f"- documented as unable to host the OS sandbox: {args.unavailable}")
    else:
        if len(live_passed) < args.min_live:
            failures.append(
                f"{len(live_passed)} live confinement test(s) passed, {args.min_live} required"
            )
        for test_id, message in forbidden:
            failures.append(f"{test_id} skipped because the sandbox backend is missing: {message}")
    lines += [f"- FAIL: {failure}" for failure in failures]
    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding = "utf-8") as handle:
            handle.write(report + "\n\n")
    for failure in failures:
        print(f"::error::{args.leg}: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
