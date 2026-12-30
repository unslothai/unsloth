#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pick the legs of an install workflow for the event that triggered it.

Prints each job's legs and count for `$GITHUB_OUTPUT`; `pull_request` gets only `pr: true` legs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def select(legs_by_job: dict, event_name: str) -> dict[str, dict]:
    subset = event_name == "pull_request"
    picked: dict[str, dict] = {}
    for job, legs in legs_by_job.items():
        if not isinstance(legs, list):
            raise SystemExit(f"{job}: expected a list of legs, got {type(legs).__name__}")
        include = []
        for leg in legs:
            if not isinstance(leg, dict) or "pr" not in leg:
                raise SystemExit(f"{job}: every leg needs a `pr` flag: {leg!r}")
            if subset and not leg["pr"]:
                continue
            include.append({k: v for k, v in leg.items() if k != "pr"})
        picked[job] = {"include": include}
    return picked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("--file", required = True, type = Path, help = "the matrix file")
    parser.add_argument("--event", required = True, help = "github.event_name")
    args = parser.parse_args(argv)
    legs_by_job = yaml.safe_load(args.file.read_text(encoding = "utf-8"))
    if not isinstance(legs_by_job, dict):
        raise SystemExit(f"{args.file}: expected a mapping of job -> legs")
    for job, matrix in select(legs_by_job, args.event).items():
        print(f"{job}={json.dumps(matrix, separators = (',', ':'))}")
        print(f"{job}_count={len(matrix['include'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
