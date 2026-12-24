#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Print --ignore flags for the tests/studio and tests/python paths other workflows name, so whole-directory jobs skip them."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ("workflow-trigger-lint.yml", "studio-cross-tests-ci.yml", "core-repo-tests-ci.yml")
# Named above and still collected here: the lint job has no huggingface_hub, so one of its tests skips there.
ALSO_HERE = {"tests/studio/test_cached_paths_hold_no_credentials.py"}
_NAMED = re.compile(r"(?<![\w/=.])tests/(?:studio|python)/\w[\w/]*(?:\.py)?(?![\w/.:*])")


def named_paths(root: Path = ROOT) -> dict:
    """{test file or directory: the workflow that names it}, from uncommented lines."""
    found = {}
    for name in WORKFLOWS:
        text = (root / ".github" / "workflows" / name).read_text(encoding = "utf-8")
        for line in text.splitlines():
            if not line.lstrip().startswith("#"):
                for path in _NAMED.findall(line):
                    if (root / path).exists():
                        found.setdefault(path, name)
    return found


if __name__ == "__main__":
    print(" ".join(f"--ignore={path}" for path in sorted(set(named_paths()) - ALSO_HERE)))
