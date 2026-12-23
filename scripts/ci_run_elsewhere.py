#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Print a pytest --ignore for each tests/studio and tests/python path that another workflow runs by name.

studio-contract-tests-ci.yml and studio-installer-tests-ci.yml collect whole directories, so a new file runs
without an edit. The workflows below name single paths of those directories; naming one there is all it takes
to move it.
"""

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
