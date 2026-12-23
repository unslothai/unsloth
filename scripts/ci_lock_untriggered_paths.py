#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Make every tracked file that does not trigger a workflow unreadable in that workflow's jobs.

A path-gated workflow is only right while its `paths` hold everything its tests read. Run after the
install and before pytest, this turns a gap into a failure: a test that opens, imports or hands to
node, bash or git a file no path lists gets "Permission denied", in the pull request that adds it.
Directories stay listable and names stay visible, so only contents are guarded.

    python scripts/ci_lock_untriggered_paths.py .github/workflows/studio-contract-tests-ci.yml
"""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def trigger_paths(workflow: Path) -> list:
    """The workflow's pull_request `paths`, in order."""
    import yaml

    doc = yaml.safe_load(workflow.read_text(encoding = "utf-8"))
    on = doc.get(True) if True in doc else doc["on"]
    return list(on["pull_request"]["paths"])


def _regex(pattern: str) -> re.Pattern:
    """GitHub's filter syntax without `?` and `+`, which mean something else there than in a shell."""
    if re.search(r"[?+]", pattern):
        raise ValueError(f"{pattern!r}: `?` and `+` are not supported here")
    out = []
    for token in re.findall(r"\*\*/|\*\*|\*|\[[^\]]*\]|.", pattern):
        out.append(
            {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*"}.get(token)
            or (token if token.startswith("[") and len(token) > 1 else re.escape(token))
        )
    return re.compile("".join(out) + r"\Z")


def triggers(path: str, patterns: list) -> bool:
    """Whether a change to `path` starts the workflow: the last pattern that matches decides."""
    hit = False
    for pattern in patterns:
        if _regex(pattern.lstrip("!")).match(path):
            hit = not pattern.startswith("!")
    return hit


def untriggered(files: list, patterns: list) -> list:
    rules = [(_regex(pattern.lstrip("!")), not pattern.startswith("!")) for pattern in patterns]
    out = []
    for path in files:
        hit = False
        for regex, wanted in rules:
            if regex.match(path):
                hit = wanted
        if not hit:
            out.append(path)
    return out


def lock(root: Path, patterns: list) -> list:
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], check = True, capture_output = True
    ).stdout.decode()
    locked = [
        path
        for path in untriggered([p for p in listed.split("\0") if p], patterns)
        if (root / path).is_file() and not (root / path).is_symlink()
    ]
    for path in locked:
        os.chmod(root / path, 0)
    return locked


def main(argv: list) -> int:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        print("only for CI runners: it takes read permission from the checkout", file = sys.stderr)
        return 2
    if os.geteuid() == 0:
        print(
            "root reads files without permission, so this guards nothing as root", file = sys.stderr
        )
        return 2
    locked = lock(ROOT, trigger_paths(ROOT / argv[0]))
    print(f"{len(locked)} tracked files do not trigger {argv[0]} and are now unreadable")
    return 0 if locked else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
