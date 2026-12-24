#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "studio" / "backend"
WORKFLOW = REPO / ".github" / "workflows" / "studio-backend-ci.yml"
SHARD = "a-f"
AREAS = {
    "frontend": ("studio/frontend/", "studio/src-tauri/"),
    "unsloth": ("unsloth/",),
    "tests": ("tests/",),
}
# studio/backend/tests/conftest.py loads tests/_shared for every file.
EVERY_FILE = ("tests/_shared/",)
NAMES = {
    "frontend": re.compile(r"frontend[\"'/]|src-tauri|src_tauri"),
    "unsloth": re.compile(
        r"/\s*[\"']unsloth[\"']|\b(?:import|from) unsloth\b|unsloth/(?:\w+/)*\w+\.py|spec\w*\([\"']unsloth[\"']"
    ),
    "tests": re.compile(
        r"tests/(?:studio|sh|python|_zoo)|[\"']tests[\"']\s*/\s*[\"'](?!_shared)|_zoo_aggressive|_en_catalog"
    ),
}
# Tests that read an area without naming it; the nightly run (tests/_shared/backend_reads.py) finds new ones.
UNNAMED = {
    "frontend": ("tests/test_studio_core_option_wiring.py", "tests/test_vendored_truststore.py"),
    "unsloth": (),
    "tests": ("tests/multi_account/test_perf_gate.py",),
}
# The backend loads these through other files, so tests that never name them still depend on them: a change runs
# every shard, like one to a file loaded_by_the_backend() finds by itself.
LOADED_THROUGH_OTHERS = frozenset(
    f"unsloth/{name}.py"
    for name in (
        "_cpu_allocator_env",
        "_gpu_init",
        "_import_gc",
        "_triton_off",
        "_version",
        "bnb_shim/__init__",
        "fsdp2_launch",
        "models/fsdp2_row_embedding",
        "models/gguf_packed_archs",
        "models/loader_utils",
        "models/mapper",
        "parallel_auto",
        "parallel_capabilities",
        "parallel_env",
    )
)


def loaded_by_the_backend() -> frozenset[str]:
    """Files of unsloth/ a change of which runs every shard. A new one the backend names by path needs no edit here."""
    found = set(LOADED_THROUGH_OTHERS)
    for path in BACKEND.rglob("*.py"):
        if "tests" in path.relative_to(BACKEND).parts:
            continue
        text = path.read_text(encoding = "utf-8")
        if re.search(r"spec\w*\(\s*[\"']unsloth[\"']", text):
            named = re.findall(r"[\"']((?:\w+/)*\w+\.py)[\"']", text)
            # Also when it does not exist: a pull request may delete a file the backend still loads.
            found |= {f"unsloth/{name}" for name in named}
    return frozenset(found)


def areas(changed: list[str]) -> set[str] | None:
    found, loaded = set(), loaded_by_the_backend()
    for path in changed:
        area = next((name for name, prefixes in AREAS.items() if path.startswith(prefixes)), None)
        if area is None or path.startswith(EVERY_FILE) or path in loaded:
            return None
        found.add(area)
    return found or None


def test_files() -> list[str]:
    paths = {
        *BACKEND.glob("tests/**/test_*.py"),
        *BACKEND.glob("tests/**/*_test.py"),
    }
    return sorted(p.relative_to(BACKEND).as_posix() for p in paths)


def readers(found: set[str]) -> list[str]:
    out = []
    for path in test_files():
        text = (BACKEND / path).read_text(encoding = "utf-8")
        if any(NAMES[a].search(text) or path in UNNAMED[a] for a in found):
            out.append(path)
    return out


def serial_files() -> list[str]:
    step = WORKFLOW.read_text(encoding = "utf-8").split(
        "- name: Backend tests that cannot share a worker"
    )[1]
    return re.findall(r"^\s+(tests/\S+\.py)", step.split("- name:")[0], re.M)


def run_elsewhere() -> set[str]:
    """What the shards ignore and no step here reruns, mostly the files of studio-cross-tests-ci.yml."""
    ignored = re.findall(r"--ignore=(tests/\S+\.py)", WORKFLOW.read_text(encoding = "utf-8"))
    return set(ignored) - set(serial_files())


def changed_files() -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD"],
        cwd = REPO,
        check = True,
        capture_output = True,
        text = True,
    ).stdout
    return [path for path in out.split("\0") if path]


def plan(shard: str, found: set[str] | None) -> dict[str, str]:
    if found is None:
        return {}
    # Every shard works out the list, so a failure runs all of them, not only the one that uses it.
    elsewhere, serial = run_elsewhere(), serial_files()
    selected = [p for p in readers(found) if p not in elsewhere]
    if not all(re.fullmatch(r"[\w./-]+", path) for path in selected):
        raise ValueError("a test file name the shell would split")
    out = {
        "narrow": "true",
        "tests": " ".join(p for p in selected if p not in serial),
        "serial": " ".join(p for p in selected if p in serial),
    }
    if not serial or not out["tests"]:
        raise ValueError("no serial files, or no test file reads what changed: the scan is wrong")
    return out if shard == SHARD else {"skip": "true"}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: backend_ci_plan.py EVENT SHARD", file = sys.stderr)
        return 2
    event, shard = argv
    try:
        found = areas(changed_files()) if event == "pull_request" else None
        out = plan(shard, found)
    except Exception as e:  # noqa: BLE001 - any failure runs every backend test
        print(f"::warning::running every backend test: {type(e).__name__}: {e}", file = sys.stderr)
        found, out = None, {}
    print(f"limited to: {sorted(found) if found else 'nothing, every shard runs'}", file = sys.stderr)
    for key, value in out.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
