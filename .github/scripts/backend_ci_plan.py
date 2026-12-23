#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which backend tests a pull request can change; on any doubt all of them run.

A pull request that changes only the areas below runs, on one shard, the test files that read those areas.
Everything else, main and the nightly run every shard.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "studio" / "backend"
WORKFLOW = REPO / ".github" / "workflows" / "studio-backend-ci.yml"
SHARD = "a-f"  # also has the serial step and the steps that install unsloth_zoo
AREAS = {
    "frontend": ("studio/frontend/", "studio/src-tauri/"),
    "unsloth": ("unsloth/",),
    "tests": ("tests/",),
}
NOWHERE = ("tests/test_studio_api.py",)  # needs a live model; no shard runs it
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
# Read an area and do not name it. The nightly run finds new ones (tests/_shared/backend_reads.py).
UNNAMED = {
    "frontend": ("tests/test_studio_core_option_wiring.py", "tests/test_vendored_truststore.py"),
    "unsloth": (),
    "tests": ("tests/multi_account/test_perf_gate.py",),
}
# The backend itself loads these, so tests that never name unsloth/ depend on them: a change here runs every
# shard. Recorded with a file access hook, and checked by the same nightly run.
LOADED_BY_THE_BACKEND = frozenset(
    f"unsloth/{name}.py"
    for name in (
        "__init__",
        "_cpu_allocator_env",
        "_gpu_init",
        "_import_gc",
        "_import_metadata_cache",
        "_torchao_nodist",
        "_version",
        "bnb_shim/__init__",
        "context_parallel",
        "dataset_num_proc",
        "fsdp2_launch",
        "import_fixes",
        "model_capabilities",
        "models/fsdp2_row_embedding",
        "models/gguf_packed_archs",
        "models/loader_utils",
        "models/mapper",
        "nccl_env",
        "parallel_auto",
        "parallel_capabilities",
        "parallel_env",
    )
)


def areas(changed: list[str]) -> set[str] | None:
    """The areas a change is limited to; None when every shard has to run."""
    found = set()
    for path in changed:
        area = next((name for name, prefixes in AREAS.items() if path.startswith(prefixes)), None)
        if area is None or path.startswith(EVERY_FILE) or path in LOADED_BY_THE_BACKEND:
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
    """What the parallel step ignores because the serial step runs it."""
    step = WORKFLOW.read_text(encoding = "utf-8").split(
        "- name: Backend tests that cannot share a worker"
    )[1]
    return re.findall(r"^\s+(tests/\S+\.py)", step.split("- name:")[0], re.M)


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
    """Step outputs; none of them means the shard runs as always."""
    if found is None:
        return {}
    # Every shard works out the list: if that fails, all of them run, not only the one that uses it.
    selected, serial = [p for p in readers(found) if p not in NOWHERE], serial_files()
    if not all(re.fullmatch(r"[\w./-]+", path) for path in selected):
        raise ValueError("a test file name the shell would split")
    out = {
        "narrow": "true",
        "tests": " ".join(p for p in selected if p not in serial),
        "serial": " ".join(p for p in selected if p in serial),
    }
    if not serial or not out["tests"]:
        raise ValueError("no serial files, or no test file reads what changed: the scan is wrong")
    if "unsloth" in found:
        out["zoo"] = "true"
    return out if shard == SHARD else {"skip": "true"}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: backend_ci_plan.py EVENT SHARD", file = sys.stderr)
        return 2
    event, shard = argv
    try:
        found = areas(changed_files()) if event == "pull_request" else None
        out = plan(shard, found)
    except Exception as e:  # noqa: BLE001 - no parent commit, git missing, an odd name: run everything
        print(f"::warning::running every backend test: {type(e).__name__}: {e}", file = sys.stderr)
        found, out = None, {}
    print(f"limited to: {sorted(found) if found else 'nothing, every shard runs'}", file = sys.stderr)
    for key, value in out.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
