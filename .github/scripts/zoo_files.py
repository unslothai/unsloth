#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs unsloth_zoo test files from its checkout, each in a process of its own (tests/_shared/file_processes.py).

``python zoo_files.py FILE...`` or, for a whole shard, ``python zoo_files.py --shard 1/2``."""

import sys
import tempfile
import types
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tests" / "_shared")]
import file_processes  # noqa: E402
import pytest_file_shard  # noqa: E402
from zoo_ci_plan import SERIAL  # noqa: E402

ARGS = ["-q", "-rs", "--tb=short"]
# Needs a GPU; the full suite leaves it out too.
ARGS += [
    "--deselect",
    "tests/test_unsloth_zoo_lora_merge.py::test_merge_lora_moves_cpu_inputs_to_active_device",
]


_import_conftest = file_processes._warm


def _warm(conftest: str, modules: list) -> None:
    # As under pytest, a filter that an import installs does not outlive tests/conftest.py.
    with warnings.catch_warnings():
        _import_conftest(conftest, modules)


# unsloth_zoo's conftest.py knows pytest's temporary folders by this name.
_FOLDERS = types.SimpleNamespace(mkdtemp = lambda prefix: tempfile.mkdtemp(prefix = "pytest-of-files-"))


def main(argv: list) -> int:
    files = argv[1:]
    if files[:1] == ["--shard"]:
        k, n = pytest_file_shard.parse(files[1])
        found = sorted(path.as_posix() for path in Path("tests").rglob("test_*.py"))
        files = [f for f in found if pytest_file_shard.shard_of(Path(f).name, n) == k]
    missing = [f for f in files if not Path(f).is_file()]
    if missing or not files:
        print(f"::error::not test files of this unsloth_zoo checkout: {missing}")
        return 2
    file_processes._warm, file_processes.tempfile = _warm, _FOLDERS
    file_processes.CONFTEST = str(Path("tests", "conftest.py").resolve())
    alone = [f for f in files if SERIAL.fullmatch(f)]
    codes = [
        file_processes.main(["-n", str(workers), *some, "--", *ARGS])
        for workers, some in ((4, [f for f in files if f not in alone]), (1, alone))
        if some
    ]
    return max(codes)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
