# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Core zoo runs the unsloth_zoo suite as file shards (.github/scripts/pytest_file_shard.py): every test
file lands in exactly one shard, every shard is in the matrix, and work that must run once per combo
(serial reruns, the compiler.py test) runs on shard 1 only. Each shard compiles different kernels, so
each keeps its own Inductor cache."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGIN = REPO_ROOT / ".github" / "scripts" / "pytest_file_shard.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "consolidated-tests-ci.yml"


def _plugin():
    spec = importlib.util.spec_from_file_location("pytest_file_shard", PLUGIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _job():
    return yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["consolidated-zoo"]


def _step(job, needle):
    return next(s for s in job["steps"] if needle in str(s.get("name", "")))


def test_every_file_lands_in_exactly_one_shard():
    shard = _plugin()
    names = [f"test_{i}_{w}.py" for i in range(400) for w in ("a", "bb")]
    for n in (1, 2, 3):
        seen = [shard.shard_of(name, n) for name in names]
        assert set(seen) == set(range(1, n + 1))
        assert all(1 <= s <= n for s in seen)


def test_the_spec_is_validated():
    shard = _plugin()
    assert shard.parse("") is None and shard.parse(None) is None
    assert shard.parse("2/2") == (2, 2)
    for bad in ("0/2", "3/2", "2", "a/b"):
        with pytest.raises(ValueError):
            shard.parse(bad)


def test_the_plugin_splits_a_real_collection(tmp_path):
    for i in range(30):
        (tmp_path / f"test_f{i}.py").write_text("def test_x():\n    pass\n", encoding = "utf-8")
    counts = []
    for k in (1, 2):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "pytest_file_shard",
                str(tmp_path),
            ],
            env = {
                "PYTEST_FILE_SHARD": f"{k}/2",
                "PYTHONPATH": str(PLUGIN.parent),
                "PATH": "/usr/bin:/bin",
            },
            capture_output = True,
            text = True,
            cwd = tmp_path,
            timeout = 120,
        )
        counts.append(sum(1 for line in proc.stdout.splitlines() if "::test_x" in line))
    assert sum(counts) == 30 and all(counts), counts


def test_the_matrix_runs_every_shard_the_step_names():
    job = _job()
    shards = job["strategy"]["matrix"]["shard"]
    step = _step(job, "full pytest (CPU)")
    spec = step["env"]["PYTEST_FILE_SHARD"]
    assert spec == "${{ matrix.shard }}/" + str(len(shards))
    assert shards == list(range(1, len(shards) + 1))
    assert "-p pytest_file_shard" in step["run"]
    assert ".github/scripts" in step["env"]["PYTHONPATH"]
    assert "matrix.shard" in job["name"], "shards of one combo would share a check name"


def test_once_per_combo_work_runs_on_shard_one():
    job = _job()
    run = _step(job, "full pytest (CPU)")["run"]
    gate = run.index('if [ "${{ matrix.shard }}" != 1 ]; then')
    assert gate < run.index("tests/test_mlx_generate.py ||")
    assert "matrix.shard == 1" in _step(job, "test_apply_fused_lm_head")["if"]


def test_each_shard_keeps_its_own_inductor_cache():
    job = _job()
    save = _step(job, "Save the Inductor cache")
    restore = _step(job, "Restore the Inductor cache")
    assert "matrix.shard" not in save["if"]
    for key in (save["with"]["key"], restore["with"]["key"], restore["with"]["restore-keys"]):
        assert "-s${{ matrix.shard }}-" in key
