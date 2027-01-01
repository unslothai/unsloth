# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Colab and Kaggle: the model's own tokenizer is read from the files its download has just put on disk."""

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import unsloth

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    getattr(unsloth, "_IS_MLX", False), reason = "the MLX loader reads models its own way"
)
HOSTS = {
    "colab": {"COLAB_RELEASE_TAG": "x"},
    "kaggle": {"UNSLOTH_IS_KAGGLE": "1"},
    "other": {},
}


@pytest.fixture(
    scope = "module",
    params = [
        pytest.param(host, marks = pytest.mark.xdist_group(f"hosted_tokenizer_cache_{host}"))
        for host in HOSTS
    ],
)
def loads(request, tmp_path_factory):
    # The worker writes tokenizer.model with it. On Windows `import unsloth` blocks the import in this process.
    if not any(importlib.metadata.distributions(name = "sentencepiece")):
        pytest.skip("needs sentencepiece")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COLAB_", "KAGGLE_"))}
    env.pop("UNSLOTH_IS_KAGGLE", None)
    env["UNSLOTH_DISABLE_SENTENCEPIECE"] = (
        "0"  # the worker writes a model file with it, on Windows too
    )
    path = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "_hosted_tokenizer_cache_worker.py")],
        env = {**env, **HOSTS[request.param], "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""},
        cwd = tmp_path_factory.mktemp(request.param),
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 900,
    )
    found = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert found, run.stdout[-3000:] + run.stderr[-6000:]
    result = json.loads(found[-1].removeprefix("RESULT "))
    assert result["hosted"] == [request.param == "colab", request.param == "kaggle"]
    return {**result, "host": request.param}


def test_the_models_own_tokenizer_is_downloaded_once(loads):
    assert loads["first folders"] == []
    got = [r for r in loads["first"]["requests"] if r.startswith("GET /org/model/resolve/")]
    names = [request.rsplit("/", 1)[1] for request in got]
    assert "tokenizer.json" in names and len(names) == len(set(names)), got


def test_the_tokenizer_is_the_same(loads):
    for name in ("first", "again"):
        assert loads[name]["ids"] == [1, 5, 99999, 0], loads[name]
        assert loads[name]["template"] == "template 1.0"


def test_a_tokenizer_from_another_repo_keeps_its_folder(loads):
    assert loads["other repo"]["template"] == "template 2.0", loads["other repo"]
    hosted = loads["host"] != "other"
    assert loads["other repo folders"] == (["models--org--tokenizer"] if hosted else [])


def test_the_tokenizer_is_saved_whole_after_a_short_disk_deleted_the_model(loads):
    assert loads["purged"] is True
    saved = loads["saved"]
    assert "tokenizer.model" in saved["before"]
    for name in ("first", "second", "after"):
        assert sorted(saved[name]) == sorted(saved["before"]), name
        assert saved[name] == saved["before"], name
