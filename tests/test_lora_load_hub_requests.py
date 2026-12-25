# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A LoRA from the Hub: every file is read at the commit its config came from, and cached files are not asked for again."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import unsloth
from unsloth.models import loader_utils

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    getattr(unsloth, "_IS_MLX", False), reason = "the MLX loader reads adapters its own way"
)


@pytest.fixture(scope = "module")
def results():
    path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "_lora_hub_requests_worker.py")],
        env = {**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""},
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 900,
    )
    found = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert found, run.stdout[-3000:] + run.stderr[-6000:]
    return json.loads(found[-1].removeprefix("RESULT "))


@pytest.fixture(params = ["FastLanguageModel", "FastModel"])
def loads(request, results):
    return results[request.param]


def _files(load):
    """The adapter files a load asked for, without the commit or ref. transformers < 5.18 also asks for a config.json."""
    files = [re.sub(r".*/resolve/[^/]+/", "", r) for r in load["requests"] if "/resolve/" in r]
    return [name for name in files if name != "config.json"]


@pytest.mark.parametrize("name", ["again", "main after branch", "private again"])
def test_a_cached_adapter_asks_for_no_file_twice(loads, name):
    # PEFT asks if the weights file is there. transformers < 5.18 has no commit to give the config probe.
    config = [] if loader_utils._hub_resolve_revision else ["adapter_config.json"]
    assert sorted(_files(loads[name])) == [*config, "adapter_model.safetensors"], loads[name]


@pytest.mark.parametrize("name", ["cold", "changed", "branch", "private", "bin only"])
def test_a_new_commit_is_read_from_one_commit(loads, name):
    commits = {
        r.split("/resolve/")[1].split("/")[0] for r in loads[name]["requests"] if "/resolve/" in r
    }
    # The first question goes to the ref; everything after it to the commit.
    assert len([c for c in commits if re.fullmatch("[0-9a-f]{40}", c)]) == 1, loads[name]
    by_ref = [r for r in loads[name]["requests"] if re.search("/resolve/(main|v3)/", r)]
    assert {r.rsplit("/", 1)[1] for r in by_ref} <= {"config.json", "adapter_config.json"}, by_ref


@pytest.mark.parametrize(
    "name, value",
    [
        ("cold", 1.0),
        ("again", 1.0),
        ("changed", 2.0),
        ("old commit", 1.0),
        ("branch", 3.0),
        ("main after branch", 2.0),
        ("cache_dir", 1.0),
        ("cache_dir changed", 2.0),
        ("cache_dir local_files_only", 2.0),
        ("local_files_only", 2.0),
        ("offline", 2.0),
        ("private", 5.0),
        ("private again", 5.0),
        ("bin only", 6.0),
    ],
)
def test_the_right_weights_load(loads, name, value):
    assert loads[name].get("value") == value, loads[name]


def test_offline_loads_ask_nothing(loads):
    for name in ("local_files_only", "cache_dir local_files_only", "offline"):
        assert loads[name]["requests"] == []


def test_access_is_asked_again_with_the_callers_token(loads):
    for name in ("private", "private again"):
        assert loads[name]["tokens"] == ["hf_owner"]
    assert loads["private, other token"]["tokens"] == ["hf_other"]
    assert "is restricted" in loads["gated"]["error"]
    # huggingface_hub < 1 reads the config from the cache, and the download step then finds files missing.
    for name in ("private, other token", "deleted"):
        texts = ("Repository Not Found", "incomplete snapshot")
        assert any(text in loads[name]["error"] for text in texts), loads[name]
    assert "Can't find 'adapter_config.json'" in loads["unknown revision"]["error"]
    # transformers 4 guesses a config from a repo's name instead.
    if "error" in loads["no adapter_config"]:
        assert "Can't find 'adapter_config.json'" in loads["no adapter_config"]["error"]
