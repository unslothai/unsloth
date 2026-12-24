# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What Data Recipes say when Smart App Control refuses a library."""

import importlib.abc
import queue
import sys
from types import SimpleNamespace

import pytest

_REFUSED = (
    "DLL load failed while importing {}: An Application Control policy has blocked this file."
)


@pytest.mark.parametrize("seed", [None, "github"])
def test_validation_says_what_windows_refused(monkeypatch, seed):
    pytest.importorskip("fastapi")
    from routes.data_recipe import validate as module

    def refused(recipe):
        raise ImportError(_REFUSED.format("_duckdb"), name = "_duckdb")

    monkeypatch.setattr(module, "validate_recipe", refused)
    monkeypatch.setattr(module, "build_config_builder", refused)
    recipe = {"columns": [{"name": "n"}]}
    if seed:
        source = {
            "seed_type": "github_repo",
            "repos": ["a/b"],
            "item_types": ["issues"],
            "limit": 1,
        }
        recipe["seed_config"] = {"source": source}
    answer = module.validate(SimpleNamespace(recipe = recipe), via_api_key = False)
    assert answer.valid is False
    assert "Windows blocked a library (_duckdb)" in answer.errors[0].message


def test_a_run_says_what_windows_refused(monkeypatch, tmp_path):
    pytest.importorskip("pyarrow")
    from core.data_recipe.jobs import worker

    _refuse(monkeypatch, "data_designer")
    monkeypatch.setattr(worker, "_ARTIFACT_ROOT", tmp_path)
    events = queue.Queue()
    worker.run_job_process(event_queue = events, recipe = {"columns": []}, run = {"rows": 1})
    errors = [e for e in list(events.queue) if e["type"] == worker.EVENT_JOB_ERROR]
    assert len(errors) == 1 and errors[0]["error"].startswith("Data Recipes is not available")


class _RefuseImports(importlib.abc.MetaPathFinder):
    def __init__(self, package):
        self.package = package

    def find_spec(
        self,
        name,
        path,
        target = None,
    ):
        if name.split(".")[0] == self.package:
            raise ImportError(_REFUSED.format("_x"), name = "_x")


def _refuse(monkeypatch, package):
    for name in [n for n in sys.modules if n.split(".")[0] == package]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_RefuseImports(package), *sys.meta_path])


def test_the_other_recipe_pages_say_what_windows_refused(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from core.data_recipe import huggingface
    from routes.data_recipe import mcp, seed

    _refuse(monkeypatch, "data_designer")
    answer = mcp.list_mcp_tools(SimpleNamespace(mcp_providers = [], timeout_sec = 1), via_api_key = False)
    assert "Windows blocked a library (_x)" in answer.providers[0].error

    monkeypatch.setattr(huggingface, "_resolve_recipe_artifact_path", lambda path: tmp_path)
    monkeypatch.setattr(huggingface, "account_hf_token", lambda token: token)
    with pytest.raises(huggingface.RecipeDatasetPublishError, match = "Windows blocked a library"):
        huggingface.publish_recipe_dataset(
            artifact_path = "x", repo_id = "a/b", description = "", hf_token = None
        )

    _refuse(monkeypatch, "pandas")
    monkeypatch.setattr(seed, "account_path", lambda path: path)
    with pytest.raises(HTTPException) as caught:
        seed._read_preview_rows_from_local_file(tmp_path / "a.csv", 1)
    assert "Windows blocked a library (_x)" in caught.value.detail
