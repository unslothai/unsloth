# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses jsonpath-rust-bindings, which Data Designer imports for one template filter."""

import importlib.abc
import importlib.metadata
import queue
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
_REFUSED = (
    "DLL load failed while importing {}: An Application Control policy has blocked this file."
)

_REFUSE = """
import importlib.abc, sys
sys.path.insert(0, sys.argv[1])

class Refuse(importlib.abc.MetaPathFinder):
    tries = 0

    def find_spec(self, name, path, target = None):
        if name == "jsonpath_rust_bindings.jsonpath_rust_bindings":
            Refuse.tries += 1
            raise ImportError("DLL load failed while importing jsonpath_rust_bindings: An Application Control policy has blocked this file.", name = "jsonpath_rust_bindings")

sys.meta_path.insert(0, Refuse())
"""


def _needs_the_library() -> None:
    """Not importorskip: once a test imported core.data_recipe, its stand-in answers that import on any machine."""
    try:
        importlib.metadata.version("jsonpath-rust-bindings")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("jsonpath-rust-bindings is not installed")


def _run(code: str) -> str:
    run = subprocess.run(
        [sys.executable, "-c", _REFUSE + textwrap.dedent(code), str(_BACKEND)],
        capture_output = True,
        text = True,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


def test_a_recipe_runs_when_windows_refuses_the_filter_library(tmp_path, monkeypatch):
    pytest.importorskip("data_designer")
    _needs_the_library()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    out = _run(
        """
        import core.data_recipe
        from core.data_recipe.service import preview_recipe, validate_recipe

        recipe = {"columns": [
            {"name": "n", "column_type": "sampler", "sampler_type": "category", "params": {"values": ["a"]}},
            {"name": "out", "column_type": "expression", "expr": "hello {{ n }}"},
        ]}
        validate_recipe(recipe)
        print(preview_recipe(recipe, 2)[0])
        print("tries", Refuse.tries)

        from data_designer.engine.processing.ginja.environment import jsonpath_jinja_filter
        for row in range(3):
            try:
                jsonpath_jinja_filter({"a": 1}, "$.a")
            except RuntimeError as exc:
                print("filter:", exc)
        print("tries after 3 rows", Refuse.tries)
        """
    )
    assert out.count("hello a") == 2
    assert "tries 0" in out  # no notification from Windows either
    refused = "filter: The jsonpath filter is not available: Windows blocked a library (jsonpath_rust_bindings)"
    assert out.count(refused) == 3
    assert "tries after 3 rows 1" in out


def test_the_filter_uses_the_real_library_where_it_loads():
    _needs_the_library()
    code = """
        import sys
        sys.path.insert(0, sys.argv[1])
        from core.data_recipe.jsonpath_compat import load_jsonpath_on_first_use
        load_jsonpath_on_first_use()
        load_jsonpath_on_first_use()
        from jsonpath_rust_bindings import Finder
        assert "jsonpath_rust_bindings.jsonpath_rust_bindings" not in sys.modules
        print([found.data for found in Finder({"a": {"b": 3}}).find("$.a.b")])
        import jsonpath_rust_bindings
        load_jsonpath_on_first_use()
        assert sys.modules["jsonpath_rust_bindings"] is jsonpath_rust_bindings
        assert hasattr(jsonpath_rust_bindings, "__file__")
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(_BACKEND)], capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.strip() == "[3]"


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


@pytest.mark.parametrize(
    "column",
    [
        {"column_type": "expression", "expr": "{{ n | jsonpath('$.a') }}"},
        {"column_type": "llm-text", "prompt": "{{ n | jsonpath('$.a') }}", "model_alias": "m"},
    ],
)
def test_no_recipe_can_use_the_jsonpath_filter(column):
    """So Windows needs no jsonpath-rust-bindings. If a newer Data Designer fails this, Windows needs a replacement."""
    pytest.importorskip("data_designer")
    from core.data_recipe.service import validate_recipe

    first = {
        "name": "n",
        "column_type": "sampler",
        "sampler_type": "category",
        "params": {"values": ["a"]},
    }
    with pytest.raises(Exception, match = "No filter named 'jsonpath'"):
        validate_recipe({"columns": [first, {"name": "out", **column}]})
