# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses jsonpath-rust-bindings, which Data Designer imports for one template filter."""

import importlib.abc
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
            raise ImportError("DLL load failed while importing jsonpath_rust_bindings: An Application Control policy has blocked this file.")

sys.meta_path.insert(0, Refuse())
"""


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
    pytest.importorskip("jsonpath_rust_bindings")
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
        try:
            jsonpath_jinja_filter({"a": 1}, "$.a")
        except RuntimeError as exc:
            print("filter:", exc)
        """
    )
    assert out.count("hello a") == 2
    assert "tries 0" in out  # no notification from Windows either
    assert "filter: The jsonpath filter is not available" in out


def test_the_filter_uses_the_real_library_where_it_loads():
    pytest.importorskip("jsonpath_rust_bindings")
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

    class Refuse(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            name,
            path,
            target = None,
        ):
            if name.split(".")[0] == "data_designer":
                raise ImportError(_REFUSED.format("_duckdb"), name = "_duckdb")

    for name in [n for n in sys.modules if n.split(".")[0] == "data_designer"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [Refuse(), *sys.meta_path])
    monkeypatch.setattr(worker, "_ARTIFACT_ROOT", tmp_path)
    events = queue.Queue()
    worker.run_job_process(event_queue = events, recipe = {"columns": []}, run = {"rows": 1})
    errors = [e for e in list(events.queue) if e["type"] == worker.EVENT_JOB_ERROR]
    assert len(errors) == 1 and errors[0]["error"].startswith("Data Recipes is not available")
