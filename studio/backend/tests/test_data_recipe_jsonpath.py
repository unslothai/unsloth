# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Data Recipes on Windows find JSONPath values without jsonpath-rust-bindings, and find the same ones."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from core.data_recipe.jsonpath_compat import Finder

_BACKEND = Path(__file__).resolve().parent.parent
_SHOP = {
    "books": [
        {"title": "a", "price": 8.95, "tags": ["x", "y"], "isbn": ""},
        {"title": "b", "price": 12, "tags": [], "isbn": "1"},
        {"title": "c", "price": 22.99, "isbn": "2"},
    ],
    "bike": {"price": 19.95, "color": "red"},
    "wanted": ["a", "c"],
    "limit": 12.0,
    "a b": None,
}
_QUERIES = {
    "$.books[*].title": ["a", "b", "c"],
    "$..price": [19.95, 8.95, 12, 22.99],
    "$.bike.*": ["red", 19.95],
    "$.books[-1].title": ["c"],
    "$.books[::-2]['title']": ["c", "a"],
    "$.books[*]['title', \"price\"]": ["a", "b", "c", 8.95, 12, 22.99],
    "$['a b']": [None],
    "$.missing": [],
    "$.books[?@.price < 10].title": ["a"],
    "$.books[?(@.price == $.limit)].title": ["b"],
    "$.books[?(@.price > 10 && !(@.title == 'c'))].title": ["b"],
    "$.books[?@.isbn].title": ["b", "c"],
    "$.books[?!@.tags].title": ["b", "c"],
    "$.books[?length(@.tags) >= 1 || @.title == 'c'].title": ["a", "c"],
    "$.books[?count(@.*) == 3].title": ["c"],
    "$.books[?match(@.title, '[ab]')].title": ["a", "b"],
    "$.books[?search(@.tags[0], 'x')].title": ["a"],
    "$.books[?in(@.title, $.wanted)].title": ["a", "c"],
    "$.books[?nin(@.title, $.wanted)].title": ["b"],
    "$.books[?any_of(@.tags, $.books[0].tags)].title": ["a"],
}


@pytest.mark.parametrize("query", _QUERIES)
def test_finds_what_the_library_finds(query):
    assert [found.data for found in Finder(_SHOP).find(query)] == _QUERIES[query]
    library = pytest.importorskip("jsonpath_rust_bindings")
    assert [found.data for found in library.Finder(_SHOP).find(query)] == _QUERIES[query]


@pytest.mark.parametrize(
    "query",
    [
        "",
        "books",
        "$.",
        "$[",
        "$.books[]",
        "$.books[?1]",
        "$.a.sum()",
        "$[?@.a == @.*]",
        "$[?no(@)]",
    ],
)
def test_refuses_what_the_library_refuses(query):
    with pytest.raises(ValueError):
        Finder(_SHOP).find(query)
    library = pytest.importorskip("jsonpath_rust_bindings")
    with pytest.raises(ValueError):
        library.Finder(_SHOP).find(query)


def test_text_true_and_numbers_are_told_apart_and_names_are_in_order():
    data = {"l": [1, 1.0, True, "1", None, float("nan")], "z": {"b": 1, "a": (1, 2)}}
    assert [found.data for found in Finder(data).find("$.l[?@ == 1]")] == [1, 1.0]
    assert [found.data for found in Finder(data).find("$.l[?@ == true]")] == [True]
    assert [found.data for found in Finder(data).find("$.l[?@ == null]")] == [None, None]
    assert str(Finder(data).find("$.z")[0].data) == "{'a': [1, 2], 'b': 1}"
    assert Finder({"q": "it's"}).find(r"$[?@ == 'it\'s']")[0].data == "it's"


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_only_windows_uses_it_and_never_loads_the_library(platform, tmp_path, monkeypatch):
    pytest.importorskip("data_designer")
    if platform != "win32":
        pytest.importorskip("jsonpath_rust_bindings")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    code = f"""
        import runpy, sys
        sys.path.insert(0, sys.argv[1])
        load = runpy.run_path(sys.argv[1] + "/core/data_recipe/jsonpath_compat.py")
        real, sys.platform = sys.platform, {platform!r}
        load["use_python_jsonpath_on_windows"]()
        sys.platform = real
        import core.data_recipe
        from core.data_recipe.service import preview_recipe, validate_recipe

        recipe = {{"columns": [
            {{"name": "n", "column_type": "sampler", "sampler_type": "category", "params": {{"values": ["a"]}}}},
            {{"name": "out", "column_type": "expression", "expr": "hello {{{{ n }}}}"}},
        ]}}
        validate_recipe(recipe)
        print(preview_recipe(recipe, 2)[0])
        from data_designer.engine.processing.ginja.environment import jsonpath_jinja_filter
        print("found", jsonpath_jinja_filter({{"a": {{"b": 3}}}}, "$.a.b"))
        print("library", "jsonpath_rust_bindings.jsonpath_rust_bindings" in sys.modules)
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(_BACKEND)], capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.count("hello a") == 2
    assert "found [3]" in run.stdout
    assert f"library {platform != 'win32'}" in run.stdout
