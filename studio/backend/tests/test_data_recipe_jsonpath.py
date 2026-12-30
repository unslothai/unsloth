# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Data Recipes on Windows find JSONPath values without jsonpath-rust-bindings, and find the same ones."""

import importlib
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
    "$.books[?count(@.tags[5:]) == 0].title": ["a", "b"],
    "$.books[?length(@.tags[5:]) == 0].title": ["a", "b"],
    "$[?length(@..color) == 1].color": ["red"],
    "$.books[?match(@.title, $.wanted[:1])].title": [],
    "$.books[?match(@.title, $.wanted[0])].title": ["a"],
    "$.books[?count(@..none) == 0].title": ["a", "b", "c"],
    "$.books[?count(@.none) == 0].title": [],
    "$.books[?match(@.title, '[ab]')].title": ["a", "b"],
    "$.books[?search(@.tags[0], 'x')].title": ["a"],
    "$.books[?in(@.title, $.wanted)].title": ["a", "c"],
    "$.books[?nin(@.title, $.wanted)].title": ["b"],
    "$.books[?any_of(@.tags, $.books[0].tags)].title": ["a"],
}


@pytest.fixture(scope = "module")
def library():
    """The real one or None. Not importorskip: on Windows the stand-in in sys.modules answers that."""
    loaded = sys.modules.pop("jsonpath_rust_bindings", None)
    try:
        return importlib.import_module("jsonpath_rust_bindings")
    except ImportError:
        return None
    finally:
        if loaded is not None:
            sys.modules["jsonpath_rust_bindings"] = loaded


def _needs(library):
    if library is None:
        pytest.skip(
            "jsonpath-rust-bindings does not load here; only the fixed results were checked"
        )


@pytest.mark.parametrize("query", _QUERIES)
def test_finds_what_the_library_finds(query, library):
    assert [found.data for found in Finder(_SHOP).find(query)] == _QUERIES[query]
    _needs(library)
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
        "$[?@.a == 9007199254740992]",
    ],
)
def test_refuses_what_the_library_refuses(query, library):
    with pytest.raises(ValueError):
        Finder(_SHOP).find(query)
    _needs(library)
    with pytest.raises(ValueError):
        library.Finder(_SHOP).find(query)


def test_text_true_and_numbers_are_told_apart_and_names_are_in_order():
    data = {"l": [1, 1.0, True, "1", None, float("nan")], "z": {"b": 1, "a": (1, 2)}}
    assert [found.data for found in Finder(data).find("$.l[?@ == 1]")] == [1, 1.0]
    assert [found.data for found in Finder(data).find("$.l[?@ == true]")] == [True]
    assert [found.data for found in Finder(data).find("$.l[?@ == null]")] == [None, None]
    assert str(Finder(data).find("$.z")[0].data) == "{'a': [1, 2], 'b': 1}"
    assert Finder({"q": "it's"}).find(r"$[?@ == 'it\'s']")[0].data == "it's"


@pytest.mark.parametrize(
    "sign, found", [("==", 1), ("!=", 0), ("<", 0), ("<=", 1), (">", 0), (">=", 1)]
)
def test_large_numbers_compare_as_in_the_library(sign, found, library):
    data = {"l": [{"a": 1175874312345678901, "b": 1175874312345678902}]}
    query = f"$.l[?@.a {sign} @.b]"
    assert len(Finder(data).find(query)) == found
    _needs(library)
    assert len(library.Finder(data).find(query)) == found


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_only_windows_uses_it_and_never_loads_the_library(platform, tmp_path, monkeypatch, library):
    pytest.importorskip("data_designer")
    if platform != "win32":
        _needs(library)
        if sys.platform == "win32":
            pytest.skip("importing core.data_recipe puts the stand-in there on a real Windows")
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
            {{"name": "d", "column_type": "expression", "expr": '{{"a": "{{{{ n }}}}"}}'}},
            # Data Designer 0.5.4 accepts the filter only inside an if.
            {{"name": "out", "column_type": "expression", "expr": "hello {{{{ (d | jsonpath('$.a'))[0] if d }}}}"}},
        ]}}
        validate_recipe(recipe)
        print(preview_recipe(recipe, 2)[0])
        print("library", "jsonpath_rust_bindings.jsonpath_rust_bindings" in sys.modules)
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(_BACKEND)], capture_output = True, text = True
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.count("hello a") == 2
    assert f"library {platform != 'win32'}" in run.stdout


@pytest.mark.parametrize(
    "query, found",
    [
        ("$.l[?match(@, 'ab')]", ["ab"]),
        ("$.l[?search(@, 'b$')]", ["ab"]),
        ("$.l[?search(@, '[$]')]", ["b$"]),
        ("$.l[?search(@, '(?m)b$')]", ["ab", "ab\n"]),
        (r"$.l[?search(@, '\bab\b')]", ["ab", "ab\n"]),
        (r"$.l[?search(@, '\\bab\\b')]", ["ab", "ab\n"]),
        ("$.l[?search(@, '^[a-z&&[^b]]')]", ["ab", "ab\n"]),
        ("$.l[?search(@, '[a-z--[ab]]')]", []),
        ("$.l[?search(@, '[]$]')]", ["b$"]),
        ("$.l[?search(@, '[[:alpha:]]')]", ["ab", "ab\n", "b$"]),
    ],
)
def test_a_pattern_finds_what_it_finds_in_the_library(query, found, library):
    data = {"l": ["ab", "ab\n", "b$", "é"]}
    assert [each.data for each in Finder(data).find(query)] == found
    _needs(library)
    assert [each.data for each in library.Finder(data).find(query)] == found


def test_a_pattern_without_end_stops_the_recipe_and_does_not_hang(monkeypatch):
    from core.data_recipe import jsonpath_compat
    monkeypatch.setattr(jsonpath_compat, "_PATTERN_SECONDS", 0.05)
    with pytest.raises(ValueError, match = "takes too long"):
        Finder({"l": ["a" * 60 + "b"]}).find("$.l[?match(@, '(a|a|aa)+')]")
