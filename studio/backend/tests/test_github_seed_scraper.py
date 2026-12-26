# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The GitHub seed plugin against a stub GitHub: what it asks, what it writes, what it returns."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

_PACKAGE = (
    Path(__file__).resolve().parents[1]
    / "plugins/data-designer-github-repo-seed/src/data_designer_github_repo_seed"
)
_IMPL_MODULES = ("gh_client", "queries", "scraper", "state_store")


@pytest.fixture
def plugin(monkeypatch):
    # The implementation is imported under these bare names, so leave none of them behind.
    for name in _IMPL_MODULES:
        monkeypatch.delitem(sys.modules, name, raising = False)
    spec = importlib.util.spec_from_file_location("_github_seed_scraper", _PACKAGE / "scraper.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(sys, "path", [str(_PACKAGE / "scraper_impl"), *sys.path])
    spec.loader.exec_module(module)
    yield module
    for name in _IMPL_MODULES:
        sys.modules.pop(name, None)


def _answer(operation, variables):
    if operation == "RepoMeta":
        return {"repository": {"id": "R", "defaultBranchRef": {"name": "trunk"}}}
    start = int(variables["after"] or 0)
    end = start + variables["first"]
    page = {
        "pageInfo": {"hasNextPage": True, "endCursor": str(end)},
        "nodes": [
            {
                "id": f"{operation}{n}",
                "number": n,
                "oid": f"sha{n}",
                "title": f"t{n}",
                "author": {"login": "a"},
                # A longer thread is not followed: the recipe only reads the first comments.
                "comments": {
                    "pageInfo": {"hasNextPage": True, "endCursor": "c"},
                    "nodes": [{"author": {"login": "b"}, "body": "hi"}],
                },
            }
            for n in range(start, end)
        ],
    }
    if operation == "CommitsPage":
        return {"repository": {"ref": {"target": {"history": page}}}}
    return {"repository": {"issues": page, "pullRequests": page}}


def test_the_scrape_asks_only_for_what_the_recipe_reads(plugin, tmp_path, monkeypatch):
    client_class, _scraper = plugin._load_impl()
    asked = []

    def graphql(
        self,
        query,
        variables = None,
        max_retries = 20,
    ):
        operation = re.search(r"query (\w+)", query).group(1)
        asked.append((operation, variables.get("first"), variables.get("branch")))
        return {"data": _answer(operation, variables)}

    monkeypatch.setattr(client_class, "graphql", graphql)
    config = plugin.ScrapeConfig(
        repos = ["o/r"],
        token = "t",
        item_types = ["issues", "pulls", "commits"],
        limit = 30,
        include_comments = True,
        max_comments_per_item = 5,
    )
    rows = plugin.scrape(config, tmp_path)

    assert asked == [
        ("RepoMeta", None, None),
        ("IssuesPageLight", 30, None),
        ("PRsPageLight", 25, None),
        ("PRsPageLight", 25, None),
        ("CommitsPage", 30, "refs/heads/trunk"),
    ]
    assert [row["item_type"] for row in rows] == ["issue"] * 30 + ["pull"] * 30 + ["commit"] * 30
    assert rows[0]["comments"] == "[b]: hi"
    assert sorted(path.name for path in (tmp_path / "o__r").iterdir()) == [
        "commits.jsonl",
        "issues.jsonl",
        "pull_requests.jsonl",
        "repo_meta.jsonl",
    ]
