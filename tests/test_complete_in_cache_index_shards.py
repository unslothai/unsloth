# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A cached index naming a shard outside the repo (share, absolute or parent path) is never probed."""

import ast
import json
import os

import pytest

_LOADER_UTILS = os.path.join(
    os.path.dirname(__file__), os.pardir, "unsloth", "models", "loader_utils.py"
)


def _load():
    with open(_LOADER_UTILS, encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    wanted = {"_complete_in_cache", "_plain_repo_filename"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    namespace = {}
    exec(compile(ast.Module(body = nodes, type_ignores = []), "loader_utils.py", "exec"), namespace)
    return namespace["_complete_in_cache"]


def _cache(tmp_path, shards):
    commit = "0" * 40
    repo = tmp_path / "models--evil--repo"
    snapshot = repo / "snapshots" / commit
    snapshot.mkdir(parents = True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}})
    )
    for shard in shards:
        if "/" not in shard and "\\" not in shard:
            (snapshot / shard).write_text("")
    return str(tmp_path)


@pytest.mark.parametrize(
    "outside",
    [
        "//evil.example/share/x.safetensors",
        "/srv/outside/x.safetensors",
        "../../../outside/x.safetensors",
    ],
)
def test_outside_shard_is_refused_before_any_probe(tmp_path, monkeypatch, outside):
    complete_in_cache = _load()
    cache_dir = _cache(tmp_path, ["model-00001.safetensors", outside])
    probes = []
    for name in ("isfile", "isdir", "exists"):
        original = getattr(os.path, name)

        def spy(path, _original = original):
            text = os.fspath(path)
            if not os.path.abspath(text).startswith(str(tmp_path)) or ".." in text:
                probes.append(text)
            return _original(path)

        monkeypatch.setattr(os.path, name, spy)
    assert complete_in_cache("evil/repo", cache_dir) is False
    assert probes == []


def test_a_fully_cached_sharded_repo_is_still_complete(tmp_path):
    complete_in_cache = _load()
    cache_dir = _cache(
        tmp_path, ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    )
    assert complete_in_cache("evil/repo", cache_dir) is True
