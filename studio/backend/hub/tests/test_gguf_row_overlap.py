# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
from pathlib import Path, PurePath
from types import SimpleNamespace

import pytest

from hub.utils import gguf


def _row(path: Path, source: str = "custom") -> SimpleNamespace:
    return SimpleNamespace(path = str(path), source = source, model_format = "gguf", partial = False)


def _model_rows(folder: Path, quant: str = "Q4_K_M") -> list:
    folder.mkdir(parents = True)
    file = folder / f"M-{quant}.gguf"
    file.write_bytes(b"GGUF")
    return [_row(folder), _row(file, "lmstudio")]


def _link_folder(target: Path, alias: Path) -> None:
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(alias))
    else:
        alias.symlink_to(target, target_is_directory = True)


@pytest.mark.parametrize("file_ids", [True, False])
def test_a_folder_listed_through_a_link_contains_what_is_below_it(tmp_path, monkeypatch, file_ids):
    if not file_ids:  # Some network drives have none: a folder is then known by its resolved path.
        monkeypatch.setattr(
            gguf, "local_path_physical_identity", lambda raw: f"path\x00{os.path.realpath(raw)}"
        )
    child = _model_rows(tmp_path / "real" / "BF16" / "Q8_0", "Q8_0")[0]
    alias = tmp_path / "alias"
    _link_folder(tmp_path / "real", alias)
    parent = _row(alias)
    assert gguf.suppress_grouped_gguf_file_rows([child, parent, child]) == [parent]


def test_hardlinks_are_one_physical_model(tmp_path):
    original = tmp_path / "kokoro-82m-q8_0.gguf"
    original.write_bytes(b"GGUF")
    link = tmp_path / "aliases" / "kokoro-82m-q8_0.gguf"
    link.parent.mkdir()
    os.link(original, link)
    identity = gguf.local_path_physical_identity
    assert identity(str(original)) == identity(str(link))


def test_a_folder_behind_a_link_is_below_the_folder_with_the_link(tmp_path):
    parent = _model_rows(tmp_path / "model", "Q8_0")[0]
    (tmp_path / "outside" / "Q8_0").mkdir(parents = True)
    _link_folder(tmp_path / "outside", tmp_path / "model" / "BF16")
    child = _row(tmp_path / "model" / "BF16" / "Q8_0")
    os.link(tmp_path / "model" / "M-Q8_0.gguf", tmp_path / "outside" / "Q8_0" / "M-Q8_0.gguf")
    assert gguf.suppress_grouped_gguf_file_rows([child, parent]) == [parent]


def test_a_folder_two_levels_down_joins_the_listed_model(tmp_path):
    rows = _model_rows(tmp_path / "model") + _model_rows(
        tmp_path / "model" / "BF16" / "Q8_0", "Q8_0"
    )
    assert gguf.dedupe_custom_gguf_rows(rows) == [rows[0]]


@pytest.mark.parametrize(
    "function", [gguf.suppress_grouped_gguf_file_rows, gguf.dedupe_custom_gguf_rows]
)
def test_a_folder_deleted_during_the_listing_does_not_end_it(function, tmp_path, monkeypatch):
    kept, gone = tmp_path / "kept", tmp_path / "gone"
    rows = _model_rows(gone) + _model_rows(gone / "Q8_0", "Q8_0") + _model_rows(kept)
    identity = gguf.local_path_physical_identity
    calls = delete_at = 0

    def deleting(raw):
        nonlocal calls
        if calls == delete_at:
            gone.rename(tmp_path / "deleted")
        calls += 1
        return identity(raw)

    monkeypatch.setattr(gguf, "local_path_physical_identity", deleting)
    while calls >= delete_at:
        calls = 0
        listed = function(rows)
        assert [row for row in listed if Path(row.path).is_relative_to(kept)] == [rows[4]]
        if calls > delete_at:
            (tmp_path / "deleted").rename(gone)
        delete_at += 1
    assert delete_at > 5


@pytest.mark.parametrize(
    "function", [gguf.suppress_grouped_gguf_file_rows, gguf.dedupe_custom_gguf_rows]
)
def test_overlap_cost_grows_with_the_folders_not_their_pairs(function, tmp_path, monkeypatch):
    calls = 0

    def counted(original):
        def call(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        return call

    def cost(folders: int) -> int:
        nonlocal calls
        root = tmp_path / str(folders)
        rows = [row for index in range(folders) for row in _model_rows(root / f"model-{index}")]
        calls = 0
        assert function(rows) == rows[::2]
        return calls

    identity = gguf.local_path_physical_identity
    monkeypatch.setattr(gguf, "local_path_physical_identity", counted(identity))
    monkeypatch.setattr(PurePath, "relative_to", counted(PurePath.relative_to))
    few = cost(10)
    assert few and cost(40) <= 4 * few
