# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Overlapping GGUF rows: the indexed lookups keep the rows a comparison of every pair kept, at a linear cost."""

import os
import random
from dataclasses import dataclass, replace
from pathlib import Path, PurePath

import pytest

from hub.utils import gguf


@dataclass(eq = False)
class _Row:
    path: str
    source: str
    model_format: str = "gguf"
    partial: bool = False
    size_bytes: int = 1

    def model_copy(self, update):
        return replace(self, **update)


# The two functions as they were when they compared every pair of folders.
def _pairwise_suppress(rows):
    from utils.models.model_config import _extract_quant_label as _loader_quant

    def row_path_is_dir(row) -> bool:
        try:
            return Path(getattr(row, "path", "")).is_dir()
        except OSError:
            return False

    grouped_rows = [
        (row, Path(os.path.abspath(os.path.expanduser(getattr(row, "path", "")))))
        for row in rows
        if getattr(row, "model_format", None) == "gguf"
        and not getattr(row, "partial", False)
        and row_path_is_dir(row)
    ]
    if not grouped_rows:
        return list(rows)

    paths_by_group = {
        id(row): list(gguf.iter_gguf_files(directory, recursive = True))
        for row, directory in grouped_rows
    }
    physical_ancestors_by_group = {
        id(row): {
            gguf.local_path_physical_identity(str(parent))
            for parent in Path(os.path.realpath(directory)).parents
        }
        for row, directory in grouped_rows
    }
    families_by_group = {}
    for row, directory in grouped_rows:
        families_by_file = {}
        for file in paths_by_group[id(row)]:
            try:
                filename = str(file.relative_to(directory))
            except ValueError:
                filename = file.name
            if (
                gguf.is_mmproj_filename(file.name)
                or gguf.is_imatrix_filename(file.name)
                or gguf.is_mtp_drafter_path(filename)
                or gguf.is_appledouble_metadata(file)
                or gguf.is_big_endian_gguf_path(filename, _loader_quant(filename))
            ):
                continue
            file_identity = gguf.local_path_physical_identity(str(file))
            families_by_file.setdefault(file_identity, set()).add(
                gguf.gguf_checkpoint_family(filename)
            )
        families_by_group[id(row)] = families_by_file

    nested_groups_to_drop = set()
    for row, directory in grouped_rows:
        families_by_file = families_by_group[id(row)]
        if not families_by_file:
            continue
        physical_ancestors = physical_ancestors_by_group[id(row)]
        for parent_row, parent_directory in grouped_rows:
            if row is parent_row:
                continue
            parent_families_by_file = families_by_group[id(parent_row)]
            parent_identity = gguf.local_path_physical_identity(getattr(parent_row, "path", ""))
            try:
                lexically_nested = bool(directory.relative_to(parent_directory).parts)
            except ValueError:
                lexically_nested = False
            matching_families = [
                families & parent_families_by_file.get(file_identity, set())
                for file_identity, families in families_by_file.items()
            ]
            outside_families = set().union(
                *(
                    families
                    for file_identity, families in parent_families_by_file.items()
                    if file_identity not in families_by_file
                )
            )
            if (
                (lexically_nested or parent_identity in physical_ancestors)
                and all(matching_families)
                and (
                    not outside_families
                    or all(families & outside_families for families in matching_families)
                )
            ):
                nested_groups_to_drop.add(id(row))
                break

    filtered = []
    for row in rows:
        if id(row) in nested_groups_to_drop:
            continue
        if getattr(row, "model_format", None) == "gguf" and not row_path_is_dir(row):
            path = getattr(row, "path", "")
            loose_path = Path(os.path.abspath(os.path.expanduser(path)))
            file_identity = gguf.local_path_physical_identity(path)
            family = gguf.gguf_checkpoint_family(Path(path).name)
            resolved_parent = Path(os.path.realpath(loose_path.parent))
            physical_parent_ancestry = {
                gguf.local_path_physical_identity(str(parent))
                for parent in (resolved_parent, *resolved_parent.parents)
            }
            for grouped_row, directory in grouped_rows:
                grouped_families = families_by_group[id(grouped_row)].get(file_identity, set())
                if not grouped_families:
                    continue
                try:
                    lexically_nested = bool(loose_path.relative_to(directory).parts)
                except ValueError:
                    lexically_nested = False
                grouped_identity = gguf.local_path_physical_identity(
                    getattr(grouped_row, "path", "")
                )
                if (
                    not lexically_nested and grouped_identity not in physical_parent_ancestry
                ) or family in grouped_families:
                    break
            else:
                filtered.append(row)
                continue
            continue
        filtered.append(row)
    return filtered


def _pairwise_dedupe(rows):
    from utils.models.model_config import colocated_split_shards

    def row_path_is_dir(row) -> bool:
        try:
            return Path(getattr(row, "path", "")).is_dir()
        except OSError:
            return False

    deduped = list(rows)
    split_groups = {}
    for row in deduped:
        path = Path(getattr(row, "path", ""))
        if (
            getattr(row, "source", None) not in {"models_dir", "lmstudio"}
            or getattr(row, "model_format", None) != "gguf"
            or getattr(row, "partial", False)
            or row_path_is_dir(row)
        ):
            continue
        shards, complete = colocated_split_shards(path)
        if not complete or len(shards) < 2:
            continue
        key = tuple(gguf.local_path_physical_identity(str(shard)) for shard in shards)
        split_groups.setdefault(key, []).append((row, path, shards))

    dropped_rows = set()
    replacement_rows = {}
    for candidates in split_groups.values():
        shards = candidates[0][2]
        first_identity = gguf.local_path_physical_identity(str(shards[0]))
        chosen = next(
            (
                row
                for row, path, _shards in candidates
                if gguf.local_path_physical_identity(str(path)) == first_identity
            ),
            None,
        )
        if chosen is None:
            continue
        for row, _path, _shards in candidates:
            if row is not chosen:
                dropped_rows.add(id(row))
        if hasattr(chosen, "size_bytes"):
            size_bytes = 0
            for shard in shards:
                try:
                    size_bytes += shard.stat().st_size
                except OSError:
                    pass
            replacement_rows[id(chosen)] = chosen.model_copy(update = {"size_bytes": size_bytes})

    deduped = [replacement_rows.get(id(row), row) for row in deduped if id(row) not in dropped_rows]

    grouped_dirs = {
        gguf.local_path_physical_identity(getattr(row, "path", ""))
        for row in deduped
        if getattr(row, "source", None) != "lmstudio"
        and getattr(row, "model_format", None) == "gguf"
        and not getattr(row, "partial", False)
        and row_path_is_dir(row)
    }
    gguf_dirs = [
        Path(getattr(row, "path", ""))
        for row in deduped
        if getattr(row, "model_format", None) == "gguf"
        and not getattr(row, "partial", False)
        and row_path_is_dir(row)
    ]
    files_by_parent = {}
    for row in deduped:
        path = Path(getattr(row, "path", ""))
        if (
            getattr(row, "source", None) == "lmstudio"
            and getattr(row, "model_format", None) == "gguf"
            and not getattr(row, "partial", False)
            and not row_path_is_dir(row)
        ):
            files_by_parent.setdefault(
                gguf.local_path_physical_identity(str(path.parent)), []
            ).append(path)

    grouped_decisions = {
        parent: gguf.should_group_local_gguf_files([path.name for path in files])
        for parent, files in files_by_parent.items()
        if parent in grouped_dirs
    }
    if not grouped_decisions:
        return deduped

    grouped_paths = {
        gguf.local_path_physical_identity(str(path)): path
        for path in gguf_dirs
        if gguf.local_path_physical_identity(str(path)) in grouped_decisions
    }
    nested_groups_to_drop = set()
    for parent_identity, parent_path in grouped_paths.items():
        nested_paths = []
        for candidate in gguf_dirs:
            if candidate == parent_path:
                continue
            try:
                candidate.relative_to(parent_path)
            except ValueError:
                continue
            nested_paths.append(candidate)
        if not nested_paths:
            continue

        filenames = [path.name for path in files_by_parent[parent_identity]]
        nested_identities = set()
        parent_visible_files = {
            gguf.local_path_physical_identity(str(file))
            for file in gguf.iter_gguf_files(parent_path, recursive = True)
        }
        for nested_path in nested_paths:
            nested_identities.add(gguf.local_path_physical_identity(str(nested_path)))
            try:
                relative_parent = nested_path.relative_to(parent_path)
                nested_files = [
                    file
                    for file in nested_path.iterdir()
                    if file.is_file()
                    and gguf.is_gguf_filename(file.name)
                    and not gguf.is_mmproj_filename(file.name)
                    and not gguf.is_imatrix_filename(file.name)
                    and not gguf.is_mtp_drafter_path(file.name)
                    and not gguf.is_appledouble_metadata(file)
                ]
            except OSError:
                grouped_decisions[parent_identity] = False
                break
            if not nested_files or any(
                gguf.local_path_physical_identity(str(file)) not in parent_visible_files
                for file in nested_files
            ):
                grouped_decisions[parent_identity] = False
                break
            filenames.extend(str(relative_parent / file.name) for file in nested_files)
        else:
            grouped_decisions[parent_identity] = gguf.should_group_local_gguf_files(filenames)
        if grouped_decisions[parent_identity]:
            nested_groups_to_drop.update(nested_identities)

    filtered = []
    for row in deduped:
        path = Path(getattr(row, "path", ""))
        is_dir = row_path_is_dir(row)
        identity = gguf.local_path_physical_identity(str(path if is_dir else path.parent))
        keep_group = grouped_decisions.get(identity)
        if getattr(row, "model_format", None) == "gguf" and (
            (
                keep_group is not None
                and ((is_dir and not keep_group) or (not is_dir and keep_group))
            )
            or (is_dir and gguf.local_path_physical_identity(str(path)) in nested_groups_to_drop)
        ):
            continue
        filtered.append(row)
    return filtered


_PAIRS = [
    (_pairwise_suppress, gguf.suppress_grouped_gguf_file_rows),
    (_pairwise_dedupe, gguf.dedupe_custom_gguf_rows),
]


def _link(target: str, alias: str, link) -> bool:
    try:
        link(target, alias)
        return True
    except OSError:
        return False


def _link_folder(
    target: str,
    alias: str,
    junction: bool = True,
) -> None:
    def symlink(target, alias):
        os.symlink(target, alias, target_is_directory = True)

    link = symlink
    if junction and os.name == "nt":
        import _winapi
        link = _winapi.CreateJunction
    if not _link(target, alias, link):
        os.mkdir(alias)


def _random_rows(root: str, rnd: random.Random) -> list:
    """Rows for a random tree of nested and linked folders, hard links, shards and loose files."""
    tree, outside = os.path.join(root, "tree"), os.path.join(root, "outside")
    folders = [tree, outside]
    for folder in folders:
        os.mkdir(folder)
    outside_real = os.path.realpath(outside)

    def is_outside(folder: str) -> bool:
        return os.path.realpath(folder).startswith(outside_real)

    for _ in range(rnd.randint(1, 6)):
        parent = rnd.choice(folders)
        folder = os.path.join(parent, rnd.choice(["a", "Q8_0", "M-GGUF"]))
        if os.path.exists(folder):
            continue
        if rnd.random() < 0.25 and not is_outside(parent):
            target = rnd.choice(folders)
            # os.walk enters junctions: they only lead out of the tree, so that no walk is endless.
            _link_folder(target, folder, junction = is_outside(target))
        else:
            os.mkdir(folder)
        folders.append(folder)
    files = []
    for _ in range(rnd.randint(1, 7)):
        name = f"{rnd.choice('MN')}-{rnd.choice(['Q4_K_M', 'Q8_0', 'BF16'])}"
        shards = rnd.choice([[""], [""], ["-00001-of-00002", "-00002-of-00002"]])
        folder = rnd.choice(folders)
        for shard in shards:
            file = os.path.join(folder, f"{name}{shard}.gguf")
            if os.path.exists(file):
                continue
            if not (files and rnd.random() < 0.3 and _link(rnd.choice(files), file, os.link)):
                Path(file).write_bytes(b"GGUF")
            files.append(file)
    rows = []
    for path in folders + files:
        for _ in range(rnd.choice([0, 1, 1, 1, 1, 2])):
            spelled = path
            if rnd.random() < 0.15:
                # The same folder on Windows and macOS, a missing one on Linux.
                parent, name = os.path.split(path)
                spelled = os.path.join(parent, name.swapcase())
            elif rnd.random() < 0.15:
                spelled = os.path.realpath(path)
            source = rnd.choice(["custom", "lmstudio", "lmstudio", "models_dir"])
            rows.append(_Row(spelled, source, partial = rnd.random() < 0.05))
    rnd.shuffle(rows)
    return rows


def test_overlap_matches_the_comparison_of_every_pair(tmp_path):
    rnd = random.Random(1)
    dropped = [0, 0]
    for tree in range(120):
        root = tmp_path / str(tree)
        root.mkdir()
        rows = _random_rows(str(root), rnd)
        for index, (pairwise, current) in enumerate(_PAIRS):
            expected = [(r.path, r.source, r.size_bytes) for r in pairwise(rows)]
            assert [(r.path, r.source, r.size_bytes) for r in current(rows)] == expected
            dropped[index] += len(expected) < len(rows)
    assert min(dropped) > 20, dropped


def test_a_folder_listed_through_a_link_still_contains_its_subfolder(tmp_path):
    child = tmp_path / "real" / "Q8_0"
    child.mkdir(parents = True)
    (child / "M-Q8_0.gguf").write_bytes(b"GGUF")
    alias = tmp_path / "alias"
    _link_folder(str(tmp_path / "real"), str(alias))
    rows = [_Row(str(child), "custom"), _Row(str(alias), "custom")]
    assert _pairwise_suppress(rows) == [rows[1]]
    assert gguf.suppress_grouped_gguf_file_rows(rows) == [rows[1]]


def _overlap_calls(function, root: Path, folders: int, monkeypatch) -> int:
    rows = []
    for index in range(folders):
        folder = root / f"model-{index}"
        folder.mkdir(parents = True)
        file = folder / f"model-{index}-Q4_K_M.gguf"
        file.write_bytes(b"GGUF")
        rows += [_Row(str(folder), "custom"), _Row(str(file), "lmstudio")]
    calls = 0

    def counted(original):
        def call(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        return call

    with monkeypatch.context() as patch:
        identity = gguf.local_path_physical_identity
        patch.setattr(gguf, "local_path_physical_identity", counted(identity))
        patch.setattr(PurePath, "relative_to", counted(PurePath.relative_to))
        assert len(function(rows)) == folders
    return calls


@pytest.mark.parametrize(
    "function", [gguf.suppress_grouped_gguf_file_rows, gguf.dedupe_custom_gguf_rows]
)
def test_overlap_cost_grows_with_the_folders_not_their_pairs(function, tmp_path, monkeypatch):
    few = _overlap_calls(function, tmp_path / "few", 10, monkeypatch)
    many = _overlap_calls(function, tmp_path / "many", 40, monkeypatch)
    assert many <= 4 * few
