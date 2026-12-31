# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path


def load_saved_dataset(path, splits: tuple[str, ...] = ("train",)):
    path = Path(path)
    if not _is_saved_dataset(path) and not _is_saved_dataset_dict(path):
        return None
    _require_manifest_inside(path)
    from datasets import DatasetDict, load_from_disk
    from utils.datasets.cache_safe import with_preparation_version

    try:
        view = _writable_view(path)
    except OSError:
        view = path
    dataset = load_from_disk(str(view))
    if isinstance(dataset, DatasetDict):
        dataset = dataset[_pick_split(list(dataset), splits)]
    return with_preparation_version(_plain_rows(dataset))


def preview_saved_dataset(path, rows: int):
    """First rows and row count of the split that trains, read without writing to disk."""
    path = Path(path)
    folder = saved_split_folder(path)
    if folder is None:
        return None
    _require_manifest_inside(path)
    from datasets import Dataset, DatasetInfo, load_from_disk
    from datasets.table import InMemoryTable

    dataset = load_from_disk(str(folder))
    table = dataset.with_format("arrow")[:rows]
    # Arrow trusts the offsets in the file, so a damaged one could read outside its buffers.
    table.validate(full = True)
    # In memory, because map() writes its cache beside a dataset that has files.
    preview = Dataset(
        InMemoryTable(table.combine_chunks()), info = DatasetInfo(features = dataset.features)
    )
    # Plain rows of the columns chosen with set_format, as in _plain_rows.
    preview = preview.with_format(
        None,
        columns = getattr(dataset, "_format_columns", None),
        output_all_columns = dataset.format["output_all_columns"],
    )
    return preview, len(dataset)


def saved_split_folder(path, splits: tuple[str, ...] = ("train",)) -> Path | None:
    path = Path(path)
    if _is_saved_dataset(path):
        return path
    if not _is_saved_dataset_dict(path):
        return None
    _require_manifest_inside(path)
    names = json.loads((path / "dataset_dict.json").read_text(encoding = "utf-8"))["splits"]
    return path / _pick_split(names, splits)


def _pick_split(names: list[str], splits: tuple[str, ...]) -> str:
    if splits != ("train",):
        from datasets.data_files import SPLIT_KEYWORDS

        # Same file-name matching as datasets, so "val" and "test_sft" count.
        for split in splits:
            if split in names:
                return split
            keywords = set(SPLIT_KEYWORDS.get(split, ()))
            for name in names:
                if keywords & set(re.split(r"[-._ 0-9]+", name)):
                    return name
    return "train" if "train" in names else names[0]


def _plain_rows(dataset):
    """save_to_disk keeps set_format; format detection and trainers need plain Python rows."""
    fmt = dataset.format
    if fmt["type"] in (None, "python"):
        return dataset
    return dataset.with_format(
        None,
        # format["columns"] lists every column when none were selected.
        columns = getattr(dataset, "_format_columns", fmt["columns"]),
        output_all_columns = fmt["output_all_columns"],
    )


def _writable_view(path: Path) -> Path:
    splits = [""]
    if not _is_saved_dataset(path):
        splits = json.loads((path / "dataset_dict.json").read_text(encoding = "utf-8"))["splits"]
    if all(_can_write(path / split) for split in splits):
        return path
    # A crafted split or file name could escape the view into another dataset's folder.
    if any(Path(split).anchor or ".." in Path(split).parts for split in splits) or any(
        name in ("", "..") or Path(name).name != name for name in _data_files(path, splits)
    ):
        return path
    from utils.datasets.cache_safe import studio_datasets_cache

    source = path.resolve()
    # Saving again changes the times, so an old copy is never used for newer data.
    saved_at = [(source / split / "state.json").stat().st_mtime_ns for split in splits]
    name = hashlib.sha256(
        repr((str(source), saved_at)).encode("utf-8", "surrogatepass")
    ).hexdigest()[:16]
    view = Path(studio_datasets_cache()) / "saved" / name
    for folder in {"", *splits}:
        (view / folder).mkdir(parents = True, exist_ok = True)
        for file in (source / folder).iterdir():
            link = view / folder / file.name
            inside = source in file.resolve().parents
            if inside and file.is_file() and not link.exists():
                _link_or_copy(file, link)
    return view


def _data_files(path: Path, splits) -> list[str]:
    states = [
        json.loads((path / split / "state.json").read_text(encoding = "utf-8")) for split in splits
    ]
    return [str(file["filename"]) for state in states for file in state["_data_files"]]


def _can_write(folder: Path) -> bool:
    if os.name != "nt":
        return os.access(folder, os.W_OK)
    # os.access calls every Windows folder writable.
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY
    try:
        os.close(os.open(folder / f".unsloth-{uuid.uuid4().hex}", flags))
    except OSError:
        return False
    return True


def _link_or_copy(file: Path, link: Path) -> None:
    try:
        link.symlink_to(file)
        return
    except OSError:
        if link.exists():
            return
    part = link.with_name(f"{link.name}.{uuid.uuid4().hex}")
    try:
        shutil.copyfile(file, part)
        os.replace(part, link)
    except PermissionError:
        if not link.exists():
            raise
    finally:
        part.unlink(missing_ok = True)


def _is_saved_dataset(path: Path) -> bool:
    return (path / "dataset_info.json").is_file() and (path / "state.json").is_file()


def _is_saved_dataset_dict(path: Path) -> bool:
    try:
        splits = json.loads((path / "dataset_dict.json").read_text(encoding = "utf-8")).get("splits")
    except (OSError, ValueError, AttributeError):
        return False
    if isinstance(splits, list):
        for split in splits:
            _refuse_share_entry(path, split)
    return (
        isinstance(splits, list)
        and bool(splits)
        and all(isinstance(split, str) and _is_saved_dataset(path / split) for split in splits)
    )


def _refuse_share_entry(path: Path, entry) -> None:
    # On Windows, merely probing a share path signs in over SMB.
    from utils.paths.path_utils import is_network_or_device_path
    if isinstance(entry, str) and is_network_or_device_path(entry):
        raise ValueError(f"saved dataset at {path} refers to a network or device path")


def _require_manifest_inside(path: Path) -> None:
    # load_from_disk follows manifest paths unchecked and reads "::" as an fsspec URL chain.
    if "::" in str(path):
        raise ValueError(
            f"saved dataset at {path} has '::' in its path, which datasets reads as a URL chain"
        )
    root = path.resolve()

    def check(entry: Path) -> Path:
        resolved = entry.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"saved dataset at {path} refers to files outside its folder")
        return resolved

    # load_from_disk prefers state.json over dataset_dict.json, so check both.
    folders = [path]
    if _is_saved_dataset_dict(path):
        splits = (
            json.loads((path / "dataset_dict.json").read_text(encoding = "utf-8")).get("splits") or []
        )
        if any("::" in str(split) for split in splits):
            raise ValueError(f"saved dataset at {path} has '::' in a split name")
        folders += [check(path / str(split)) for split in splits]
    for folder in folders:
        state = folder / "state.json"
        if state.is_file():
            for data_file in json.loads(state.read_text(encoding = "utf-8")).get("_data_files") or []:
                filename = str(data_file.get("filename", ""))
                _refuse_share_entry(path, filename)
                check(folder / filename)
