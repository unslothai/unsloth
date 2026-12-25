# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decides when the Hub dataset viewer's rows are, value for value, the rows check-format would stream.
Pure functions over the repo listing, the dataset card and the viewer's answer: anything not recognised
as identical is refused, so the caller streams as before."""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

_ROW_FILE_EXTS = (".parquet", ".jsonl", ".json", ".csv")
# datasets.data_files.SPLIT_KEYWORDS: what gives a file a split when the card names none.
_SPLIT_WORDS = {
    "train": {"train", "training"},
    "validation": {"validation", "valid", "dev", "val"},
    "test": {"test", "testing", "eval", "evaluation"},
}
_NOT_DATA = re.compile(r"\.gitattributes|\.gitignore|LICENSE|[^/]*\.md", re.IGNORECASE)
_PICTURE = re.compile(r"[^/]+\.(png|jpe?g|gif|svg|webp)", re.IGNORECASE)
_SHARD = re.compile(r"data/([^/]+)-\d{5}-of-\d{5}[^/]*\.[^/]*")
_INT_DTYPES = {f"{sign}int{bits}" for sign in ("", "u") for bits in (8, 16, 32, 64)}
# The JSON reader turns text like this into a timestamp, and which reader version does so differs.
_DATE_LIKE = re.compile(r"\s*\d{4}-\d\d?-\d\d?")


class ViewerSplit(NamedTuple):
    """The viewer split whose first rows the reader would stream."""

    config: str
    first_file: str
    # The reader loads ``first_file`` alone, by name (tier 1), not the whole split.
    file_by_name: bool
    more_files: bool


def _file_ext(path: str) -> Optional[str]:
    return next((ext for ext in _ROW_FILE_EXTS if path.lower().endswith(ext)), None)


def _files_matching(pattern, files: list[str]) -> list[str]:
    """``files`` a card pattern selects, in the order datasets reads them; [] for a pattern not handled."""
    if not isinstance(pattern, str) or re.search(r"[\[\]{}?\\:]", pattern) or "***" in pattern:
        return []
    regex = ""
    for part in re.split(r"(\*\*/|\*\*|\*)", pattern):
        regex += {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*"}.get(part, re.escape(part))
    return sorted(path for path in files if re.fullmatch(regex, path))


def _card_split_files(entry: dict, split: str, files: list[str]) -> list[str]:
    # Any other key (sep, features, data_dir, ...) changes how the rows are read.
    if entry.keys() - {"config_name", "data_files", "default"}:
        return []
    data_files = entry.get("data_files")
    if isinstance(data_files, str):
        data_files = [data_files]
    if not isinstance(data_files, list) or not data_files:
        return []
    if all(isinstance(item, str) for item in data_files):
        paths = data_files if split == "train" else []
    elif all(isinstance(item, dict) for item in data_files):
        chosen = [item.get("path") for item in data_files if item.get("split") == split]
        if len(chosen) != 1:
            return []
        paths = chosen[0] if isinstance(chosen[0], list) else chosen
    else:
        return []
    matched: list[str] = []
    for pattern in paths:
        found = _files_matching(pattern, files)
        if not found:
            return []
        matched += [path for path in found if path not in matched]
    return matched


def _split_words(text: str) -> set[str]:
    words = set(re.split(r"[^a-z]+", text.lower()))
    return {split for split, names in _SPLIT_WORDS.items() if names & words}


def _uncarded_split_files(split: str, files: list[str]) -> list[str]:
    """The split's files when the card has no ``configs``, for layouts datasets reads in one way only:
    ``data/<split>-00000-of-00001`` shards, else no split named anywhere, else every data file in one
    folder and named after one split."""
    shards = {path: found[1] for path in files if (found := _SHARD.fullmatch(path))}
    if shards:
        same_type = len({_file_ext(path) for path in shards}) == 1
        return sorted(path for path, name in shards.items() if name == split) if same_type else []
    data = sorted(path for path in files if not _NOT_DATA.fullmatch(path))
    if not any(_split_words(path) for path in data):
        # A logo beside the data is not read: the most common file type decides.
        rows = [path for path in data if not _PICTURE.fullmatch(path)]
        return rows if split == "train" and len(rows) > len(data) - len(rows) else []
    folders = {path.rpartition("/")[0] for path in data}
    if len(folders) != 1 or _split_words(folders.pop()):
        return []
    named = {path: _split_words(path) for path in data}
    if any(len(found) != 1 for found in named.values()):
        return []
    return [path for path in data if named[path] == {split}]


def viewer_split(
    dataset_name: str,
    files: list[str],
    card: dict,
    *,
    subset: Optional[str],
    split: str,
    tier1_file: Optional[str],
) -> Optional[ViewerSplit]:
    """The viewer split that starts with the rows the reader streams: ``tier1_file``'s when it picked one
    file by name, else those of the config ``load_dataset`` resolves. None when that is not certain."""
    repo_name = dataset_name.rpartition("/")[2]
    # datasets refuses a script repo (the viewer may still hold old rows); a .huggingface.yaml overrides the card.
    if f"{repo_name}.py" in files or ".huggingface.yaml" in files:
        return None
    configs = card.get("configs")
    if configs:
        if not isinstance(configs, list) or not all(isinstance(entry, dict) for entry in configs):
            return None
        by_name = {str(entry.get("config_name") or "default"): entry for entry in configs}
        if len(by_name) != len(configs):
            return None
        if tier1_file:
            names = [subset] if subset in by_name else list(by_name)
        elif subset:
            names = [subset] if subset in by_name else []
        else:
            names = [
                name
                for name, entry in by_name.items()
                if len(by_name) == 1 or name == "default" or entry.get("default")
            ]
            names = names if len(names) == 1 else []
        splits = {name: _card_split_files(by_name[name], split, files) for name in names}
    elif tier1_file or not subset or subset == "default":
        splits = {"default": _uncarded_split_files(split, files)}
    else:
        return None
    for name, paths in splits.items():
        if not paths or (tier1_file and paths[0] != tier1_file):
            continue
        exts = {_file_ext(path) for path in paths}
        hidden = any(re.search(r"(^|/)(\.|__)", path) for path in paths)
        if len(exts) != 1 or None in exts or hidden:
            continue
        return ViewerSplit(name, paths[0], bool(tier1_file), len(paths) > 1)
    return None


def _card_columns(card: dict, config: str) -> Optional[list]:
    infos = card.get("dataset_info")
    for info in infos if isinstance(infos, list) else [infos]:
        if isinstance(info, dict) and str(info.get("config_name") or "default") == config:
            features = info.get("features")
            if isinstance(features, list):
                return [item.get("name") for item in features if isinstance(item, dict)]
    return None


def _cells_exact(kind, cells: list, typed_file: bool) -> bool:
    """Whether the viewer's JSON carries these cells of one column (or nested field) unchanged.
    ``typed_file`` is False for JSON / CSV files, whose types the reader infers."""
    present = [cell for cell in cells if cell is not None]
    if isinstance(kind, list):
        # The older spelling of a list feature.
        kind = {"_type": "List", "feature": kind[0]} if len(kind) == 1 else None
    if not isinstance(kind, dict):
        return False
    type_name = kind.get("_type")
    if not isinstance(type_name, str):
        # A struct. One with no field at all, or a field named _type, is not worth telling apart.
        if not kind or "_type" in kind:
            return False
        if not all(isinstance(cell, dict) and list(cell) == list(kind) for cell in present):
            return False
        return all(
            _cells_exact(child, [cell[name] for cell in present], typed_file)
            for name, child in kind.items()
        )
    if type_name in ("List", "LargeList", "Sequence"):
        child = kind.get("feature")
        # A Sequence of a struct reads as a struct of lists.
        if type_name == "Sequence" and isinstance(child, dict) and "_type" not in child:
            return False
        if not all(isinstance(cell, list) for cell in present):
            return False
        return _cells_exact(child, [item for cell in present for item in cell], typed_file)
    if type_name == "ClassLabel":
        return all(type(cell) is int for cell in present)
    if type_name != "Value":
        return False
    dtype = kind.get("dtype")
    if dtype in ("string", "large_string"):
        return all(
            isinstance(cell, str) and (typed_file or not _DATE_LIKE.match(cell)) for cell in present
        )
    if dtype in _INT_DTYPES:
        return all(type(cell) is int for cell in present)
    if dtype == "bool":
        return all(type(cell) is bool for cell in present)
    if dtype in ("float32", "float64"):
        # JSON has no NaN or infinity: the viewer sends null for them.
        return len(present) == len(cells) and all(type(cell) is float for cell in present)
    return dtype == "null" and not present


def exact_rows(
    body: dict, card: dict, split: ViewerSplit, preview_size: int
) -> Optional[list[dict]]:
    """The viewer's rows when each value is the one the stream yields, else None."""
    entries = body.get("rows") or []
    total = body.get("num_rows_total")
    if type(total) is not int or not entries or len(entries) < min(preview_size, total):
        return None
    if any(entry.get("truncated_cells") for entry in entries):
        return None
    features = {item["name"]: item["type"] for item in body.get("features") or []}
    typed_file = _file_ext(split.first_file) == ".parquet"
    card_columns = _card_columns(card, split.config)
    if card_columns is not None and (
        card_columns != list(features)
        # A JSON / CSV file read by name does not get the card's types, the viewer's rows do.
        or (split.file_by_name and not typed_file)
    ):
        return None
    if not features:
        return None
    rows = [entry["row"] for entry in entries[:preview_size]]
    return rows if _cells_exact(features, rows, typed_file) else None
