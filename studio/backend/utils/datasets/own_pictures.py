# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures that lie beside their rows, as in a Data Recipes run and its download: images/photo/one.png."""

from pathlib import Path

_FOLDER = "images"


def _holds_text(feature) -> bool:
    if isinstance(feature, list):
        feature = feature[0]
    feature = getattr(feature, "feature", feature)
    return getattr(feature, "dtype", None) in ("string", "large_string")


def _is_own_name(name) -> bool:
    return isinstance(name, str) and name.replace("\\", "/").startswith(f"{_FOLDER}/")


def _run_folder(files):
    """The folder that holds images/ for these data files, None without one."""
    folders = {Path(file).absolute().parent for file in files}
    if len(folders) != 1:
        return None
    folder = folders.pop()
    if folder.name == "parquet-files":
        folder = folder.parent
    return folder.resolve() if (folder / _FOLDER).is_dir() else None


def _picture_columns(texts) -> list:
    """Every row counts: the first ones may have no picture."""
    import pyarrow as pa
    import pyarrow.compute as pc

    found = set()
    for table in texts.with_format("arrow").iter(batch_size = 10_000):
        for column in set(table.column_names) - found:
            names = table[column]
            if not (pa.types.is_string(names.type) or pa.types.is_large_string(names.type)):
                names = pc.list_flatten(names)
            if pc.any(pc.match_substring_regex(names, rf"^{_FOLDER}[/\\\\]")).as_py():
                found.add(column)
    return [column for column in texts.column_names if column in found]


def with_own_pictures(dataset, files):
    """``dataset`` with full paths for the pictures beside ``files``, its data files; never outside that folder."""
    run = _run_folder(files) if files else None
    if run is None:
        return dataset
    texts = [name for name, feature in dataset.features.items() if _holds_text(feature)]
    columns = _picture_columns(dataset.select_columns(texts)) if texts else []
    if not columns:
        return dataset
    pictures = (run / _FOLDER).resolve()

    def full(name):
        if not _is_own_name(name):
            return name
        path = (run / name.replace("\\", "/")).resolve()
        if not (pictures.is_relative_to(run) and path.is_relative_to(pictures)):
            raise ValueError(f"The picture '{name}' is outside the folder of its dataset.")
        return str(path)

    def rows(batch):
        return {
            column: [
                [full(name) for name in cell] if isinstance(cell, list) else full(cell)
                for cell in batch[column]
            ]
            for column in columns
        }

    return dataset.map(rows, batched = True, features = dataset.features)
