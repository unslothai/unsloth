# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import functools

# Share of the RAM free when conversion starts.
_DECODED_SHARE = 0.35
# Decoded bytes of a row from which threads save time: a picture of 512 x 384.
THREADS_FROM = 512 * 384 * 4
# After this many small rows in a row, reading headers costs more than threads save.
_SMALL_RUN = 16


class _StoredPicture:
    """Placeholder for picture number k in the cell that read() returns."""

    __slots__ = ("read", "k", "resolve")

    def __init__(self, read, k, resolve):
        self.read, self.k, self.resolve = read, k, resolve


def _with_pictures(row, change):
    out = dict(row)
    if row.get("images"):
        out["images"] = [change(image) for image in row["images"]]
    out["messages"] = [
        {
            **turn,
            "content": [
                {**part, "image": change(part["image"])} if "image" in part else part
                for part in turn["content"]
            ],
        }
        if isinstance(turn["content"], list)
        else turn
        for turn in row["messages"]
    ]
    return out


def _decoded(row):
    cells, pictures = [], {}  # one picture can stand in several turns

    def change(image):
        if not isinstance(image, _StoredPicture):
            return image
        if image.k not in pictures:
            if not cells:
                cells.extend(image.read())
            pictures[image.k] = image.resolve(cells[image.k])
        return pictures[image.k]

    try:
        return _with_pictures(row, change)
    except OSError as exc:
        raise OSError(
            f"A picture of the training data can no longer be read ({exc}). Pictures that do not fit in RAM are "
            "read again during training, so keep the dataset files in place until it ends."
        ) from exc


class VisionRows(list):
    """Reading a row decodes its stored pictures; copies and splits decode nothing."""

    def __getitem__(self, key):
        got = super().__getitem__(key)
        return VisionRows(got) if isinstance(key, slice) else _decoded(got)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __reduce__(self):
        return VisionRows, (self.as_stored(),)

    def as_stored(self):
        return list(super().__iter__())

    def picked(self, indices):
        rows = super().__getitem__
        return VisionRows([rows(int(i)) for i in indices])


def _free_bytes():
    from utils import host_memory
    free = host_memory.usable_mib(
        host_memory.system_available_mib(), host_memory.cgroup_headroom_mib()
    )
    return (free or 0) << 20


class PictureKeeper:
    def __init__(self):
        self.rows, self.left = [], int(_free_bytes() * _DECODED_SHARE)
        self.waiting = 0  # decoded bytes of the rows read ahead of add()
        self.small_run = _SMALL_RUN  # small rows since the last large one

    def __len__(self):
        return len(self.rows)

    @property
    def has_large(self):
        return self.small_run < _SMALL_RUN

    def add(self, row):
        from PIL import Image

        size, seen = 0, set()

        def measure(image):
            nonlocal size
            if isinstance(image, Image.Image) and id(image) not in seen:
                seen.add(id(image))
                size += image.width * image.height * 4
            return image

        _with_pictures(row, measure)
        self.small_run = 0 if size >= THREADS_FROM else self.small_run + 1
        if size + self.waiting > self.left:
            row = _with_pictures(row, lambda image: getattr(image, "unsloth_stored", image))
        else:
            self.left -= size
        self.rows.append(row)

    def finish(self):
        return VisionRows(self.rows)


def _read_cell(dataset, column, index):
    cell = dataset[index][column]
    return cell if isinstance(cell, list) else [cell]


class cell_reader:
    """resolve turns a cell value into a picture."""

    def __init__(self, dataset, column, resolve):
        self.column, self.resolve = column, resolve
        self.source = (
            dataset.select_columns([column]) if _pictures_are_local(dataset, column) else None
        )

    def mark(self, image, index, k, cell):
        from PIL import Image

        value = cell[k] if isinstance(cell, list) else cell
        if self.source is None or (isinstance(value, str) and "://" in value):
            return  # rereading needs the network, so keep decoded
        if not isinstance(image, Image.Image):
            return
        read = functools.partial(_read_cell, self.source, self.column, index)
        image.unsloth_stored = _StoredPicture(read, k, self.resolve)


def _pictures_are_local(dataset, column):
    """Arrow only: nothing is decoded or copied."""
    import pyarrow as pa
    import pyarrow.compute as pc

    try:
        if dataset.format["type"] is not None:
            return False  # a transform can do anything
        cells = dataset.data.column(column)
        while pa.types.is_list(cells.type) or pa.types.is_large_list(cells.type):
            cells = pc.list_flatten(cells)
        if pa.types.is_binary(cells.type) or pa.types.is_large_binary(cells.type):
            return True
        if pa.types.is_string(cells.type) or pa.types.is_large_string(cells.type):
            paths = cells
        else:
            paths = cells.filter(pc.is_null(pc.struct_field(cells, "bytes")))
            paths = pc.struct_field(paths, "path")
        paths = paths.drop_null()
        return len(paths) == 0 or "://" not in paths[0].as_py()
    except Exception:  # noqa: BLE001 - an unusual column keeps today's behaviour
        return False
