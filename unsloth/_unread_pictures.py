# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

__all__ = ["refuse_unread_pictures"]

_COLUMNS = ("images", "image", "videos", "video")
_TEXTS = ("prompt", "chosen", "rejected", "completion")
_PARTS = ("image", "image_url", "video")


def _batches(dataset, column):
    for batch in dataset.select_columns([column]).with_format("arrow").iter(batch_size = 100):
        yield _flat(batch[column])


def _flat(cells):
    import pyarrow.compute as pc
    while str(cells.type).startswith(("list", "large_list")):
        cells = pc.list_flatten(cells)
    return cells


def _filled(dataset, column):
    try:
        return any(cells.null_count < len(cells) for cells in _batches(dataset, column))
    except Exception:
        row = next(iter(dataset), None) or {}
        cell = row.get(column)
        return (
            any(x is not None for x in cell)
            if isinstance(cell, (list, tuple))
            else cell is not None
        )


def _parts_hold_pictures(dataset, column):
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        for messages in _batches(dataset, column):
            kinds = pc.struct_field(_flat(pc.struct_field(messages, "content")), "type")
            if pc.any(pc.is_in(kinds, value_set = pa.array(_PARTS, kinds.type))).as_py():
                return True
    except Exception:  # not a column of messages made of parts
        pass
    return False


def _named_in_messages(dataset, columns):
    for key in _TEXTS:
        if key in columns and _parts_hold_pictures(dataset, key):
            return key
    row = next(iter(dataset), None) or {}
    for key in _TEXTS:
        messages = row.get(key)
        for message in messages if isinstance(messages, (list, tuple)) else ():
            parts = message.get("content") if isinstance(message, dict) else None
            for part in parts if isinstance(parts, (list, tuple)) else ():
                if isinstance(part, dict) and part.get("type") in _PARTS:
                    return key
    return None


def refuse_unread_pictures(trainer, model, *datasets):
    if getattr(getattr(model, "config", None), "vision_config", None) is None:
        return
    for dataset in datasets:
        for part in dataset.values() if isinstance(dataset, dict) else (dataset,):
            if part is None:
                continue
            columns = getattr(part, "column_names", None) or ()
            where = next((c for c in _COLUMNS if c in columns and _filled(part, c)), None)
            where = where or _named_in_messages(part, columns)
            if where is not None:
                raise ValueError(
                    f"Unsloth: {trainer} reads text only, so the pictures in the `{where}` column would never reach "
                    "the model. Train on pictures with DPOTrainer, or remove them to train on the text alone."
                )
