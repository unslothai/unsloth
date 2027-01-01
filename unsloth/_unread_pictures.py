# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import warnings
from itertools import islice

__all__ = ["refuse_unread_pictures", "warn_unread_pictures"]

_COLUMNS = ("images", "image", "videos", "video")
_TEXTS = ("prompt", "chosen", "rejected", "completion")
_PARTS = ("image", "image_url", "video")
_SOUND_PARTS = ("audio", "input_audio", "audio_url")
_TEXT_COLLATORS = ("DataCollatorForLanguageModeling", "DataCollatorForSeq2Seq")


def _batches(dataset, column):
    batches = dataset.select_columns([column]).with_format("arrow").iter(batch_size = 100)
    if not hasattr(dataset, "__len__"):
        # A stream can be endless, and reading it downloads it: its first rows decide.
        batches = islice(batches, 1)
    for batch in batches:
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


def _any_named(batches, names):
    import pyarrow as pa
    import pyarrow.compute as pc

    for messages in batches:
        kinds = pc.struct_field(_flat(pc.struct_field(messages, "content")), "type")
        if pc.any(pc.is_in(kinds, value_set = pa.array(names, kinds.type))).as_py():
            return True
    return False


def _parts_hold_pictures(
    dataset,
    column,
    names = _PARTS,
):
    try:
        # The stored table first: reading through the indices of a shuffle copies every text.
        table = getattr(dataset, "data", None)
        if table is not None and not _any_named(map(_flat, table.column(column).chunks), names):
            return False
        return _any_named(_batches(dataset, column), names)
    except Exception:  # not a column of messages made of parts
        return False


def _named_in_messages(
    dataset,
    columns,
    texts = _TEXTS,
    names = _PARTS,
):
    for key in texts:
        if key in columns and _parts_hold_pictures(dataset, key, names):
            return key
    row = next(iter(dataset), None) or {}
    for key in texts:
        messages = row.get(key)
        for message in messages if isinstance(messages, (list, tuple)) else ():
            parts = message.get("content") if isinstance(message, dict) else None
            for part in parts if isinstance(parts, (list, tuple)) else ():
                if isinstance(part, dict) and part.get("type") in names:
                    return key
    return None


def _parts_of(datasets):
    for dataset in datasets:
        for part in dataset.values() if isinstance(dataset, dict) else (dataset,):
            if part is not None:
                yield part


def _is_vision_model(model):
    return getattr(getattr(model, "config", None), "vision_config", None) is not None


def _is_first_rank():
    import torch.distributed as dist
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def warn_unread_pictures(model, data_collator, train_dataset, *others):
    """For SFTTrainer: without a vision collator, chats that hold their own pictures train as text."""
    if not _is_vision_model(model) or not (
        data_collator is None or type(data_collator).__name__ in _TEXT_COLLATORS
    ):
        return
    # A stream is not read ahead.
    if not hasattr(train_dataset, "__len__") or not _is_first_rank():
        return
    # As TRL: without a collator, it takes its own vision one when the first training row has one of these.
    if data_collator is None and not {"image", "images"}.isdisjoint(
        next(iter(train_dataset), None) or ()
    ):
        return
    for part in _parts_of((train_dataset, *others)):
        if not hasattr(part, "__len__"):
            continue
        columns = getattr(part, "column_names", None) or ()
        texts = ("messages", "conversations", *_TEXTS)
        where = _named_in_messages(part, columns, texts, _PARTS + _SOUND_PARTS + ("input_image",))
        if where is not None:
            warnings.warn(
                f"Unsloth: the `{where}` column holds pictures, video or audio, but this trainer has no vision data collator, so the "
                "model trains on the text alone and never sees them. Pass `data_collator = "
                "UnslothVisionDataCollator(model, processor)` to train on them.",
                stacklevel = 3,
            )
            return


def refuse_unread_pictures(trainer, model, *datasets):
    if not _is_vision_model(model):
        return
    for part in _parts_of(datasets):
        columns = getattr(part, "column_names", None) or ()
        where = next((c for c in _COLUMNS if c in columns and _filled(part, c)), None)
        where = where or _named_in_messages(part, columns)
        if where is not None:
            raise ValueError(
                f"Unsloth: {trainer} reads text only, so the pictures in the `{where}` column would never reach "
                "the model. Train on pictures with DPOTrainer, or remove them to train on the text alone."
            )
