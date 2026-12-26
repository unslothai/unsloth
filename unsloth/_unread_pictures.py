# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# TRL's ORPO and CPO trainers (and KTO before TRL 1.7) read text only. Unsloth lets them take a vision model's processor,
# for text rows, so rows with pictures trained too: on the text alone, without a message.

__all__ = ["refuse_unread_pictures"]

_COLUMNS = ("images", "image", "videos", "video")
_TEXTS = ("prompt", "chosen", "rejected", "completion")


def _filled(dataset, column):
    """Whether any row of `column` holds something. HF datasets are read as Arrow: no picture is decoded."""
    try:
        import pyarrow.compute as pc
        for batch in dataset.select_columns([column]).with_format("arrow").iter(batch_size = 100):
            cells = batch[column]
            while str(cells.type).startswith(("list", "large_list")):
                cells = pc.list_flatten(cells)
            if cells.null_count < len(cells):
                return True
        return False
    except Exception:  # a streamed dataset, or one of another library: its first row
        row = next(iter(dataset), None) or {}
        cell = row.get(column)
        return (
            any(x is not None for x in cell)
            if isinstance(cell, (list, tuple))
            else cell is not None
        )


def _named_in_messages(dataset):
    row = next(iter(dataset), None) or {}
    for key in _TEXTS:
        messages = row.get(key)
        for message in messages if isinstance(messages, (list, tuple)) else ():
            parts = message.get("content") if isinstance(message, dict) else None
            for part in parts if isinstance(parts, (list, tuple)) else ():
                if isinstance(part, dict) and part.get("type") in ("image", "image_url", "video"):
                    return key
    return None


def refuse_unread_pictures(trainer, model, *datasets):
    """Raise if a vision model gets rows with pictures in a trainer that would not show them to it. Empty picture
    cells, and text models beside a picture column, train as before."""
    if getattr(getattr(model, "config", None), "vision_config", None) is None:
        return
    for dataset in datasets:
        for part in dataset.values() if isinstance(dataset, dict) else (dataset,):
            if part is None:
                continue
            columns = getattr(part, "column_names", None) or ()
            where = next((c for c in _COLUMNS if c in columns and _filled(part, c)), None)
            where = where or _named_in_messages(part)
            if where is not None:
                raise ValueError(
                    f"Unsloth: {trainer} reads text only, so the pictures in the `{where}` column would never reach "
                    "the model. Train on pictures with DPOTrainer, or remove them to train on the text alone."
                )
