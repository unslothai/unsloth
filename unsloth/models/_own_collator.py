# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from collections.abc import Mapping
from functools import partial
from inspect import signature


def is_own_collator(collator, base):
    if type(collator) is base or not isinstance(collator, base):
        return False
    return any(
        getattr(type(collator), name, None) is not getattr(base, name, None)
        for name in ("__call__", "torch_call")
    )


class _StandIn:
    """Acts as the user's object instead of copying it, so state, later edits and `__slots__` are shared."""

    __slots__ = ("_own",)

    def __init__(self, own):
        object.__setattr__(self, "_own", own)

    __class__ = property(lambda self: type(self._own))

    def __getattr__(self, name):
        return getattr(self._own, name)

    def __setattr__(self, name, value):
        setattr(self._own, name, value)

    def __call__(self, *args, **kwargs):
        return self._own(*args, **kwargs)

    def __repr__(self):
        return repr(self._own)

    def __reduce_ex__(self, protocol):
        return type(self), (self._own,)


class _Labelled(_StandIn):
    __slots__ = ("_completion_only", "_lost_mask")

    def __init__(
        self,
        own,
        completion_only = False,
        lost_mask = None,
    ):
        super().__init__(own)
        object.__setattr__(self, "_completion_only", completion_only)
        object.__setattr__(self, "_lost_mask", lost_mask)

    def __reduce_ex__(self, protocol):
        return type(self), (self._own, self._completion_only, self._lost_mask)

    def _labels_from_masks(self, rows):
        names = _mask_names(self._completion_only)
        made = []
        for row in rows:
            masks = [row[name] for name in names if row.get(name) is not None]
            if masks and row.get("labels") is None:
                labels, *masks = [
                    x.tolist() if hasattr(x, "tolist") else x for x in (row["input_ids"], *masks)
                ]
                for mask in masks:
                    labels = [token if bit else -100 for token, bit in zip(labels, mask)]
                row = {**row, "labels": labels}
            made.append(row)
        return made

    def __call__(self, rows, *args, **kwargs):
        if isinstance(rows, (list, tuple)) and all(
            isinstance(row, Mapping) and "input_ids" in row for row in rows
        ):
            rows = self._labels_from_masks(rows)
        batch = self._own(rows, *args, **kwargs)
        if "input_ids" in batch and batch.get("labels") is None:
            if any(isinstance(row, Mapping) and row.get("labels") is not None for row in rows):
                raise ValueError(
                    f"Unsloth: the rows have labels, but your {type(self._own).__name__} returns a "
                    "batch without them. Return `labels` too, or masked tokens would be trained."
                )
            if self._lost_mask:
                raise ValueError(
                    f"Unsloth: your rows have `{self._lost_mask}` but no `labels`, and with "
                    "`skip_prepare_dataset=True` TRL removes that mask, so the prompts would be trained. Add a "
                    "`labels` column (-100 for tokens not to train), or drop `skip_prepare_dataset`."
                )
            labels = batch["input_ids"].clone()
            pad = getattr(getattr(self, "tokenizer", None), "pad_token_id", None)
            if pad is not None:
                labels[labels == pad] = -100
            batch["labels"] = labels
        return batch


class _PaddingProcessor(_StandIn):
    __slots__ = ()

    def __getattr__(self, name):
        own = self._own
        return getattr(own if hasattr(own, name) else own.tokenizer, name)


def labels_if_missing(
    collator,
    args = None,
    train_columns = (),
):
    if type(collator) is _Labelled:
        return collator
    completion_only = bool(_completion_only(args, train_columns))
    return _Labelled(collator, completion_only, _lost_mask(args, train_columns, completion_only))


def _mask_names(completion_only):
    return ("completion_mask", "assistant_masks") if completion_only else ("assistant_masks",)


def _skips_preparation(args):
    return bool((getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"))


def _lost_mask(args, train_columns, completion_only):
    """Newer TRL reads masks only while it prepares rows, then removes them as unused columns."""
    if not _skips_preparation(args) or not getattr(args, "remove_unused_columns", True):
        return None
    from trl import SFTTrainer

    if not hasattr(SFTTrainer, "_reject_skip_prepare_without_labels"):
        return None
    return next((name for name in _mask_names(completion_only) if name in train_columns), None)


def _completion_only(args, train_columns):
    """As in TRL, the training rows decide for the evaluation too."""
    wanted = getattr(args, "completion_only_loss", None)
    return "prompt" in train_columns and "completion" in train_columns if wanted is None else wanted


def padding_settings(collator, args, train_dataset):
    """What `drop_padding` has to know, so that the shorter rows still fit this collator."""
    from unsloth_zoo.padded_rows import drop_padding

    from ._utils import _unsloth_dataset_column_names

    if "collator" not in signature(drop_padding).parameters:
        return {}
    return {
        "collator": collator,
        "completion_only": bool(
            _completion_only(args, _unsloth_dataset_column_names(train_dataset))
        ),
        "keeps_columns": getattr(args, "remove_unused_columns", True) is False,
    }


def _label_masked(batch, masks):
    columns = [
        [row.tolist() if hasattr(row, "tolist") else row for row in batch[name]]
        for name in ("input_ids", *masks)
    ]
    return {
        "labels": [
            [token if all(bits) else -100 for token, *bits in zip(*row)] for row in zip(*columns)
        ]
    }


def label_masked_evals(collator, args, train_dataset, eval_dataset):
    """Masks of tokenized evaluation rows that TRL would drop, or leave to a collator that cannot pad them, become labels."""
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTTrainer

    from ._utils import _unsloth_dataset_column_names

    train_columns = _unsloth_dataset_column_names(train_dataset)
    prepared = "labels" not in train_columns or hasattr(
        SFTTrainer, "_reject_skip_prepare_without_labels"
    )
    if (
        eval_dataset is None
        or (prepared and not _skips_preparation(args))
        # A user's own collator may not pad labels, unless it gets them in training too.
        or not (
            _is_stock(collator)
            or ("labels" in train_columns and isinstance(collator, DataCollatorForSeq2Seq))
        )
    ):
        return eval_dataset
    names = _mask_names(_completion_only(args, train_columns))

    def labelled(rows):
        columns = _unsloth_dataset_column_names(rows)
        masks = [name for name in names if name in columns]
        if not hasattr(rows, "map") or getattr(rows, "_format_type", None) == "custom":
            return rows
        if not masks or "labels" in columns or "input_ids" not in columns:
            return rows
        return rows.map(
            _label_masked,
            batched = True,
            fn_kwargs = {"masks": masks},
            remove_columns = masks if _is_stock(collator) else None,
        )

    if isinstance(eval_dataset, dict):
        made = {name: labelled(rows) for name, rows in eval_dataset.items()}
        return made if any(made[name] is not eval_dataset[name] for name in made) else eval_dataset
    return labelled(eval_dataset)


def let_processor_pad(collator):
    held = getattr(collator, "tokenizer", None)
    if not hasattr(held, "pad") and hasattr(held, "tokenizer"):
        collator.tokenizer = _PaddingProcessor(held)


def loss_is_masked_later(
    collator,
    args,
    train_dataset,
    eval_dataset = None,
):
    """Defer to TRL when prompts are masked: transformers' LM collator would train them."""
    from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq

    from ._utils import _unsloth_dataset_column_names

    if not isinstance(collator, DataCollatorForSeq2Seq) and not (
        isinstance(collator, DataCollatorForLanguageModeling) and not collator.mlm
    ):
        return False
    train = _unsloth_dataset_column_names(train_dataset)
    evals = eval_dataset.values() if isinstance(eval_dataset, dict) else [eval_dataset]
    evals = [_unsloth_dataset_column_names(rows) for rows in evals if rows is not None]
    if "labels" in train or any({"image", "images"} & set(names) for names in (train, *evals)):
        return False
    completion_only = _completion_only(args, train)
    skips = _skips_preparation(args)

    def masked(columns):
        if "labels" in columns:
            return True
        if "input_ids" in columns:
            return any(name in columns for name in _mask_names(completion_only))
        pairs = "prompt" in columns and "completion" in columns
        return not skips and (
            completion_only and pairs or getattr(args, "assistant_only_loss", False)
        )

    return any(masked(names) for names in (train, *evals))


def _is_stock(collator):
    from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq
    if isinstance(collator, DataCollatorForSeq2Seq):
        return not is_own_collator(collator, DataCollatorForSeq2Seq)
    return (
        isinstance(collator, DataCollatorForLanguageModeling)
        and not is_own_collator(collator, DataCollatorForLanguageModeling)
        and not collator.mlm
    )


def plain_rows_collator(collator, args, tokenizer):
    """For datasets without labels or masks: what a run with only such datasets would use."""
    from transformers import DataCollatorForLanguageModeling

    if not _is_stock(collator):
        return None
    if not hasattr(tokenizer, "pad") and hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    elif isinstance(collator, DataCollatorForLanguageModeling):
        return collator
    return DataCollatorForLanguageModeling(
        tokenizer, mlm = False, pad_to_multiple_of = getattr(args, "pad_to_multiple_of", None)
    )


def _plain_rows_apart(collator, torch_call, plain, rows):
    read = {"labels"}
    if hasattr(collator, "completion_only_loss"):  # newer TRL collators read no masks
        read.update(_mask_names(collator.completion_only_loss))
    if not read.isdisjoint(rows[0]):
        return torch_call(rows)
    if collator.padding_free or "seq_lengths" in rows[0]:
        batch = torch_call(rows)
        padding = batch["input_ids"] == plain.tokenizer.pad_token_id
        batch["labels"] = batch["labels"].masked_fill(padding, -100)
        return batch
    unread = _mask_names(True)
    return plain([{k: v for k, v in row.items() if k not in unread} for row in rows])


def keep_plain_rows_collator(trainer, plain):
    """One dataset with labels or masks decides the trainer's collator. For rows without them, TRL's trains
    padding that is already in `input_ids`, and Seq2Seq makes no labels."""
    from transformers import DataCollatorForSeq2Seq

    from ._utils import _unsloth_dataset_column_names

    used = trainer.data_collator
    if hasattr(used, "pad_token_id") and hasattr(used, "torch_call"):
        used.torch_call = partial(_plain_rows_apart, used, used.torch_call, plain)
    elif isinstance(used, DataCollatorForSeq2Seq):
        evals = trainer.eval_dataset
        evals = evals.values() if isinstance(evals, dict) else [evals]
        columns = [set(_unsloth_dataset_column_names(rows)) for rows in evals if rows is not None]
        if any("input_ids" in x and not x & {"labels", "image", "images"} for x in columns):
            completion_only = bool(getattr(trainer.args, "completion_only_loss", None))
            trainer.data_collator = _Labelled(used, completion_only)
