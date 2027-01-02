# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from collections.abc import Mapping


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
    __slots__ = ()

    def __call__(self, rows, *args, **kwargs):
        batch = self._own(rows, *args, **kwargs)
        if "input_ids" in batch and batch.get("labels") is None:
            if any(isinstance(row, Mapping) and row.get("labels") is not None for row in rows):
                raise ValueError(
                    f"Unsloth: the rows have labels, but your {type(self._own).__name__} returns a "
                    "batch without them. Return `labels` too, or masked tokens would be trained."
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


def labels_if_missing(collator):
    return collator if type(collator) is _Labelled else _Labelled(collator)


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
    """Rows without `labels` whose prompts are masked only when TRL prepares them. TRL's own collator keeps those
    masks. Transformers' `DataCollatorForLanguageModeling` trains every token, the prompt too."""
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
    completion_only = getattr(args, "completion_only_loss", None)
    if completion_only is None:  # as in TRL, the training rows decide for the evaluation too
        completion_only = "prompt" in train and "completion" in train
    skips = bool((getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"))

    def masked(columns):
        if "labels" in columns:
            return True
        if "input_ids" in columns:
            return "assistant_masks" in columns or completion_only and "completion_mask" in columns
        pairs = "prompt" in columns and "completion" in columns
        return not skips and (
            completion_only and pairs or getattr(args, "assistant_only_loss", False)
        )

    return any(masked(names) for names in (train, *evals))
