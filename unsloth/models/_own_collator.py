# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Collators that a user derives from the Transformers ones: their batches must reach the trainer."""

import copy
import functools


def is_own_collator(collator, base):
    """A subclass of `base` with its own batch function, which may make or mask the labels."""
    if type(collator) is base or not isinstance(collator, base):
        return False
    return any(
        getattr(type(collator), name, None) is not getattr(base, name, None)
        for name in ("__call__", "torch_call")
    )


@functools.lru_cache(maxsize = None)
def _labelled(cls):
    class Labelled(cls):
        def __call__(self, *args, **kwargs):
            batch = super().__call__(*args, **kwargs)
            if "input_ids" in batch and batch.get("labels") is None:
                labels = batch["input_ids"].clone()
                pad = getattr(getattr(self, "tokenizer", None), "pad_token_id", None)
                if pad is not None:
                    labels[labels == pad] = -100
                batch["labels"] = labels
            return batch

        def __reduce__(self):
            return _restore, (cls, self.__dict__)

    Labelled.__name__, Labelled.__qualname__ = cls.__name__, cls.__qualname__
    return Labelled


def _restore(cls, attributes):
    collator = object.__new__(_labelled(cls))
    collator.__dict__.update(attributes)
    return collator


def labels_if_missing(collator):
    """The user's collator; a batch it leaves without labels trains on all tokens, as with the stock ones."""
    return _restore(type(collator), collator.__dict__)


def padding_with(collator, tokenizer):
    """A processor cannot pad, so the collator gets the tokenizer inside it."""
    if hasattr(getattr(collator, "tokenizer", tokenizer), "pad"):
        return collator
    collator = copy.copy(collator)
    collator.tokenizer = tokenizer
    return collator
