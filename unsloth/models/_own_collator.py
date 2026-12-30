# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Collators that a user derives from the Transformers ones: their batches must reach the trainer."""

from collections.abc import Mapping


def is_own_collator(collator, base):
    """A subclass of `base` with its own batch function, which may make or mask the labels."""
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
    """The user's collator; a batch it leaves without labels trains on all tokens, as with the stock ones."""
    return collator if type(collator) is _Labelled else _Labelled(collator)


def let_processor_pad(collator):
    """A processor cannot pad, so what it lacks comes from the tokenizer inside it."""
    held = getattr(collator, "tokenizer", None)
    if not hasattr(held, "pad") and hasattr(held, "tokenizer"):
        collator.tokenizer = _PaddingProcessor(held)
