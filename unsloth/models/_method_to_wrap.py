# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The method a wrapper on a trainer class should call."""

import functools

__all__ = ["method_to_wrap"]


def method_to_wrap(cls, name):
    """`getattr(cls, name, None)`, but an inherited method is looked up again at every call: transformers.Trainer gets
    more wrappers after the trainers are built, and a kept function would skip them."""
    found = getattr(cls, name, None)
    if found is None or name in vars(cls):
        return found

    @functools.wraps(found)
    def inherited(self, *args, **kwargs):
        return getattr(super(cls, cls), name)(self, *args, **kwargs)

    return inherited
