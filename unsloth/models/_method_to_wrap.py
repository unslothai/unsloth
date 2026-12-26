# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools

__all__ = ["method_to_wrap"]


def method_to_wrap(cls, name):
    """Looks an inherited method up at every call: transformers.Trainer gets wrapped later."""
    found = getattr(cls, name, None)
    if found is None or name in vars(cls):
        return found

    @functools.wraps(found)
    def inherited(self, *args, **kwargs):
        return getattr(super(cls, cls), name)(self, *args, **kwargs)

    return inherited
