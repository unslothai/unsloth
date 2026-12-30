# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Python 3.11 to 3.14 keeps call frames in blocks of 16 KB. A call that starts at the end of a block maps a new block and
frees it on return, each time: 3 to 8 microseconds, a hundred times its normal cost. Training makes thousands of calls
at the same depth, so one frame more or less, such as a callback or a notebook cell, could make each step 5 to 20% slower.
A loop that runs inside `in_one_block` has room for all its frames in one block."""

import functools
import os
import sys

__all__ = ["in_one_block", "install_frame_block"]

# Slots of 8 bytes: Python opens a block of 512 KB and leaves about half of it for the calls inside.
_SLOTS = 33000


def _python_frees_each_block(version = None):
    # Python 3.13.13 and 3.14.4 keep one spare block.
    version = tuple(version or sys.version_info)[:3]
    return (3, 11) <= version < (3, 13, 13) or (3, 14) <= version < (3, 14, 4)


def _wanted():
    return (
        sys.implementation.name == "cpython"
        and _python_frees_each_block()
        and os.environ.get("UNSLOTH_FRAME_BLOCK", "1") != "0"
    )


def in_one_block(function):
    if getattr(function, "_unsloth_one_block", False) or not _wanted():
        return function

    @functools.wraps(function)
    def run(*args, **kwargs):
        return function(*args, **kwargs)

    run.__code__ = run.__code__.replace(co_stacksize = _SLOTS)
    run._unsloth_one_block = True
    return run


def install_frame_block(trainer_class = None):
    if trainer_class is None:
        from transformers import Trainer as trainer_class
    for name in ("train", "evaluate", "predict"):
        method = trainer_class.__dict__.get(name)
        if method is not None:
            setattr(trainer_class, name, in_one_block(method))
    return trainer_class
