# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Lets several Hub downloads on Windows share ``refs/<branch>``.

huggingface_hub >= 1.18 moves a temp file over the ref. Windows refuses the move while anything has the ref open, and
refuses to open it during the move, so one of several files fetched side by side failed with "Access is denied". Here
the ref is written in place, as before 1.18: readers and writers then share it."""

import os
import random
import re
import sys
import time

_HUB_REF = re.compile(r"[\\/][a-z]+--[^\\/]+[\\/]refs[\\/]")
# Only a program that shares nothing (an antivirus scan) still gets in the way. About 1 s in all.
_WAITS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0)
_MARK = "_unsloth_hub_refs"


def _write_in_place(src, dst):
    with open(src, "rb") as handle:
        commit = handle.read()
    # Not emptied first: commits are equally long, so a reader sees the old one or the new one.
    target = os.open(dst, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0))
    try:
        os.write(target, commit)
        os.ftruncate(target, len(commit))
    finally:
        os.close(target)


def _wrap(replace):
    def replace_or_write_ref(src, dst, **kwargs):
        if not _HUB_REF.search(os.fsdecode(dst)):
            return replace(src, dst, **kwargs)
        try:
            for wait in _WAITS:
                try:
                    return _write_in_place(src, dst)
                except PermissionError:
                    if not wait:
                        raise
                    time.sleep(wait * random.uniform(0.5, 1.0))
        finally:
            try:
                os.unlink(src)
            except OSError:
                pass

    setattr(replace_or_write_ref, _MARK, True)
    return replace_or_write_ref


def install():
    """Windows only, idempotent. Patches ``os.replace``, so neither import order nor the library's names matter."""
    if sys.platform == "win32" and not getattr(os.replace, _MARK, False):
        os.replace = _wrap(os.replace)
