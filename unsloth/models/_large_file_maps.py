# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Retry the private file maps Linux refuses for size, with MAP_NORESERVE so they are not counted as memory."""

import errno
import functools
import mmap
import os
import sys

import torch

__all__ = ["patch_private_file_maps"]


def _map_uncounted(filename, nbytes):
    flags = mmap.MAP_PRIVATE | getattr(mmap, "MAP_NORESERVE", 0x4000)
    fd = os.open(filename, os.O_RDONLY)
    try:
        view = mmap.mmap(fd, nbytes, flags = flags, prot = mmap.PROT_READ | mmap.PROT_WRITE)
    finally:
        os.close(fd)
    return torch.frombuffer(view, dtype = torch.uint8).untyped_storage()


def _refused(error):
    return "unable to mmap" in str(error) and f"({errno.ENOMEM})" in str(error)


def patch_private_file_maps():
    if sys.platform != "linux":
        return False
    original = torch.UntypedStorage.from_file
    if getattr(original, "_unsloth_uncounted_map", False):
        return True

    @functools.wraps(original)
    def from_file(
        filename,
        shared = False,
        nbytes = 0,
    ):
        try:
            return original(filename, shared, nbytes)
        except RuntimeError as error:
            if shared or not _refused(error) or os.path.getsize(filename) < nbytes:
                raise
            try:
                return _map_uncounted(filename, nbytes)
            except Exception:
                raise error from None

    from_file._unsloth_uncounted_map = True
    torch.UntypedStorage.from_file = staticmethod(from_file)
    return True
