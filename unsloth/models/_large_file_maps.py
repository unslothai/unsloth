# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Weight files larger than RAM and swap together can be opened on Linux.

safetensors and `torch.load(mmap = True)` map a file private and writable (`UntypedStorage.from_file`). The kernel counts
such a map as memory and refuses one larger than RAM + swap ("unable to mmap ... Cannot allocate memory"), although no
page is written. The same map with MAP_NORESERVE is not counted. Only a refused map takes this path."""

import errno
import functools
import mmap
import os
import sys

import torch

__all__ = ["patch_private_file_maps"]


def _map_uncounted(filename, nbytes):
    """`filename` mapped private and writable, as torch does, but with no memory reserved for it."""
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
    """Retry a map Linux refused for its size without counting it as memory. Idempotent; True when installed."""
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
