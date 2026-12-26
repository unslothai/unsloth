# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import copy
import errno
import functools
import logging
import os

logger = logging.getLogger(__name__)

_DISK_FULL = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
# Windows: winerror 112 (errno 28) or 39 (errno 22).
_DISK_FULL_WINERRORS = {112, 39}
_READ_ONLY = {errno.EACCES, errno.EPERM, errno.EROFS}


def is_disk_full(error) -> bool:
    # The datasets builder's room check raises without an errno.
    return isinstance(error, OSError) and (
        error.errno in _DISK_FULL
        or getattr(error, "winerror", None) in _DISK_FULL_WINERRORS
        or "Not enough disk space" in str(error)
    )


def is_read_only(error) -> bool:
    return isinstance(error, OSError) and error.errno in _READ_ONLY


def _in_memory(dataset):
    from datasets.table import InMemoryTable

    dataset = copy.copy(dataset)
    dataset._data = InMemoryTable(dataset._data.table)
    if dataset._indices is not None:
        dataset._indices = InMemoryTable(dataset._indices.table)
    return dataset


def _cache_refused(dataset, error: OSError) -> bool:
    if not dataset.cache_files:
        return False
    if is_disk_full(error):
        return True
    # Memory does not help a map function's own unreadable file.
    folder = os.path.dirname(dataset.cache_files[0]["filename"])
    return is_read_only(error) and os.path.dirname(str(error.filename)) == folder


def fits_in_memory(size: int) -> bool:
    from utils.host_memory import usable_host_ram_mib
    usable = usable_host_ram_mib()
    return usable is None or 4 * size < usable * 1024**2


def _rows_fit(dataset) -> bool:
    # Media rows may be file names, so decoded size is unknown.
    if any(kind in repr(dataset.features) for kind in ("Audio(", "Image(", "Video(")):
        return False
    return fits_in_memory(dataset.data.nbytes)


def _with_fallback(method):
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except OSError as error:
            if not _cache_refused(self, error) or not _rows_fit(self):
                raise
            logger.warning("Could not save prepared rows (%s); keeping them in memory", error)
            return method(_in_memory(self), *args, **kwargs)

    run._studio_memory_fallback = True
    return run


def install() -> None:
    from datasets import Dataset
    for name in ("map", "shuffle", "sort", "train_test_split"):
        method = getattr(Dataset, name)
        if not hasattr(method, "_studio_memory_fallback"):
            setattr(Dataset, name, _with_fallback(method))
