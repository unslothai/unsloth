# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures that lie beside their rows, as in a Data Recipes run and its download: images/photo/one.png.

The rows keep these names, so no folder of this computer gets into the training text or an export."""

import errno
import os
import stat
from pathlib import Path

_FOLDER = "images"


class OwnPictures:
    def __init__(self, folder: Path, is_run: bool):
        from utils.account_context import current_account
        self.root, self.is_run, self.account = os.path.realpath(folder), is_run, current_account()
        self.inside = Path(self.root, _FOLDER)

    def open(self, name):
        """The opened picture, or None for a name that is opened as in any other dataset."""
        parts = name.replace("\\", "/").split("/") if isinstance(name, str) else []
        if parts[:1] != [_FOLDER]:
            return None
        target = os.path.realpath(os.path.join(self.root, os.sep.join(parts)))
        try:
            if ".." in parts or not Path(target).is_relative_to(self.inside):
                raise PermissionError(f"The picture '{name}' is outside the folder of its dataset.")
            return self._open_inside(target, name)
        except OSError:
            # Rows that no recipe wrote may name a picture in the folder Studio was started from.
            if not self.is_run and os.path.exists(name):
                return None
            raise

    def _open_inside(self, target: str, name: str):
        from utils.account_context import run_as
        from utils.security.dataset_media import require_readable_media

        run_as(self.account, require_readable_media, target)
        try:
            file = os.fdopen(_open_unlinked(self.root, target), "rb")
        except OSError as exc:
            # Without the full path: this text can reach the browser and the logs.
            raise type(exc)(exc.errno, os.strerror(exc.errno or 0), name) from None
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            file.close()
            raise PermissionError(
                f"The picture '{name}' is not a file in the folder of its dataset."
            )
        return file


def _open_unlinked(root: str, target: str) -> int:
    """No step may be a link: ``target`` is resolved, so one that is there now was put there since."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if os.open not in os.supports_dir_fd:
        opened = os.open(target, flags)
        if os.path.realpath(target) != target:  # Windows: an open file cannot be moved away
            os.close(opened)
            raise PermissionError(errno.EACCES, "", target)
        return opened
    folder = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        *folders, file = os.path.relpath(target, root).split(os.sep)
        for step in folders:
            inner = os.open(step, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd = folder)
            os.close(folder)
            folder = inner
        return os.open(file, flags | os.O_NOFOLLOW, dir_fd = folder)
    finally:
        os.close(folder)


def own_pictures(files):
    """The pictures beside ``files``, the data files of one dataset; None without an images folder there."""
    folders = {Path(file).absolute().parent for file in files or ()}
    if len(folders) != 1:
        return None
    folder = folders.pop()
    is_run = folder.name == "parquet-files"
    if is_run:
        folder = folder.parent
    return OwnPictures(folder, is_run) if (folder / _FOLDER).is_dir() else None
