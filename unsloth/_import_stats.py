# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fewer file system calls while `import unsloth` runs: each takes 0.1 to 0.2 ms on Colab and Kaggle. Stdlib only."""

import errno
import inspect
import os
import stat
import sys

from ._import_transformers_index import run_after_import

__all__ = ["install", "uninstall"]


_TORCH_UTILS = "torch._library.utils"


def _get_source(stacklevel):
    # torch asks inspect for the "file:line" of every operator it registers, and inspect resolves the path of every
    # imported module and reads the calling file for it. The frame already has the answer.
    frame = sys._getframe(stacklevel)
    file = frame.f_code.co_filename
    module = sys.modules.get(frame.f_globals.get("__name__"))
    if module is not None and getattr(module, "__file__", None) == file:
        # torch asks inspect.getmodule(frame) next: the entry inspect would make after its walk over sys.modules.
        inspect.modulesbyfile.setdefault(os.path.normcase(os.path.abspath(file)), module.__name__)
    return f"{file}:{frame.f_lineno}"


def _cheap_op_source(module):
    code = module.get_source.__code__
    known = {"inspect", "getframeinfo", "sys", "_getframe", "filename", "lineno"}
    if code.co_varnames[: code.co_argcount] == ("stacklevel",) and set(code.co_names) == known:
        _get_source.__doc__ = module.get_source.__doc__
        module.get_source = _get_source


def _importlib():
    return sys.modules.get("_frozen_importlib_external")


def _installed_folders():
    folders = {os.path.dirname(os.__file__)}
    folders.update(x for x in sys.path if os.path.basename(x) in ("site-packages", "dist-packages"))
    return tuple(folders)


def install(owner = None):
    """owner: the module being imported; Python's own function is back as soon as its import failed."""
    if _TORCH_UTILS in sys.modules:
        _cheap_op_source(sys.modules[_TORCH_UTILS])
    else:
        run_after_import(_TORCH_UTILS, _cheap_op_source)
    external = _importlib()
    original = getattr(external, "_path_stat", None)
    if original is None or hasattr(original, "_unsloth_original"):
        return None
    installed = _installed_folders()
    inside = tuple(x + os.sep for x in installed)
    name = getattr(owner, "__name__", None)
    compiled = {"__init__" + x for x in getattr(external, "EXTENSION_SUFFIXES", ())}
    folders, files, last = {}, {}, [(None, ())]

    def _path_stat(path):
        if owner is not None and sys.modules.get(name) is not owner:
            uninstall(_path_stat)
            return original(path)
        # A package is first asked for three compiled __init__ files, which hardly one has: one listing answers all.
        folder, _, file = path.rpartition(os.sep)
        if file in compiled and folder.startswith(inside):
            listed = last[
                0
            ]  # one pair, so another importing thread cannot swap the listing in between
            if listed[0] != folder:
                try:
                    listed = last[0] = folder, os.listdir(folder)
                except OSError:
                    return original(path)
            if file not in listed[1]:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        # Python asks for the folder and twice for the file of each module: "is it a file", then its time and size.
        found = files.pop(path, None) or folders.get(path)
        if found is None:
            found = original(path)
            if stat.S_ISREG(found.st_mode):
                files[path] = found
            # Installed packages only. After importlib.invalidate_caches() Python lists the folder again anyway.
            elif path in installed or path.startswith(inside):
                folders[path] = found
        return found

    _path_stat._unsloth_original = original
    external._path_stat = _path_stat
    return _path_stat


def uninstall(token):
    external = _importlib()
    if token is not None and getattr(external, "_path_stat", None) is token:
        external._path_stat = token._unsloth_original
