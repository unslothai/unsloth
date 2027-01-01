# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pillow opens an EPS picture by running the PostScript program inside it through Ghostscript, whatever the
file is called. No process of Studio does that: such a picture is refused as unreadable."""

from __future__ import annotations

import importlib.machinery
import sys

_PLUGIN = "PIL.EpsImagePlugin"


def _refuse(*args, **kwargs):
    raise OSError("EPS pictures are not supported")


def _switch_off(module) -> None:
    module.gs_binary = False  # has_ghostscript() then answers False without looking for it
    module.Ghostscript = _refuse  # Pillow before 10.1 has no gs_binary


class _Finder:
    @staticmethod
    def find_spec(
        name,
        path = None,
        target = None,
    ):
        if name != _PLUGIN:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _switch_off(module)

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Does not import Pillow. Call again at will."""
    loaded = sys.modules.get(_PLUGIN)
    if loaded is not None:
        _switch_off(loaded)
    elif _Finder not in sys.meta_path:
        sys.meta_path.insert(0, _Finder)
