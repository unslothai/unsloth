# SPDX-License-Identifier: AGPL-3.0-only
"""Resolve Studio's in-tree model classes (families diffusers does not ship) for tiny.py. Each family group keeps its
resolver in its own module (intree_img.py, intree_video.py): ``resolve(cls_name)`` returns the class or None. The
Studio backend of the tree under test is already on sys.path (tiny.py --src)."""

from __future__ import annotations

import importlib

GROUPS = ("studio_regress.dmini.intree_img", "studio_regress.dmini.intree_video")


def resolve(cls_name: str):
    for name in GROUPS:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name == name:
                continue
            raise
        try:
            c = mod.resolve(cls_name)
        except (KeyError, LookupError, AttributeError):  # a group resolver that raises on a name it does not own
            c = None
        if c is not None:
            return c
    raise LookupError(f"no diffusers / transformers / in-tree class named {cls_name}")
