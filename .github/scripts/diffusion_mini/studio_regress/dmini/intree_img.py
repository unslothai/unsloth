# SPDX-License-Identifier: AGPL-3.0-only
"""In-tree Studio image classes for tiny.py (MOSS-Image, MiniMax-H3-Image): resolve(cls_name) -> class or None.
The Studio backend of the tree under test is on sys.path when this runs."""

from __future__ import annotations


def resolve(cls_name: str):
    try:
        from core.inference import diffusion_moss_image as moss
        c = moss.in_tree_class(cls_name)
        if c is not None:
            return c
    except ImportError:
        pass
    try:
        from core.inference import diffusion_minimax_h3_image as h3
        c = h3.in_tree_class(cls_name)
        if c is not None:
            return c
    except ImportError:
        pass
    return None
