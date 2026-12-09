# SPDX-License-Identifier: AGPL-3.0-only
"""Video-family classes that are not top-level diffusers / transformers exports (tiny.py's in-tree resolver).
LTX-2 / LTX-2.5 ship their text connectors, vocoder and duration head as diffusers.pipelines.ltx2 classes (the
"ltx2" library in model_index.json)."""

from __future__ import annotations

import importlib

_MODULES = ("diffusers.pipelines.ltx2", "diffusers.pipelines.ltx2.connectors", "diffusers.pipelines.ltx2.vocoder",
            "diffusers.pipelines.ltx2.duration_head")


def resolve(cls_name: str):
    for name in _MODULES:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        c = getattr(mod, cls_name, None)
        if c is not None:
            return c
    return None
