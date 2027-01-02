# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The part of a model class that sizes a load, read from its source: importing diffusers for a plan takes seconds."""

from __future__ import annotations

import ast
import functools
import importlib.util
import re
from pathlib import Path
from typing import Any, Iterator

_KEEP = "_keep_in_fp32_modules"
_EMPTY_BASES = re.compile(r"\w*Mixin|PreTrainedModel|Module")


def _sources(library: str, class_name: str) -> Iterator[Path]:
    spec = importlib.util.find_spec(library)
    for root in (spec and spec.submodule_search_locations) or ():
        models = Path(root) / "models"
        if library == "diffusers":
            yield from sorted(models.rglob("*.py"))
            continue
        # transformers names a class after its folder: qwen2_5_vl holds Qwen2_5_VLTextModel.
        plain = class_name.replace("_", "").lower()
        folders = [d for d in models.iterdir() if plain.startswith(d.name.replace("_", ""))]
        for folder in sorted(folders, key = lambda d: -len(d.name)):
            yield from sorted(folder.glob("modeling_*.py"))


def _kept(classes: dict[str, ast.ClassDef], name: str) -> Any:
    if name not in classes:
        if _EMPTY_BASES.fullmatch(name):
            return None
        raise LookupError(name)
    for node in classes[name].body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if any(isinstance(t, ast.Name) and t.id == _KEEP for t in targets) and node.value:
            return ast.literal_eval(node.value)
    for base in classes[name].bases:
        kept = _kept(classes, base.id if isinstance(base, ast.Name) else getattr(base, "attr", ""))
        if kept is not None:
            return kept
    return None


@functools.lru_cache(maxsize = 64)
def class_from_source(library: str, class_name: str) -> Any:
    """Stands in for the class where only its fp32 list is asked. Raises where the source does not tell."""
    import torch

    for path in _sources(library, class_name):
        text = path.read_text(encoding = "utf-8")
        if f"\nclass {class_name}" not in text:
            continue
        classes = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.ClassDef)}
        if class_name in classes:
            return type(class_name, (torch.nn.Module,), {_KEEP: _kept(classes, class_name)})
    raise LookupError(class_name)
