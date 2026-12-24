# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""What a fake `unsloth.models._gdn_op` must provide for the GDN routing path in `_block_compile.py`.

Read from source (no import of the real kernels): every name the routing functions import from `._gdn_op`, with the
call shapes those functions use, so a fake that falls behind a new import or a new parameter fails by name instead
of turning routing off through `_prepare_gdn`'s catch-all."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

_MODELS = Path(__file__).resolve().parents[2] / "unsloth" / "models"
# The functions a routing test drives; the conv adapter and its self-check have their own tests.
ROUTING_FUNCTIONS = (
    "_prepare_gdn",
    "_route_gdn_instance",
    "_gdn_dense_pending",
    "_check_gdn_dense",
    "_check_gdn_dense_now",
)


def routing_imports() -> set[str]:
    tree = ast.parse((_MODELS / "_block_compile.py").read_text(encoding = "utf-8"))
    names = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in ROUTING_FUNCTIONS:
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 1
                    and node.module == "_gdn_op"
                ):
                    names.update(alias.name for alias in node.names)
    return names


def routing_calls() -> dict[str, list[tuple[int, tuple[str, ...]]]]:
    """For each imported name, every (positional count, keyword names) the routing functions call it with."""
    tree = ast.parse((_MODELS / "_block_compile.py").read_text(encoding = "utf-8"))
    imported = routing_imports()
    calls: dict[str, list[tuple[int, tuple[str, ...]]]] = {name: [] for name in imported}
    for fn in ast.walk(tree):
        if not (isinstance(fn, ast.FunctionDef) and fn.name in ROUTING_FUNCTIONS):
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in imported
            ):
                keywords = tuple(k.arg for k in node.keywords if k.arg)
                calls[node.func.id].append((len(node.args), keywords))
    return calls


def fake_surface_gaps(fake) -> list[str]:
    """Names the routing path imports that `fake` lacks, or calls it would not accept."""
    gaps = []
    for name, calls in sorted(routing_calls().items()):
        if not hasattr(fake, name):
            gaps.append(f"{name}: missing")
            continue
        signature = inspect.signature(getattr(fake, name))
        for positional, keywords in calls:
            try:
                signature.bind(*range(positional), **dict.fromkeys(keywords))
            except TypeError as error:
                gaps.append(f"{name}({positional} positional, keywords {list(keywords)}): {error}")
    return gaps
