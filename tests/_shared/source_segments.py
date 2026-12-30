# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Load under one name to share the memo."""

import ast
from functools import lru_cache
from types import SimpleNamespace

_STANDARD = ast.get_source_segment


@lru_cache(maxsize = 1024)
def _segment_at(source, lineno, col_offset, end_lineno, end_col_offset):
    location = SimpleNamespace(
        lineno = lineno,
        col_offset = col_offset,
        end_lineno = end_lineno,
        end_col_offset = end_col_offset,
    )
    return _STANDARD(source, location)


def cached_source_segment(source, node):
    if ast.get_source_segment is not _STANDARD:
        return ast.get_source_segment(source, node)
    span = (
        getattr(node, "lineno", None),
        getattr(node, "col_offset", None),
        getattr(node, "end_lineno", None),
        getattr(node, "end_col_offset", None),
    )
    if None in span:
        return _STANDARD(source, node)
    return _segment_at(source, *span)


@lru_cache(maxsize = 16)
def _spans(source):
    """Only the positions are kept: the tree of a long module takes 100 MB."""
    spans = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        spans.append((name, (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)))
    return spans


@lru_cache(maxsize = 1024)
def _code_at(source, span):
    return compile(_segment_at(source, *span), "<string>", "exec", dont_inherit = True)


def top_level_code(source, names):
    """[(name, code)] of the top-level functions (undecorated), classes and assignments with these names.

    Parsing models/_utils.py for every test took 1 s each."""
    return [(name, _code_at(source, span)) for name, span in _spans(source) if name in names]
