# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Load by path as one name to share the memo."""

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
