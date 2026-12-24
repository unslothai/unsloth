# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The fake multi-GB checkpoints in the diffusion and video suites must cost (almost) nothing on disk."""

from __future__ import annotations

import ast
import os
from pathlib import Path

from ._sparse_file import extend_sparse

_GIB = 1 << 30


def _allocated_bytes(path) -> int:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        kernel32.GetCompressedFileSizeW.argtypes = [
            wintypes.LPCWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.GetCompressedFileSizeW.restype = wintypes.DWORD
        high = wintypes.DWORD(0)
        low = kernel32.GetCompressedFileSizeW(str(path), ctypes.byref(high))
        return (high.value << 32) | low
    return os.stat(path).st_blocks * 512


def test_a_gigabyte_fake_file_allocates_almost_nothing(tmp_path):
    path = tmp_path / "fake.safetensors"
    with open(path, "wb") as fh:
        fh.write(b"header")
        extend_sparse(fh, _GIB)
    assert os.path.getsize(path) == _GIB
    with open(path, "rb") as fh:
        assert fh.read(6) == b"header"
    assert _allocated_bytes(path) < 64 << 20, _allocated_bytes(path)


def _growing_truncates(source: str) -> list[int]:
    """Lines with a ``truncate`` that may extend a file to 64 MiB or more. A size computed with ``-`` or ``//``
    cuts a file short."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "truncate"):
            continue
        if not node.args:
            continue
        size = node.args[-1]
        if isinstance(size, ast.BinOp) and isinstance(size.op, (ast.Sub, ast.FloorDiv)):
            continue
        names = any(isinstance(part, (ast.Name, ast.Call)) for part in ast.walk(size))
        if names or eval(ast.unparse(size), {"__builtins__": {}}) >= 64 << 20:
            lines.append(node.lineno)
    return lines


def test_no_test_extends_a_big_file_with_truncate():
    """On Windows it writes every byte: 14 cases with a 31 GB fake model each filled the runner's disk, and every
    test after them failed. ``extend_sparse`` costs nothing."""
    found = []
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        source = path.read_text(encoding = "utf-8")
        if path.name != "_sparse_file.py" and ".truncate(" in source:
            found += [f"{path.name}:{line}" for line in _growing_truncates(source)]
    assert found == [], "use extend_sparse from _sparse_file.py"


def test_the_check_tells_growing_from_cutting():
    grows = [
        "f.truncate(3 * GIB)",
        "f.truncate(mib << 20)",
        "os.truncate(p, size)",
        "f.truncate(66 * 10**9)",
    ]
    cuts = [
        "f.truncate()",
        "f.truncate(0)",
        "f.truncate(4096)",
        "f.truncate(size - 1)",
        "f.truncate(size // 2)",
    ]
    assert [bool(_growing_truncates(line)) for line in grows + cuts] == [True] * 4 + [False] * 5
