#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse a test that imports a name which another test file does not have (any more)."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import warnings
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST = re.compile(r"(?:.+/)?tests/.+\.py")
IMPORT = re.compile(r"^[ \t]*from[ \t]+([.\w]+)[ \t]+import[ \t]*(?:\([^)]*\)|[^\n(]+)", re.M)
ROOTS = ("", "studio/backend/", "tests/", "tests/_shared/", "tests/studio/")


def _parse(source: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(source)


def _module_level(body):
    """Every statement that runs on import, also below if / try / with / for."""
    for node in body:
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            yield from _module_level(getattr(node, field, []))


def names_of(source: str) -> set[str] | None:
    """The names a module has, or None where they cannot be read from its source."""
    names: set[str] = {"__file__", "__name__", "__doc__"}
    for node in _module_level(_parse(source).body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return None
                names.add(alias.asname or alias.name.split(".")[0])
        else:
            for part in ast.walk(node):
                if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
                    names.add(part.id)
                # globals().update(...) and exec(...) add names that are not written down.
                elif isinstance(part, ast.Call) and isinstance(part.func, ast.Name):
                    if part.func.id in ("globals", "locals", "vars", "exec", "setattr"):
                        return None
                elif isinstance(part, (ast.MatchAs, ast.MatchStar)) and part.name:
                    names.add(part.name)
    for listed in re.findall(r"^\s+global ([\w, \t]+)", source, re.M):
        names.update(re.findall(r"\w+", listed))
    return names


def _file_of(node: ast.ImportFrom, path: str, tests: dict[str, str]) -> str | None:
    folder = PurePosixPath(path).parent
    name = (node.module or "").replace(".", "/") + ".py"
    if node.level:
        for _ in range(node.level - 1):
            folder = folder.parent
        places = [str(folder / name)]
    else:
        places = [str(folder / name), *(root + name for root in ROOTS)]
    return next((place for place in places if place in tests), None)


def _imports(source: str, stems: set[str]) -> list[ast.ImportFrom]:
    """The imports a line-wise look finds, with the text in strings: much faster than parsing it all."""
    found = []
    for match in IMPORT.finditer(source):
        if match[1].rsplit(".", 1)[-1] in stems:
            found += _parse(match[0].strip().rstrip("\\;")).body[:1]
    return found


def findings(tests: dict[str, str]) -> list[str]:
    stems = {PurePosixPath(path).stem for path in tests}
    known: dict[str, set[str] | None] = {}

    def missing(path: str, nodes) -> list[str]:
        out = []
        for node in nodes:
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            file = _file_of(node, path, tests)
            if file is None or file == path:
                continue
            if file not in known:
                known[file] = names_of(tests[file])
            if known[file] is None:
                continue
            for alias in node.names:
                if alias.name != "*" and alias.name not in known[file]:
                    out.append(f"{path}:{node.lineno}: imports {alias.name}, which {file} lacks")
        return out

    out = []
    for path, source in sorted(tests.items()):
        try:
            suspect = missing(path, _imports(source, stems))
        except SyntaxError:  # Half a statement, or a sentence in a string.
            suspect = True
        if suspect:
            out += missing(path, ast.walk(_parse(source)))
    return out


def self_test() -> int:
    def found(
        user,
        helper = "def here(): pass",
        name = "a/tests/test_helper.py",
    ):
        return len(findings({name: helper, "a/tests/test_user.py": user}))

    take = "from test_helper import here"
    cases = [
        ("a name that exists", found(take), 0),
        ("a name that is gone", found("from test_helper import gone"), 1),
        ("one of two", found("from test_helper import (\n    here,\n    gone,\n)"), 1),
        ("a relative import", found("from .test_helper import gone"), 1),
        ("a full path", found("from a.tests.test_helper import gone"), 1),
        ("inside a function", found("def f():\n    from test_helper import gone"), 1),
        ("over two lines", found("from test_helper import here, \\\n    gone"), 1),
        ("a script in a string", found('S = """\nfrom test_helper import gone\n"""'), 0),
        ("a comment in the list", found("from test_helper import (  # (a)\n    gone,\n)"), 1),
        ("a renamed import", found("from test_helper import gone as here"), 1),
        ("a variable", found(take, "here = 1"), 0),
        ("one of a tuple", found(take, "there, here = 1, 2"), 0),
        ("below a condition", found(take, "if x:\n    pass\nelse:\n    here = 1"), 0),
        ("below an except", found(take, "try:\n    pass\nexcept E:\n    here = 1"), 0),
        ("an import of the helper", found(take, "from os import path as here"), 0),
        ("only inside a function", found(take, "def f():\n    here = 1"), 1),
        ("a global of a function", found(take, "def f():\n    global a, here\n    here = 1"), 0),
        ("a match capture", found(take, "match x:\n    case [here]:\n        pass"), 0),
        ("a star import in the helper", found(take, "from os import *"), 0),
        ("names made at run time", found(take, "globals().update(x)"), 0),
        ("names made through vars", found(take, "vars()['here'] = 1"), 0),
        ("a module of another folder", found(take, "", "b/tests/test_helper.py"), 0),
        ("a library", found("from json import gone"), 0),
    ]
    bad = [f"{name}: {got} findings, not {want}" for name, got, want in cases if got != want]
    print("\n".join(bad) if bad else f"self-test passed: {len(cases)} cases")
    return int(bool(bad))


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    ap.add_argument("--self-test", action = "store_true")
    if ap.parse_args().self_test:
        return self_test()
    listed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z"], check = True, capture_output = True
    ).stdout.decode()
    tests = {
        path: (REPO_ROOT / path).read_text(encoding = "utf-8")
        for path in listed.split("\0")
        if TEST.fullmatch(path) and (REPO_ROOT / path).is_file()
    }
    found = findings(tests)
    for line in found:
        print(line)
    if not found:
        print(f"every name that {len(tests)} test files import from each other exists")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
