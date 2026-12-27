#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Warn about files with more comment text than their area allows. Never fails.

python scripts/comment_share.py --changed-since REV   files a change puts (further) over
python scripts/comment_share.py --all                 every committed file over its limit
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

# Percent of the characters of a file.
LIMITS = {"tests": 5, "frontend": 5, "studio": 10, "ci": 10, "training": 15, "kernel": 15}
C_LIKE = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".css", ".rs", ".cu", ".cuh", ".c", ".h")
C_LIKE += (".cc", ".cpp", ".hpp")
HASH = (".yml", ".yaml", ".sh", ".ps1", ".toml")
SKIP = re.compile(
    r"(^|/)(_?vendor(ed)?|node_modules|dist|fixtures|mutants|third_party|stubs|assets)/|\.min\.|"
    r"^studio/frontend/public/|snapshot\.(py|ts)$|^\.github/scripts/diffusion_mini/|"
    r"^unsloth_zoo_downloads/"
)
GENERATED = re.compile(r"@generated|DO NOT EDIT|auto-?generated (by|file|from)", re.I)
LICENCE = re.compile(
    r"SPDX-License|Copyright|Licensed under|General Public License|Unsloth Zoo - Utilities", re.I
)
# The comment block that opens a file, when it is the long form of a licence.
HEADER = re.compile(r"\A(#![^\n]*\n)?(\s*(#|//)[^\n]*\n)+|\A\s*/\*.*?\*/", re.S)
LONG_LICENCE = re.compile(
    r"Permission is hereby granted|Licensed under|Redistribution and use|General Public License"
)
TESTS = re.compile(
    r"(^|/)(tests?|__tests__|e2e|testing|mlx_simulation)/|(^|/)(test_[^/]*|conftest)\.py$|"
    r"\.(test|spec)\.\w+$|_test\.(py|rs)$"
)
KERNEL_PATH = re.compile(
    r"(^|/)(kernels|fused_losses|flex_attention|gguf_kernels|optimizers|bnb_shim)/|"
    r"\.(cu|cuh|cpp|cc|c|h|hpp)$"
)
KERNEL = re.compile(r"^\s*(import|from) triton|@triton\.jit|\btl\.\w+\(", re.M)
# A quoted string, a regex literal behind an operator, or a comment.
C_TOKEN = re.compile(
    r'"(?:\\.|[^"\\\n])*"|`(?:\\.|[^`\\])*`|(?P<line>(?<!:)//[^\n]*)|(?P<block>/\*.*?\*/)|'
    r"(?<=[(,=:\[!&|?{};])\s*/(?![*/])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n])+/|"
    r"'(?:\\.|[^'\\\n])*'",
    re.S,
)
RUST_CHAR = re.compile(r"'(?:\\[^\n]{1,8}?|[^'\\\n])'")
# An embedded script is a string of the file around it.
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?^[ \t]*\2[ \t]*$", re.M | re.S)
HERE_STRING = re.compile(r"(?<=[=(,\s])@(['\"])[ \t]*\n.*?^\1@|<#.*?#>", re.M | re.S)
SHELL_TOKEN = re.compile(
    r"(?P<comment>(?:^|(?<=[\s;]))#(?!!)[^\n]*)|\\.|'[^']*'|\"(?:\\.|[^\"\\])*\"", re.M | re.S
)
QUOTED = re.compile(r"'[^'\n]*'|\"(?:\\.|`.|[^\"\\\n])*\"")


def area(path: str, text: str = "") -> str:
    if TESTS.search(path):
        return "tests"
    if path.startswith("studio/frontend/") or path.endswith((".css", ".html")):
        return "frontend"
    if KERNEL_PATH.search(path) or (path.endswith(".py") and KERNEL.search(text)):
        return "kernel"
    if path.startswith("studio/"):
        return "studio"
    return "training" if path.startswith(("unsloth/", "unsloth_zoo/", "unsloth_cli/")) else "ci"


def python_comments(text: str) -> list[str]:
    found = [
        token.string
        for token in tokenize.generate_tokens(io.StringIO(text).readline)
        if token.type == tokenize.COMMENT
    ]
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean = False)
            found.append(f'"""{doc}"""' if doc else "")
    return found


def c_comments(text: str, rust: bool) -> list[str]:
    if rust:
        text = RUST_CHAR.sub("0", text).replace("'", " ")
    return [m.group() for m in C_TOKEN.finditer(text) if m.lastgroup]


def shell_comments(text: str) -> list[str]:
    return [m.group() for m in SHELL_TOKEN.finditer(HEREDOC.sub("", text)) if m.lastgroup]


def hash_comments(text: str, powershell: bool) -> list[str]:
    embedded = HERE_STRING if powershell else HEREDOC
    found = [m.group() for m in embedded.finditer(text) if m.group().startswith("<#")]
    for line in embedded.sub("", text).splitlines():
        bare = QUOTED.sub(lambda m: "_" * len(m.group()), line)
        start = re.search(r"(?:^|\s)#", bare)
        if start and not bare.startswith("#!"):
            found.append(line[start.start() :].strip())
    return found


def comments(path: str, text: str) -> int | None:
    """Characters of comments and docstrings without licence lines; None when not counted."""
    if SKIP.search(path) or not text.strip() or GENERATED.search(text[:3000]):
        return None
    header = HEADER.match(text)
    if header and LONG_LICENCE.search(header.group()):
        text = text[header.end() :]
    try:
        if path.endswith(".py"):
            found = python_comments(text)
        elif path.endswith(C_LIKE):
            found = c_comments(text, path.endswith(".rs"))
        elif path.endswith(".sh"):
            found = shell_comments(text)
        elif path.endswith(HASH):
            found = hash_comments(text, path.endswith(".ps1"))
        else:
            return None
    except (SyntaxError, ValueError, tokenize.TokenError):
        return None
    return sum(len(c) for c in found if not LICENCE.search(c))


def excess(path: str, text: str) -> tuple[int, str]:
    """(characters over the limit, what to tell the author)."""
    count = comments(path, text)
    if count is None:
        return 0, ""
    kind = area(path, text)
    over = int(count - LIMITS[kind] / 100 * len(text))
    return over, (
        f"::warning file={path},title=Many comments::{100 * count / len(text):.1f}% of this file "
        f"is comments and docstrings (limit for {kind} files: {LIMITS[kind]}%). Shorten them by "
        f"about {over} characters; keep licence headers and source links."
    )


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output = True, check = True).stdout


def old_paths(name_status: str) -> dict[str, str]:
    """{path: path before the change} from ``git diff -z --name-status``."""
    fields = iter(name_status.split("\0")[:-1])
    found = {}
    for status in fields:
        old = next(fields)
        found[next(fields) if status[0] in "RC" else old] = old
    return found


def read(rev: str, path: str) -> str:
    """The file at ``rev``, or as checked out for ""."""
    if not rev:
        file = Path(path)
        return file.read_text("utf-8", "replace") if file.is_file() else ""
    try:
        return git("show", f"{rev}:{path}").decode("utf-8", "replace")
    except subprocess.CalledProcessError:
        return ""


def self_test() -> None:
    long = "x" * 200
    cases = {
        "unsloth/a.py": (f'"""{long}"""\n# yy\nz = "# no"\n', 210),
        "studio/frontend/a.ts": (
            f'const u = "https://a.b"; // {long}\n/* c */ const r = /[/]"/;',
            210,
        ),
        "studio/src-tauri/a.rs": ("fn f<'a>(x: &'a str) { let c = '\"'; } // yes", 6),
        ".github/workflows/a.yml": ("# SPDX-License-Identifier: X\na: '# no' # yes\n", 5),
        "b.py": ("# Permission is hereby granted\n# to all\n\n# yy\nz = 1\n# w\n", 3),
        "a.sh": ("cat <<'EOF'\n# no\nEOF\necho ${a#b} $# '\n# no' # two\n", 5),
        "a.ps1": ('<# block #>\n$a = @"\n# no\n"@\n# yes', 16),
    }
    for path, (text, want) in cases.items():
        got = comments(path, text)
        assert got == want, (path, got, want)
    assert comments("studio/frontend/dist/a.js", "// x") is None
    assert area("studio/backend/tests/test_a.py") == "tests" and area("scripts/a.py") == "ci"
    assert area("studio/backend/a.py", "import triton") == "kernel"
    assert old_paths("M\0a\0R099\0b\0c\0") == {"a": "a", "c": "b"}
    print("self-test passed")


def main() -> int:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required = True)
    mode.add_argument("--changed-since", metavar = "REV")
    mode.add_argument("--all", action = "store_true")
    mode.add_argument("--self-test", action = "store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.all:
        names = git("ls-files", "-z").decode("utf-8", "surrogateescape").split("\0")
        paths = {path: path for path in names if path}
    else:
        diff = ("diff", "-z", "-M", "--name-status", "--diff-filter=ACMRT")
        paths = old_paths(git(*diff, args.changed_since, "HEAD").decode("utf-8", "surrogateescape"))
    rows = []
    for path, old in paths.items():
        if SKIP.search(path) or not path.endswith((".py", *C_LIKE, *HASH)):
            continue
        over, message = excess(path, read("", path))
        if over > 0 and (args.all or over > excess(old, read(args.changed_since, old))[0]):
            rows.append((over, message))
    for _, message in sorted(rows, reverse = True):
        print(message)
    print(f"{len(rows)} file(s) over the comment limit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
