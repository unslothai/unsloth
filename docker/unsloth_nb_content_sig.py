#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

import hashlib
import json
import re
import sys

_BOILERPLATE_MD = (
    "to run this, press",
    'press "*runtime*"',
    "### news",
    "introducing **unsloth studio**",
    "you will learn how to do",
    "this notebook is licensed",
    "and we're done",
    "this notebook and all unsloth notebooks are licensed",
    "join discord if you need help",
    "star us on",
    "some other resources",
)


def _text(cell):
    src = cell.get("source", "")
    if isinstance(src, list):
        src = "".join(src)
    return src.replace("\r\n", "\n").replace("\r", "\n")


_INSTALL_MARKERS = (
    "pip install",
    "pip3-autoremove",
    "uv pip install",
    "conda install",
    "apt-get install",
    "apt install",
)


_MAGIC_INSTALL = ("%pip", "%uv", "%conda")


def _is_shell_cell(text):
    for line in text.split("\n"):
        s = line.strip()
        if s:
            return s.startswith(("%%bash", "%%sh", "%%script"))
    return False


def _unquoted(line):
    """Blank quoted stretches (length kept) so a marker in a string is not read as a command."""
    out = []
    quote = None
    for ch in line:
        if quote:
            out.append(" ")
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


# Shell separators: a marker right after one starts a command; elsewhere it is an argument.
_SEG_RE = re.compile(r"\|\||&&|[;&|(){}`]")

_CMD_PREFIXES = ("sudo", "env", "time", "nohup", "xargs", "then", "do", "else", "!")

_PY_DASH_M = re.compile(r"^\S*python[0-9.]* -m ")


def _starts_command(segment):
    s = " ".join(segment.split())
    while True:
        head = s.split(" ", 1)
        if len(head) != 2:
            break
        if head[0] in _CMD_PREFIXES or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", head[0]):
            s = head[1]
            continue
        break
    return _PY_DASH_M.sub("", s).startswith(_INSTALL_MARKERS)


def _is_install_line(line, shell):
    """Quoted or prose mentions must not count, or a real edit there would hash as unchanged."""
    low = _unquoted(line.lower())
    if not any(m in low for m in _INSTALL_MARKERS):
        return False
    s = low.lstrip()
    if s.startswith("!") or s.startswith(_MAGIC_INSTALL):
        return True
    return shell and any(_starts_command(seg) for seg in _SEG_RE.split(low))


def _is_install_code(cell):
    if cell.get("cell_type") != "code":
        return False
    t = _text(cell)
    shell = _is_shell_cell(t)
    return any(_is_install_line(line, shell) for line in t.split("\n"))


def _is_boilerplate_md(cell):
    if cell.get("cell_type") != "markdown":
        return False
    low = _text(cell).lower()
    return any(m in low for m in _BOILERPLATE_MD)


def _strip_comment(line):
    """Only an unquoted token-opening `#` is a comment; `#subdirectory=pkg` selects the package."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def _normalize_install(text):
    """Package specs must stay in the hash; non-install lines keep bytes that may be data."""
    shell = _is_shell_cell(text)
    lines = []
    for raw in text.split("\n"):
        if _is_install_line(raw, shell):
            line = _strip_comment(raw)
        else:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if any(ch in raw for ch in ('"', "'", "#")):
                lines.append(raw)
                continue
            line = raw
        body = " ".join(line.split())
        if not body:
            continue
        # Keep the indentation: it decides which runtime branch a line is in.
        indent = line[: len(line) - len(line.lstrip())]
        lines.append(" " * len(indent.expandtabs(4)) + body)
    return "\n".join(lines)


def middle_digest(path):
    try:
        with open(path, "r", encoding = "utf-8") as f:
            nb = json.load(f)
    except Exception:
        return None
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return None
    h = hashlib.sha256()
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        if _is_boilerplate_md(cell):
            continue
        text = _text(cell)
        if _is_install_code(cell):
            text = _normalize_install(text)
        h.update(b"\x00")
        h.update(str(cell.get("cell_type", "")).encode("utf-8"))
        h.update(b"\x01")
        h.update(text.encode("utf-8"))
    return h.hexdigest()


def main(argv):
    if len(argv) == 2:
        d = middle_digest(argv[1])
        if d is None:
            print("ERR")
            return 0
        print(d)
        return 0
    if len(argv) == 3:
        a = middle_digest(argv[1])
        b = middle_digest(argv[2])
        if a is None or b is None:
            print("ERR")
        elif a == b:
            print("SAME")
        else:
            print("DIFF")
        return 0
    print("ERR")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
