# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Built-in or always-loaded only: a file beside the script could shadow others.
import _ast
import builtins
import sys
from os import getpid

_LIMIT = 1_000_000
_NAME = "__unsloth_last_value__"

path = sys.argv[1]
pid = getpid()
sys.argv = sys.argv[1:]
if not getattr(sys.flags, "safe_path", False):
    sys.path[0] = path.rpartition("\\" if sys.platform == "win32" else "/")[0]
main = type(sys)("__main__")
main.__dict__.update(__file__ = path, __builtins__ = builtins, __cached__ = None)
sys.modules["__main__"] = main
quiet = True


def _notice_first_write(stream):
    def write(text):
        global quiet
        quiet = False
        if vars(stream).get("write") is write:
            del stream.write
        return type(stream).write(stream, text)

    stream.write = write


for _stream in (sys.stdout, sys.stderr):
    if _stream is not None:
        _notice_first_write(_stream)

try:
    with open(path, "rb") as stream:
        tree = compile(stream.read(), path, "exec", 0x400, True)  # ast.PyCF_ONLY_AST
    last = tree.body[-1]
    place = {name: getattr(last, name) for name in last._attributes}
    target = _ast.Name(id = _NAME, ctx = _ast.Store(), **place)
    tree.body[-1] = _ast.Assign(targets = [target], value = last.value, type_comment = None, **place)
    code = compile(tree, path, "exec", 0, True)
    exec(compile("exec(code, space)", "<sys>", "exec"), {"code": code, "space": main.__dict__})
except SystemExit:
    raise
except BaseException as error:
    trace = error.__traceback__.tb_next
    error.__traceback__ = trace and trace.tb_next
    sys.excepthook(type(error), error, error.__traceback__)
    sys.exit(1)


def _table(value):
    """A bounded preview for the page, in pandas' own formatting. The model reads the repr."""
    pandas = sys.modules.get("pandas")
    if type(value) is not getattr(pandas, "DataFrame", None):
        return ""

    def label(name):
        text = " / ".join(map(str, name)) if isinstance(name, tuple) else str(name)
        return "" if name is None else text[:120]

    view = value.iloc[:60, :50]
    levels = [view.index.get_level_values(n) for n in range(view.index.nlevels)]
    formatter = sys.modules["pandas.io.formats.format"].DataFrameFormatter
    with pandas.option_context("display.max_colwidth", 120):
        cells = [
            formatter(part).format_col(n)
            for part in (*(level.to_frame(index = False) for level in levels), view)
            for n in range(part.shape[1])
        ]
    rows, room = [], 20_000
    for row in zip(*cells):
        rows.append([cell.strip(" ")[:120] for cell in row])
        room -= sum(map(len, rows[-1])) + 4 * len(row)
        if room < 0:
            break
    data = {
        "shape": value.shape,
        "index": [label(level.name) for level in levels],
        "columns": [label(name) for name in view.columns],
        "dtypes": [str(dtype)[:40] for dtype in view.dtypes],
        "rows": rows,
    }
    # pandas has loaded json; an import here could find the user's file.
    return sys.modules["json"].dumps(data, ensure_ascii = False)


def _hex(text):
    return b" " + text.encode("utf-8", "replace").hex().encode("ascii")


value = main.__dict__.pop(_NAME, None)
# repr may print or be slow; a forked child must not write.
if quiet and value is not None and getpid() == pid:
    try:
        text = value if isinstance(value, str) else repr(value)
        more = len(text) - _LIMIT
        if more > 0:
            text = f"{text[:_LIMIT]}\n... ({more} more chars)"
        try:
            table = _table(value)
        except Exception:  # noqa: BLE001 - the text alone still answers
            table = ""
        with open(path, "ab") as stream:
            stream.write(b"\n#" + _hex(str(text)) + _hex(table) + b"\n")
    except BaseException:  # noqa: BLE001 - a value that cannot be shown is left out
        pass
