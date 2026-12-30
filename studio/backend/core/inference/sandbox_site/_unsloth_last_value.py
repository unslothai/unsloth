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
    # pandas has already loaded json. Never import from the user's directory.
    dumps = sys.modules["json"].dumps

    def cell(item):
        text = str(item)
        return text if len(text) <= 120 else text[:119] + "…"

    view = value.iloc[:60, :50]
    data = {
        "type": "studio.table.v1",
        "shape": list(value.shape),
        "columns": [cell(item) for item in view.columns],
        "dtypes": [str(item)[:40] for item in view.dtypes],
        "index": cell(view.index.name) if view.index.name is not None else "",
        "rows": [],
    }

    def encode():
        text = dumps(data, separators = (",", ":"), ensure_ascii = False)
        # The page strips terminal codes first, and these characters can start one.
        return text.translate({code: f"\\u{code:04x}" for code in range(0x7F, 0xA0)})

    def size():
        # The page counts UTF-16 units, two for an emoji.
        return len(encode().encode("utf-16-le", "surrogatepass")) // 2

    # Keep whole records, including the header, inside the UI preview budget.
    while size() > 4500:
        data["columns"].pop()
        data["dtypes"].pop()
    for row in view.itertuples(index = True, name = None):
        data["rows"].append([cell(item) for item in row[: len(data["columns"]) + 1]])
        while size() > 9700 and len(data["rows"]) == 1 and len(data["columns"]) > 1:
            for part in (data["columns"], data["dtypes"], data["rows"][0]):
                part.pop()
        if size() > 9700:
            data["rows"].pop()
            break
    return encode()


def _display(value):
    if type(value) is getattr(sys.modules.get("pandas"), "DataFrame", None):
        try:
            return _table(value)
        except Exception:
            pass
    return value if isinstance(value, str) else repr(value)


value = main.__dict__.pop(_NAME, None)
# repr may print or be slow; a forked child must not write.
if quiet and value is not None and getpid() == pid:
    try:
        text = _display(value)
        more = len(text) - _LIMIT
        if more > 0:
            text = f"{text[:_LIMIT]}\n... ({more} more chars)"
        with open(path, "ab") as stream:
            stream.write(
                b"\n# " + str(text).encode("utf-8", "replace").hex().encode("ascii") + b"\n"
            )
    except BaseException:  # noqa: BLE001 - a value that cannot be shown is left out
        pass
