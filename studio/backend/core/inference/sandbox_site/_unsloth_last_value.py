# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Only built-in or always-loaded modules: a file beside the script could shadow any other.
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
        # Never a function the script put there itself.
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
    # Named like the place above a script, which a warning with stacklevel 2 shows.
    exec(compile("exec(code, space)", "<sys>", "exec"), {"code": code, "space": main.__dict__})
except SystemExit:
    raise
except BaseException as error:
    # Drop the two frames above the script, so the traceback reads as if it ran alone.
    trace = error.__traceback__.tb_next
    error.__traceback__ = trace and trace.tb_next
    sys.excepthook(type(error), error, error.__traceback__)
    sys.exit(1)

value = main.__dict__.pop(_NAME, None)
# Studio drops a printed script's value; repr may print or be slow, and a forked child must not write.
if quiet and value is not None and getpid() == pid:
    try:
        text = value if isinstance(value, str) else repr(value)
        more = len(text) - _LIMIT
        if more > 0:
            text = f"{text[:_LIMIT]}\n... ({more} more chars)"
        with open(path, "ab") as stream:
            stream.write(
                b"\n# " + str(text).encode("utf-8", "replace").hex().encode("ascii") + b"\n"
            )
    except BaseException:  # noqa: BLE001 - a value that cannot be shown is left out
        pass
