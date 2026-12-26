# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runs a script whose last statement is a value and leaves that value behind it, as a comment in its file.

Studio starts it only for such a script and shows the value only if the script printed nothing. It
imports only what is built in or loaded at every start: any other module would hide a file of that
name beside the script."""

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
        vars(stream).pop("write", None)
        return stream.write(text)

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
    exec(compile(tree, path, "exec", 0, True), main.__dict__)
except SystemExit:
    raise
except BaseException as error:
    # Without this file's own frame, so the traceback reads as if the script ran alone.
    error.__traceback__ = error.__traceback__.tb_next
    sys.excepthook(type(error), error, error.__traceback__)
    sys.exit(1)

value = main.__dict__.pop(_NAME, None)
# Studio would drop the value of a script that printed, and its repr may print or be slow.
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
