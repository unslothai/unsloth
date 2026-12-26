# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Exit spawned test ranks via os._exit after atexit: a joinable gloo thread can abort Python's shutdown (SIGABRT).

A test that starts ranks with subprocess gets their command from `rank_command`."""

from __future__ import annotations

import os
import pickle
import sys
import types

__all__ = ["install", "rank_command"]


class _Ending:
    def __init__(self, process_obj):
        self.process_obj, self._name = process_obj, process_obj._name

    def __reduce__(self):
        from multiprocessing.reduction import ForkingPickler
        return _rebuild, (bytes(ForkingPickler.dumps(self.process_obj)),)


def _rebuild(data):
    process_obj = pickle.loads(data)
    bootstrap = process_obj._bootstrap

    def run(parent_sentinel = None):
        code = bootstrap(parent_sentinel)
        if "torch" in sys.modules:
            from rank_zygote import _leave
            _leave(code)
        return code

    process_obj._bootstrap = run
    return process_obj


def install() -> bool:
    import multiprocessing

    if sys.platform == "win32" or multiprocessing.parent_process() is not None:
        return False
    from multiprocessing.popen_spawn_posix import Popen

    launch = Popen._launch
    if not getattr(launch, "_unsloth_ending", False):

        def _launch(self, process_obj):
            return launch(self, _Ending(process_obj))

        _launch._unsloth_ending = True
        Popen._launch = _launch
    return True


def rank_command(*args) -> list:
    """`python *args`, a file or "-c" and code first, for a rank that must not abort after it finished."""
    return [sys.executable, os.path.abspath(__file__), *args]


def _run_as_main(argv):
    """What `python FILE ARGS` or `python -c CODE ARGS` runs, with its exit code returned."""
    main = types.ModuleType("__main__")
    if argv[0] == "-c":
        source, path, folder = argv.pop(1), "<string>", ""
    else:
        path, folder = argv[0], os.path.dirname(os.path.abspath(argv[0]))
        main.__file__ = path
        with open(path, "rb") as f:
            source = f.read()
    sys.argv, sys.path[0], sys.modules["__main__"] = argv, folder, main
    try:
        exec(compile(source, path, "exec", dont_inherit = True), main.__dict__)
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            return e.code or 0
        print(e.code, file = sys.stderr)
        return 1
    except BaseException:
        sys.excepthook(*sys.exc_info())
        return 1
    return 0


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    code = _run_as_main(sys.argv[1:])
    sys.path.insert(0, here)
    from rank_zygote import _leave

    _leave(code)
