# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ends a spawned test process that imported torch with os._exit, once its work and its atexit handlers are done.

A process that used torch.distributed can still own a joinable gloo thread when Python shuts down. The C++ runtime
then aborts it ("terminate called without an active exception", SIGABRT), so a test whose ranks all finished fails now
and then. Ranks forked by rank_zygote.py leave the same way.
"""

from __future__ import annotations

import os
import pickle
import sys

__all__ = ["install"]


class _Ending:
    """Pickles as the process object, which then leaves through _leave in the child."""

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
            from rank_zygote import _exit_like_a_spawned_rank
            _exit_like_a_spawned_rank()
            os._exit(code & 0xFF)
        return code

    process_obj._bootstrap = run
    return process_obj


def install() -> bool:
    """Patch this pytest process's spawn starts; False on Windows and inside a spawned process."""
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
