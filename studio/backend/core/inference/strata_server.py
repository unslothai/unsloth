# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Keeps a Strata server in this process's tree. ``strata launch`` starts the server detached and
returns; Studio owns an engine through its child process, so this adopts the server, relays its
log, stops it on SIGTERM and exits when it does."""

import ctypes
import glob
import os
import signal
import subprocess
import sys
import time

_PR_SET_CHILD_SUBREAPER = 36


def _children() -> list:
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding = "utf-8", errors = "replace") as handle:
                fields = handle.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if int(fields[1]) == os.getpid() and fields[0] != "Z":
            found.append(int(entry))
    return found


def _reap() -> None:
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass


def main() -> int:
    strata, arguments = sys.argv[1], sys.argv[2:]
    ctypes.CDLL(None, use_errno = True).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    stopping = []

    def stop(*_):
        if stopping:
            return
        stopping.append(True)
        try:
            subprocess.run([strata, "launch", "--stop"], timeout = 20, check = False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for pid in _children():
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    launched = subprocess.run([strata, "launch", *arguments], check = False).returncode
    if launched:
        return launched
    logs = os.path.join(os.environ.get("XDG_STATE_HOME", ""), "strata", "launch", "*.engine.log")
    offsets: dict = {}
    while True:
        _reap()
        for path in glob.glob(logs):
            try:
                with open(path, encoding = "utf-8", errors = "replace") as handle:
                    handle.seek(offsets.get(path, 0))
                    sys.stdout.write(handle.read())
                    offsets[path] = handle.tell()
            except OSError:
                continue
        sys.stdout.flush()
        if not _children():
            return 0 if stopping else 1
        time.sleep(0.5)


if __name__ == "__main__":
    sys.exit(main())
