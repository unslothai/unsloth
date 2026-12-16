# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""``strata launch`` detaches; this adopts the server so Studio owns, logs and stops it."""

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


def _shutdown(strata: str) -> None:
    try:
        subprocess.run([strata, "launch", "--stop"], timeout = 40, check = False)
    except (OSError, subprocess.TimeoutExpired):
        pass
    deadline = time.monotonic() + 10
    signalled = set()
    while True:
        _reap()
        pids = _children()
        if not pids:
            return
        late = time.monotonic() >= deadline
        for pid in pids:
            if late or pid not in signalled:
                try:
                    os.kill(pid, signal.SIGKILL if late else signal.SIGTERM)
                except OSError:
                    pass
                signalled.add(pid)
        time.sleep(0.2)


def main() -> int:
    strata, arguments = sys.argv[1], sys.argv[2:]
    ctypes.CDLL(None, use_errno = True).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if stopping:
        return 0
    try:
        launcher = subprocess.Popen([strata, "launch", *arguments])
        while not stopping and launcher.poll() is None:
            time.sleep(0.2)
        if stopping:
            return 0
        if launcher.returncode:
            return launcher.returncode
        logs = os.path.join(
            os.environ.get("XDG_STATE_HOME", ""), "strata", "launch", "*.engine.log"
        )
        offsets: dict = {}
        while not stopping:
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
        return 0
    finally:
        if stopping or _children():
            _shutdown(strata)


if __name__ == "__main__":
    sys.exit(main())
