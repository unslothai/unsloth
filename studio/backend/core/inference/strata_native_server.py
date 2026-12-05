# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Supervise a detached native Strata launch. The parent owns the write end of stdin."""

import os
import socket
import subprocess
import sys
import threading

import psutil


def supervise(argv):
    stop = threading.Event()

    def watch_parent():
        try:
            while os.read(0, 4096):
                pass
        finally:
            stop.set()

    threading.Thread(target = watch_parent, daemon = True).start()
    separator = argv.index("--")
    prefix, arguments = argv[:separator], argv[separator + 1 :]
    port = int(arguments[arguments.index("--port") + 1])
    launcher = psutil.Popen([*prefix, "launch", *arguments], stdin = subprocess.DEVNULL)
    try:
        while launcher.poll() is None and not stop.wait(0.2):
            pass
        if stop.is_set():
            return 0
        if launcher.returncode:
            return launcher.returncode
        # A successful launch returns once the listener is ready; tolerate a transient failed connect.
        misses = 0
        while not stop.wait(1):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout = 3):
                    misses = 0
            except OSError:
                misses += 1
                if misses >= 3:
                    return 1
        return 0
    finally:
        pending = []
        if launcher.poll() is None:
            try:
                pending = launcher.children(recursive = True)
                launcher.kill()
                launcher.wait(timeout = 5)
            except psutil.NoSuchProcess:
                pass
        try:
            subprocess.run(
                [*prefix, "launch", "--stop"], stdin = subprocess.DEVNULL, timeout = 40, check = False
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            for process in reversed(pending):
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass


if __name__ == "__main__":
    sys.exit(supervise(sys.argv[1:]))
