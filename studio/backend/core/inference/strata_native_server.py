# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Supervise a detached native Strata launch. The parent owns the write end of stdin."""

import json
import os
import socket
import subprocess
import sys
import threading

import psutil

LISTENER_ENV = "UNSLOTH_STRATA_LISTENER"


def listens(process, port):
    for conn in process.net_connections(kind = "inet"):
        laddr = conn.laddr
        # Windows can report a live listener as NONE.
        if (
            laddr
            and laddr.port == port
            and not conn.raddr
            and conn.status in (psutil.CONN_LISTEN, psutil.CONN_NONE)
        ):
            return True
    return False


def _record(process):
    # The listener outlives the launcher, so Studio cannot find it in our process tree later.
    path = os.environ.get(LISTENER_ENV)
    if not path:
        return
    temporary = path + ".tmp"
    with open(temporary, "w", encoding = "utf-8") as handle:
        json.dump({"pid": process.pid, "created": process.create_time()}, handle)
    os.replace(temporary, path)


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
    # Descendants seen while the launcher lived: the only processes we may later stop by identity.
    known = {}
    listener = None

    def observe():
        nonlocal listener
        try:
            for process in launcher.children(recursive = True):
                known.setdefault(process.pid, process)
        except psutil.NoSuchProcess:
            pass
        if listener is not None:
            return
        for process in known.values():
            try:
                if listens(process, port):
                    listener = process
                    _record(process)
                    return
            except (psutil.Error, OSError):
                continue

    try:
        while launcher.poll() is None and not stop.wait(0.2):
            observe()
        if stop.is_set():
            return 0
        if launcher.returncode:
            return launcher.returncode
        observe()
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
        observe()
        if launcher.poll() is None:
            try:
                launcher.kill()
                launcher.wait(timeout = 5)
            except psutil.Error:
                pass
        try:
            subprocess.run(
                [*prefix, "launch", "--stop"], stdin = subprocess.DEVNULL, timeout = 40, check = False
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            # psutil.Process checks its creation time, so a reused pid is never killed.
            survivors = []
            for process in known.values():
                try:
                    if process.is_running():
                        survivors += [*process.children(recursive = True), process]
                except psutil.Error:
                    continue
            for process in survivors:
                try:
                    process.kill()
                except psutil.Error:
                    pass
            psutil.wait_procs(survivors, timeout = 10)


if __name__ == "__main__":
    sys.exit(supervise(sys.argv[1:]))
