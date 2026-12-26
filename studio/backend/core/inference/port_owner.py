# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Who listens on a local server's port. Imports little: flm_host.py loads it in its own process."""

from __future__ import annotations

import socket
import sys
from typing import Optional

LOOPBACK_REACHABLE_BIND_IPS = frozenset(
    {"127.0.0.1", "0.0.0.0", "::", "::ffff:127.0.0.1", "::ffff:0.0.0.0"}
)


def has_ancestor(
    pid: int,
    ancestor_pid: int,
    *,
    max_depth: int = 8,
) -> bool:
    try:
        import psutil
        proc = psutil.Process(pid)
        for _ in range(max_depth):
            proc = proc.parent()
            if proc is None:
                return False
            if proc.pid == ancestor_pid:
                return True
    except Exception:  # noqa: BLE001 -- gone / no permission: treat as unknown
        return False
    return False


def listener_is_ours(
    process,
    port,
    bind_host = None,
    windows: Optional[bool] = None,
) -> tuple[bool, str]:
    """(False, why) when the port is demonstrably foreign; an owner that cannot be read counts as ours."""
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or not isinstance(port, int):
        return True, ""
    # A child that already exited cannot be the server that answered.
    poll = getattr(process, "poll", None)
    if callable(poll) and poll() is not None:
        return False, ""
    try:
        import psutil
    except Exception:  # noqa: BLE001 -- optional dependency
        return True, ""
    if windows is None:
        windows = sys.platform == "win32"
    bind_ips = set(LOOPBACK_REACHABLE_BIND_IPS)
    if bind_host:
        try:
            bind_ips.update(a[4][0] for a in socket.getaddrinfo(bind_host, port))
        except OSError:
            pass

    def _listens(conn) -> bool:
        laddr = getattr(conn, "laddr", None)
        if not (
            bool(laddr)
            and getattr(laddr, "port", None) == port
            and getattr(laddr, "ip", None) in bind_ips
        ):
            return False
        if conn.status == psutil.CONN_LISTEN:
            return True
        # Windows can report the live listener as NONE: a TCP socket with no peer still is one.
        return (
            windows
            and conn.status == psutil.CONN_NONE
            and not getattr(conn, "raddr", None)
            and getattr(conn, "type", socket.SOCK_STREAM) == socket.SOCK_STREAM
        )

    tree_readable = True

    def _member_listens(member) -> bool:
        nonlocal tree_readable
        try:
            read = getattr(member, "net_connections", None) or member.connections
            return any(_listens(c) for c in read(kind = "inet"))
        except psutil.NoSuchProcess:
            return False
        except Exception:  # noqa: BLE001 -- access denied / platform quirk
            tree_readable = False
            return False

    def _named_holders() -> list[int]:
        try:
            # pid 0 is the System Idle Process on Windows: psutil's other "unknown owner".
            return [
                conn.pid
                for conn in psutil.net_connections(kind = "inet")
                if _listens(conn) and conn.pid is not None and not (windows and conn.pid == 0)
            ]
        except Exception:  # noqa: BLE001 -- permissions / platform quirks
            return []

    holders = None
    try:
        root = psutil.Process(pid)
        # The launched process first: its children cost a look at every process on the machine.
        if _member_listens(root):
            return True, ""
        if windows:
            # Here the socket table is quick (0.3 ms) and any question about parents slow (135 ms).
            holders = _named_holders()
            if not holders:
                return True, ""
        children = root.children(recursive = True)
    except psutil.NoSuchProcess:
        return False, ""
    except Exception:  # noqa: BLE001 -- access denied / platform quirk
        return True, ""
    if any(_member_listens(child) for child in children):
        return True, ""
    tree_pids = {pid, *(child.pid for child in children)}
    foreign = None
    # Look at every holder: a foreign one listed before ours must not refuse our start.
    for holder in _named_holders() if holders is None else holders:
        if holder in tree_pids or has_ancestor(holder, pid):
            return True, ""
        foreign = holder
    if foreign is not None:
        return False, f"port {port} is held by pid {foreign}, not our child {pid}"
    if tree_readable and not windows:
        return False, f"port {port} answered but our child {pid} is not listening on it"
    return True, ""
