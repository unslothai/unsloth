# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux: how much of a card is held by processes that stay, so nobody waits for it to come back."""

import ctypes
import os
from pathlib import Path
from typing import Any, Collection, Optional

from loggers import get_logger

logger = get_logger(__name__)

LINUX_OTHERS_ENV = "UNSLOTH_LINUX_SETTLE_COUNTS_OTHERS"
_KFD = Path("/sys/class/kfd/kfd")
_PROC = Path("/proc")
_PF_EXITING = 0x4
_NVML_INSUFFICIENT_SIZE = 7
_NVML_NOT_AVAILABLE = ctypes.c_ulonglong(-1).value
_NVML_NO_INSTANCE = 0xFFFFFFFF


class _NvmlProcess(ctypes.Structure):
    # nvmlProcessInfo_v2_t, which the _v3 calls fill.
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("used", ctypes.c_ulonglong),
        ("gpu_instance", ctypes.c_uint),
        ("compute_instance", ctypes.c_uint),
    ]


def _nvidia_holders(uuid: Any) -> dict[int, int]:
    from .nvidia import nvml_card

    card = nvml_card(f"GPU-{str(uuid).removeprefix('GPU-')}")
    if card is None:
        return {}
    lib, handle = card
    held: dict[int, int] = {}
    # A process with both kinds of context is in both lists with the same figure.
    for name in (
        "nvmlDeviceGetComputeRunningProcesses_v3",
        "nvmlDeviceGetGraphicsRunningProcesses_v3",
    ):
        count = ctypes.c_uint(64)
        rows = (_NvmlProcess * count.value)()
        rc = getattr(lib, name)(handle, ctypes.byref(count), rows)
        if rc == _NVML_INSUFFICIENT_SIZE:
            count = ctypes.c_uint(count.value * 2 + 8)
            rows = (_NvmlProcess * count.value)()
            rc = getattr(lib, name)(handle, ctypes.byref(count), rows)
        if rc != 0:
            return {}
        for row in rows[: count.value]:
            if row.gpu_instance != _NVML_NO_INSTANCE:
                return {}  # MIG: the card lists the processes of every instance
            if row.used != _NVML_NOT_AVAILABLE:
                held[row.pid] = max(held.get(row.pid, 0), int(row.used))
    return held


def _kfd_gpu_id(props: Any) -> Optional[str]:
    """gpu_id of the card torch names by its PCI address; the only one if torch does not say."""
    found = []
    for node in (_KFD / "topology/nodes").iterdir():
        gpu_id = (node / "gpu_id").read_text(encoding = "utf-8").strip()
        if gpu_id != "0":
            text = (node / "properties").read_text(encoding = "utf-8").split()
            found.append((gpu_id, dict(zip(text[::2], text[1::2]))))
    bus = getattr(props, "pci_bus_id", None)
    if isinstance(bus, int):
        want = (getattr(props, "pci_domain_id", 0) or 0, bus, getattr(props, "pci_device_id", 0))
        found = [
            (gpu_id, p)
            for gpu_id, p in found
            for where in (int(p.get("location_id", -1)),)
            if (int(p.get("domain", 0)), where >> 8 & 0xFF, where >> 3 & 0x1F) == want
        ]
    return found[0][0] if len(found) == 1 else None


def _amd_holders(props: Any) -> dict[int, int]:
    gpu_id = _kfd_gpu_id(props)
    if gpu_id is None:
        return {}
    held = {}
    for process in (_KFD / "proc").iterdir():
        try:
            used = (process / f"vram_{gpu_id}").read_text(encoding = "utf-8")
            held[int(process.name)] = int(used)
        except (OSError, ValueError):
            continue  # it ended, or does not use this card
    return held


def _stays(pid: int, loaded_servers: Collection[int]) -> bool:
    """Running, and not a child of ours unless it is one of ``loaded_servers``."""
    at = pid
    while at:
        try:
            state, parent, *rest = (
                (_PROC / str(at) / "stat").read_bytes().rpartition(b")")[2].split()
            )
        except OSError:
            return False
        # The kernel closes the card's files before the process becomes a zombie.
        if at == pid and (state in (b"Z", b"X") or int(rest[4]) & _PF_EXITING):
            return False
        at = int(parent)
        if at == os.getpid():
            return pid in loaded_servers
    return True


def staying_bytes(
    props: Any,
    *,
    rocm: bool,
    loaded_servers: Collection[int] = (),
) -> int:
    """Held by running foreign processes and ``loaded_servers``. Our own memory and our other children may be on
    their way out, so they are left out. 0 when process ids cannot be matched (containers)."""
    if (os.environ.get(LINUX_OTHERS_ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return 0
    try:
        held = _amd_holders(props) if rocm else _nvidia_holders(getattr(props, "uuid", None))
        # torch has this card open, so a list without us counts in another PID namespace.
        if held.pop(os.getpid(), None) is None or not held:
            return 0
        return sum(used for pid, used in held.items() if _stays(pid, loaded_servers))
    except Exception as exc:  # noqa: BLE001 - without the reading the caller waits as before
        logger.debug("GPU holders unreadable: %s", exc)
        return 0
