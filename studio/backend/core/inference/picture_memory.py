# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Says why the CPU reads pictures although the vision projector, which waits in system RAM, should visit the GPU."""

from __future__ import annotations

import math
import os
import re
import sys
import threading
from typing import Any, Callable, Mapping, Optional, Sequence

from loggers import get_logger

from core.inference import gpu_memory_squeeze
from core.inference.gpu_memory_squeeze import CardUse

logger = get_logger(__name__)

ENCODED = "mtmd_visit_encode: encoded on "
FREE_ENV = "LLAMA_MMPROJ_VISIT_FREE_MIB"
_FREE_DEFAULT_MIB = 384
_MIB = 1024 * 1024
_NO_ROOM = re.compile(
    r"mtmd_visit_encode: encoding on the CPU, no room: needs ([\d.]+) \+ ([\d.]+) MiB of .*?, "
    r"([\d.]+) MiB of the text model, ([\d.]+) MiB free"
)


def missing_mib(line: str, env: Mapping[str, str]) -> Optional[int]:
    """What llama-server's own check lacked, or None where the picture failed for another reason."""
    found = _NO_ROOM.search(line)
    if found is None:
        return None
    need, temp, lent, free = map(float, found.groups())
    try:
        keep = max(0, int(env.get(FREE_ENV) or _FREE_DEFAULT_MIB))
    except ValueError:
        keep = _FREE_DEFAULT_MIB
    # The text model's buffer serves as it is, or is given back and counts as free already.
    return max(1, math.ceil((0 if need == lent else need) + temp + keep - free))


def _nvidia_smi_rows(query: str, gpu_ids: Sequence[int]) -> list[list[int]]:
    from utils.hardware import gpu_query
    from utils.hardware.nvidia import _nvidia_smi_executable
    from utils.native_path_leases import child_env_without_native_path_secret

    result = gpu_query.run_nvidia_smi(
        [
            _nvidia_smi_executable(),
            query,
            "--format=csv,noheader,nounits",
            "-i",
            ",".join(str(int(i)) for i in gpu_ids),
        ],
        timeout = 5,
        cache = False,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = child_env_without_native_path_secret(),
    )
    if result.returncode != 0:
        raise RuntimeError("nvidia-smi failed")
    rows = (re.findall(r"\d+", row) for row in (result.stdout or "").splitlines())
    return [[int(v) for v in row] for row in rows if row]


def read_card_use(server_pid: int, gpu_ids: Sequence[int]) -> Optional[CardUse]:
    if sys.platform.startswith("win"):
        return gpu_memory_squeeze.read_card_use(server_pid)
    if len(gpu_ids) != 1:
        return None
    used = _nvidia_smi_rows("--query-gpu=memory.used", gpu_ids)
    by_pid = {
        row[0]: row[1]
        for row in _nvidia_smi_rows("--query-compute-apps=pid,used_memory", gpu_ids)
        if len(row) == 2
    }
    # In a container the driver names the host's processes: no reading.
    if server_pid not in by_pid or not used:
        return None
    server = by_pid[server_pid]
    own = sum(by_pid.get(pid, 0) for pid in gpu_memory_squeeze._own_pids() - {server_pid})
    return CardUse(
        server_shared = 0,
        others_dedicated = max(0, used[0][0] - server - own) * _MIB,
        server_dedicated = server * _MIB,
        own_dedicated = own * _MIB,
    )


class PictureMemoryWatch:
    def __init__(
        self, proc: Any, env: Mapping[str, str], read_use: Callable[[], Optional[CardUse]]
    ):
        self.proc = proc
        self._env = env
        self._read_use = read_use
        self._base: Optional[CardUse] = None
        self.note: Optional[dict] = None
        self._pictures = 0

    def _read(self) -> Optional[CardUse]:
        try:
            return self._read_use()
        except Exception as exc:
            logger.debug("GPU memory reading for pictures failed: %s", exc)
            return None

    def _in_background(self, work: Callable[[], None]) -> None:
        # nvidia-smi may take seconds, and the log reader must not wait for it.
        threading.Thread(target = work, daemon = True, name = "picture-memory").start()

    def start(self) -> "PictureMemoryWatch":
        def first() -> None:
            self._base = self._read()

        self._in_background(first)
        return self

    def cause(self, missing: int) -> str:
        """Another program only if the memory it took since the start is what is missing now."""
        base, now = self._base, self._read()
        if base is None or now is None:
            return "no_room"
        others = max(0, now.others_dedicated - base.others_dedicated)
        own = max(0, now.own_dedicated - base.own_dedicated)
        if max(others, own) < missing * _MIB:
            return "no_room"
        return "own" if own > others else "other"

    def on_line(self, line: str) -> None:
        if ENCODED in line:
            self._pictures += 1
            self.note = None
            return
        missing = missing_mib(line, self._env)
        if missing is None:
            return

        pictures = self._pictures

        def tell() -> None:
            note = {
                "missing_mib": missing,
                "cause": self.cause(missing),
                "server": self.proc.pid,
            }
            # A later picture may have found room during the reading.
            if pictures == self._pictures:
                self.note = note

        self._in_background(tell)
