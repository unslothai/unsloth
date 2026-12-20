# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Server-side KV parking (llama-server ``--preempt-ram``): gating, notices, park grace, RAM sizing.

A llama-server that parks swaps a sequence's KV to host RAM (or re-prefills it later) when the
shared ``--kv-unified`` pool is full, instead of failing a request. Where it does, every slot may
use the whole context C, so Studio keeps the requested slot count and admits by slots rather than
charging each request a C/N fair share. Studio only trusts what the running server reports in
``/props.preempt`` for that process.

The gate is the bundled build itself, read from its files without spawning it: the KV preemption
change compiles ``LLAMA_ARG_PREEMPT_RAM`` into the server's common library, and the DeepSeek-V4 row
pool preemption compiles ``LLAMA_DSV4_PREEMPT_POOL`` into libllama. A build without the first marker
gets exactly the non-parking launch. ``UNSLOTH_LLAMA_SERVER_PREEMPT=0`` (or false / no / off) turns
the feature off everywhere: launch, slot count, admission and stream readers are then the
non-parking ones. Unset or ``1`` both mean auto: park where the build carries the markers (``1``
cannot force a build without the flag, which would exit on it).
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Union

PREEMPT_ENV = "UNSLOTH_LLAMA_SERVER_PREEMPT"
_OFF_VALUES = frozenset({"0", "false", "no", "off"})

# libllama's DeepSeek-V4 row pool preemption is on by default; this in the server's environment turns it off.
DSV4_POOL_ENV = "LLAMA_DSV4_PREEMPT_POOL"

# Bytes the bundled build carries when it has each change (read from the files, never by spawning).
# common/arg.cpp: .set_env("LLAMA_ARG_PREEMPT_RAM") lands wherever common/ is linked (server or libllama-common).
PREEMPT_RAM_MARKERS = (b"LLAMA_ARG_PREEMPT_RAM",)
# src/llama-kv-cache-dsv4.cpp: getenv("LLAMA_DSV4_PREEMPT_POOL") lands in libllama.
DSV4_PREEMPT_POOL_MARKERS = (b"LLAMA_DSV4_PREEMPT_POOL",)
# The unified-KV parity pins (unslothai/llama.cpp #739, #743-#748): --kv-resident-seqs N sizes the
# sliding windows of a shared pool for N live sequences and parks the rest, so one user on -np 4 gets
# the -np 1 cache and output. common/arg.cpp: .set_env("LLAMA_ARG_KV_RESIDENT_SEQS") (server or
# libllama-common); libllama: the #739 kill switch and the #746 park layout fix (restores a parked
# lone sequence into the cells it left, so forced parks stay token-identical).
KV_RESIDENT_COMMON_MARKERS = (b"LLAMA_ARG_KV_RESIDENT_SEQS",)
KV_RESIDENT_LIB_MARKERS = (b"LLAMA_KVU_RESIDENT\0", b"LLAMA_KVU_FAST_PARKLAYOUT\0")
# In the environment llama-server inherits, 0 makes libllama ignore --kv-resident-seqs (a window per slot).
KVU_RESIDENT_ENV = "LLAMA_KVU_RESIDENT"
KV_RESIDENT_ARG_ENV = "LLAMA_ARG_KV_RESIDENT_SEQS"
# One resident window: the -np 1 cache for whoever is generating; other slots park in host RAM.
KV_RESIDENT_SEQS_DEFAULT = 1
_ON_VALUES = frozenset({"1", "true", "yes", "on"})

# /props.preempt.notices is the SSE notice protocol version; 2 = ": preempted / resumed / recomputed / preempt-keepalive".
PREEMPT_NOTICES_MIN = 2

# A parked stream's first-token and stall timers stop for at most this long per park.
PARK_GRACE_CAP_S = 1800.0

# Per parked slot on top of its KV: sampler, draft and recurrent bookkeeping (#10301 sizing).
PREEMPT_RAM_SLOT_MARGIN_MIB = 64
PREEMPT_RAM_HOST_SHARE = 0.25
PREEMPT_RAM_RESERVE_FLOOR_MIB = 4096
PREEMPT_RAM_RESERVE_SHARE = 0.15

# DeepSeek-V4 / V4.1 keep per-sequence row streams (dsv4 shares_cells=false): they park only with
# libllama's row pool preemption (DSV4_PREEMPT_POOL_MARKERS) and its kill switch unset.
DSV4_ARCHITECTURES = frozenset({"deepseek4", "deepseek41"})

# llama-server reports preempt.enabled=false for these, so Studio keeps the fair share and the floor:
# pure recurrent models have no shared KV cells to park.
_GATED_OFF_ARCHITECTURES = frozenset(
    {
        "mamba",
        "mamba2",
        "rwkv6",
        "rwkv6qwen2",
        "rwkv7",
        "arwkv7",
    }
)


def preempt_switch_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """False only when ``UNSLOTH_LLAMA_SERVER_PREEMPT`` is 0/false/no/off; unset (auto) and 1 are on,
    the build's markers deciding the rest."""
    value = (os.environ if env is None else env).get(PREEMPT_ENV)
    return value is None or value.strip().lower() not in _OFF_VALUES


def preempt_switch_forced(env: Optional[Mapping[str, str]] = None) -> bool:
    """``UNSLOTH_LLAMA_SERVER_PREEMPT=1``: park even on a build without the resident-window pins."""
    value = (os.environ if env is None else env).get(PREEMPT_ENV)
    return value is not None and value.strip().lower() in _ON_VALUES


def kv_resident_killed(env: Optional[Mapping[str, str]] = None) -> bool:
    value = (os.environ if env is None else env).get(KVU_RESIDENT_ENV)
    return value is not None and value.strip() == "0"


def architecture_gated_off(architecture: Optional[str]) -> bool:
    return (architecture or "").strip().lower() in _GATED_OFF_ARCHITECTURES


def is_dsv4_architecture(architecture: Optional[str]) -> bool:
    return (architecture or "").strip().lower() in DSV4_ARCHITECTURES


def dsv4_pool_killed(env: Optional[Mapping[str, str]] = None) -> bool:
    """``LLAMA_DSV4_PREEMPT_POOL=0`` in the environment the server inherits disables libllama's row pool."""
    value = (os.environ if env is None else env).get(DSV4_POOL_ENV)
    return value is not None and value.strip() == "0"


def dsv4_can_park(has_pool_marker: bool, env: Optional[Mapping[str, str]] = None) -> bool:
    return bool(has_pool_marker) and not dsv4_pool_killed(env)


@dataclass(frozen = True)
class ServerPreempt:
    """``/props.preempt`` of one llama-server process."""

    enabled: bool
    ram_mib: int
    notices: int
    policy: Optional[str] = None
    # /props.preempt.resident: the --kv-resident-seqs the server applied (0 = a window per slot).
    resident: int = 0

    @property
    def parks(self) -> bool:
        # A build that parks without the notices would leave stream readers blind to the park.
        return self.enabled and self.notices >= PREEMPT_NOTICES_MIN and self.ram_mib != 0


def parse_props_preempt(props: Optional[Mapping]) -> Optional[ServerPreempt]:
    """None for a server without ``/props.preempt`` (stock or older builds)."""
    if not isinstance(props, Mapping):
        return None
    raw = props.get("preempt")
    if not isinstance(raw, Mapping):
        return None
    try:
        ram_mib = int(raw.get("ram_mib") or 0)
    except (TypeError, ValueError):
        ram_mib = 0
    try:
        notices = int(raw.get("notices") or 0)
    except (TypeError, ValueError):
        notices = 0
    policy = raw.get("policy")
    try:
        resident = max(0, int(raw.get("resident") or 0))
    except (TypeError, ValueError):
        resident = 0
    return ServerPreempt(
        resident = resident,
        enabled = raw.get("enabled") is True,
        ram_mib = ram_mib,
        notices = notices,
        policy = policy if isinstance(policy, str) else None,
    )


def server_instance_key(backend) -> Optional[tuple]:
    """Identity of the llama-server process a backend talks to now: a relaunch or a model swap changes it."""
    process = getattr(backend, "_process", None)
    if process is None:
        return None
    return (id(process), getattr(process, "pid", None), getattr(backend, "_port", None))


def record_server_preempt(backend, props: Optional[Mapping]) -> Optional[ServerPreempt]:
    """Store ``/props.preempt`` against the current server process (never process-global)."""
    info = parse_props_preempt(props)
    backend._server_preempt = (server_instance_key(backend), info)
    return info


def server_confirms_parking(backend, env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether THIS backend's running llama-server parks: env switch, model gate, then its own /props."""
    if backend is None or not preempt_switch_on(env):
        return False
    architecture = getattr(backend, "_architecture", None)
    if architecture_gated_off(architecture):
        return False
    # DeepSeek-V4 only where its launch found the row pool and the server was not told to drop it.
    if is_dsv4_architecture(architecture) and not (
        getattr(backend, "_preempt_dsv4_pool", False) and not dsv4_pool_killed(env)
    ):
        return False
    if int(getattr(backend, "effective_parallel_slots", 1) or 1) < 2:
        return False
    recorded = getattr(backend, "_server_preempt", None)
    if not isinstance(recorded, tuple) or len(recorded) != 2:
        return False
    key, info = recorded
    if info is None or key is None or key != server_instance_key(backend):
        return False
    return info.parks


def parking_planned(
    *,
    caps: Mapping,
    architecture: Optional[str],
    has_preempt_marker: bool,
    has_dsv4_pool_marker: bool = False,
    has_resident_marker: bool = False,
    extra_args = None,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Before launch: the build carries the preemption marker (and, for DeepSeek-V4, the row pool one)
    and nothing opts out, so Studio names a budget. /props confirms it after launch; admission keeps
    the fair share until it does. Unset switch: only builds with the resident-window pins, since
    parking alone frees no VRAM (every slot still holds its own sliding window); =1 parks on any
    build with the preemption marker."""
    if not preempt_switch_on(env) or not has_preempt_marker:
        return False
    if not has_resident_marker and not preempt_switch_forced(env):
        return False
    if not caps.get("supports_kv_unified"):
        return False
    if architecture_gated_off(architecture):
        return False
    if is_dsv4_architecture(architecture) and not dsv4_can_park(has_dsv4_pool_marker, env):
        return False
    named = extra_args_preempt_ram(extra_args)
    if named is not None and named == 0:
        return False
    args = [str(a) for a in (extra_args or ())]
    if "--no-kv-unified" in args or "-no-kvu" in args:
        return False
    return True


def _last_int_arg(extra_args, flag: str) -> Optional[int]:
    value: Optional[int] = None
    args = [str(a) for a in (extra_args or ())]
    for i, raw in enumerate(args):
        text = None
        if raw == flag and i + 1 < len(args):
            text = args[i + 1]
        elif raw.startswith(flag + "="):
            text = raw.split("=", 1)[1]
        if text is None:
            continue
        try:
            value = int(text)
        except ValueError:
            continue
    return value


def user_kv_resident_seqs(extra_args, env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The ``--kv-resident-seqs`` a user chose: extra args, else ``LLAMA_ARG_KV_RESIDENT_SEQS``."""
    named = _last_int_arg(extra_args, "--kv-resident-seqs")
    if named is not None:
        return named
    value = (os.environ if env is None else env).get(KV_RESIDENT_ARG_ENV)
    if value is None:
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def kv_resident_seqs_planned(
    *,
    parking: bool,
    has_resident_marker: bool,
    architecture: Optional[str] = None,
    extra_args = None,
    env: Optional[Mapping[str, str]] = None,
) -> int:
    """Sliding windows the launch prices: the user's ``--kv-resident-seqs``, else Studio's 1 on a
    build with the pins; 0 (a window per slot) without parking, the pins or with the kill switch.
    DeepSeek-V4 keeps per-sequence row streams (no shared cells), which libllama refuses to cap."""
    if not parking or not has_resident_marker or kv_resident_killed(env):
        return 0
    if is_dsv4_architecture(architecture):
        return 0
    named = user_kv_resident_seqs(extra_args, env)
    if named is not None:
        return max(0, named)
    return KV_RESIDENT_SEQS_DEFAULT


def extra_args_preempt_ram(extra_args) -> Optional[int]:
    """The last ``--preempt-ram`` a user typed (``--preempt-ram N`` or ``--preempt-ram=N``)."""
    value: Optional[int] = None
    args = [str(a) for a in (extra_args or ())]
    for i, raw in enumerate(args):
        text = None
        if raw == "--preempt-ram" and i + 1 < len(args):
            text = args[i + 1]
        elif raw.startswith("--preempt-ram="):
            text = raw.split("=", 1)[1]
        if text is None:
            continue
        try:
            value = int(text)
        except ValueError:
            continue
    return value


def preempt_ram_mib(
    *,
    target_pool_bytes: int,
    draft_pool_bytes: int,
    slots: int,
    available_mib: Optional[int],
    total_mib: Optional[int],
    expert_host_bytes: int = 0,
    unsized_mib: int = 8192,
) -> int:
    """``--preempt-ram`` from host RAM (#10301): need = (target + draft pool + 64 MiB) x slots, each slot may
    park the whole pool; bound = min(25% avail, avail - max(4 GiB, 15% total)) after the experts the load keeps
    in host RAM. 0 turns parking off; unreadable RAM gets the fixed ``unsized_mib``."""
    slots = max(0, int(slots or 0))
    if slots < 2:
        return 0
    pool_mib = -(
        -(max(0, int(target_pool_bytes or 0)) + max(0, int(draft_pool_bytes or 0))) // (1 << 20)
    )
    need = (pool_mib + PREEMPT_RAM_SLOT_MARGIN_MIB) * slots
    if not available_mib or available_mib <= 0:
        return min(need, unsized_mib) if pool_mib else unsized_mib
    avail = int(available_mib) - -(-max(0, int(expert_host_bytes or 0)) // (1 << 20))
    total = int(total_mib or available_mib)
    reserve = max(PREEMPT_RAM_RESERVE_FLOOR_MIB, int(total * PREEMPT_RAM_RESERVE_SHARE))
    bound = min(int(avail * PREEMPT_RAM_HOST_SHARE), avail - reserve)
    if bound <= 0:
        return 0
    return int(min(need, bound)) if pool_mib else int(bound)


def host_can_park(available_mib: Optional[int], total_mib: Optional[int]) -> bool:
    """Whether the host bound leaves any RAM to park into; unreadable RAM is sized later (fixed budget)."""
    return (
        preempt_ram_mib(
            target_pool_bytes = 0,
            draft_pool_bytes = 0,
            slots = 2,
            available_mib = available_mib,
            total_mib = total_mib,
        )
        > 0
    )


# ": preempted", ": resumed 1", ": recomputed", ": preempt-keepalive" (index appended for n_cmpl > 1).
_NOTICE_RE = re.compile(r"^:\s*(preempted|resumed|recomputed|preempt-keepalive)(?:\s+(\d+))?\s*$")
_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")


def parse_notice(line: Union[str, bytes]) -> Optional[tuple[str, Optional[int]]]:
    """(kind, completion index) of one SSE comment line, or None when it is not a park notice."""
    if isinstance(line, (bytes, bytearray)):
        line = bytes(line).decode("utf-8", "replace")
    match = _NOTICE_RE.match(line.strip("\r\n"))
    if match is None:
        return None
    index = match.group(2)
    return match.group(1), int(index) if index is not None else None


def strip_notices(text: str) -> str:
    """``text`` without park notice lines, for readers that do not skip SSE comments."""
    if ":" not in text:
        return text
    lines = text.splitlines(keepends = True)
    return "".join(line for line in lines if parse_notice(line) is None)


class ParkGrace:
    """Stops a stream's first-token and stall timers while llama-server has it parked.

    Fed every chunk (text or bytes, any split) the reader gets. ``paused_s`` is the time spent parked,
    each park counted up to ``cap_s``; readers add it to their deadlines. ``observe`` says whether a
    chunk carried nothing but notices, so keepalives never count as output. Disabled when the switch is off;
    a server that does not park never sends a notice, so it changes nothing there.
    """

    __slots__ = (
        "cap_s",
        "enabled",
        "_clock",
        "_buffer",
        "_parked_since",
        "_paused",
        "parks",
        "recomputes",
    )

    def __init__(
        self,
        cap_s: float = PARK_GRACE_CAP_S,
        *,
        enabled: Optional[bool] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.cap_s = float(cap_s)
        self.enabled = preempt_switch_on() if enabled is None else bool(enabled)
        # Looked up per call, so a patched time.monotonic reaches it.
        self._clock = clock or (lambda: time.monotonic())
        self._buffer = ""
        self._parked_since: Optional[float] = None
        self._paused = 0.0
        self.parks = 0
        self.recomputes = 0

    @property
    def parked(self) -> bool:
        return self._parked_since is not None

    def _note(self, kind: str, now: float) -> None:
        if kind == "preempted" or (kind == "preempt-keepalive" and self._parked_since is None):
            if self._parked_since is None:
                self._parked_since = now
                self.parks += kind == "preempted"
        elif kind == "resumed":
            if self._parked_since is not None:
                self._paused += min(self.cap_s, max(0.0, now - self._parked_since))
                self._parked_since = None
        elif kind == "recomputed":
            self.recomputes += 1

    def observe(self, chunk: Union[str, bytes, None]) -> bool:
        """Feed one chunk; True when it held park notices and nothing but blank lines besides."""
        if not self.enabled or not chunk:
            return False
        if isinstance(chunk, (bytes, bytearray)):
            chunk = bytes(chunk).decode("utf-8", "replace")
        if ":" not in chunk and not self._buffer:
            # Blank keep-alive line of a parked stream still is not output.
            return self.parked and not chunk.strip()
        text = self._buffer + chunk
        lines = _LINE_SPLIT_RE.split(text)
        # The unterminated tail waits for the rest of its line ("" when the chunk ended a line).
        self._buffer = lines.pop()
        if len(self._buffer) > 256:
            self._buffer = ""
        now = self._clock()
        saw_notice = False
        only_notices = True
        for line in lines:
            parsed = parse_notice(line)
            if parsed is not None:
                saw_notice = True
                self._note(parsed[0], now)
            elif line.strip():
                only_notices = False
        if (
            self._buffer
            and parse_notice(self._buffer) is None
            and not _could_be_notice(self._buffer)
        ):
            only_notices = False
        return saw_notice and only_notices

    def paused_s(self, now: Optional[float] = None) -> float:
        """Parked seconds so far, each park capped at ``cap_s``."""
        if not self.enabled:
            return 0.0
        paused = self._paused
        if self._parked_since is not None:
            now = self._clock() if now is None else now
            paused += min(self.cap_s, max(0.0, now - self._parked_since))
        return paused


def _could_be_notice(prefix: str) -> bool:
    stripped = prefix.lstrip()
    if not stripped.startswith(":"):
        return False
    body = stripped[1:].lstrip()
    return any(
        word.startswith(body) or body.startswith(word)
        for word in ("preempted", "resumed", "recomputed", "preempt-keepalive")
    )
