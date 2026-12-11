# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Why a worker died without a traceback, on Linux: OOM kills in Studio's own memory cgroup and NVIDIA
Xid lines in the kernel log. Sampled once at spawn and once after an unexpected exit, never during a
run. Anything unreadable (no cgroup v2/v1 counter, restricted dmesg, no journal access) is silently
skipped, so the exit message only gains a sentence when there is evidence for it."""

from __future__ import annotations

import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from utils.host_memory import CGROUP_ROOT, PROC_SELF_CGROUP

# memory.events (v2): oom_group_kill exists on 5.17+. memory.oom_control (v1): oom_kill on 4.13+.
_V2_KEYS = ("oom_kill", "oom_group_kill")
_V1_KEYS = ("oom_kill",)
# Kernel log reads are bounded: one short subprocess each, capped output, only after an unexpected exit.
_KERNEL_LOG_TIMEOUT_S = 3.0
_KERNEL_LOG_MAX_BYTES = 2 * 1024 * 1024
# printk and journal clocks can lag the wall clock a little; Xids just before spawn are not this run's.
_WINDOW_SLACK_S = 2.0
_MAX_XID_REPORTS = 3

_XID_RE = re.compile(
    r"NVRM: Xid \(PCI:(?P<domain>[0-9a-fA-F]{4,8}):(?P<bus>[0-9a-fA-F]{2}):(?P<dev>[0-9a-fA-F]{2})"
    r"(?:\.[0-7])?(?P<ctx>[^)]*)\):\s*(?P<code>\d+)(?P<rest>.*)$"
)
_PID_RE = re.compile(r"\bpid=(\d+)")
# "Out of memory: Killed process 1234 (python)" / "Memory cgroup out of memory: Killed process 1234"
# and the one-line summary "oom-kill:constraint=...,task=python,pid=1234,uid=1000".
_OOM_KILLED_RE = re.compile(r"[Oo]ut of memory: Killed process (\d+)\b|oom-kill:.*\bpid=(\d+)\b")
_DMESG_LINE_RE = re.compile(r"^\[\s*(\d+(?:\.\d+)?)\]\s?(.*)$")
_JOURNAL_LINE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s+(.*)$")


@dataclass(frozen = True)
class XidEvent:
    code: int
    pci: tuple[int, str]  # (domain, "BUS:DEV"), upper case
    timestamp: float  # epoch seconds
    pid: Optional[int] = None
    context: str = ""  # MIG instance text such as "GPU-I:05", kept as reported


@dataclass
class ExitBaseline:
    started_at: float
    oom_counters: Optional[dict[str, int]] = None
    gpu_ids: Optional[list[int]] = field(default = None)


def _read_keyed_counters(path: str, keys: Iterable[str]) -> Optional[dict[str, int]]:
    try:
        with open(path, "r", encoding = "utf-8") as f:
            text = f.read(64 * 1024)
    except (OSError, UnicodeDecodeError):
        return None
    wanted = set(keys)
    values: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in wanted:
            try:
                values[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return values or None


def _cgroup_lines(proc_self_cgroup: str) -> list[str]:
    try:
        with open(proc_self_cgroup, "r", encoding = "utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except (OSError, UnicodeDecodeError):
        return []


def _own_dir(root: str, relative: str) -> Optional[str]:
    root = os.path.abspath(root)
    current = os.path.normpath(os.path.join(root, relative.lstrip("/")))
    try:
        if os.path.commonpath((root, current)) != root:
            return None
    except ValueError:
        return None
    return current


def oom_kill_counters(
    cgroup_root: Optional[str] = None, proc_self_cgroup: Optional[str] = None
) -> Optional[dict[str, int]]:
    """OOM kill counters of this process's own memory cgroup (the worker inherits it), or None.

    v2 ``memory.events`` counts processes in the cgroup and its descendants killed by any OOM killer,
    host-wide or limit-driven. Ancestors are not read: their counters include unrelated siblings."""
    if not sys.platform.startswith("linux") and cgroup_root is None:
        return None
    cgroup_root = CGROUP_ROOT if cgroup_root is None else cgroup_root
    proc_self_cgroup = PROC_SELF_CGROUP if proc_self_cgroup is None else proc_self_cgroup
    lines = _cgroup_lines(proc_self_cgroup)
    v2_relative = next((line[3:] for line in lines if line.startswith("0::")), None)
    if v2_relative is not None:
        directory = _own_dir(cgroup_root, v2_relative)
        if directory is not None:
            values = _read_keyed_counters(os.path.join(directory, "memory.events"), _V2_KEYS)
            if values is not None:
                return {f"v2:{key}": value for key, value in values.items()}
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            directory = _own_dir(os.path.join(cgroup_root, "memory"), parts[2])
            if directory is None:
                return None
            values = _read_keyed_counters(os.path.join(directory, "memory.oom_control"), _V1_KEYS)
            if values is not None:
                return {f"v1:{key}": value for key, value in values.items()}
            return None
    return None


def oom_kill_delta(
    before: Optional[dict[str, int]], after: Optional[dict[str, int]]
) -> Optional[int]:
    """Largest counter increase between two samples; None when either is missing or they disagree on
    which file was read (a cgroup move between spawn and exit is no evidence)."""
    if not before or not after:
        return None
    shared = set(before) & set(after)
    if not shared:
        return None
    return max(after[key] - before[key] for key in shared)


def normalize_pci(bus_id: str) -> Optional[tuple[int, str]]:
    """'00000000:3B:00.0' (nvidia-smi) / '0000:3b:00' (Xid) -> (domain, '3B:00')."""
    domain, sep, rest = (bus_id or "").strip().partition(":")
    if not sep:
        return None
    rest = rest.split(".", 1)[0].upper()
    if not re.fullmatch(r"[0-9A-F]{2}:[0-9A-F]{2}", rest):
        return None
    try:
        return int(domain, 16), rest
    except ValueError:
        return None


def parse_xid_line(message: str, timestamp: float) -> Optional[XidEvent]:
    match = _XID_RE.search(message)
    if match is None:
        return None
    pid_match = _PID_RE.search(match.group("rest"))
    return XidEvent(
        code = int(match.group("code")),
        pci = (int(match.group("domain"), 16), f"{match.group('bus')}:{match.group('dev')}".upper()),
        timestamp = timestamp,
        pid = int(pid_match.group(1)) if pid_match else None,
        context = match.group("ctx").strip(),
    )


def parse_kernel_log(text: str, *, boot_epoch: Optional[float] = None) -> list[tuple[float, str]]:
    """``(epoch, message)`` from ``journalctl -o short-unix`` lines or, given ``boot_epoch``, plain
    ``dmesg`` lines (seconds since boot). Lines without a timestamp are dropped."""
    out = []
    for line in (text or "").splitlines():
        if boot_epoch is not None:
            match = _DMESG_LINE_RE.match(line)
            if match:
                out.append((boot_epoch + float(match.group(1)), match.group(2)))
            continue
        match = _JOURNAL_LINE_RE.match(line)
        if match:
            out.append((float(match.group(1)), match.group(2)))
    return out


def xid_events(
    lines: Iterable[tuple[float, str]],
    *,
    start: float,
    end: float,
    gpus: Optional[set[tuple[int, str]]] = None,
) -> list[XidEvent]:
    """Xid records inside [start - slack, end + slack], on ``gpus`` when known (else on any card)."""
    events = []
    seen = set()
    for timestamp, message in lines:
        if timestamp < start - _WINDOW_SLACK_S or timestamp > end + _WINDOW_SLACK_S:
            continue
        event = parse_xid_line(message, timestamp)
        if event is None or (gpus is not None and event.pci not in gpus):
            continue
        key = (event.code, event.pci, event.pid, event.context)
        if key in seen:
            continue
        seen.add(key)
        events.append(event)
    return events


def oom_killed_pids(lines: Iterable[tuple[float, str]], *, start: float, end: float) -> set[int]:
    pids = set()
    for timestamp, message in lines:
        if timestamp < start - _WINDOW_SLACK_S or timestamp > end + _WINDOW_SLACK_S:
            continue
        match = _OOM_KILLED_RE.search(message)
        if match:
            pids.add(int(match.group(1) or match.group(2)))
    return pids


def _run_quietly(argv: list[str]) -> Optional[str]:
    """stdout of an unprivileged read, or None when it is missing, refused, or slow."""
    if shutil.which(argv[0]) is None:
        return None
    env = {key: value for key, value in os.environ.items() if not key.startswith("LC_")}
    env["LC_ALL"] = "C"
    env["SYSTEMD_PAGER"] = ""
    try:
        from utils.native_path_leases import child_env_without_native_path_secret
        env = child_env_without_native_path_secret(env)
    except Exception:
        pass
    try:
        proc = subprocess.Popen(
            argv,
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            env = env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # Keep only the tail while reading, so a large journal never sits in memory whole.
    tail = bytearray()
    deadline = time.monotonic() + _KERNEL_LOG_TIMEOUT_S
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    return None
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                tail += chunk
                if len(tail) > _KERNEL_LOG_MAX_BYTES:
                    del tail[: len(tail) - _KERNEL_LOG_MAX_BYTES]
        returncode = proc.wait(timeout = max(deadline - time.monotonic(), 0.1))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout = 1)
            except subprocess.SubprocessError:
                pass
        proc.stdout.close()
    if returncode != 0 or not tail:
        return None
    return bytes(tail).decode("utf-8", errors = "replace")


def read_kernel_log(start: float) -> list[tuple[float, str]]:
    """Kernel messages since ``start`` that this user may read without privileges; [] otherwise."""
    lines: list[tuple[float, str]] = []
    since = f"@{int(max(start - _WINDOW_SLACK_S, 0))}"
    journal = _run_quietly(
        ["journalctl", "-k", "-q", "--no-pager", "-o", "short-unix", "--since", since]
    )
    if journal:
        # short-unix keeps the host and "kernel:" prefix; the Xid / OOM patterns search past it.
        lines.extend(parse_kernel_log(journal))
    dmesg = _run_quietly(["dmesg"])
    if dmesg:
        try:
            # printk stamps are seconds since boot on a clock close to CLOCK_MONOTONIC.
            boot_epoch = time.time() - time.clock_gettime(time.CLOCK_MONOTONIC)
        except (AttributeError, OSError):
            boot_epoch = None
        if boot_epoch is not None:
            lines.extend(parse_kernel_log(dmesg, boot_epoch = boot_epoch))
    return lines


def capture_baseline(
    gpu_ids: Optional[Iterable[int]] = None,
    *,
    counters: Optional[Callable[[], Optional[dict[str, int]]]] = None,
) -> Optional[ExitBaseline]:
    """Spawn-time sample: two small file reads on Linux, nothing elsewhere."""
    if not sys.platform.startswith("linux") and counters is None:
        return None
    try:
        sample = (counters or oom_kill_counters)()
    except Exception:
        sample = None
    ids = None
    if gpu_ids is not None:
        try:
            ids = [int(index) for index in gpu_ids]
        except (TypeError, ValueError):
            ids = None
    return ExitBaseline(started_at = time.time(), oom_counters = sample, gpu_ids = ids)


def _gpu_bus_ids(gpu_ids: Optional[list[int]]) -> Optional[set[tuple[int, str]]]:
    """PCI ids of the worker's physical GPUs (nvidia-smi rows), or None when they cannot be named."""
    if not gpu_ids:
        return None
    try:
        from utils.hardware import nvidia
        bus_ids = nvidia.get_pci_bus_ids()
    except Exception:
        return None
    out = set()
    for index in gpu_ids:
        domain_rest = bus_ids.get(index)
        if domain_rest is None:
            return None
        key = normalize_pci(f"{domain_rest[0]:x}:{domain_rest[1]}")
        if key is None:
            return None
        out.add(key)
    return out


def _gib(mib: Optional[int]) -> Optional[str]:
    return None if mib is None else f"{mib / 1024:.1f} GiB"


def host_ram_summary() -> str:
    try:
        from utils.host_memory import cgroup_limit_mib, system_available_mib, system_total_mib
        available, total, limit = system_available_mib(), system_total_mib(), cgroup_limit_mib()
    except Exception:
        return ""
    parts = []
    if available is not None and total is not None:
        parts.append(f"{_gib(available)} available of {_gib(total)} now")
    elif total is not None:
        parts.append(f"{_gib(total)} total")
    if limit is not None and (total is None or limit < total):
        parts.append(f"Studio's memory limit is {_gib(limit)}")
    return "; ".join(parts)


def _format_pci(pci: tuple[int, str]) -> str:
    return f"{pci[0]:04X}:{pci[1]}"


def describe_exit(
    *,
    exitcode,
    pid,
    oom_delta: Optional[int],
    oom_pids: Optional[set[int]] = None,
    xids: Optional[list[XidEvent]] = None,
    ram_summary: str = "",
) -> str:
    """Sentences to append to the exit message; "" when nothing points at a cause."""
    sentences = []
    killed = exitcode == -signal.SIGKILL
    pid_named = bool(oom_pids) and pid is not None and pid in oom_pids
    if killed and ((oom_delta or 0) > 0 or pid_named):
        detail = []
        if (oom_delta or 0) > 0:
            kills = (
                "an out-of-memory kill" if oom_delta == 1 else f"{oom_delta} out-of-memory kills"
            )
            detail.append(f"{kills} in Studio's memory cgroup during the run")
        if pid_named:
            detail.append("the kernel log names this process")
        sentence = (
            "The OS killed training because it ran out of memory (" + ", ".join(detail) + ")."
        )
        if ram_summary:
            sentence += f" Host RAM: {ram_summary}."
        sentence += " Try a smaller model or batch size, or close other programs using RAM."
        sentences.append(sentence)
    for event in (xids or [])[:_MAX_XID_REPORTS]:
        where = _format_pci(event.pci)
        if event.context:
            where += f" {event.context}"
        stamp = time.strftime("%H:%M:%S", time.localtime(event.timestamp))
        owner = f", pid {event.pid}" if event.pid is not None else ""
        sentences.append(
            f"The NVIDIA driver reported Xid {event.code} on GPU {where} at {stamp}{owner} "
            "during this run; this can be a GPU or driver fault."
        )
    return " ".join(sentences)


def explain_worker_exit(
    baseline: Optional[ExitBaseline],
    pid,
    exitcode,
    *,
    counters: Optional[Callable[[], Optional[dict[str, int]]]] = None,
    kernel_log: Optional[Callable[[float], list[tuple[float, str]]]] = None,
    gpu_bus_ids: Optional[Callable[[Optional[list[int]]], Optional[set]]] = None,
    ram_summary: Optional[Callable[[], str]] = None,
) -> str:
    """Exit-time sample against ``baseline``; "" off Linux, without a baseline, or without evidence."""
    if baseline is None:
        return ""
    end = time.time()
    try:
        after = (counters or oom_kill_counters)()
    except Exception:
        after = None
    delta = oom_kill_delta(baseline.oom_counters, after)
    try:
        lines = (kernel_log or read_kernel_log)(baseline.started_at)
    except Exception:
        lines = []
    oom_pids = oom_killed_pids(lines, start = baseline.started_at, end = end) if lines else set()
    xids: list[XidEvent] = []
    if lines and any("NVRM: Xid" in message for _, message in lines):
        try:
            gpus = (gpu_bus_ids or _gpu_bus_ids)(baseline.gpu_ids)
        except Exception:
            gpus = None
        xids = xid_events(lines, start = baseline.started_at, end = end, gpus = gpus)
    killed = exitcode == -signal.SIGKILL
    summary = ""
    if killed and ((delta or 0) > 0 or (pid in oom_pids)):
        try:
            summary = (ram_summary or host_ram_summary)()
        except Exception:
            summary = ""
    return describe_exit(
        exitcode = exitcode,
        pid = pid,
        oom_delta = delta,
        oom_pids = oom_pids,
        xids = xids,
        ram_summary = summary,
    )
