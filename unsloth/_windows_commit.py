# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Integrated-GPU memory counts against Windows' commit limit, which CUDA's free bytes ignore, also inside WSL2."""

import functools
import os
import platform
import sys
import threading
import time

__all__ = ["ask_windows_early", "on_windows_pc", "return_cached_memory", "spare_gpu_bytes"]

_KEEP_FREE = 4 << 30
# One batch of a new length took 10.6 GiB more here (Qwen3.5-4B, 2 x 2048 tokens), and 13.2 without Triton, where a
# step holds twice as much: half of what the largest step held counts too.
_ROOM = 12 << 30
_WORTH_RETURNING = 1 << 30
_PROCESS = os.getpid()


@functools.lru_cache(maxsize = None)
def _in_wsl():
    return sys.platform == "linux" and "microsoft" in platform.release().lower()


def on_windows_pc():
    """Windows itself, or Linux in WSL2."""
    return sys.platform == "win32" or _in_wsl()


@functools.lru_cache(maxsize = None)
def _charged_to_windows(device):
    if not on_windows_pc() or os.environ.get("UNSLOTH_WINDOWS_COMMIT_LIMIT", "1").strip() == "0":
        return False
    try:
        import torch

        if getattr(torch.version, "hip", None):
            return False
        index = device if device is None or isinstance(device, int) else torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        return bool(getattr(torch.cuda.get_device_properties(index), "is_integrated", 0))
    except Exception:
        return False


def _vm_used_bytes():
    """RAM that the WSL2 VM has touched; its file cache counts, Windows gave that memory too."""
    values = {}
    with open("/proc/meminfo", encoding = "utf-8") as file:
        for line in file:
            name, _, rest = line.partition(":")
            if name in ("MemTotal", "MemFree"):
                values[name] = int(rest.split()[0]) * 1024
    return values["MemTotal"] - values["MemFree"]


def _is_worker():
    """A fork, a worker of a data loader or pool, or a spawned process that still imports the script. A spawned process
    that trains is none of them: Studio starts one for each training."""
    if os.getpid() != _PROCESS:
        return True
    loader = getattr(sys.modules.get("torch.utils.data"), "get_worker_info", None)
    if loader is not None and loader() is not None:
        return True
    for name in ("multiprocessing.process", "multiprocess.process"):
        current = getattr(sys.modules.get(name), "current_process", None)
        process = current() if current is not None else None
        if "PoolWorker" in getattr(process, "name", "") or getattr(process, "_inheriting", False):
            return True
    return False


class _WindowsFromWSL:
    """What Windows can still allocate, seen from WSL2. Only a Windows program can tell, which takes about half a second, so
    it is asked in the background now and then, and the memory this process and the VM took since then is subtracted.
    RAM the VM frees does not go back to Windows at once, so a plan for a whole training waits for a new answer."""

    WAIT = 10.0
    REFRESH = 20.0
    FRESH = 2.0
    TIMEOUT = 60.0
    # Of the memory CUDA reports (RAM plus what Windows may share again, 1.7 times the RAM on an RTX Spark).
    SHARE = 0.4
    COMMAND = "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"

    def __init__(self):
        self.lock = threading.Lock()
        self.answered = threading.Event()  # the last question has its answer, or failed
        self.reading = None  # bytes Windows had, bytes torch held, bytes the VM used
        self.asked = None
        self.asking = self.failed = False
        self.lost = (
            False  # a question failed: what other programs took since the reading is unknown
        )

    @staticmethod
    def _held(device):
        import torch
        return int(torch.cuda.memory_reserved(device))

    @staticmethod
    def _start():
        import shutil
        import subprocess

        program = shutil.which("powershell.exe") or (
            "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        # Never -WindowStyle: it would act on the user's own terminal, whose console this call shares.
        return subprocess.Popen(
            [program, "-NoProfile", "-NonInteractive", "-Command", _WindowsFromWSL.COMMAND],
            stdin = subprocess.DEVNULL,
            stdout = subprocess.PIPE,
            stderr = subprocess.DEVNULL,
            cwd = "/mnt/c" if os.path.isdir("/mnt/c") else "/",
        )

    def _ask(self, meanwhile):
        """The answer in bytes; `meanwhile` is called every 20 ms until it is there."""
        import subprocess

        program, deadline = self._start(), time.monotonic() + self.TIMEOUT
        while True:
            meanwhile()
            try:
                answer, _ = program.communicate(timeout = 0.02)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() > deadline:
                    program.kill()
                    raise
        meanwhile()
        return int(answer.split()[0]) * 1024

    def _run(self, device):
        try:
            # Windows answers for some moment in between. The least that was held meanwhile is subtracted: memory
            # given back during the question would otherwise count twice.
            seen = []
            windows = self._ask(lambda: seen.append((self._held(device), _vm_used_bytes())))
            self.reading = (windows, min(held for held, _ in seen), min(vm for _, vm in seen))
        except Exception:
            self.failed = self.lost = True
        finally:
            self.asking = False
            self.answered.set()

    def ask(
        self,
        device,
        older_than = REFRESH,
    ):
        if _is_worker():  # before any lock: a fork may have copied it while it was held
            self.failed = True
            return
        with self.lock:
            now = time.monotonic()
            if self.asking or self.failed:
                return
            if self.asked is not None and now - self.asked < older_than:
                return
            self.asked, self.asking = now, True
            self.answered.clear()
        threading.Thread(
            target = self._run, args = (device,), name = "unsloth-windows-memory", daemon = True
        ).start()

    def available(
        self,
        device,
        fresh = False,
    ):
        self.ask(device, self.FRESH if fresh else self.REFRESH)
        if (fresh or self.reading is None) and not self.failed:
            left = self.WAIT - (time.monotonic() - self.asked)
            self.answered.wait(max(0.0, left))
        reading, lost, limits = self.reading, self.lost, []
        if reading is None or lost:
            import torch
            free, total = torch.cuda.mem_get_info(device)
            limits.append(int(self.SHARE * total) - (total - free) - _vm_used_bytes())
        if reading is not None:
            windows, held, vm = reading
            limits.append(windows - (self._held(device) - held) - max(0, _vm_used_bytes() - vm))
        return min(limits)


_FROM_WSL = _WindowsFromWSL()


def ask_windows_early(device = None):
    """At a model's load, so that the first training step finds the answer."""
    try:
        if _in_wsl() and _charged_to_windows(device):
            _FROM_WSL.ask(device)
    except Exception:
        pass


def _windows_can_allocate(device = None, fresh = False):
    """ullAvailPageFile: bytes that Windows still lets programs allocate, RAM and page file together."""
    if _in_wsl():
        return _FROM_WSL.available(device, fresh)
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in (
                "ullTotalPhys",
                "ullAvailPhys",
                "ullTotalPageFile",
                "ullAvailPageFile",
                "ullTotalVirtual",
                "ullAvailVirtual",
                "ullAvailExtendedVirtual",
            )
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullAvailPageFile)


def spare_gpu_bytes(
    free,
    device = None,
    cached = False,
):
    """Caps `free` at Windows' allowance; `cached` adds torch's granted unused blocks. Speed-only: loads may exceed it."""
    if not _charged_to_windows(device):
        return free
    try:
        limit = _windows_can_allocate(device, fresh = cached) - _KEEP_FREE
        if cached:
            import torch
            limit += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return max(0, min(int(free), limit))
    except Exception:
        return free


def return_cached_memory(device = None):
    if not _charged_to_windows(device):
        return False
    try:
        import torch

        step = torch.cuda.max_memory_allocated(device) - torch.cuda.memory_allocated(device)
        if _windows_can_allocate(device) >= _KEEP_FREE + max(_ROOM, step // 2):
            return False
        if (
            torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            < _WORTH_RETURNING
        ):
            return False
        torch.cuda.empty_cache()
        return True
    except Exception:
        return False
