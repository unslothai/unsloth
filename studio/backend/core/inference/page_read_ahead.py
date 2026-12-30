# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read-ahead for the last Images/Video load; standard library only, as the page opens before heavy imports."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

ENV = "UNSLOTH_STUDIO_PAGE_READ_AHEAD"
_FORMAT = 2
_BLOCK_BYTES = 8 << 20
_CHECK_BYTES = 256 << 20
_MIN_BYTES = 256 << 20
# Free RAM the reading leaves alone, whatever half of it would allow.
_KEEP_FREE_MIB = 8192
# Where cache state is unknown (Windows): a first part read faster than a drive can deliver is already in RAM.
_PROBE_BYTES = 512 << 20
_RAM_BYTES_PER_S = 6 << 30
# How long the reader waits to hear whether a started load wants the same files (not on Linux).
_SAME_FILES_WAIT_S = 60.0
# Any "fuse.*" counts too (sshfs, rclone, s3fs ...).
_NETWORK_FILESYSTEMS = frozenset(
    ("nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "fuse", "ceph", "afs", "lustre", "zfs")
)


class _Load:
    """One load's file list, carried by its thread so a stopped load still running can't add to the next one's."""

    def __init__(self, kind: str, account: str) -> None:
        self.kind = kind
        self.account = account
        self.files: list[str] = []
        self.loaded = False
        self.speed_off = False
        self.no_checks = False


_lock = threading.Lock()
_mine: ContextVar[Optional[_Load]] = ContextVar("page_read_ahead_load", default = None)
_latest: Optional[_Load] = None
_reader: Optional["_Reader"] = None
_said: set[str] = set()


def enabled() -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
    # macOS: not measured
    return sys.platform != "darwin" and raw not in ("0", "false", "no", "off")


def _record_path(kind: str, account: str) -> Path:
    from utils.paths.storage_roots import cache_root
    name = hashlib.sha256(account.encode()).hexdigest()[:16]
    return cache_root() / "page_read_ahead" / f"{kind}-{name}.json"


def _account_here() -> str:
    from utils.account_context import current_account_id
    return str(current_account_id())


def may_start() -> bool:
    return enabled() and _reader is None and _latest is None


def load_started(kind: str) -> None:
    global _latest
    load = _Load(kind, _account_here())
    _mine.set(load)
    with _lock:
        _latest = load
        reader = _reader
    if reader is not None:
        reader.make_way(load.account)


def speed_chosen(mode: Optional[str]) -> None:
    load = _mine.get()
    if load is not None:
        load.speed_off = str(mode or "").strip().lower() == "off"


def needed_no_checks() -> None:
    load = _mine.get()
    if load is not None:
        load.no_checks = True


def last_needed_no_checks(account: Optional[str] = None) -> bool:
    account = _account_here() if account is None else account
    said = []
    for kind in ("images", "video"):
        try:
            record = json.loads(_record_path(kind, account).read_text(encoding = "utf-8"))
            said.append(record.get("no_checks") is True)
        except FileNotFoundError:
            continue
        except Exception:  # noqa: BLE001
            said.append(False)
    return bool(said) and all(said)


def last_speed_off(account: Optional[str] = None) -> bool:
    account = _account_here() if account is None else account
    for kind in ("images", "video"):
        with contextlib.suppress(Exception):
            if json.loads(_record_path(kind, account).read_text(encoding = "utf-8")).get("speed_off"):
                return True
    return False


def note(paths: Iterable[Any]) -> None:
    try:
        load = _mine.get()
        if load is None:
            return
        new = []
        for path in paths:
            real = os.path.realpath(path) if path else ""
            if real and real not in load.files and real not in new and os.path.isfile(real):
                new.append(real)
        load.files.extend(new)
        reader = _reader
        if reader is not None and load is _latest:
            reader.load_reads(new)
        if load.loaded and new:
            _save(load)
    except Exception:  # noqa: BLE001 - only a list for the next start
        pass


def loaded(kind: str) -> None:
    load = _mine.get()
    if load is None or load.kind != kind:
        return
    load.loaded = True
    _save(load)


def forget(account: str) -> None:
    for kind in ("images", "video"):
        with contextlib.suppress(OSError):
            _record_path(kind, account).unlink()


def _stamp(path: str) -> list:
    found = os.stat(path)
    return [found.st_size, found.st_mtime_ns]


def _save(load: _Load) -> None:
    if not enabled():
        return
    try:
        rows = [[path, *_stamp(path)] for path in load.files]
        target = _record_path(load.kind, load.account)
        if not rows:
            return
        target.parent.mkdir(parents = True, exist_ok = True)
        handle, name = tempfile.mkstemp(dir = target.parent, suffix = ".tmp")
        try:
            with os.fdopen(handle, "w", encoding = "utf-8") as out:
                json.dump(
                    {
                        "format": _FORMAT,
                        "files": rows,
                        "speed_off": load.speed_off,
                        "no_checks": load.no_checks,
                    },
                    out,
                )
            os.replace(name, target)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(name)
            raise
    except Exception:  # noqa: BLE001 - the next start reads nothing ahead
        pass


def loaded_within(days: float) -> bool:
    """Whether any account of this install finished an image or video load in that time."""
    now = time.time()
    with contextlib.suppress(OSError):
        for record in _record_path("images", "").parent.glob("*.json"):
            if now - record.stat().st_mtime <= days * 86400:
                return True
    return False


def recorded_files(kind: str, account: Optional[str] = None) -> list[str]:
    try:
        target = _record_path(kind, _account_here() if account is None else account)
        data = json.loads(target.read_text(encoding = "utf-8"))
        if data.get("format") != _FORMAT:
            return []
        same = []
        for path, *stamp in data["files"]:
            with contextlib.suppress(OSError):
                if _stamp(path) == stamp:
                    same.append(path)
        return same
    except Exception:  # noqa: BLE001 - no list yet
        return []


def _on_battery() -> bool:
    try:
        import psutil
        battery = psutil.sensors_battery()
        return battery is not None and battery.power_plugged is False
    except Exception:  # noqa: BLE001 - no battery to ask
        return False


def _linux_mount(path: str) -> tuple[str, str]:
    best, source, kind = "", "", ""
    with open("/proc/self/mounts", encoding = "utf-8", errors = "replace") as mounts:
        for line in mounts:
            parts = line.split()
            mount = parts[1].replace("\\040", " ")
            inside = path == mount or path.startswith(mount.rstrip("/") + "/")
            if inside and len(mount) >= len(best):
                best, source, kind = mount, parts[0], parts[2]
    return source, kind


def _linux_drive_is_fast(path: str) -> bool:
    from .diffusion_fast_load import _on_rotational_disk, _rotational

    source, kind = _linux_mount(path)
    if kind in _NETWORK_FILESYSTEMS or kind.startswith("fuse.") or _on_rotational_disk(path):
        return False
    # btrfs files carry a device number sysfs does not know; the mounted device answers
    with contextlib.suppress(OSError):
        if source.startswith("/dev/"):
            return not _rotational(os.stat(source).st_rdev)
    return True


def _windows_drive_is_fast(path: str) -> bool:
    import ctypes
    from ctypes import wintypes

    drive = os.path.splitdrive(path)[0]
    if len(drive) != 2:  # a network share
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error = True)
    if kernel.GetDriveTypeW(drive + "\\") != 3:  # DRIVE_FIXED
        return False
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.DeviceIoControl.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    # no access rights asked: works without administrator
    volume = kernel.CreateFileW("\\\\.\\" + drive, 0, 3, None, 3, 0, None)
    if volume in (None, ctypes.c_void_p(-1).value):
        return False
    try:
        query = (ctypes.c_uint32 * 3)(7, 0, 0)  # StorageDeviceSeekPenaltyProperty
        answer = (ctypes.c_uint32 * 3)()  # version, size, seek penalty (one byte)
        got = wintypes.DWORD()
        done = kernel.DeviceIoControl(
            volume, 0x2D1400, query, 12, answer, 12, ctypes.byref(got), None
        )
        return bool(done) and got.value >= 9 and (answer[2] & 0xFF) == 0
    finally:
        kernel.CloseHandle(volume)


def _drive_is_fast(path: str) -> bool:
    """Reading ahead on a hard disk or network drive slows down everything else."""
    try:
        if sys.platform == "win32":
            return _windows_drive_is_fast(path)
        return _linux_drive_is_fast(path)
    except Exception:  # noqa: BLE001 - unknown: leave the disk alone
        return False


def _lowest_priority() -> None:
    with contextlib.suppress(Exception):
        import ctypes

        if sys.platform == "win32":
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentThread.restype = ctypes.c_void_p
            kernel.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
            kernel.SetThreadPriority(
                kernel.GetCurrentThread(), 0x10000
            )  # THREAD_MODE_BACKGROUND_BEGIN
            return
        thread = threading.get_native_id()
        os.setpriority(os.PRIO_PROCESS, thread, 19)
        _set_io_priority(thread, _IO_IDLE)


_IO_IDLE = 3 << 13


def _set_io_priority(thread: int, value: int) -> None:
    import ctypes
    import platform

    number = {"x86_64": 251, "aarch64": 30}.get(platform.machine())
    if number is not None:
        ctypes.CDLL(None).syscall(number, 1, thread, value)  # ioprio_set


def _nice_can_be_undone() -> bool:
    """Linux lets most users only lower a priority, never raise it again. Tried on a thread of its own."""
    answer: list[bool] = []

    def attempt() -> None:
        with contextlib.suppress(OSError):
            thread = threading.get_native_id()
            was = os.getpriority(os.PRIO_PROCESS, thread)
            os.setpriority(os.PRIO_PROCESS, thread, was + 1)
            os.setpriority(os.PRIO_PROCESS, thread, was)
            answer.append(True)

    worker = threading.Thread(target = attempt, name = "nice-check", daemon = True)
    worker.start()
    worker.join()
    return bool(answer)


def low_priority_until_needed() -> Callable[[], None]:
    """For work that a request may have to wait for, such as an import. Lowers this thread as far as
    it can be undone; the result undoes it, from any thread."""
    thread = threading.get_native_id()
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenThread.restype = ctypes.c_void_p
        kernel.OpenThread.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]

        # Not the background mode: only the thread itself could end that.
        def set_to(priority: int) -> None:
            handle = kernel.OpenThread(0x0020, 0, thread)  # THREAD_SET_INFORMATION
            if handle:
                kernel.SetThreadPriority(handle, priority)
                kernel.CloseHandle(handle)

        with contextlib.suppress(Exception):
            set_to(-15)  # THREAD_PRIORITY_IDLE
        return lambda: set_to(0)
    if not sys.platform.startswith("linux"):
        return lambda: None
    was = os.getpriority(os.PRIO_PROCESS, thread)
    lowered = _nice_can_be_undone()
    with contextlib.suppress(Exception):
        if lowered:
            os.setpriority(os.PRIO_PROCESS, thread, 19)
        _set_io_priority(thread, _IO_IDLE)

    def undo() -> None:
        with contextlib.suppress(Exception):
            _set_io_priority(thread, 0)
            if lowered:
                os.setpriority(os.PRIO_PROCESS, thread, was)

    return undo


def _chat_needs_the_pc() -> bool:
    """Only asks modules that are already imported."""
    try:
        llama = sys.modules.get("core.inference.llama_cpp")
        if llama is not None and llama.chat_load_active():
            return True
        chat = sys.modules.get("core.inference.orchestrator")
        backend = chat.peek_inference_backend() if chat is not None else None
        slots = sys.modules.get("core.inference.model_slots")
        if getattr(backend, "loading_models", None) or (slots is not None and slots.any_loading()):
            return True
        active = sys.modules.get("state.active_generations")
        return active is not None and active.count() > 0
    except Exception:  # noqa: BLE001 - unknown: go on
        return False


def _training_needs_the_pc() -> bool:
    try:
        training = sys.modules.get("core.training.training")
        backend = getattr(training, "_training_backend", None)
        if backend is not None and backend.is_training_active():
            return True
        lora = sys.modules.get("core.training.diffusion_training_service")
        service = getattr(lora, "_service", None)
        return service is not None and service.is_active()
    except Exception:  # noqa: BLE001 - unknown: go on
        return False


def _busy() -> str:
    if _chat_needs_the_pc():
        return "chat needs the PC"
    return "training needs the PC" if _training_needs_the_pc() else ""


def _open_shared(path: str) -> Any:
    """On Windows the file can still be deleted while it is open (not replaced)."""
    if sys.platform != "win32":
        return open(path, "rb", buffering = 0)
    import ctypes
    import msvcrt
    from ctypes import wintypes

    create = ctypes.WinDLL("kernel32", use_last_error = True).CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    # GENERIC_READ; share read, write and delete; OPEN_EXISTING
    handle = create(path, 0x80000000, 7, None, 3, 0x80, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY), "rb", buffering = 0)


def _room_bytes() -> int:
    """The file cache counts as free, so what this reader has read does not lower it."""
    from utils.host_memory import usable_host_ram_mib

    free = usable_host_ram_mib()
    if free is None:
        return 0
    free_bytes = int(free) << 20
    return min(free_bytes // 2, free_bytes - (_KEEP_FREE_MIB << 20))


class _Reader:
    def __init__(self, files: list[str], logger: Any, account: str) -> None:
        self.files = files
        self.account = account
        self.logger = logger
        self.read_bytes = 0
        self.cached_files = 0
        self.ended = ""
        self._stop = threading.Event()
        self._hold = threading.Event()
        self._wanted = threading.Event()
        self.thread = threading.Thread(target = self._run, name = "media-page-read-ahead", daemon = True)

    def make_way(self, account: str) -> None:
        """On Linux the load reads ahead itself and skips what is cached."""
        if sys.platform.startswith("linux") or account != self.account:
            self._stop.set()
            self._wanted.set()
        else:
            self._wanted.clear()
            self._hold.set()

    def load_reads(self, paths: Iterable[str]) -> None:
        if not self._hold.is_set() or not paths:
            return
        if not set(paths) <= set(self.files):
            self._stop.set()
        self._wanted.set()

    def _blocked(self) -> str:
        if self._hold.is_set() and not self._wanted.is_set() and not self._stop.is_set():
            self._wanted.wait(_SAME_FILES_WAIT_S)
            if not self._wanted.is_set():
                return "a load started"
        if self._stop.is_set():
            return "a load started"
        return _busy()

    def _run(self) -> None:
        began = time.perf_counter()
        try:
            _lowest_priority()
            self.ended = self._read()
        except Exception as exc:  # noqa: BLE001 - only a hint
            self.ended = type(exc).__name__  # its text can name a file
        if self.logger is not None:
            self.logger.info(
                "media page: %d file(s) of the last model, %.1f GiB read in %.1f s%s%s",
                len(self.files),
                self.read_bytes / 2**30,
                time.perf_counter() - began,
                f", {self.cached_files} in RAM already" if self.cached_files else "",
                f"; ended: {self.ended}" if self.ended else "",
            )

    def _read(self) -> str:
        from .diffusion_fast_load import _chunk_resident, _residency_map

        buffer = memoryview(bytearray(_BLOCK_BYTES))
        room = _room_bytes()
        checked = 0
        for path in self.files:
            if not _drive_is_fast(path):
                return "not on a local SSD"
            mapped = _residency_map(path)
            try:
                with _open_shared(path) as handle:
                    size = os.fstat(handle.fileno()).st_size
                    at = got_here = 0
                    took = 0.0
                    probed = False
                    while at < size:
                        why = self._blocked()
                        if why:
                            return why
                        want = min(_BLOCK_BYTES, size - at)
                        if mapped is not None and _chunk_resident(mapped, at, want):
                            at += want
                            continue
                        if self.read_bytes - checked >= _CHECK_BYTES:
                            checked = self.read_bytes
                            # another program may have started since
                            room = min(room, _room_bytes())
                        if self.read_bytes + want > room:
                            return "no more free RAM to use"
                        handle.seek(at)
                        began = time.perf_counter()
                        got = handle.readinto(buffer[:want])
                        took += time.perf_counter() - began
                        if not got:
                            break
                        at += got
                        got_here += got
                        self.read_bytes += got
                        if mapped is None and got_here >= _PROBE_BYTES and not probed:
                            probed = True
                            if got_here > _RAM_BYTES_PER_S * took:
                                self.cached_files += 1
                                break
                    if mapped is not None and size and not got_here:
                        self.cached_files += 1
            finally:
                if mapped is not None:
                    mapped.close()
        return ""


def _nothing_read(kind: str, why: str, logger: Any) -> bool:
    if (
        logger is not None and (kind + why) not in _said
    ):  # the page asks for its gallery again and again
        _said.add(kind + why)
        logger.info("media page: nothing read ahead for %s: %s", kind, why)
    return False


def page_opened(
    kind: str,
    logger: Any = None,
    account: Optional[str] = None,
) -> bool:
    """Once per server start; never beside or after a load."""
    global _reader
    if not may_start():
        return False
    account = _account_here() if account is None else account
    files = recorded_files(kind, account)
    if not files:
        return _nothing_read(kind, "no list of an earlier load, or its files changed", logger)
    if sum(_stamp(path)[0] for path in files) < _MIN_BYTES:
        return _nothing_read(kind, "the files are small", logger)
    if _on_battery():
        return _nothing_read(kind, "the computer runs on battery", logger)
    busy = _busy()
    if busy:
        return _nothing_read(kind, busy, logger)
    with _lock:
        if _reader is not None or _latest is not None:
            return False
        reader = _reader = _Reader(files, logger, account)
    reader.thread.start()
    return True
