# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Free pages for a model on a Windows PC whose Radeon shares the PC's memory (Strix Halo).

Windows keeps file pages in RAM after a download until something else needs them. A load that starts then gets its card
memory out of that cache, and the card runs slower on it for as long as the model is loaded: Krea-2 took 57 to 62 s per
picture instead of 31 to 35 s with less than 0.1 GB free, and the usual time with 50 GB free. A card test shows the same
without Studio (int8-size matmul 20 to 50 ms instead of 10). Memory another program gave back is fast again.

So a load first makes sure that enough pages are really free: it drops model files the load does not read from the file
cache (Windows does that when a file is opened unbuffered: 0.07 s per GB, no rights needed, nothing on disk changes), and
takes and gives back the rest (0.3 s per GB, cached pages only)."""

from __future__ import annotations

import os
import stat
import sys
import threading
import time
from typing import Any, Callable, Iterable, Optional

FREE_PAGES_ENV = "UNSLOTH_DIFFUSION_WINDOWS_FREE_PAGES"
_COUNTER = r"\Memory\Free & Zero Page List Bytes"
_MIB = 1024 * 1024
_MIN_FILE_BYTES = 64 * _MIB
# Left for everything else on the PC: pages are only taken from the file cache, never from other programs.
_RESERVE_MIB = 8 * 1024
# A load also reads its files and compiles: Krea-2 used 32 GB of free pages for 18 GB on the card.
_LOAD_FACTOR = 1.25
# Free pages never add up exactly, and taking memory always takes all of it: 3 s for a shortfall of 0.5%.
_CLOSE_ENOUGH = 0.95
_BLOCK_BYTES = 256 * _MIB
_THREADS = 8
# One load at a time: two would each take what is available.
_ROOM_LOCK = threading.Lock()


def enabled() -> bool:
    raw = (os.environ.get(FREE_PAGES_ENV) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def free_pages_mib() -> Optional[int]:
    """MiB on Windows' free and zeroed page lists (the "available" number also counts the file cache), None if unread."""
    try:
        import ctypes
        from ctypes import wintypes

        class Value(ctypes.Structure):
            _fields_ = [("status", wintypes.DWORD), ("large", ctypes.c_longlong)]

        pdh = ctypes.WinDLL("pdh")
        query, counter = ctypes.c_void_p(), ctypes.c_void_p()
        if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)):
            return None
        try:
            if pdh.PdhAddEnglishCounterW(query, _COUNTER, None, ctypes.byref(counter)):
                return None
            value = Value()
            if pdh.PdhCollectQueryData(query) or pdh.PdhGetFormattedCounterValue(
                counter, 0x400, None, ctypes.byref(value)
            ):
                return None
            return int(value.large) // _MIB if value.status in (0, 1) else None
        finally:
            pdh.PdhCloseQuery(query)
    except Exception:  # noqa: BLE001 - no reading: the load goes on as before
        return None


def _memory_status_mib() -> tuple[int, int]:
    """(available RAM, available commit) in MiB."""
    import ctypes
    from ctypes import wintypes

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong)
            for name in (
                "total",
                "avail",
                "page_total",
                "page_avail",
                "v_total",
                "v_avail",
                "v_ext",
            )
        ]

    status = Status()
    status.length = ctypes.sizeof(Status)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.avail) // _MIB, int(status.page_avail) // _MIB


def drop_from_file_cache(path: str) -> bool:
    """Opens ``path`` unbuffered and closes it: Windows then takes its pages out of the file cache. A file some program
    has mapped keeps them."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32")
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    # GENERIC_READ, share read / write / delete, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING
    handle = k32.CreateFileW(path, 0x80000000, 7, None, 3, 0x20000000, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        return False
    k32.CloseHandle(handle)
    return True


def _take_and_give_back(mib: int, stopped: Callable[[], bool] = lambda: False) -> int:
    """Touches one byte per page of ``mib`` MiB and frees it; MiB taken. Free pages go first, then the file cache.
    ``stopped`` is asked four times a second and ends it after the blocks being touched, as does another program that
    needs the reserve meanwhile."""
    import ctypes
    from ctypes import wintypes

    import numpy as np

    k32 = ctypes.WinDLL("kernel32")
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    blocks: list[int] = []
    touched: list[int] = []
    running: list[threading.Thread] = []
    stop = threading.Event()

    def touch(part: list[int]) -> None:
        for address in part:
            if stop.is_set():
                return
            view = (ctypes.c_ubyte * _BLOCK_BYTES).from_address(address)
            np.frombuffer(view, np.uint8)[::4096] = 1
            touched.append(address)

    try:
        for _ in range(mib * _MIB // _BLOCK_BYTES):
            address = k32.VirtualAlloc(
                None, _BLOCK_BYTES, 0x3000, 4
            )  # commit + reserve, read-write
            if not address:
                break
            blocks.append(address)
        for i in range(_THREADS):
            thread = threading.Thread(target = touch, args = (blocks[i::_THREADS],), daemon = True)
            thread.start()
            running.append(thread)
        for thread in running:
            while thread.is_alive():
                thread.join(0.25)
                if not stop.is_set() and (
                    stopped() or min(_memory_status_mib()) < _RESERVE_MIB // 2
                ):
                    stop.set()
    finally:
        # A thread still touching a freed block would crash Studio.
        stop.set()
        for thread in running:
            thread.join()
        for address in blocks:
            k32.VirtualFree(address, 0, 0x8000)
    return len(touched) * _BLOCK_BYTES // _MIB


def _repo_folder(repo: Any) -> str:
    """The Hub cache folder of a repo id, or of a path inside that cache."""
    name = str(repo).replace("\\", "/").lower()
    inside = [part for part in name.split("/") if part.startswith("models--")]
    return inside[0] if inside else "models--" + name.replace("/", "--")


def models_in_use() -> list[str]:
    """Repo ids and files of the models Studio holds or loads now: each llama-server, the Transformers chat model, the
    native image engine and the image and video pipelines (a load names its mirror and hosted files here). Reads loaded
    modules only, starts nothing."""
    found: list[Any] = []

    def ask(module: str, read: Callable[[Any], Iterable[Any]]) -> None:
        loaded = sys.modules.get("core.inference." + module)
        if loaded is None:
            return
        try:
            found.extend(read(loaded))
        except Exception:  # noqa: BLE001 - Windows keeps the pages of a mapped file anyway
            pass

    def pipeline(attr: str) -> Callable[[Any], Iterable[Any]]:
        def read(module: Any) -> Iterable[Any]:
            backend = getattr(module, attr)
            state = getattr(backend, "_state", None)
            return (
                getattr(state, "repo_id", None),
                getattr(state, "base_repo", None),
                *getattr(backend, "loading_repo_ids", tuple)(),
                *getattr(backend, "loaded_repo_ids", tuple)(),
            )

        return read

    ask("llama_cpp", lambda m: [b.gguf_path for b in m._serving_backends_snapshot() if b.is_active])
    ask("orchestrator", lambda m: [getattr(m._inference_backend, "active_model_name", None)])
    ask("model_slots", lambda m: [slot.orchestrator.active_model_name for slot in m.resident()])
    ask("sd_cpp_backend", pipeline("_sd_cpp_backend"))
    ask("diffusion", pipeline("_diffusion_backend"))
    ask("video", pipeline("_backend"))
    return [str(name) for name in found if name]


def cached_model_files(keep_repos: Iterable[Any]) -> list[str]:
    """Large files of the models in the Hub cache, without the repos this load reads, largest first."""
    from utils.hf_cache_settings import active_hf_hub_cache

    keep = {_repo_folder(repo) for repo in keep_repos if repo}
    found: list[tuple[int, str]] = []
    try:
        folders = [entry for entry in os.scandir(active_hf_hub_cache()) if entry.is_dir()]
    except OSError:
        return []
    for folder in folders:
        name = folder.name.lower()
        # a companion repo (Krea-2-Turbo-FP8 beside Krea-2-Turbo) belongs to the same load
        if not name.startswith("models--") or any(name.startswith(repo) for repo in keep):
            continue
        # Without the right to make symlinks (the Windows default) the files are in snapshots, not in blobs.
        for part in ("blobs", "snapshots"):
            for root, _dirs, names in os.walk(os.path.join(folder.path, part)):
                for file in names:
                    path = os.path.join(root, file)
                    try:
                        info = os.lstat(path)
                    except OSError:
                        continue
                    if (
                        stat.S_ISREG(info.st_mode)
                        and info.st_size >= _MIN_FILE_BYTES
                        and not file.endswith(".incomplete")
                    ):
                        found.append((info.st_size, path))
    return [path for _size, path in sorted(found, reverse = True)]


def make_room(
    need_mib: Optional[int],
    keep_repos: Iterable[Any],
    logger: Any = None,
    stopped: Callable[[], bool] = lambda: False,
) -> Optional[dict]:
    """Frees pages until ``need_mib`` (times ``_LOAD_FACTOR``) are really free or ``stopped()``; what was done, or None
    for nothing. Files of a model in use stay cached. Never raises."""
    if sys.platform != "win32" or not enabled() or not need_mib or int(need_mib) <= 0:
        return None
    while not _ROOM_LOCK.acquire(timeout = 0.25):
        if stopped():
            return None
    try:
        before = free_pages_mib()
        if before is None:
            return None
        needed = int(int(need_mib) * _LOAD_FACTOR)
        want = min(needed, min(_memory_status_mib()) - _RESERVE_MIB)
        if before >= want * _CLOSE_ENOUGH:
            return None
        started = time.perf_counter()
        free, dropped, taken = before, 0, 0
        for path in cached_model_files((*keep_repos, *models_in_use())):
            if stopped():
                break
            if drop_from_file_cache(path):
                dropped += 1
            reading = free_pages_mib()
            free = free if reading is None else reading
            if free >= want:
                break
        if free < want and not stopped():
            # Read again: other programs may have grown while the files were dropped.
            want = min(want, min(_memory_status_mib()) - _RESERVE_MIB)
            if free < want * _CLOSE_ENOUGH:
                taken = _take_and_give_back(want, stopped)
                reading = free_pages_mib()
                free = free if reading is None else reading
        done = {
            "want_mib": want,
            "free_before_mib": before,
            "free_after_mib": free,
            "dropped_files": dropped,
            "taken_mib": taken,
            "seconds": round(time.perf_counter() - started, 2),
        }
        if logger is not None:
            logger.info(
                "diffusion.free_pages: %d MiB of RAM were really free and this load wants %d: opened %d cached model "
                "file(s) to drop them from the file cache, took and gave back %d MiB, %d MiB free now (%.2f s)",
                before,
                want,
                dropped,
                taken,
                free,
                done["seconds"],
            )
        return done
    except Exception as exc:  # noqa: BLE001 - a slower card at worst
        if logger is not None:
            logger.debug("diffusion.free_pages: skipped (%r)", exc)
        return None
    finally:
        _ROOM_LOCK.release()


def make_room_for_load(
    need_mib: Any,
    target: Any,
    keep_repos: Iterable[Any],
    logger: Any = None,
    check: Optional[Callable[[], None]] = None,
) -> Optional[dict]:
    """``make_room`` on a Radeon that shares the PC's memory. ``need_mib``: MiB on the card, or the memory plan;
    ``target``: a device or a load's device target. ``check`` raises once the load is stopped: the step then ends early
    and the error goes to the caller."""
    if sys.platform != "win32" or not enabled():
        return None

    def stopped() -> bool:
        try:
            if check is not None:
                check()
        except Exception:  # noqa: BLE001 - raised again below, after the memory is given back
            return True
        return False

    done = None
    try:
        from .host_pinning import rocm_is_integrated
        if rocm_is_integrated(getattr(target, "torch_device", target)):
            if not isinstance(need_mib, (int, float)):
                need_mib = (getattr(need_mib, "estimates", None) or {}).get("resident_required_mib")
            done = make_room(need_mib, tuple(keep_repos), logger, stopped)
    except Exception:  # noqa: BLE001 - a slower card at worst
        pass
    if done is not None and check is not None:
        check()
    return done
