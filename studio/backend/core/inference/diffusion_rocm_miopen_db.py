# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MIOpen reads MIOPEN_USER_DB_PATH once, at the process's first conv; a later install has no effect there."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Optional

from .rocm_bf16 import is_rocm_torch

MIOPEN_DB_ENV = "UNSLOTH_DIFFUSION_ROCM_MIOPEN_DB"
USER_DB_ENV = "MIOPEN_USER_DB_PATH"
# A user who set any of these runs MIOpen their own way: Studio stays out.
_USER_ENVS = (USER_DB_ENV, "MIOPEN_FIND_MODE", "MIOPEN_FIND_ENFORCE")
TUNED_ARCHES = frozenset({"gfx1151"})
MANIFEST = "manifest.json"
STACK_KEYS = ("arch", "torch", "hip", "miopen", "platform")
_OWNER_ATTR = "_unsloth_miopen_db_owner"
_SHIPPED_MARK = ".unsloth_shipped"

_DB_DIR = Path(__file__).resolve().parent / "rocm_miopen_db"
_LOCK = threading.RLock()
_UNSET = object()
_STARTUP_OWNER = object()
_STATE: dict = {"active": False, "path": None, "snapshot": _UNSET, "owners": set(), "db": None}


def _env() -> str:
    return (os.environ.get(MIOPEN_DB_ENV) or "").strip().lower()


def disabled() -> bool:
    return _env() in ("0", "off", "false", "no")


def _user_owns_miopen() -> bool:
    for k in _USER_ENVS:
        v = os.environ.get(k)
        if v is None:
            continue
        if k == USER_DB_ENV and _STATE["active"] and v == _STATE["path"]:
            continue
        return True
    return False


def _arch(device: Any = None) -> Optional[str]:
    try:
        import torch

        props = torch.cuda.get_device_properties(
            device if device is not None else torch.cuda.current_device()
        )
        name = str(getattr(props, "gcnArchName", "") or "")
        return name.split(":", 1)[0] or None
    except Exception:  # noqa: BLE001
        return None


def _device_count(torch: Any) -> int:
    try:
        return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return 0


def current_stack(arch: str) -> dict:
    import torch
    try:
        miopen = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        miopen = None
    return {
        "arch": str(arch),
        "torch": str(torch.__version__),
        "hip": str(getattr(torch.version, "hip", None)),
        "miopen": str(miopen),
        "platform": sys.platform,
    }


def _manifest(path: Path) -> dict:
    try:
        data = json.loads((path / MANIFEST).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _db_files(path: Path, manifest: dict) -> list:
    names = manifest.get("files") or []
    files = [path / str(n) for n in names if isinstance(n, str) and "/" not in n and "\\" not in n]
    return files if files and all(f.is_file() for f in files) else []


def shipped_db(stack: dict) -> Optional[Path]:
    want = {k: str(stack.get(k)) for k in STACK_KEYS}
    for path in sorted(_DB_DIR.glob(f"{stack.get('arch')}_*")):
        if not path.is_dir():
            continue
        m = _manifest(path)
        have = m.get("stack") if isinstance(m.get("stack"), dict) else {}
        if {k: str(have.get(k)) for k in STACK_KEYS} == want and all(k in have for k in STACK_KEYS):
            if _db_files(path, m):
                return path
    return None


def eligible(device: Any = None) -> tuple:
    if disabled():
        return False, f"{MIOPEN_DB_ENV}=0"
    if _user_owns_miopen():
        return False, "MIOPEN_USER_DB_PATH / MIOPEN_FIND_* set by the user"
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False, "no torch"
    if not is_rocm_torch(torch) or not torch.cuda.is_available():
        return False, "not ROCm"
    arch = _arch(device)
    if arch not in TUNED_ARCHES:
        return False, f"arch {arch} not measured"
    # MIOpen's user db is process-wide: every visible card must share the arch the db was measured on.
    others = {_arch(i) for i in range(_device_count(torch))} - {arch}
    if others:
        return False, f"mixed archs {sorted(map(str, others))} beside {arch}"
    return True, arch


def _digest(files: list) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _materialise(src: Path, manifest: dict) -> Path:
    from .diffusion_compile_cache import cache_root

    files = _db_files(src, manifest)
    dest = cache_root() / "miopen_db" / src.name
    digest = _digest(files)
    mark = dest / _SHIPPED_MARK
    try:
        if mark.read_text(encoding = "utf-8").strip() == digest and all(
            (dest / f.name).is_file() for f in files
        ):
            return dest
    except OSError:
        pass
    dest.mkdir(parents = True, exist_ok = True)
    for f in files:
        tmp = dest / f".{f.name}.{os.getpid()}.tmp"
        # MIOpen parses records line by line: a CRLF checkout must not leave "\r" in the last solver field.
        tmp.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
        os.replace(tmp, dest / f.name)
    mark.write_text(digest + "\n", encoding = "utf-8")
    return dest


def _activate(arch: str, logger: Any = None) -> bool:
    with _LOCK:
        if _STATE["active"]:
            return True
        src = shipped_db(current_stack(arch))
        if src is None:
            return False
        manifest = _manifest(src)
        try:
            dest = _materialise(src, manifest)
        except OSError as exc:
            if logger is not None:
                logger.info(
                    "diffusion.rocm_miopen_db: could not seed %s (%s); MIOpen keeps its own db",
                    src.name,
                    exc,
                )
            return False
        _STATE.update(
            active = True,
            path = str(dest),
            snapshot = os.environ.get(USER_DB_ENV, _UNSET),
            db = src.name,
        )
        os.environ[USER_DB_ENV] = str(dest)
    if logger is not None:
        logger.info(
            "diffusion.rocm_miopen_db: %s convs read the measured MIOpen db %s (%s)",
            arch,
            src.name,
            manifest.get("measured") or "",
        )
    return True


def _restore() -> None:
    # Caller holds _LOCK.
    if _STATE["active"]:
        snap = _STATE["snapshot"]
        if os.environ.get(USER_DB_ENV) == _STATE["path"]:
            if snap is _UNSET:
                os.environ.pop(USER_DB_ENV, None)
            else:
                os.environ[USER_DB_ENV] = snap
    _STATE["owners"].clear()
    _STATE.update(active = False, path = None, snapshot = _UNSET, db = None)


def seed_process(device: Any = None, logger: Any = None) -> bool:
    """Holds a process-level claim so unloading one pipeline does not drop the variable before a later one loads."""
    ok, why = eligible(device)
    if not ok:
        if _STATE["active"] and disabled():
            uninstall(None)
        return False
    with _LOCK:
        if not _activate(why, logger):
            return False
        _STATE["owners"].add(_STARTUP_OWNER)
    return True


def install_for_pipe(
    pipe: Any,
    device: Any = None,
    logger: Any = None,
) -> bool:
    ok, why = eligible(device)
    if not ok:
        if _STATE["active"]:  # A declined load must not inherit an earlier load's db.
            uninstall(None)
        return False
    with _LOCK:
        if not _activate(why, logger):
            return False
        _claim(pipe)
    return True


def _claim(pipe: Any) -> None:
    token = getattr(pipe, _OWNER_ATTR, None)
    if token is None:
        token = object()
        try:
            setattr(pipe, _OWNER_ATTR, token)
        except Exception:  # noqa: BLE001 - untaggable: never released, stays on as before
            return
        root = pipe
        while "_pipe" in getattr(
            root, "__dict__", {}
        ):  # a view: the claim lives on the pipe it wraps
            root = root.__dict__["_pipe"]
        try:
            weakref.finalize(root, _drop, token)
        except TypeError:
            pass
    with _LOCK:
        _STATE["owners"].add(token)


def _drop(token: object) -> None:
    with _LOCK:
        if token not in _STATE["owners"]:
            return
        _STATE["owners"].discard(token)
        if _STATE["active"] and not _STATE["owners"]:
            _restore()


def release(pipe: Any) -> None:
    if pipe is None:
        return
    token = getattr(pipe, _OWNER_ATTR, None)
    if token is None:
        return
    try:
        delattr(pipe, _OWNER_ATTR)
    except Exception:  # noqa: BLE001
        pass
    _drop(token)


def uninstall(pipe: Any = None) -> None:
    with _LOCK:
        _restore()
    if pipe is not None:
        try:
            delattr(pipe, _OWNER_ATTR)
        except Exception:  # noqa: BLE001
            pass


def is_active() -> bool:
    return bool(_STATE["active"])


# Start only once the db is active: a warm-up conv before it would lock the db out for the process.
WARM_ENV = "UNSLOTH_DIFFUSION_ROCM_MIOPEN_WARM"
WARM_THREAD = "unsloth-miopen-warm"
_WARM: dict = {"started": False, "thread": None}
# The signed copy is a 75 to 115 MB download, once. A slow one must not hold up the first image.
SIGN_WAIT_S = 30.0
_SIGNING: dict = {}  # by arch: the page warms GPU 0, the load may pick another card


def _sign_conv_library(device: Any = None) -> Optional[threading.Thread]:
    """MIOpen itself loads MIOpenCKGroupedConv at the first conv, where our import hook cannot swap a refused file.
    Without it Windows shows a notice and half-precision convs are 2.5 to 6 times slower."""
    if sys.platform != "win32":
        return None
    try:
        import torch
        from utils.code_integrity import smart_app_control_is_on
        from utils.wheel_utils import use_signed_copies

        if not is_rocm_torch(torch) or not smart_app_control_is_on():
            return None
        arch = _arch(device)
        if arch is None:
            return None
        with _LOCK:
            if arch not in _SIGNING:
                thread = threading.Thread(
                    target = use_signed_copies,
                    args = (sys.executable, f"rocm_sdk_device_{arch}"),
                    name = "unsloth-miopen-sign",
                    daemon = True,
                )
                thread.start()
                _SIGNING[arch] = thread
            return _SIGNING[arch]
    except Exception:  # noqa: BLE001 - MIOpen then works without the library
        return None


def _warm_conv(device: Any) -> None:
    import torch
    with torch.no_grad():
        x = torch.randn(1, 16, 64, 64, device = device, dtype = torch.bfloat16)
        w = torch.randn(128, 16, 3, 3, device = device, dtype = torch.bfloat16)
        torch.nn.functional.conv2d(x, w, padding = 1)
        torch.cuda.synchronize(device)


def warm_ahead(device: Any = None, logger: Any = None) -> bool:
    """HIP blocks other card work while the libraries load, so warm up before a load needs the card."""
    _sign_conv_library(device)
    try:
        if (
            sys.platform != "win32"
            or _WARM["started"]
            or (os.environ.get(WARM_ENV) or "").strip().lower() == "late"
        ):
            return False
        from .diffusion_speed import ROCM_AUTO_EAGER_ENV, _enable_miopen_immediate

        # Off, an Auto load may drop the tables before its first conv.
        if (os.environ.get(ROCM_AUTO_EAGER_ENV) or "").strip().lower() in (
            "0",
            "off",
            "false",
            "no",
        ):
            return False
        if not seed_process(device, logger):
            return False
        # Without it the conv takes MIOpen's Find path, which leaves the library to the first image.
        if not _enable_miopen_immediate(logger):
            return False
        return start_conv_warmup(device, logger)
    except Exception:  # noqa: BLE001
        return False


def start_conv_warmup(device: Any = None, logger: Any = None) -> bool:
    signing = _sign_conv_library(device)
    try:
        if sys.platform != "win32" or (os.environ.get(WARM_ENV) or "").strip().lower() in (
            "0",
            "off",
            "false",
            "no",
        ):
            return False
        if not is_active():
            return False
        with _LOCK:
            if _WARM["started"]:
                return False
            _WARM["started"] = True
        dev = device if device is not None else "cuda"

        def _run() -> None:
            import time

            if signing is not None:
                signing.join(SIGN_WAIT_S)
            t0 = time.perf_counter()
            try:
                _warm_conv(dev)
            except Exception as exc:  # noqa: BLE001 - the first VAE decode pays the load instead
                if logger is not None:
                    logger.info("diffusion.rocm_miopen_db: conv warm-up skipped (%s)", exc)
                return
            if logger is not None:
                logger.info(
                    "diffusion.rocm_miopen_db: MIOpen conv libraries loaded off the request path in %.1f s",
                    time.perf_counter() - t0,
                )

        thread = threading.Thread(target = _run, name = WARM_THREAD, daemon = True)
        thread.start()
        _WARM["thread"] = thread
        return True
    except Exception:  # noqa: BLE001
        return False


def join_conv_warmup() -> None:
    thread = _WARM.get("thread")
    if thread is not None and thread is not threading.current_thread():
        thread.join()
