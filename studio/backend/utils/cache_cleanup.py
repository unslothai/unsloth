# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import errno
import os
import shutil
import structlog
from loggers import get_logger
from pathlib import Path
from typing import List, Optional

logger = get_logger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _BACKEND_DIR.parent.parent

_CACHE_DIRS = [
    _BACKEND_DIR / "unsloth_compiled_cache",
    _PROJECT_ROOT / "unsloth_compiled_cache",
    _PROJECT_ROOT / "studio" / "tmp" / "unsloth_compiled_cache",
]


_DEFAULT_COMPILE_LEAF = "unsloth_compiled_cache"


def _configured_location() -> str:
    """No ~ expansion or strip, matching unsloth_zoo.compiler's os.makedirs."""
    configured = os.environ.get("UNSLOTH_COMPILE_LOCATION") or ""
    return configured if configured.strip() else ""


def _configured_cache_dirs() -> List[Path]:
    """Skip the CWD default if a location is configured, and never add the <tempdir> fallback: may not be ours."""
    raw = Path(_configured_location() or _DEFAULT_COMPILE_LEAF)
    try:
        return [raw if raw.is_absolute() else Path.cwd() / raw]
    except (OSError, RuntimeError, ValueError):
        return []


def get_existing_cache_dirs() -> List[Path]:
    seen: set = set()
    found: List[Path] = []
    for candidate in [*_CACHE_DIRS, *_configured_cache_dirs()]:
        try:
            key = candidate.resolve()
        except OSError:
            key = candidate
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            found.append(candidate)
    return found


CACHE_MARKER = ".unsloth_compiled_cache"

import re as _re

_GENERATED_NAME_RE = _re.compile(r"\A(unsloth_compiled_module_.+|Unsloth.+Trainer)\.py\Z")
# Narrower for dirs we don't own: a user's subclass may be named Unsloth*Trainer.py.
_OWNED_DELETE_RE = _re.compile(r"\Aunsloth_compiled_module_.+\.py\Z")


def _is_dedicated_cache(path: Path) -> bool:
    """A marker symlink must not count, or rmtree could delete a user's directory."""
    marker = path / CACHE_MARKER
    try:
        return marker.is_file() and not marker.is_symlink()
    except OSError:
        return False


def _trusted_cache_paths() -> set:
    trusted = _builtin_cache_paths()
    if _configured_location():
        trusted.update(str(path) for path in _configured_cache_dirs())
    return trusted


def _entries(path: Path) -> list:
    try:
        return list(path.iterdir())
    except OSError:
        return []


def _holds_generated_modules(path: Path) -> bool:
    try:
        return any(
            item.is_file() and _GENERATED_NAME_RE.match(item.name) for item in path.iterdir()
        )
    except OSError:
        return False


def _builtin_cache_paths() -> set:
    """A CWD directory is ours only if marked."""
    return {str(p) for p in _CACHE_DIRS}


def _cleanable_cache_dirs() -> "List[tuple]":
    """Non-dedicated dirs lose only generated files."""
    builtin = _builtin_cache_paths()
    cleanable: "List[tuple]" = []
    for cache_dir in get_existing_cache_dirs():
        # A symlinked built-in path needs the marker: clearing resolves the link.
        owned_by_path = str(cache_dir) in builtin and not cache_dir.is_symlink()
        if owned_by_path or _is_dedicated_cache(cache_dir):
            cleanable.append((cache_dir, True))
        elif _holds_generated_modules(cache_dir):
            cleanable.append((cache_dir, False))
        else:
            logger.warning(
                "Not clearing %s: Unsloth did not create it and it holds no generated "
                "modules. Point UNSLOTH_COMPILE_LOCATION at a directory used only for "
                "the compiled cache.",
                cache_dir,
            )
    return cleanable


def register_compiled_cache_on_path() -> None:
    import os
    import sys

    pypath = os.environ.get("PYTHONPATH", "")
    pypath_entries = [p for p in pypath.split(os.pathsep) if p]

    # Only owned dirs may go on sys.path; reversed so higher priority ends up first.
    trusted = _trusted_cache_paths()
    registrable = [
        d
        for d, dedicated in _cleanable_cache_dirs()
        if dedicated
        or str(d) in trusted
        or any(_OWNED_DELETE_RE.match(item.name) for item in _entries(d))
    ]
    for cache_dir in reversed(registrable):
        resolved = str(cache_dir.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
        if resolved not in pypath_entries:
            pypath_entries.insert(0, resolved)

    os.environ["PYTHONPATH"] = os.pathsep.join(pypath_entries)


def cache_coordination_dir() -> Path:
    from utils.paths.storage_roots import studio_root
    return studio_root()


# On LOCK_UNAVAILABLE the caller still probes, unserialized, so the cache can still be cleared.
LOCK_HELD = "held"
LOCK_BUSY = "busy"
LOCK_UNAVAILABLE = "unavailable"

_LOCK_TIMEOUT = 10.0


# Other errnos mean no lock support; treating them as busy would pin the cache.
_CONTENTION_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EACCES", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EDEADLOCK", None),
        getattr(errno, "EDEADLK", None),
    )
    if code is not None
)


def _try_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fd: int) -> None:
    with contextlib.suppress(Exception):
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    with contextlib.suppress(OSError):
        os.close(fd)


@contextlib.contextmanager
def compiled_cache_lock(timeout: float = _LOCK_TIMEOUT):
    """Hold across sibling probe plus clear, and run.py's marker write."""
    import time

    try:
        lock_dir = cache_coordination_dir()
        lock_dir.mkdir(parents = True, exist_ok = True)
        fd = os.open(str(lock_dir / "compiled-cache.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Could not open the compiled-cache lock ({exc})")
        yield LOCK_UNAVAILABLE
        return

    fds: "List[int]" = []
    state = LOCK_HELD
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                _try_lock(fd)
                fds.append(fd)
                break
            except OSError as exc:
                if exc.errno not in _CONTENTION_ERRNOS:
                    logger.debug(f"Compiled-cache locking unavailable ({exc})")
                    with contextlib.suppress(OSError):
                        os.close(fd)
                    state = LOCK_UNAVAILABLE
                    break
                if time.monotonic() >= deadline:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                    state = LOCK_BUSY
                    break
                time.sleep(0.05)
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Compiled-cache locking unavailable ({exc})")
                with contextlib.suppress(OSError):
                    os.close(fd)
                state = LOCK_UNAVAILABLE
                break
        yield state
    finally:
        for fd in fds:
            _unlock(fd)


def clear_compiled_cache_unless_shared(sibling_probe = None) -> None:
    """Sibling backends share this cache and may be importing from it."""
    if not callable(sibling_probe):
        clear_unsloth_compiled_cache()
        return
    with compiled_cache_lock() as lock_state:
        if lock_state == LOCK_BUSY:
            logger.info(
                "Keeping the compiled cache: another backend of this install holds the cache lock"
            )
            return
        sibling = sibling_probe()
        if sibling is None:
            clear_unsloth_compiled_cache()
            return
    logger.info(
        f"Keeping the compiled cache: another backend of this install is live (PID {sibling})"
    )


def clear_unsloth_compiled_cache(preserve_patterns: Optional[List[str]] = None) -> None:
    for cache_dir, dedicated in _cleanable_cache_dirs():
        if not dedicated:
            logger.info(f"Cleaning generated modules from shared directory: {cache_dir}")
            for item in cache_dir.iterdir():
                if not item.is_file() or not _OWNED_DELETE_RE.match(item.name):
                    continue
                if preserve_patterns and any(item.match(p) for p in preserve_patterns):
                    continue
                try:
                    item.unlink()
                except OSError as e:
                    logger.debug(f"Could not delete {item}: {e}")
        elif preserve_patterns:
            logger.info(
                f"Cleaning unsloth compiled cache (preserving {preserve_patterns}): " f"{cache_dir}"
            )

            for item in cache_dir.iterdir():
                if item.is_file():
                    preserve = any(item.match(pattern) for pattern in preserve_patterns)
                    if not preserve:
                        try:
                            item.unlink()
                        except OSError as e:
                            logger.debug(f"Could not delete {item}: {e}")

                elif item.is_dir():
                    shutil.rmtree(item, ignore_errors = True)
        else:
            # Resolved first: rmtree refuses a symlink.
            logger.info(f"Removing unsloth compiled cache: {cache_dir}")
            shutil.rmtree(Path(os.path.realpath(cache_dir)), ignore_errors = True)
        # Restore the marker, or the next cleanup treats our cache as shared.
        if dedicated and (str(cache_dir) not in _builtin_cache_paths() or cache_dir.is_symlink()):
            try:
                restored = Path(os.path.realpath(cache_dir))
                restored.mkdir(parents = True, exist_ok = True)
                (restored / CACHE_MARKER).touch(exist_ok = True)
            except OSError as e:
                logger.debug(f"Could not restore the cache marker in {cache_dir}: {e}")
