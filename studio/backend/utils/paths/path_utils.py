# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Path utilities for model and dataset handling."""

import os
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional, TypeVar
import structlog
from loggers import get_logger

logger = get_logger(__name__)

# Opening a cloud placeholder for data recalls it; these attributes are available through ``stat_result.st_file_attributes`` on Windows without reading file contents.
_WINDOWS_CONTENT_RECALL_ATTRIBUTES = 0x00001000 | 0x00040000 | 0x00400000


def file_contents_available_locally(path, stat_result = None) -> bool:
    """Whether opening *path* can read data without recalling a cloud placeholder. Non-Windows files have no ``st_file_attributes`` and are treated as local; an inaccessible path is not safe to open during inventory discovery."""
    try:
        info = stat_result if stat_result is not None else os.stat(path)
    except OSError:
        return False
    attributes = int(getattr(info, "st_file_attributes", 0) or 0)
    return not bool(attributes & _WINDOWS_CONTENT_RECALL_ATTRIBUTES)


# A stamp this close to the read may hide a same-tick write, so it is never trusted.
STAT_SETTLE_NS = 2_000_000_000


def settled_stat_key(path, settled_before_ns: int) -> Optional[tuple]:
    """Identity of a file version; None while its stamps are too recent to tell two writes apart."""
    st = os.stat(path)
    if st.st_mtime_ns >= settled_before_ns or st.st_ctime_ns >= settled_before_ns:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


# macOS stores xattrs in ._ companions on exFAT/FAT/SMB/NFS; only the magic identifies one,
# since a user's own ._model.gguf is a real model.
# ── macOS Finder metadata companions ───────────────────────────
_MAGIC = b"\x00\x05\x16\x07"

PathLike = TypeVar("PathLike", str, Path)


def is_appledouble_name(path: str) -> bool:
    """A name test only: it decides which files are worth opening, never what one is."""
    return str(path).replace("\\", "/").rsplit("/", 1)[-1].startswith("._")


def has_appledouble_magic(path: Path) -> bool:
    """The four bytes ``file(1)`` reads to report "AppleDouble encoded Macintosh file"."""
    try:
        # Directory scans reach here with whatever the volume holds, and opening a FIFO blocks until someone writes to it. Only a regular file can carry the magic anyway.
        if not path.is_file():
            return False
        with open(path, "rb") as handle:
            return handle.read(len(_MAGIC)) == _MAGIC
    except OSError:
        return False


def is_appledouble_metadata(path: Path) -> bool:
    """True only for a ``._`` file whose bytes ARE AppleDouble."""
    path = Path(path)
    return is_appledouble_name(path.name) and has_appledouble_magic(path)


def drop_appledouble_metadata(paths: Iterable[PathLike]) -> list[PathLike]:
    """*paths* without the entries that are Finder metadata, preserving order and type."""
    return [p for p in paths if not is_appledouble_metadata(Path(p))]


def any_not_appledouble_metadata(paths: Iterable[PathLike]) -> bool:
    """Whether *paths* holds anything that is not Finder metadata, stopping at the first. Callers hand this a live ``glob``, which materializing would walk in full."""
    return any(not is_appledouble_metadata(Path(p)) for p in paths)


def _shadowed_name(path: str) -> str:
    head, _, name = str(path).replace("\\", "/").rpartition("/")
    return f"{head}/{name[2:]}" if head else name[2:]


def drop_shadowed_appledouble_names(
    # Optional[...] rather than a PEP 604 union: this module has no `from __future__ import annotations`, so annotations are evaluated at import and PEP 604 is a TypeError on the declared 3.9 floor. tests/test_python39_compatibility.py gates it.
    files: list[str],
    *,
    subject_key: Optional[Callable[[str], object]] = None,
) -> list[str]:
    """*files* without the ``._`` entries whose subject is present in the same listing. For remote listings, which carry no bytes to read, so a sole candidate survives whatever it is called. *subject_key* widens what counts as the subject, for files that come in sets."""
    key = subject_key or (lambda name: name)
    present = {key(f.replace("\\", "/")) for f in files}
    return [f for f in files if not (is_appledouble_name(f) and key(_shadowed_name(f)) in present)]


# Per-process cache to avoid repeated cache-dir scans for the same identifier.
_CACHE_CASE_RESOLUTION_MEMO: dict[str, str] = {}

_CACHE_CASE_RESOLUTION_STATS: dict[str, int] = {
    "calls": 0,
    "memo_hits": 0,
    "exact_hits": 0,
    "variant_hits": 0,
    "tie_breaks": 0,
    "fallbacks": 0,
    "errors": 0,
}


def _is_wsl() -> bool:
    """Detect if we are running inside WSL (Windows Subsystem for Linux)."""
    if sys.platform == "win32":
        return False
    try:
        with open("/proc/version", "r", encoding = "utf-8") as f:
            return "microsoft" in f.read().lower()
    except Exception:
        return False


_IS_WSL: bool = _is_wsl()


def normalize_path(path: str) -> str:
    """Normalize filesystem paths for cross-platform use: WSL maps drive-letter paths to ``/mnt/<drive>/...``, native Windows keeps the drive and normalizes separators, elsewhere slashes are forward-only."""
    if not path:
        return path

    if len(path) >= 3 and path[1] == ":" and path[2] in ("\\", "/"):
        if _IS_WSL:
            drive = path[0].lower()
            rest = path[3:].replace("\\", "/")
            return f"/mnt/{drive}/{rest}"
        return path.replace("\\", "/")

    return path.replace("\\", "/")


def wsl_automount_root() -> str:
    """DrvFs root WSL maps Windows drives under, with a trailing slash. Set via ``/etc/wsl.conf`` ``[automount] root``, so hard-coding ``/mnt/`` mistranslates drive paths on a host that moved it (``root = /`` puts C: at ``/c/``)."""
    default = "/mnt/"
    if not _IS_WSL:
        return default
    try:
        import configparser

        parser = configparser.ConfigParser(inline_comment_prefixes = ("#", ";"))
        parser.read("/etc/wsl.conf", encoding = "utf-8")
        root = parser.get("automount", "root", fallback = "").strip().strip("\"'")
    except Exception:
        return default
    if not root:
        return default
    return root if root.endswith("/") else f"{root}/"


_WSL_AUTOMOUNT_ROOT: str = wsl_automount_root()


def _looks_windows_shaped(path: str) -> bool:
    """True for a drive-letter path (``C:\\x``, ``c:/x``) or a UNC path (``\\\\host\\share``)."""
    if path.startswith("\\\\"):
        return True
    return len(path) >= 3 and path[1] == ":" and path[2] in ("\\", "/")


def host_normalize_path(path: str) -> str:
    """Separators change only for Windows-shaped paths: a POSIX backslash is a legal filename character, and rewriting it would lose that directory."""
    if not path:
        return path

    if _looks_windows_shaped(path):
        if _IS_WSL and path[1:2] == ":":
            drive = path[0].lower()
            rest = path[3:].replace("\\", "/")
            return f"{_WSL_AUTOMOUNT_ROOT}{drive}/{rest}"
        return path.replace("\\", "/")

    if os.name == "nt":
        return path.replace("\\", "/")

    return path


def _raise_oserror(error: OSError) -> None:
    raise error


def is_unfinished_hf_local_dir(path: str) -> bool:
    """Whether a bare owner/name only names a folder an `hf download --local-dir owner/name` left
    without a single finished file (a cancelled download): then the id means the Hub repo."""
    if (
        not path
        or path.count("/") != 1
        or path.startswith(("/", ".", "~"))
        or ":" in path
        or "\\" in path
        or os.path.isabs(path)
    ):
        return False
    try:
        if not os.path.isdir(os.path.join(path, ".cache", "huggingface")):
            return False
        root = Path(path)
        # An unreadable subfolder may hold a finished file: keep the folder local then.
        for current, dirs, files in os.walk(root, onerror = _raise_oserror):
            # os.walk does not follow a linked subfolder, so it may hold the finished model.
            if files or any(os.path.islink(os.path.join(current, d)) for d in dirs):
                return False
            if Path(current) == root:
                # hf keeps its .incomplete parts and metadata here, never the model itself.
                dirs[:] = [d for d in dirs if d != ".cache"]
    except OSError:
        return False
    return True


def is_local_path(path: str) -> bool:
    """Whether path is a local filesystem path rather than a HuggingFace model identifier: local for /home/user/model, ./model or ~/model, not local for unsloth/llama-3.1-8b or microsoft/phi-2."""
    if not path:
        return False

    if is_unfinished_hf_local_dir(path):
        return False

    # Exists on disk → local (covers relative paths like "outputs/foo").
    try:
        if Path(normalize_path(path)).expanduser().exists():
            return True
    except Exception:
        pass

    # "C:/model" has one slash like a repo id, but no repo id holds a drive.
    if (
        path.count("/") == 1
        and not path.startswith(("/", ".", "~"))
        and not _looks_windows_shaped(path)
    ):
        return False

    return path.startswith(("/", ".", "~")) or ":" in path or "\\" in path or os.path.isabs(path)


def local_path_is_missing(path: str) -> bool:
    """Whether nothing exists at this local path. False unless certain: no permission, a stalled network share, or an id with a colon (``llama3:8b``, ``lemonade:...``) that names no path."""
    if not (path.startswith(("/", ".", "~")) or "\\" in path or _looks_windows_shaped(path)):
        return False
    # A POSIX folder name may hold a backslash, so the given spelling counts too.
    for spelling in dict.fromkeys((path, normalize_path(path))):
        try:
            os.stat(Path(spelling).expanduser())
        except (FileNotFoundError, NotADirectoryError):
            continue
        except (OSError, RuntimeError, ValueError):
            pass
        return False
    return True


def get_cache_path(model_name: str) -> Optional[Path]:
    """Get HuggingFace cache path for a model if it exists."""
    cache_dir = _hf_hub_cache_dir()
    resolved_name = resolve_cached_repo_id_case(model_name)
    model_cache_name = resolved_name.replace("/", "--")
    model_cache_path = cache_dir / f"models--{model_cache_name}"

    return model_cache_path if model_cache_path.exists() else None


def is_model_cached(model_name: str) -> bool:
    """Check if model is downloaded in HuggingFace cache."""
    cache_path = get_cache_path(model_name)
    if not cache_path:
        return False

    for suffix in [".safetensors", ".bin", ".json"]:
        if any_not_appledouble_metadata(cache_path.rglob(f"*{suffix}")):
            return True

    return False


def _hf_hub_cache_dir() -> Path:
    """Return HF cache root honoring HF_HUB_CACHE when available."""
    from utils.hf_cache_settings import get_hf_cache_paths
    return get_hf_cache_paths().hub_cache


def resolve_cached_repo_id_case(model_name: str, use_memo: bool = True) -> str:
    """Resolve repo_id to the exact casing already present in the local HF cache. Prefer the requested/canonical repo_id, but reuse a case-variant's exact cached spelling when one already exists, avoiding duplicate downloads while preserving user intent where possible."""
    _CACHE_CASE_RESOLUTION_STATS["calls"] += 1

    if not model_name or "/" not in model_name:
        _CACHE_CASE_RESOLUTION_STATS["fallbacks"] += 1
        return model_name

    cache_dir = _hf_hub_cache_dir()
    if not cache_dir.exists():
        _CACHE_CASE_RESOLUTION_STATS["fallbacks"] += 1
        return model_name

    expected_dir = f"models--{model_name.replace('/', '--')}"

    # Exact-case path first so a new exact match beats a memoized variant.
    exact_path = cache_dir / expected_dir
    if exact_path.is_dir():
        if use_memo:
            _CACHE_CASE_RESOLUTION_MEMO[model_name] = model_name
        _CACHE_CASE_RESOLUTION_STATS["exact_hits"] += 1
        return model_name

    # Revalidate memoized entries on disk to avoid stale results.
    if use_memo:
        cached = _CACHE_CASE_RESOLUTION_MEMO.get(model_name)
        if cached is not None:
            cached_path = cache_dir / f"models--{cached.replace('/', '--')}"
            if cached_path.is_dir():
                _CACHE_CASE_RESOLUTION_STATS["memo_hits"] += 1
                return cached
            _CACHE_CASE_RESOLUTION_MEMO.pop(model_name, None)

    expected_lower = expected_dir.lower()
    try:
        candidates: list[str] = []
        for entry in cache_dir.iterdir():
            if not entry.is_dir():
                continue
            if entry.name.lower() != expected_lower:
                continue
            if not entry.name.startswith("models--"):
                continue
            repo_part = entry.name[len("models--") :]
            if not repo_part:
                continue
            candidates.append(repo_part.replace("--", "/"))

        if candidates:
            # Deterministic tie-break if multiple case variants coexist
            resolved = sorted(candidates)[0]
            if len(candidates) > 1:
                _CACHE_CASE_RESOLUTION_STATS["tie_breaks"] += 1
            _CACHE_CASE_RESOLUTION_STATS["variant_hits"] += 1
            if use_memo:
                _CACHE_CASE_RESOLUTION_MEMO[model_name] = resolved
            return resolved
    except Exception as exc:
        _CACHE_CASE_RESOLUTION_STATS["errors"] += 1
        logger.debug(f"Could not resolve cached repo_id case for '{model_name}': {exc}")

    _CACHE_CASE_RESOLUTION_STATS["fallbacks"] += 1
    return model_name


def get_cache_case_resolution_stats() -> dict[str, int]:
    """Return a copy of case-resolution instrumentation counters."""
    return dict(_CACHE_CASE_RESOLUTION_STATS)


def reset_cache_case_resolution_state() -> None:
    """Clear resolver memo and counters (primarily for tests)."""
    _CACHE_CASE_RESOLUTION_MEMO.clear()
    for key in _CACHE_CASE_RESOLUTION_STATS:
        _CACHE_CASE_RESOLUTION_STATS[key] = 0


def _comparable_path(path, pathmod) -> str:
    """Case-folded path for comparison; drops the Windows extended-length prefix."""
    text = os.fspath(path)
    if pathmod.sep == "\\":
        if text[:8].upper() == "\\\\?\\UNC\\":
            text = "\\\\" + text[8:]
        elif text[:4] == "\\\\?\\":
            text = text[4:]
    text = pathmod.normpath(text)
    drive, rest = pathmod.splitdrive(text)
    if not rest and drive[:2] == "\\\\":
        # A bare \\server\share has no root, so commonpath treats it as relative.
        text += "\\"
    return pathmod.normcase(text)


def is_path_within(
    path,
    root,
    *,
    allow_root: bool = False,
    pathmod = os.path,
) -> bool:
    """Whether resolved path is inside resolved root, via commonpath: a sibling sharing a name prefix (ab beside a) is not inside; other drives are not."""
    candidate, base = _comparable_path(path, pathmod), _comparable_path(root, pathmod)
    try:
        common = pathmod.commonpath([candidate, base])
    except ValueError:
        return False
    return common == base and (allow_root or candidate != base)


def is_network_or_device_path(value) -> bool:
    """A UNC share (``\\\\host\\share``, ``//host/share``) or a ``\\\\?\\`` / ``\\\\.\\`` / ``\\??\\`` device path.
    Any filesystem call on one makes Windows reach out over SMB with the service account's
    credentials, so managed-account checks refuse it before touching the disk."""
    text = str(value).strip()
    return text.startswith(("\\\\", "//", "\\/", "/\\", "\\??\\"))


def same_path(
    left,
    right,
    *,
    pathmod = os.path,
) -> bool:
    """Whether two resolved paths are one, compared as ``is_path_within`` compares them."""
    return _comparable_path(left, pathmod) == _comparable_path(right, pathmod)


def _wsl_reveal_in_explorer(path: Path, is_file: bool) -> bool:
    import subprocess
    if not _IS_WSL:
        return False
    try:
        windows_path = subprocess.run(
            ["wslpath", "-w", str(path)],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            check = True,
            timeout = 10,
        ).stdout.strip()
        if not windows_path:
            return False
        subprocess.Popen(
            ["explorer.exe", "/select,", windows_path]
            if is_file
            else ["explorer.exe", windows_path]
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False


_FILE_MANAGER1 = "org.freedesktop.FileManager1"


def _linux_show_items(path: Path, is_file: bool) -> bool:
    """Reveals path via the FileManager1 D-Bus interface; False when no file manager answers."""
    import subprocess

    # as_uri percent-encodes quotes and commas, so the URI is safe in both argument syntaxes.
    uri = Path(os.path.abspath(path)).as_uri()
    method = f"{_FILE_MANAGER1}.{'ShowItems' if is_file else 'ShowFolders'}"
    object_path = "/org/freedesktop/FileManager1"
    commands = (
        ["gdbus", "call", "--session", "--dest", _FILE_MANAGER1, "--object-path", object_path]
        + ["--method", method, f"['{uri}']", "''"],
        ["dbus-send", "--session", "--print-reply", f"--dest={_FILE_MANAGER1}", object_path]
        + [method, f"array:string:{uri}", "string:"],
    )
    for command in commands:
        try:
            result = subprocess.run(
                command,
                stdin = subprocess.DEVNULL,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                timeout = 10,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0:
            return True
    return False


def _linux_xdg_open(folder: str) -> None:
    """Raises when xdg-open exits non-zero (no handler for folders) instead of doing nothing."""
    import subprocess

    launcher = subprocess.Popen(
        ["xdg-open", folder],
        stdin = subprocess.DEVNULL,
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
    )
    try:
        status = launcher.wait(timeout = 5)
    except subprocess.TimeoutExpired:
        return  # Generic fallbacks run the file manager in the foreground.
    if status != 0:
        raise RuntimeError(f"xdg-open exited with status {status}")


def reveal_in_file_manager(path: Path, expect_dir: bool = False) -> None:
    """Raises FileNotFoundError when gone, rather than revealing the parent folder; expect_dir refuses symlinks and non-dirs, and is off by default."""
    import stat as stat_module
    import subprocess

    if expect_dir:
        try:
            entry = os.lstat(path)
        except OSError as exc:
            raise FileNotFoundError(str(path)) from exc
        if not stat_module.S_ISDIR(entry.st_mode):
            raise FileNotFoundError(str(path))
        is_dir, is_file = True, False
    else:
        if not path.exists():
            raise FileNotFoundError(str(path))
        # Decided ONCE and then only read; each branch used to re-stat.
        is_dir = path.is_dir()
        is_file = not is_dir and path.is_file()
        if not is_dir and not is_file:
            raise FileNotFoundError(str(path))

    target = str(path)
    if sys.platform == "darwin":
        cmd = ["open", "-R", target] if is_file else ["open", target]
        subprocess.Popen(cmd)
    elif os.name == "nt":
        if is_file and '"' not in target:
            subprocess.Popen(f'explorer /select,"{target}"')
        elif is_file:
            os.startfile(str(path.parent))  # noqa: S606 - local user's own file manager
        else:
            os.startfile(target)  # noqa: S606 - local user's own file manager
    elif not _wsl_reveal_in_explorer(path, is_file) and not _linux_show_items(path, is_file):
        # No FileManager1 on this desktop: open the folder without selecting the file.
        _linux_xdg_open(str(path.parent) if is_file else target)


# Viewer-opened types only: scripts or installers would execute, and these files are model-written.
DEFAULT_APP_OPEN_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".xml",
        ".yaml",
        ".yml",
        ".log",
        ".rtf",
        ".docx",
        ".xlsx",
        ".pptx",
        ".odt",
        ".ods",
        ".odp",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".avif",
        ".tif",
        ".tiff",
        ".mp3",
        ".wav",
        ".flac",
        ".ogg",
        ".m4a",
        ".mp4",
        ".mov",
        ".webm",
        ".mkv",
        ".parquet",
        ".ipynb",
    }
)


_OPEN_STAGING_MAX_AGE_S = 24 * 60 * 60


# Older builds staged hard links the OS sandbox refuses; only the name goes, so an app holding the dir can still save.
def _break_hard_links(entry: Path) -> None:
    import stat as stat_module
    import tempfile
    for child in list(entry.iterdir()):
        info = child.lstat()
        if not (stat_module.S_ISREG(info.st_mode) and info.st_nlink > 1):
            continue
        handle, name = tempfile.mkstemp(dir = entry)
        os.close(handle)
        held, legacy = Path(name), False
        try:
            os.replace(child, held)
            moved = held.lstat()
            legacy = (moved.st_dev, moved.st_ino) == (info.st_dev, info.st_ino)
            if not legacy:
                try:
                    os.link(held, child)
                except FileExistsError:
                    pass
        finally:
            if legacy or os.path.lexists(child):
                held.unlink(missing_ok = True)


def _prune_open_staging(root: Path, break_links: bool = False) -> None:
    import shutil
    import stat as stat_module
    import time

    def real_dir(info: os.stat_result) -> bool:
        return stat_module.S_ISDIR(info.st_mode) and not getattr(info, "st_reparse_tag", 0)

    cutoff = time.time() - _OPEN_STAGING_MAX_AGE_S
    try:
        # Never through a symlink or junction, which would reach outside the cache.
        if not real_dir(root.lstat()):
            return
        entries = list(root.iterdir())
    except OSError:
        return
    for entry in entries:
        try:
            info = entry.lstat()
            if info.st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors = True)
            elif break_links and real_dir(info):
                _break_hard_links(entry)
        except OSError:
            continue


# Only under the lock, so sibling backends sharing the home never swap at once; no lock = links wait for a later call.
def prune_open_staging() -> None:
    from utils.cache_cleanup import _try_lock, _unlock
    from utils.paths.storage_roots import cache_root

    try:
        handle = os.open(cache_root() / "open-staging.lock", os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        return
    try:
        _try_lock(handle)
    except OSError:
        os.close(handle)
        return
    try:
        _prune_open_staging(cache_root() / "open-staging", break_links = True)
    finally:
        _unlock(handle)


def _opened_path(handle: int) -> Optional[str]:
    """Where an open file really is, or None where the OS can't say."""
    if sys.platform == "darwin":
        import fcntl
        return os.fsdecode(fcntl.fcntl(handle, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0"))
    proc = f"/proc/self/fd/{handle}"
    return os.readlink(proc) if os.path.islink(proc) else None


def _same_bytes(handle: int, staged: Path, size: int) -> bool:
    with os.fdopen(os.dup(handle), "rb") as source, open(staged, "rb") as copy:
        source.seek(0)
        while size:
            chunk = source.read(min(size, 1 << 20))
            if not chunk or copy.read(len(chunk)) != chunk:
                return False
            size -= len(chunk)
    return True


def _stage_for_open(path: Path, root: Optional[Path] = None) -> Path:
    """Copies the file to a Studio-only dir for the opener (sandbox can swap in a symlink); not a
    hard link; O_NOFOLLOW covers only the last component, so check the real location against
    root."""
    import shutil
    import stat as stat_module
    import tempfile

    from utils.paths.storage_roots import cache_root

    try:
        handle = os.open(
            path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        )
    except OSError as exc:
        raise FileNotFoundError(str(path)) from exc
    try:
        info = os.fstat(handle)
        if not stat_module.S_ISREG(info.st_mode):
            raise FileNotFoundError(str(path))
        if root is not None:
            real = _opened_path(handle)
            if real is None:
                # By name, so it must still be the file that was opened (Windows junctions).
                real = os.path.realpath(path)
                same = os.stat(real)
                if (same.st_dev, same.st_ino) != (info.st_dev, info.st_ino):
                    raise FileNotFoundError(str(path))
            if not Path(real).is_relative_to(os.path.realpath(root)):
                raise FileNotFoundError(str(path))
        staging = cache_root() / "open-staging"
        staging.mkdir(parents = True, exist_ok = True)
        _prune_open_staging(staging)

        # Reuse the newest copy only if byte-identical: an app may have edited it, and coarse mtimes miss same-size rewrites.
        def newest_first(entry: Path) -> int:
            try:
                return entry.lstat().st_mtime_ns
            except OSError:
                return 0

        key = f"{info.st_dev}-{info.st_ino}-{info.st_size}-"
        for entry in sorted(staging.glob(key + "*"), key = newest_first, reverse = True)[:1]:
            try:
                staged = os.lstat(entry / path.name)
                if (
                    stat_module.S_ISREG(staged.st_mode)
                    and staged.st_nlink == 1
                    and staged.st_size == info.st_size
                    and _same_bytes(handle, entry / path.name, info.st_size)
                ):
                    os.utime(entry)
                    return entry / path.name
            except OSError:
                continue
        target = Path(tempfile.mkdtemp(prefix = key, dir = staging)) / path.name
        try:
            with os.fdopen(os.dup(handle), "rb") as source, open(target, "xb") as copy:
                source.seek(0)
                remaining = info.st_size
                while remaining and (chunk := source.read(min(remaining, 1 << 20))):
                    remaining -= copy.write(chunk)
            if remaining:
                raise OSError(f"{path.name} got shorter while it was being copied")
        except OSError:
            shutil.rmtree(target.parent, ignore_errors = True)
            raise
        return target
    finally:
        os.close(handle)


def open_in_default_app(path: Path, root: Optional[Path] = None) -> None:
    """Refuses extensions outside DEFAULT_APP_OPEN_EXTENSIONS (PermissionError) and symlinks; the opener gets a staged name, never path itself."""
    import stat as stat_module

    if path.suffix.lower() not in DEFAULT_APP_OPEN_EXTENSIONS:
        raise PermissionError(str(path))
    try:
        entry = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(str(path)) from exc
    if not stat_module.S_ISREG(entry.st_mode):
        raise FileNotFoundError(str(path))
    launch_default_app(str(_stage_for_open(path, root)))


def launch_default_app(target: str) -> None:
    import subprocess
    if sys.platform == "darwin":
        subprocess.Popen(["open", target])
    elif os.name == "nt":
        os.startfile(target)  # noqa: S606 - local user's own default app
    elif _IS_WSL:
        windows_path = subprocess.run(
            ["wslpath", "-w", target],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            check = True,
            timeout = 10,
        ).stdout.strip()
        subprocess.Popen(["explorer.exe", windows_path])
    else:
        subprocess.Popen(["xdg-open", target])


# pathconf's _PC_CASE_SENSITIVE on macOS, which Python has no name for.
_PC_CASE_SENSITIVE = 11


def macos_volume_ignores_case(path: str) -> bool:
    """APFS/HFS+ ignore case unless case-sensitive; True off macOS unless tests act as macOS."""
    if sys.platform != "darwin":
        return True
    probe = path
    while True:
        try:
            return os.pathconf(probe, _PC_CASE_SENSITIVE) == 0
        except FileNotFoundError:
            parent = os.path.dirname(probe)
            if not parent or parent == probe:
                return True
            probe = parent
        except (OSError, ValueError):
            return True
