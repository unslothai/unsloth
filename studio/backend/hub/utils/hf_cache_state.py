# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import errno
import os
import re
import stat as stat_module
import sys
from pathlib import Path, PureWindowsPath
from typing import Iterable, Iterator, Optional

from utils.checkpoint_config import mistral_release_config
from utils.scan_listing import folder_entries, scan_resolve, scan_stat, tree_entries
from utils.scan_memo import memoized


EXIT_CANCELLED = 130

TRANSPORT_HTTP = "http"
TRANSPORT_XET = "xet"
VALID_TRANSPORTS = frozenset({TRANSPORT_HTTP, TRANSPORT_XET})
# Not in VALID_TRANSPORTS: the on-disk .transport marker must name the writer of a partial.
TRANSPORT_AUTO = "auto"
VALID_TRANSPORT_MODES = frozenset({TRANSPORT_HTTP, TRANSPORT_XET, TRANSPORT_AUTO})
TRANSPORT_MARKER_NAME = ".transport"
INCOMPLETE_SUFFIX = ".incomplete"
_PROCESS_UNIQUE_PARTIAL_RE = re.compile(
    r"^(?P<blob_hash>(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64}))\.[0-9a-fA-F]{8}$"
)


def incomplete_blob_hash(name: str) -> Optional[str]:
    if not name.endswith(INCOMPLETE_SUFFIX):
        return None
    stem = name[: -len(INCOMPLETE_SUFFIX)]
    if not stem:
        return None
    process_unique = _PROCESS_UNIQUE_PARTIAL_RE.fullmatch(stem)
    return process_unique.group("blob_hash") if process_unique else stem


_LAST_RESUMABLE_PARTIAL_VERSION = (1, 17)

# A partial still advancing has a live writer, maybe in another process that no registry here can see.
ABANDONED_PARTIAL_SECONDS = 120


def hf_partials_are_resumable(hub_cache: Optional[str] = None) -> bool:
    """Can partials be resumed? hub 1.18+ can't unless the worker restores the old writer; unknown version: True."""
    try:
        from huggingface_hub import __version__ as hf_version
    except Exception:  # noqa: BLE001 - an unimportable hub is the caller's problem, not ours
        return True
    release = []
    for chunk in str(hf_version).split(".")[:2]:
        digits = ""
        for char in chunk:
            if not char.isdigit():
                break
            digits += char
        if not digits:
            return True
        release.append(int(digits))
    if tuple(release) <= _LAST_RESUMABLE_PARTIAL_VERSION:
        return True
    try:
        from hub.utils.resumable_partials import _ProbeUnavailable, can_restore_partials
        try:
            return can_restore_partials(hub_cache)
        except _ProbeUnavailable:
            return False
    except Exception:  # noqa: BLE001 - no restoration is just the stock answer
        from loggers import get_logger
        get_logger(__name__).debug(
            "Resumable-partial restoration unavailable; partials stay unresumable.",
            exc_info = True,
        )
        return False


def invalidate_partial_resumability() -> None:
    try:
        from hub.utils.resumable_partials import invalidate_probe_cache
        invalidate_probe_cache()
    except Exception:  # noqa: BLE001 - nothing to invalidate is not an error
        pass


def partial_is_process_unique(name: str) -> bool:
    if not name.endswith(INCOMPLETE_SUFFIX):
        return False
    return _PROCESS_UNIQUE_PARTIAL_RE.fullmatch(name[: -len(INCOMPLETE_SUFFIX)]) is not None


def blob_download_lock_held(entry: Path, blob_hash: str) -> bool:
    """Also False if the lock cannot be probed, so callers must pair this with a staleness check."""
    lock_path = entry.parent / ".locks" / entry.name / f"{blob_hash}.lock"
    if not lock_path.exists():
        # No lock file means no writer; a SoftFileLock's file is the lock itself.
        return False
    try:
        from filelock import FileLock, Timeout
    except Exception:  # noqa: BLE001 - no filelock at all means no opinion
        return False
    try:
        with FileLock(str(lock_path), timeout = 0):
            return False
    except Timeout:
        return True
    except Exception:  # noqa: BLE001 - deliberately broad, see below
        # Any probe error means "held": a wrong "free" deletes a live writer's file.
        return True


def partial_is_resumable(name: str, hub_cache: Optional[Path | str] = None) -> bool:
    """A nonce partial is never reopened, even by a legacy writer sharing the cache."""
    if partial_is_process_unique(name):
        return False
    return hf_partials_are_resumable(str(hub_cache) if hub_cache is not None else None)


def _safe_is_dir(path: Path, scan_errors: Optional[list] = None) -> bool:
    try:
        return stat_module.S_ISDIR(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False  # genuinely not a directory here; that IS the answer
    except (OSError, ValueError) as exc:
        if scan_errors is not None:
            scan_errors.append(exc)
        return False


def same_existing_path(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except (OSError, ValueError):
        return False


def hf_cache_root(
    *,
    create: bool = False,
    root: Optional[Path] = None,
    scan_errors: Optional[list] = None,
) -> Optional[Path]:
    from utils.hf_cache_settings import get_hf_cache_paths

    root = root or get_hf_cache_paths().hub_cache
    if create:
        try:
            root.mkdir(parents = True, exist_ok = True)
        except OSError as exc:
            return None
        return root
    return root if _safe_is_dir(root, scan_errors) else None


def hf_cache_roots(scan_errors: Optional[list] = None) -> list[Path]:
    from hub.utils.paths import hf_default_cache_dir, legacy_hf_cache_dir
    from utils.hf_cache_settings import known_hf_hub_caches

    roots: list[Path] = []
    seen: set[str] = set()

    def _add(path: Optional[Path]) -> None:
        if path is None or not _safe_is_dir(path, scan_errors):
            return
        try:
            key = str(path.resolve())
        except OSError as exc:
            # An unresolvable root is unreadable, not gone; record it or downloads may be wrongly retired.
            if scan_errors is not None:
                scan_errors.append(exc)
            return
        if key in seen:
            return
        seen.add(key)
        roots.append(path)

    for configured in known_hf_hub_caches():
        _add(configured)
    _add(legacy_hf_cache_dir())
    _add(hf_default_cache_dir())
    return roots


def target_dir_name(repo_type: str, repo_id: str) -> str:
    return repo_cache_dir_name(repo_type, repo_id).lower()


def repo_cache_dir_name(repo_type: str, repo_id: str) -> str:
    return f"{repo_type}s--{repo_id.replace('/', '--')}"


def resolve_destructive_case_matches(target: str, candidates: Iterable[str]) -> Optional[set[str]]:
    values = list(candidates)
    exact = {candidate for candidate in values if candidate == target}
    if exact:
        return exact
    folded = {candidate for candidate in values if candidate.lower() == target.lower()}
    if len(folded) <= 1:
        return folded
    return None


def _blob_dir_is_partial(blobs_dir: Path) -> bool:
    try:
        return any(
            blob.name.endswith(INCOMPLETE_SUFFIX) and blob.is_file()
            for blob in folder_entries(blobs_dir)
        )
    except OSError:
        return False


def blob_bytes_present(path: Path) -> int:
    st = path.stat()
    blocks = getattr(st, "st_blocks", None)
    if blocks is not None and blocks > 0:
        return min(blocks * 512, st.st_size)
    # st_blocks 0 can be a preallocated file or a mount not reporting blocks; confirm emptiness.
    if blocks == 0 and _holds_no_data(path):
        return 0
    if sys.platform == "win32":
        allocated = _windows_allocated_size(path)
        if allocated is not None:
            return min(allocated, st.st_size)
    return st.st_size


def _holds_no_data(path: Path) -> bool:
    seek_data = getattr(os, "SEEK_DATA", None)
    if seek_data is None:
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        os.lseek(fd, 0, seek_data)
    except OSError as exc:
        return exc.errno == errno.ENXIO
    finally:
        os.close(fd)
    return False


def _windows_allocated_size(path: Path) -> Optional[int]:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        get_compressed_file_size = kernel32.GetCompressedFileSizeW
        get_compressed_file_size.argtypes = [
            wintypes.LPCWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        get_compressed_file_size.restype = wintypes.DWORD

        high = wintypes.DWORD(0)
        ctypes.set_last_error(0)
        low = get_compressed_file_size(str(path), ctypes.byref(high))
        if low == 0xFFFFFFFF and ctypes.get_last_error() != 0:
            return None
        return (int(high.value) << 32) + int(low)
    except Exception:
        return None


def snapshot_selection_key(snapshot: Path) -> tuple[float, str]:
    """mtime alone can tie; every selector must break ties by path alike."""
    try:
        mtime = scan_stat(snapshot).st_mtime
    except OSError:
        mtime = 0.0
    try:
        return mtime, str(scan_resolve(snapshot))
    except (OSError, RuntimeError, ValueError):
        return mtime, str(snapshot)


def latest_snapshot_dir(repo_dir: Path) -> Optional[Path]:
    return memoized(
        ("latest_snapshot_dir", os.fspath(repo_dir)), lambda: _latest_snapshot_dir(repo_dir)
    )


def _latest_snapshot_dir(repo_dir: Path) -> Optional[Path]:
    snapshots_dir = repo_dir / "snapshots"
    try:
        snapshots = [entry.path for entry in folder_entries(snapshots_dir) if entry.is_dir()]
        if len(snapshots) < 2:
            return snapshots[0] if snapshots else None
        return max(snapshots, key = snapshot_selection_key)
    except OSError:
        return None


def is_leftover_ref_temp(name: str) -> bool:
    return re.search(r"\.[0-9a-f]{8}\.tmp$", name) is not None


def ref_snapshot_dir(repo_dir: Path, ref: str = "main") -> Optional[Path]:
    if not ref or ref in {".", ".."} or Path(ref).name != ref or PureWindowsPath(ref).name != ref:
        return None
    try:
        repo_root = repo_dir.resolve(strict = True)
        refs = (repo_root / "refs").resolve(strict = True)
        ref_path = (refs / ref).resolve(strict = True)
        if (
            not same_existing_path(refs.parent, repo_root)
            or not refs.is_dir()
            or not same_existing_path(ref_path.parent, refs)
            or not ref_path.is_file()
            or ref_path.stat().st_size > 256
        ):
            return None
        commit = ref_path.read_text(encoding = "utf-8").strip()
    except (OSError, RuntimeError, UnicodeError):
        return None
    if (
        not commit
        or len(commit) > 256
        or commit in {".", ".."}
        or Path(commit).name != commit
        or PureWindowsPath(commit).name != commit
    ):
        return None
    try:
        snapshots = (repo_root / "snapshots").resolve(strict = True)
        if not same_existing_path(snapshots.parent, repo_root) or not snapshots.is_dir():
            return None
        snapshot = (snapshots / commit).resolve(strict = True)
        snapshot.relative_to(snapshots)
    except (OSError, RuntimeError, ValueError):
        return None
    return snapshot if _safe_is_dir(snapshot) else None


def validated_repo_cache_path(
    local_path: Optional[str], repo_type: str, repo_id: str
) -> Optional[tuple[Path, Path]]:
    if not local_path or not repo_id:
        return None
    try:
        resolved = Path(local_path).expanduser().resolve(strict = True)
        expected = target_dir_name(repo_type, repo_id)
        repo_dir = next(
            (
                candidate
                for candidate in (resolved, *resolved.parents)
                if candidate.name.lower() == expected
            ),
            None,
        )
        if repo_dir is None:
            return None
        allowed_roots = [root.resolve(strict = True) for root in hf_cache_roots() if root.exists()]
        repo_dir = repo_dir.resolve(strict = True)
        if not any(same_existing_path(repo_dir.parent, root) for root in allowed_roots):
            return None
        resolved.relative_to(repo_dir)
        return repo_dir, resolved
    except (OSError, RuntimeError, ValueError):
        return None


_CACHE_REPO_TYPES = ("model", "dataset", "space")


def _links_to_file(path: Path) -> list[Path]:
    """The file links that lead from path to its file, the closest to the file first."""
    links: list[Path] = []
    hop = path
    while len(links) < 40 and hop.name not in ("", ".."):
        hop = hop.parent.resolve(strict = True) / hop.name
        if not hop.is_symlink():
            break
        links.append(hop)
        hop = hop.parent / os.readlink(hop)
    return links[::-1]


def _repo_blobs_of_stored_file(file: Path) -> list[Path]:
    """Hub >= 1.32 lists the repo blobs that <cache>/blobs/<xx>/<hash> was stored for in <hash>.refs."""
    store = file.parent.parent
    if store.name.lower() != "blobs":
        return []
    try:
        lines = file.with_name(f"{file.name}.refs").read_text(encoding = "utf-8").splitlines()
    except (OSError, UnicodeError):
        return []
    blobs = [store.parent / line for line in lines]
    # An entry can outlive its link: a forced download, or a repo folder deleted by hand.
    return sorted(blobs, key = lambda blob: not same_existing_path(blob, file))


def cached_repo_ref_for_path(path: Path | str) -> Optional[tuple[str, str]]:
    """None means not the operator's cache (fail-open); candidates walk outward, not deepest-first."""
    try:
        given = Path(path).expanduser()
        resolved = given.resolve(strict = True)
        # Hub >= 1.32 keeps files in <cache>/blobs: the links to one name its repo, else its .refs.
        locations = (resolved, *_links_to_file(given), *_repo_blobs_of_stored_file(resolved))
    except (OSError, RuntimeError, ValueError):
        return None
    scan_errors: list = []
    resolved_roots: Optional[list] = None

    def roots() -> list:
        nonlocal resolved_roots
        if resolved_roots is None:
            resolved_roots = []
            for root in hf_cache_roots(scan_errors):
                try:
                    resolved_roots.append(root.resolve(strict = True))
                except (OSError, RuntimeError):
                    scan_errors.append(root)
        return resolved_roots

    fallback: Optional[tuple[str, str]] = None
    for candidate in (c for location in locations for c in (location, *location.parents)):
        name = candidate.name
        lowered = name.lower()
        for repo_type in _CACHE_REPO_TYPES:
            prefix = f"{repo_type}s--"
            if not lowered.startswith(prefix) or len(name) <= len(prefix):
                continue
            ref = (name[len(prefix) :].replace("--", "/"), repo_type)
            if any(same_existing_path(candidate.parent, root) for root in roots()):
                return ref
            # An unreadable root may be this path's: authorize, but a readable-root match wins.
            if scan_errors and fallback is None:
                fallback = ref
    return fallback


def _is_shared_blob_of_same_cache(path: Path, file: Path) -> bool:
    """Hub >= 1.32: <cache>/models--org--repo/blobs/<etag> links to <cache>/blobs/<xx>/<hash>."""
    links = _links_to_file(path)
    return (
        bool(links)
        and re.fullmatch(r"[0-9a-f]{64}", file.name) is not None
        and file.parent.name == file.name[:2]
        and same_existing_path(links[0].parent.parent.parent / "blobs", file.parent.parent)
    )


def cached_repo_id_for_path(path: Path | str, repo_type: str = "model") -> Optional[str]:
    """Stricter than cached_repo_ref_for_path: a repo's link to a file the Hub did not put there names no model."""
    ref = cached_repo_ref_for_path(path)
    if ref is None or ref[1] != repo_type:
        return None
    try:
        given = Path(path).expanduser()
        file = given.resolve(strict = True)
        if cached_repo_ref_for_path(file) != ref and not _is_shared_blob_of_same_cache(given, file):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return ref[0]


def _is_repo_boilerplate(path: Path) -> bool:
    """Denylist: unrecognised names count as content."""
    name = path.name
    if name in (".gitattributes", ".gitignore", ".gitmodules"):
        return True
    if name.split(".", 1)[0].upper() in ("LICENSE", "LICENCE", "NOTICE"):
        return True
    return path.suffix.lower() in (".md", ".txt")


def _holds_any(snapshot: Path, names: tuple[str, ...]) -> bool:
    return any((snapshot / name).is_file() for name in names) or (
        "config.json" in names and bool(mistral_release_config(snapshot))
    )


def repo_cache_has_usable_snapshot(
    repo_type: str,
    repo_id: str,
    metadata_filenames: tuple[str, ...] = (),
) -> bool:
    """An unlistable directory counts as usable."""
    scan_errors: list = []
    for repo_dir in iter_repo_cache_dirs(repo_type, repo_id, scan_errors = scan_errors):
        snapshots = repo_dir / "snapshots"
        try:
            revisions = list(snapshots.iterdir()) if snapshots.is_dir() else []
        except OSError:
            return True
        if not metadata_filenames:
            # Never use an extension allowlist; empty or README-only is partial.
            for revision in revisions:
                if revision.is_file():
                    return True
                try:
                    if any(
                        p.is_file() and not _is_repo_boilerplate(p) for p in revision.rglob("*")
                    ):
                        return True
                except OSError:
                    return True
            continue
        for revision in revisions:
            if _holds_any(revision, metadata_filenames):
                return True
    return bool(scan_errors)


def latest_snapshot_from_cache_path(
    local_path: Optional[str],
    repo_type: str,
    repo_id: str,
    metadata_filenames: tuple[str, ...] = (),
    required_groups: tuple[tuple[str, ...], ...] = (),
) -> Optional[str]:
    validated = validated_repo_cache_path(local_path, repo_type, repo_id)
    if validated is None:
        return None
    repo_dir, selected = validated
    try:

        def has_metadata(path: Path) -> bool:
            for group in required_groups:
                if not _holds_any(path, group):
                    return False
            if not metadata_filenames:
                return True
            return _holds_any(path, metadata_filenames)

        snapshots = (repo_dir / "snapshots").resolve(strict = True)
        if not same_existing_path(snapshots.parent, repo_dir) or not snapshots.is_dir():
            return None
        if not same_existing_path(selected, repo_dir):
            if not same_existing_path(selected.parent, snapshots) or not selected.is_dir():
                return None
            return str(selected) if has_metadata(selected) else None

        candidates: list[Path] = []
        pinned = ref_snapshot_dir(repo_dir)
        if pinned is not None and has_metadata(pinned):
            return str(pinned)
        for path in snapshots.iterdir():
            try:
                candidate = path.resolve(strict = True)
            except (OSError, RuntimeError):
                continue
            if (
                same_existing_path(candidate.parent, snapshots)
                and candidate.is_dir()
                and has_metadata(candidate)
            ):
                candidates.append(candidate)
        if not candidates:
            return None
        candidates.sort(key = snapshot_selection_key, reverse = True)
        return str(candidates[0].resolve())
    except Exception:
        return None


def snapshot_has_broken_symlinks(snapshot: Path) -> bool:
    """Checks this snapshot's links only: shared blobs/ partials may belong to another revision."""
    try:
        return any(entry.is_broken_link() for entry in tree_entries(snapshot))
    except OSError:
        return False


def _repo_dir_has_broken_snapshot_symlinks(repo_dir: Path) -> bool:
    latest = latest_snapshot_dir(repo_dir)
    if latest is None:
        return False
    return snapshot_has_broken_symlinks(latest)


def _names_matching(base: Path, folded_target: str) -> list[str]:
    """Compare strings: building a Path per entry is too slow for large caches."""
    return [name for name in os.listdir(base) if name.lower() == folded_target]


def iter_repo_cache_dirs(
    repo_type: str,
    repo_id: str,
    *,
    scan_errors: Optional[list] = None,
) -> Iterator[Path]:
    """scan_errors lets hydration tell an unreadable root from a wiped cache."""
    target = target_dir_name(repo_type, repo_id)
    for root in hf_cache_roots(scan_errors = scan_errors):
        try:
            for name in _names_matching(root, target):
                yield root / name
        except OSError as exc:
            if scan_errors is not None:
                scan_errors.append(exc)
            continue


def iter_destructive_repo_cache_dirs(
    repo_type: str,
    repo_id: str,
    *,
    root: Optional[Path] = None,
) -> Iterator[Path]:
    target = repo_cache_dir_name(repo_type, repo_id)
    folded_target = target.lower()
    if root is not None:
        scoped = hf_cache_root(root = root)
        bases = [scoped] if scoped is not None else []
    else:
        bases = hf_cache_roots()
    for base in bases:
        try:
            entries = [base / name for name in _names_matching(base, folded_target)]
        except OSError:
            continue
        matched_names = resolve_destructive_case_matches(
            target,
            (entry.name for entry in entries),
        )
        if not matched_names:
            continue
        for entry in entries:
            if entry.name in matched_names:
                yield entry


def iter_active_repo_cache_dirs(
    repo_type: str,
    repo_id: str,
    *,
    root: Optional[Path] = None,
    scan_errors: Optional[list] = None,
) -> Iterator[Path]:
    root = hf_cache_root(root = root, scan_errors = scan_errors)
    if root is None:
        return
    target = target_dir_name(repo_type, repo_id)
    try:
        for name in _names_matching(root, target):
            yield root / name
    except OSError as exc:
        if scan_errors is not None:
            scan_errors.append(exc)
        return


def preferred_repo_cache_dirs(
    repo_type: str,
    repo_id: str,
    *,
    force_active: bool = False,
    active_root: Optional[Path] = None,
    scan_errors: Optional[list] = None,
) -> list[Path]:
    active_entries = list(
        iter_active_repo_cache_dirs(repo_type, repo_id, root = active_root, scan_errors = scan_errors)
    )
    if active_entries:
        return active_entries
    if force_active:
        # A running or cancelling job writes only to the active root; reading others could show an old copy as progress.
        root = hf_cache_root(root = active_root) or active_root or _configured_hub_cache()
        if root is not None:
            canonical = repo_cache_dir_name(repo_type, repo_id)
            return [root / canonical]
    return list(iter_repo_cache_dirs(repo_type, repo_id, scan_errors = scan_errors))


def _configured_hub_cache() -> Optional[Path]:
    try:
        from utils.hf_cache_settings import get_hf_cache_paths
        configured = get_hf_cache_paths().hub_cache
        return Path(configured) if configured else None
    except Exception:
        return None


def has_incomplete_blobs(repo_type: str, repo_id: str) -> bool:
    for entry in iter_repo_cache_dirs(repo_type, repo_id):
        if repo_cache_dir_has_incomplete_blobs(entry):
            return True
    return False


def has_active_incomplete_blobs(
    repo_type: str,
    repo_id: str,
    *,
    root: Optional[Path] = None,
) -> bool:
    for entry in iter_active_repo_cache_dirs(repo_type, repo_id, root = root):
        if repo_cache_dir_has_incomplete_blobs(entry):
            return True
    return False


def repo_cache_dir_has_incomplete_blobs(repo_dir: Path) -> bool:
    blobs_dir = repo_dir / "blobs"
    return (blobs_dir.is_dir() and _blob_dir_is_partial(blobs_dir)) or (
        _repo_dir_has_broken_snapshot_symlinks(repo_dir)
    )


def _prune_empty_dirs(root: Path) -> bool:
    removed = False
    try:
        dirs = sorted(
            (path for path in root.rglob("*") if path.is_dir()),
            key = lambda path: len(path.parts),
            reverse = True,
        )
    except OSError:
        dirs = []
    for directory in [*dirs, root]:
        try:
            directory.rmdir()
            removed = True
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
    return removed


def purge_partial_repo(
    repo_type: str,
    repo_id: str,
    *,
    root: Optional[Path] = None,
) -> bool:
    removed = False
    for entry in iter_destructive_repo_cache_dirs(repo_type, repo_id, root = root):
        blobs_dir = entry / "blobs"
        if blobs_dir.is_dir():
            for blob in blobs_dir.iterdir():
                if blob.is_file() and blob.name.endswith(INCOMPLETE_SUFFIX):
                    try:
                        blob.unlink()
                        removed = True
                    except FileNotFoundError:
                        continue
        if _prune_empty_dirs(entry):
            removed = True
    return removed


def purge_repo_cache_dirs(
    repo_type: str,
    repo_id: str,
    *,
    root: Optional[Path] = None,
) -> bool:
    from hub.utils.common_store import remove_repo_dir

    removed = False
    for entry in iter_destructive_repo_cache_dirs(repo_type, repo_id, root = root):
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
            remove_repo_dir(entry)
            removed = True
        except FileNotFoundError:
            continue
    return removed


def scoped_delete_root(repo_type: str, repo_id: str, cache_path: Optional[str]) -> Optional[Path]:
    """None means cache_path is outside every known cache; the caller should reject."""
    from utils.account_context import is_owner_context
    from utils.hf_cache_settings import get_hf_cache_paths
    from utils.paths.path_utils import is_network_or_device_path
    from utils.paths.storage_roots import share_outside_account

    if not cache_path:
        return Path(get_hf_cache_paths().hub_cache).resolve(strict = False)
    if (
        not is_owner_context()
        and is_network_or_device_path(cache_path)
        and share_outside_account(cache_path, *hf_cache_roots())
    ):
        return None
    try:
        resolved = Path(cache_path).expanduser().resolve(strict = False)
    except (OSError, RuntimeError, ValueError):
        return None
    expected = repo_cache_dir_name(repo_type, repo_id).lower()
    repo_dir = next(
        (
            candidate
            for candidate in (resolved, *resolved.parents)
            if candidate.name.lower() == expected
        ),
        None,
    )
    if repo_dir is None:
        return None
    allowed = {r.resolve(strict = False) for r in hf_cache_roots()}
    root = repo_dir.parent.resolve(strict = False)
    return root if root in allowed else None


def resolve_delete_target_root(
    repo_type: str, repo_id: str, cache_path: Optional[str], owner_roots
) -> Optional[Path]:
    if cache_path:
        return scoped_delete_root(repo_type, repo_id, cache_path)
    from utils.hf_cache_settings import get_hf_cache_paths

    active = Path(get_hf_cache_paths().hub_cache).resolve(strict = False)
    roots = list(owner_roots)
    if active in roots:
        return active
    if len(roots) == 1:
        return roots[0]
    return active


def with_load_subdirs(model_name: str, names: tuple[str, ...]) -> tuple[str, ...]:
    """Spark-TTS / BiCodec load from <snapshot>/LLM; all usability probes must agree."""
    try:
        from utils.security import security_load_subdirs
        subdirs = security_load_subdirs(model_name, local_files_only = True)
    except Exception:
        from loggers import get_logger
        get_logger(__name__).debug(
            "Load-subdir detection failed for %s; using root only.",
            model_name,
            exc_info = True,
        )
        return names
    if not subdirs:
        return names
    return names + tuple(
        f"{subdir.strip('/')}/{name}" for subdir in subdirs if subdir for name in names
    )
