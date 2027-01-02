# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""HF download subprocess (killable); resume needs one writer per blob, no Xet/hf_transfer, bad partials purged."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Union

_HERE = Path(__file__).resolve().parent
_BACKEND = _HERE.parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

# A fresh interpreter does not inherit main.py's process-wide network injections.
from utils.native_tls import activate_native_tls
from utils.happy_eyeballs import activate_happy_eyeballs
from utils.subprocess_compat import survive_refused_windows_libraries

activate_native_tls()
activate_happy_eyeballs()
survive_refused_windows_libraries()

from hub.utils.snapshot_filters import (
    SNAPSHOT_IGNORE_PATTERNS,
)
from hub.utils.gguf_plan import (
    GgufVariantPlan,
    plan_from_expected_files,
    resolve_variant_plan,
    sibling_sha256,
)
from hub.utils.state_dir import RepoType
from utils.download_speed_limit import DOWNLOAD_SPEED_LIMIT_ENV, speed_limit_bytes_per_second
from hub.utils.resumable_partials import (
    LAST_STOCK_RESUMABLE_VERSION,
    _hub_version,
    restore_resumable_partials,
)

# Restores hub 1.17's HTTP writer: restart after SIGKILL resumes from .incomplete, which 1.18+ cannot.
_PARTIALS_RESUMABLE = restore_resumable_partials()

# Each file still has one sequential writer under the per-blob lock, so overlapping files is safe.
_HTTP_FILE_WORKERS = 4


def _file_workers(mode: str) -> int:
    """Xet stays serial (killed files restart from zero); HTTP overlaps only if killed partials can resume."""
    version = _hub_version()
    resumes = _PARTIALS_RESUMABLE or (bool(version) and version <= LAST_STOCK_RESUMABLE_VERSION)
    return _HTTP_FILE_WORKERS if mode == "http" and resumes else 1


# Union, not PEP 604: this alias is evaluated on import and `|` raises below Python 3.10.
HfTokenArg = Union[str, bool, None]


# Bounds only the metadata fetch, so a stalled connection fails instead of hanging at 0%.
_METADATA_REQUEST_TIMEOUT = 10.0
_METADATA_RETRY_TIMEOUT = 30.0
_METADATA_RETRY_DELAY = 1.0


def _on_signal(signum, frame):
    # `classify_exit` maps 130 to the "cancelled" job state.
    sys.exit(130)


def _lift_http_ceiling_on_modelscope() -> None:
    """Lifts the hub's client-side HTTP size limit, which ModelScope's CDN does not need."""
    from huggingface_hub import constants
    from utils.hub_settings import MODELSCOPE, active_source

    if active_source() == MODELSCOPE:
        constants.MAX_HTTP_DOWNLOAD_SIZE = sys.maxsize


class _Pacer:
    def __init__(self, bytes_per_second: float):
        self._rate = bytes_per_second
        self._lock = threading.Lock()
        self._ready_at = time.monotonic()

    def wait(self, nbytes: int) -> None:
        with self._lock:
            now = time.monotonic()
            # Quarter-second credit keeps sleep overshoot (Windows) from eroding the rate.
            self._ready_at = max(self._ready_at, now - 0.25) + nbytes / self._rate
            delay = self._ready_at - now
        if delay > 0:
            time.sleep(delay)


def _paced_stream(inner, pacer: _Pacer):
    # iter_raw demands its own library's SyncByteStream: httpx on hub 1.x, httpx2 on 2.x.
    base = sys.modules[type(inner).__module__.partition(".")[0]].SyncByteStream

    class _PacedStream(base):
        def __iter__(self):
            for chunk in inner:
                pacer.wait(len(chunk))
                yield chunk

        def close(self) -> None:
            inner.close()

    return _PacedStream()


def _install_speed_limit() -> None:
    bytes_per_second = speed_limit_bytes_per_second(os.environ.get(DOWNLOAD_SPEED_LIMIT_ENV))
    if not bytes_per_second:
        return
    try:
        from huggingface_hub import constants, set_client_factory
        from huggingface_hub.utils._http import default_client_factory
    except ImportError:
        print(
            "download speed limit needs huggingface_hub 1.x; downloading at full speed",
            file = sys.stderr,
        )
        return

    pacer = _Pacer(bytes_per_second)
    # http_get writes per DOWNLOAD_CHUNK_SIZE; large chunks stall the progress bar at low limits.
    constants.DOWNLOAD_CHUNK_SIZE = max(
        64 * 1024, min(constants.DOWNLOAD_CHUNK_SIZE, int(bytes_per_second // 2))
    )

    def pace(response) -> None:
        response.stream = _paced_stream(response.stream, pacer)

    def paced_client():
        client = default_client_factory()
        hooks = client.event_hooks
        client.event_hooks = {"request": hooks["request"], "response": [*hooks["response"], pace]}
        return client

    set_client_factory(paced_client)


def _install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    sigpipe = getattr(signal, "SIGPIPE", None)
    if sigpipe is not None:
        signal.signal(sigpipe, _on_signal)


def _parent_poll_seconds() -> float:
    raw = os.environ.get("UNSLOTH_HF_WORKER_PARENT_POLL_SECONDS")
    if raw:
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return 2.0


def _protected_blob_hashes() -> frozenset[str]:
    """A concurrent same-repo peer is writing these blobs, so this worker must not purge them."""
    raw = os.environ.get("UNSLOTH_PROTECTED_BLOB_HASHES", "")
    return frozenset(h for h in raw.split(",") if h)


def _parent_is_alive(parent_pid: int) -> bool:
    """Probes the recorded parent PID, not getppid(), so reparenting to init still reads as dead."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        SYNCHRONIZE = 0x00100000
        WAIT_OBJECT_0 = 0x0
        ERROR_INVALID_PARAMETER = 87
        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        ctypes.set_last_error(0)
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, parent_pid)
        if not handle:
            return ctypes.get_last_error() != ERROR_INVALID_PARAMETER
        try:
            return kernel32.WaitForSingleObject(handle, 0) != WAIT_OBJECT_0
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _terminate_orphaned_self(heartbeat: str | None = None) -> None:
    # Hard exit: a self-SIGTERM is deferred while the main thread is GIL-blocked in a C socket read.
    try:
        print(
            "Parent process exited; stopping orphaned download worker.",
            file = sys.stderr,
        )
        sys.stderr.flush()
    except Exception:
        pass
    # The parent owns heartbeat cleanup and is gone, so remove it here.
    try:
        from hub.utils.download_heartbeat import checked_path, remove
        remove(heartbeat)
        remove(checked_path(os.getpid()))
    except Exception:
        pass
    os._exit(130)


def _install_parent_death_watchdog(parent_pid: int | None, heartbeat: str | None = None) -> None:
    if not parent_pid or parent_pid <= 0:
        return
    interval = _parent_poll_seconds()

    def _watch() -> None:
        while True:
            try:
                alive = _parent_is_alive(parent_pid)
            except Exception:
                alive = True
            if not alive:
                _terminate_orphaned_self(heartbeat)
                return
            time.sleep(interval)

    threading.Thread(
        target = _watch,
        name = "parent-death-watchdog",
        daemon = True,
    ).start()


_REJECTED_TOKEN: str | None = None


def _hf_token_arg(hf_token: str | None) -> HfTokenArg:
    if not hf_token or hf_token == _REJECTED_TOKEN:
        return False
    return hf_token


def _metadata_read(fn, hf_token: str | None, *args, **kwargs):
    """A metadata read that retries once anonymously when the Hub rejects the token (HTTP 401)."""
    global _REJECTED_TOKEN
    from hub.utils.hf_tokens import (
        call_hub_with_anonymous_retry,
        collecting_hub_token_rejections,
        saved_token_rejected,
    )

    token = _hf_token_arg(hf_token)
    with collecting_hub_token_rejections():
        result = call_hub_with_anonymous_retry(fn, token, *args, **kwargs)
        rejected = token is not False and saved_token_rejected(token)
    if hf_token and rejected:
        _REJECTED_TOKEN = hf_token
        print(
            "Hugging Face rejected the saved token (HTTP 401); downloading without it. "
            "Update or remove the token in Settings if it has expired or been revoked.",
            file = sys.stderr,
        )
    return result


def _retry_metadata_fetch(repo_id: str, fetch, *, label: str):
    for attempt, timeout in enumerate((_METADATA_REQUEST_TIMEOUT, _METADATA_RETRY_TIMEOUT)):
        try:
            return fetch(timeout)
        except Exception as e:
            if attempt == 1:
                raise
            print(
                f"{label} request failed for {repo_id} " f"({type(e).__name__}: {e}); retrying.",
                file = sys.stderr,
            )
            time.sleep(_METADATA_RETRY_DELAY)
    raise RuntimeError(f"{label} unavailable for {repo_id}")


_RESOLVED_COMMITS: dict[str, str] = {}
# huggingface_hub's REGEX_COMMIT_HASH: only a full sha is taken as already resolved.
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def _model_info_with_retry(repo_id: str, hf_token: str | None):
    from huggingface_hub import model_info as hf_model_info

    info = _retry_metadata_fetch(
        repo_id,
        lambda timeout: _metadata_read(
            hf_model_info,
            hf_token,
            repo_id,
            timeout = timeout,
            files_metadata = True,
        ),
        label = "Metadata",
    )
    commit = getattr(info, "sha", None)
    if isinstance(commit, str) and commit:
        _RESOLVED_COMMITS[repo_id] = commit
    return info


def _read_ref(ref: Path):
    try:
        return ref.read_text(encoding = "utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _write_ref(ref: Path, commit: str) -> None:
    """Atomic, with even transient files outside refs/ (scan_cache_dir reads branch names)."""
    ref.parent.mkdir(parents = True, exist_ok = True)
    tmp = ref.parent.parent / f".studio-{ref.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(commit, encoding = "utf-8")
        os.replace(tmp, ref)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _pinned_revision(repo_type: RepoType, repo_id: str, commit) -> dict:
    """Pins an immutable revision so an unverified snapshot is not exposed through refs/main."""
    if not isinstance(commit, str) or not _COMMIT_SHA.fullmatch(commit):
        return {}
    return {"revision": commit}


def _model_manifest_attestation(commit) -> dict:
    if isinstance(commit, str) and _COMMIT_SHA.fullmatch(commit):
        return {"commit_hash": commit, "metadata_derived": True}
    return {}


# Among cooperating workers, latest-started verified success owns main; not power-loss or external-writer safe.


@dataclass(frozen = True)
class _MainRefState:
    next_sequence: int = 1
    published_sequence: int = 0
    published_commit: str | None = None
    attempts: tuple[tuple[int, str], ...] = ()
    owners: tuple[tuple[int, str], ...] = ()


def _start_main_ref(state: _MainRefState, commit: str, owner: str) -> tuple[_MainRefState, int]:
    sequence = state.next_sequence
    return _MainRefState(
        sequence + 1,
        state.published_sequence,
        state.published_commit,
        (*state.attempts, (sequence, commit)),
        (*state.owners, (sequence, owner)),
    ), sequence


def _finish_main_ref(state: _MainRefState, sequence: int, verified: bool) -> _MainRefState:
    attempts = dict(state.attempts)
    commit = attempts.pop(sequence)
    publish = verified and sequence > state.published_sequence
    return _MainRefState(
        state.next_sequence,
        sequence if publish else state.published_sequence,
        commit if publish else state.published_commit,
        tuple(attempts.items()),
        tuple((seq, owner) for seq, owner in state.owners if seq != sequence),
    )


def _prune_main_ref_attempts(state: _MainRefState, owner_is_alive) -> _MainRefState:
    for sequence, owner in state.owners:
        if not owner_is_alive(owner):
            state = _finish_main_ref(state, sequence, False)
    return state


def _main_ref_owner_lock(lock_dir: Path, owner: str):
    # Soft locks survive SIGKILL and cannot prove ownership.
    from filelock import FileLock, SoftFileLock

    lock = FileLock(lock_dir / f"studio-main-owner-{owner}.lock")
    lock.acquire(timeout = 0)
    if isinstance(lock, SoftFileLock):
        lock.release()
        raise OSError("refs/main attempt ownership requires native file locks")
    return lock


def _main_ref_owner_is_alive(lock_dir: Path, owner: str) -> bool:
    from filelock import Timeout

    try:
        lock = _main_ref_owner_lock(lock_dir, owner)
    except Timeout:
        return True
    lock.release()
    Path(lock.lock_file).unlink(missing_ok = True)
    return False


def _load_main_ref_state(path: Path, previous: str | None) -> _MainRefState:
    try:
        raw = path.read_text(encoding = "utf-8")
    except FileNotFoundError:
        return _MainRefState(published_commit = previous)
    # Resetting a damaged journal could reuse a live peer's sequence.
    data = json.loads(raw)
    state = _MainRefState(
        data["next_sequence"],
        data["published_sequence"],
        data["published_commit"],
        tuple(tuple(attempt) for attempt in data["attempts"]),
        tuple(tuple(owner) for owner in data.get("owners", ())),
    )
    if (
        type(state.next_sequence) is not int
        or type(state.published_sequence) is not int
        or not 0 <= state.published_sequence < state.next_sequence
        or not (state.published_commit is None or isinstance(state.published_commit, str))
        or (state.published_sequence > 0 and state.published_commit is None)
        or len(dict(state.attempts)) != len(state.attempts)
        or any(
            type(sequence) is not int
            or not 0 < sequence < state.next_sequence
            or not isinstance(commit, str)
            or not _COMMIT_SHA.fullmatch(commit)
            for sequence, commit in state.attempts
        )
        or len(dict(state.owners)) != len(state.owners)
        or set(dict(state.owners)) != set(dict(state.attempts))
        or any(
            type(sequence) is not int
            or not isinstance(owner, str)
            or re.fullmatch(r"[0-9a-f]{32}", owner) is None
            for sequence, owner in state.owners
        )
    ):
        raise ValueError(f"Invalid refs/main publication state: {path}")
    return state


def _update_main_ref(
    repo_dir: Path,
    *,
    commit: str | None = None,
    sequence: int | None = None,
    verified: bool = False,
    on_publish = None,
    owner: str | None = None,
    expected_files = (),
    repo_id: str | None = None,
    records_folders: bool = False,
) -> int | None:
    """No network or transfer under this lock."""
    from huggingface_hub.utils import WeakFileLock

    lock_dir = repo_dir.parent / ".locks" / repo_dir.name
    lock_dir.mkdir(parents = True, exist_ok = True)
    state_path = lock_dir / "studio-main.json"
    ref = repo_dir / "refs" / "main"
    with WeakFileLock(lock_dir / "studio-main.lock"):
        previous = _read_ref(ref)
        before = _prune_main_ref_attempts(
            _load_main_ref_state(state_path, previous),
            lambda attempt_owner: _main_ref_owner_is_alive(lock_dir, attempt_owner),
        )
        attempt = None
        if commit is not None:
            if owner is None:
                raise ValueError("refs/main attempt requires a live owner")
            state, sequence = _start_main_ref(before, commit, owner)
        else:
            attempt = dict(before.attempts).get(sequence)
            state = _finish_main_ref(before, sequence, verified)
        if verified and attempt is not None:
            # Before refs/main moves, so no crash leaves an older folder with no way back.
            try:
                from hub.utils.precision_ledger import record_verified_folders
                record_verified_folders(
                    repo_dir,
                    attempt,
                    sequence,
                    expected_files if records_folders else (),
                    next_sequence = state.next_sequence,
                    previous = previous if previous != state.published_commit else None,
                    repo_id = repo_id,
                )
            except Exception as e:
                print(f"Could not record verified precision folders ({e})", file = sys.stderr)
        try:
            _write_ref(state_path, json.dumps(asdict(state)))
            if verified and previous != state.published_commit:
                _write_ref(ref, state.published_commit)
        except BaseException:
            if verified:
                # A failed publication must not disown an older active success.
                failed = _finish_main_ref(before, sequence, False)
                _write_ref(state_path, json.dumps(asdict(failed)))
                if _read_ref(ref) != previous:
                    if previous is None:
                        ref.unlink(missing_ok = True)
                    else:
                        _write_ref(ref, previous)
            raise
        # Reclaim under this lock so no new peer loses its snapshot.
        if verified and state.published_sequence == sequence and on_publish is not None:
            on_publish(state)
    return sequence


def _pinned_snapshot_download(
    snapshot_download,
    commit,
    *,
    expected_files = (),
    verify = None,
    on_publish = None,
    records_folders: bool = False,
    **kwargs,
):
    """Transfer and verify outside the lock; publish and reclaim under it."""
    from hub.utils.snapshot_reuse import repo_cache_dir

    repo_type, repo_id = kwargs.get("repo_type") or "model", kwargs["repo_id"]
    repo_dir = repo_cache_dir(repo_type, repo_id)
    if commit is None:
        commit = _read_ref(repo_dir / "refs" / "main")
    pin = _pinned_revision(repo_type, repo_id, commit)
    if not pin:
        raise OSError(
            f"Cannot resolve an immutable revision for {repo_id}; retry when metadata is available"
        )

    lock_dir = repo_dir.parent / ".locks" / repo_dir.name
    lock_dir.mkdir(parents = True, exist_ok = True)
    owner = uuid.uuid4().hex
    owner_lock = _main_ref_owner_lock(lock_dir, owner)
    try:
        sequence = _update_main_ref(repo_dir, commit = commit, owner = owner)
        try:
            path = snapshot_download(**kwargs, **pin)
            if Path(path).name != commit or not Path(path).is_dir():
                raise OSError(
                    f"Pinned download of {repo_id} returned a snapshot other than {commit}"
                )
            # Legacy Hub can return an incomplete snapshot after metadata fails; check before publishing it.
            if expected_files:
                from hub.utils.download_manifest import Manifest, verify_against_disk
                manifest = Manifest(repo_type, repo_id, None, "", tuple(expected_files))
                if not verify_against_disk(manifest, Path(path)).ok:
                    raise OSError(f"Pinned snapshot of {repo_id} is incomplete")
            if verify is not None:
                verify(path)
        except BaseException:
            _update_main_ref(repo_dir, sequence = sequence)
            raise
        if records_folders and not expected_files:
            # No plan: verify only checked what was on disk, so record what readers would admit.
            from hub.utils.download_manifest import expected_files_from_snapshot_dir
            from hub.utils.mlx_variants import admitted_main_folders

            admitted = admitted_main_folders(repo_id, repo_dir, Path(path))
            expected_files = [
                f
                for f in expected_files_from_snapshot_dir(Path(path))
                if f.path.partition("/")[0] in admitted
            ]
        _update_main_ref(
            repo_dir,
            sequence = sequence,
            verified = True,
            on_publish = on_publish,
            expected_files = expected_files,
            repo_id = repo_id,
            records_folders = records_folders,
        )
        return path
    finally:
        owner_lock.release()
        Path(owner_lock.lock_file).unlink(missing_ok = True)


def _rebuild_header_only_ggufs(
    repo_type: RepoType, repo_id: str, commit_hash, expected_files: list, hf_token: str | None
) -> None:
    """Only pending image/video GGUFs with header-only changes are rebuilt from an older snapshot."""
    try:
        from hub.utils.download_manifest import expected_path_is_safe, normalized_commit_hash
        from hub.utils.gguf_header_delta import (
            _is_media_gguf,
            delta_enabled,
            hub_range_fetcher,
            rebuild_from_older_snapshot,
        )
        from hub.utils.snapshot_reuse import repo_cache_dir

        commit = normalized_commit_hash(commit_hash)
        if not commit or not delta_enabled():
            return
        repo_dir = repo_cache_dir(repo_type, repo_id)
        protected = _protected_blob_hashes()
        for item in expected_files:
            path = getattr(item, "path", None)
            digest = getattr(item, "sha256", None)
            size = int(getattr(item, "size", 0) or 0)
            if not expected_path_is_safe(path) or not str(path).lower().endswith(".gguf"):
                continue
            result = rebuild_from_older_snapshot(
                repo_dir,
                commit,
                path,
                size,
                digest or "",
                hub_range_fetcher(repo_id, path, hf_token, repo_type = repo_type, revision = commit),
                protected_blob_hashes = protected,
                media_gate = lambda old, path = path: _is_media_gguf(old, repo_id, path),
            )
            if result.placed:
                print(
                    f"Rebuilt {path} from the cached older copy (only its header changed): fetched "
                    f"{result.fetched_bytes / 1e6:.2f} MB instead of {result.size / 1e9:.2f} GB.",
                    file = sys.stderr,
                )
    except Exception as exc:  # noqa: BLE001 - an optimisation only: snapshot_download fetches what is left
        print(f"GGUF header reuse skipped for {repo_id}: {exc}", file = sys.stderr)


_fetching: tuple[int, float] = (0, 0.0)
_heartbeat = None
_SPEED_BYTES = 100_000_000


def _speed_path() -> Path | None:
    from hub.utils.state_dir import state_root
    root = state_root(create = True)
    return root / "download_speed.txt" if root else None


def _last_speed() -> float | None:
    try:
        return float(_speed_path().read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _keep_speed() -> None:
    size, began = _fetching
    if size < _SPEED_BYTES:
        return
    try:
        speed = size / (time.monotonic() - began)
        _speed_path().write_text(f"{speed:.0f}", encoding = "utf-8")
    except Exception:  # noqa: BLE001
        pass


def _start_clock(repo_type: RepoType, repo_id: str, files: list) -> None:
    global _fetching
    from hub.utils.download_registry import existing_blob_bytes

    hashes = frozenset(f.sha256 for f in files if getattr(f, "sha256", None))
    have = existing_blob_bytes(repo_type, repo_id, hashes) if hashes else 0
    _fetching = (sum(int(f.size or 0) for f in files) - have, time.monotonic())


def _at_lowest_priority(work, *args) -> None:
    """In a thread of its own, as the download after it runs at the normal priority again."""
    from core.inference.page_read_ahead import _lowest_priority

    def run() -> None:
        _lowest_priority()
        work(*args)

    thread = threading.Thread(target = run, daemon = True)
    thread.start()
    thread.join()


def _copy_cached_tables(
    repo_id: str, commit_hash, expected_files: list, hf_token: str | None
) -> None:
    """A quant's table shard and the repo's standalone Engram table differ in a few header bytes: copy, don't fetch."""
    try:
        from core.inference.engram_tables import cached_table_files
        from hub.utils.download_manifest import expected_path_is_safe, normalized_commit_hash
        from hub.utils.gguf_header_delta import (
            delta_enabled,
            hub_range_fetcher,
            rebuild_from_older_snapshot,
        )
        from hub.utils.snapshot_reuse import _needs_reuse, repo_cache_dir
        from utils.download_capacity import download_free_bytes

        commit = normalized_commit_hash(commit_hash)
        if not commit or not delta_enabled():
            return
        repo_dir = repo_cache_dir("model", repo_id)
        tables: dict[int, list[Path]] = {}
        for table in cached_table_files(repo_dir):
            tables.setdefault(table.stat().st_size, []).append(table)
        if not tables:
            return
        absent = [
            item
            for item in expected_files
            if _needs_reuse(
                repo_dir, repo_dir / "snapshots" / commit / item.path, item.sha256 or "-"
            )
        ]
        # A copy takes the room of a download: leave none behind for a download that is refused next.
        if sum(int(item.size or 0) for item in absent) > download_free_bytes(repo_dir.parent):
            return
        speed = _last_speed()
        for item in absent:
            size = int(getattr(item, "size", 0) or 0)
            path = getattr(item, "path", None)
            if size not in tables or not expected_path_is_safe(path):
                continue
            slower = threading.Event()
            began, written = time.monotonic(), 0

            def on_write(
                n: int,
                slower = slower,
                began = began,
            ) -> None:
                nonlocal written
                written += n
                if _heartbeat is not None:
                    _heartbeat.add(n)
                took = time.monotonic() - began
                if speed and took > 3 and written < took * speed:
                    slower.set()  # the line is faster than this disk

            result = rebuild_from_older_snapshot(
                repo_dir,
                commit,
                path,
                size,
                getattr(item, "sha256", None) or "",
                hub_range_fetcher(repo_id, path, hf_token, revision = commit),
                protected_blob_hashes = _protected_blob_hashes(),
                cancel_event = slower,
                tables = tables[size],
                on_write = on_write,
            )
            if result.placed:
                print(
                    f"Made {path} from the Engram table on this PC: fetched "
                    f"{result.fetched_bytes / 1e3:.0f} KB instead of {size / 1e9:.2f} GB.",
                    file = sys.stderr,
                )
    except Exception as exc:  # noqa: BLE001 - an optimisation only: snapshot_download fetches what is left
        print(f"Engram table reuse skipped for {repo_id}: {exc}", file = sys.stderr)


def _share_files_of_other_models(
    repo_id: str, commit: str, expected_files: list, hf_token: str | None
) -> None:
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from hub.utils import download_heartbeat
    from hub.utils.shared_files import link_files_of_other_models
    from hub.utils.snapshot_reuse import hub_remote_digests

    path = download_heartbeat.checked_path(os.getpid())
    checked = download_heartbeat.HeartbeatWriter(path)

    def on_read(n: int) -> None:
        nonlocal checked
        if not n:
            # A copy is done: its bytes are on disk or get downloaded, so the count restarts.
            download_heartbeat.remove(path)
            checked = download_heartbeat.HeartbeatWriter(path)
            return
        checked.add(n)
        if _heartbeat is not None:
            # Reading a big file is no stall.
            _heartbeat.add(n)

    try:
        linked = link_files_of_other_models(
            repo_id,
            commit,
            expected_files,
            ask = lambda repo, revision, paths: _metadata_read(
                lambda token: hub_remote_digests("model", repo, token)(revision, paths), hf_token
            ),
            allowed = lambda name: _metadata_read(
                get_hf_file_metadata, hf_token, hf_hub_url(repo_id, name, revision = commit)
            ).etag,
            protected = _protected_blob_hashes(),
            speed = _last_speed(),
            on_read = on_read,
        )
    finally:
        download_heartbeat.remove(path)
    for name, other, size in linked:
        print(
            f"{name} ({size / 1e9:.2f} GB) is the same file as in {other}: it is on this PC once "
            "and was not downloaded.",
            file = sys.stderr,
        )


def _reuse_unchanged_files(
    repo_type: RepoType, repo_id: str, commit_hash, expected_files: list, hf_token: str | None
) -> list:
    """Links unchanged files from older snapshots into this commit; returns those still to download."""
    from hub.utils.snapshot_reuse import paths_in_snapshot, reuse_unchanged_snapshot_files

    if not expected_files or not commit_hash:
        return list(expected_files)
    result = reuse_unchanged_snapshot_files(
        repo_type,
        repo_id,
        commit_hash,
        expected_files,
        # Always hash locally: a Hub digest does not prove what is on disk now.
        protected_blob_hashes = _protected_blob_hashes(),
    )
    if result.reused:
        print(
            f"Reused {len(result.reused)} unchanged file(s) ({result.reused_bytes / 1e9:.2f} GB) "
            f"from an older snapshot of {repo_id} instead of downloading them again.",
            file = sys.stderr,
        )
    _rebuild_header_only_ggufs(repo_type, repo_id, commit_hash, expected_files, hf_token)
    if repo_type == "model":
        _share_files_of_other_models(repo_id, commit_hash, expected_files, hf_token)
        _at_lowest_priority(_copy_cached_tables, repo_id, commit_hash, expected_files, hf_token)
    # Already-placed files have no blob for the preflight to discount, so drop them here.
    present = paths_in_snapshot(
        repo_type, repo_id, commit_hash, [getattr(f, "path", None) for f in expected_files]
    )
    to_download = [f for f in expected_files if getattr(f, "path", None) not in present]
    _start_clock(repo_type, repo_id, to_download)
    return to_download


def _dataset_info_with_retry(repo_id: str, hf_token: str | None):
    from huggingface_hub import HfApi
    api = HfApi()
    return _retry_metadata_fetch(
        repo_id,
        lambda timeout: _metadata_read(
            api.dataset_info,
            hf_token,
            repo_id,
            timeout = timeout,
            files_metadata = True,
        ),
        label = "Dataset metadata",
    )


# drain_stderr_excerpt keeps 500-character head/tail windows; a longer list loses the diagnostic.
_VERIFY_PATH_LIST_CAP = 10


def _format_path_list(paths: tuple[str, ...], cap: int = _VERIFY_PATH_LIST_CAP) -> str:
    if len(paths) <= cap:
        return ", ".join(paths)
    head = ", ".join(paths[:cap])
    return f"{head}, ... and {len(paths) - cap} more"


def _verify_completed_download(
    repo_type: RepoType,
    repo_id: str,
    variant: str | None,
    snapshot_path: str,
    *,
    metadata_unavailable: bool = False,
) -> None:
    """No manifest means verification is unavailable (writing it is best-effort), so trust the exit code."""
    from hub.utils import download_manifest

    manifest = download_manifest.read_manifest(repo_type, repo_id, variant)
    if manifest is None:
        return
    result = download_manifest.verify_against_disk(
        manifest,
        Path(snapshot_path),
    )
    if result.ok:
        return
    label = f"{repo_id}{f' [{variant}]' if variant else ''}"
    if metadata_unavailable:
        print(
            f"Could not reach Hugging Face for {label} and the copy on disk is "
            f"incomplete ({len(result.missing)} file(s) missing, "
            f"{len(result.size_mismatched)} the wrong size). Access to a private "
            "or restricted repo may have been lost (HF token removed or "
            "changed), the connection dropped, or Hugging Face is temporarily "
            "unavailable. Set a valid HF token or reconnect, then resume the "
            "download.",
            file = sys.stderr,
        )
    else:
        print(
            f"Verification failed for {label}: snapshot_download completed but "
            f"{len(result.missing)} expected file(s) are missing and "
            f"{len(result.size_mismatched)} have incorrect size on disk.",
            file = sys.stderr,
        )
    if result.missing:
        print(
            f"Missing: {_format_path_list(result.missing)}",
            file = sys.stderr,
        )
    if result.size_mismatched:
        print(
            f"Size mismatched: {_format_path_list(result.size_mismatched)}",
            file = sys.stderr,
        )
    sys.exit(1)


def _link_stored_files(
    repo_type: str, repo_id: str, files: list, commit: str | None, hf_token: str | None, root: Path
) -> list[Path]:
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from hub.utils.common_store import link_stored_files
    return link_stored_files(
        repo_type,
        repo_id,
        files,
        root,
        head = lambda name: _metadata_read(
            get_hf_file_metadata,
            hf_token,
            hf_hub_url(repo_id, name, repo_type = repo_type, revision = commit),
        ),
        protected = _protected_blob_hashes(),
    )


def _preflight_disk_space(
    repo_type: str,
    repo_id: str,
    expected_files: list,
    commit_hash: str | None = None,
    hf_token: str | None = None,
) -> None:
    """Fail-open: if size or free space cannot be determined, never block the download."""
    from hub.utils import download_reservations
    from hub.utils.hf_cache_state import hf_cache_root
    from utils.download_capacity import download_free_bytes

    try:
        files = []
        for expected in expected_files:
            size = int(getattr(expected, "size", 0) or 0)
            if size > 0:
                blob_hash = getattr(expected, "sha256", None)
                files.append((blob_hash or None, getattr(expected, "path", None), size))
        if not files:
            return
        root = hf_cache_root(create = True)
        if root is None:
            return
        linked = _link_stored_files(
            repo_type, repo_id, expected_files, commit_hash, hf_token, Path(root)
        )

        def still_needed() -> int:
            sizes, unhashed_bytes, have = download_reservations.pending_bytes(
                repo_type, repo_id, commit_hash, files, root
            )
            return max(0, sum(sizes.values()) + unhashed_bytes - have)

        if still_needed() <= 0:
            return
    except Exception:
        return

    def measure() -> tuple[int, int]:
        return still_needed(), download_free_bytes(root)

    try:
        reserved, remaining, free = download_reservations.claim(
            repo_type, repo_id, root, commit_hash, files, measure
        )
    except Exception:
        reserved = 0
        try:
            remaining, free = measure()
        except Exception:
            return

    if remaining > 0 and free - reserved < remaining:
        others = (
            f" after the {reserved / 1e9:.1f} GB that downloads already in progress still need"
            if reserved
            else ""
        )
        if linked:
            from hub.utils.common_store import unlink_stored_files
            unlink_stored_files(linked, Path(root))
        print(
            f"Not enough disk space to download {repo_id}: need about "
            f"{remaining / 1e9:.1f} GB free in {root}, but only "
            f"{max(0, free - reserved) / 1e9:.1f} GB is available{others}. Free up space and "
            "try again.",
            file = sys.stderr,
        )
        sys.exit(1)


def _snapshot_download_plan(info) -> tuple[list[str], list]:
    from hub.utils.download_manifest import ExpectedFile
    from hub.utils.snapshot_filters import (
        resolve_snapshot_ignore_patterns_for_files,
        snapshot_download_siblings,
    )

    filenames = [s.rfilename for s in info.siblings if isinstance(s.rfilename, str)]
    filtered = snapshot_download_siblings(info.siblings)
    expected_files = [
        ExpectedFile(
            path = s.rfilename,
            size = int(getattr(s, "size", 0) or 0),
            sha256 = sibling_sha256(s),
        )
        for s in filtered
        if isinstance(s.rfilename, str)
    ]
    return resolve_snapshot_ignore_patterns_for_files(filenames), expected_files


def _dataset_expected_files(info) -> list:
    from hub.utils.download_manifest import ExpectedFile
    return [
        ExpectedFile(
            path = s.rfilename,
            size = int(getattr(s, "size", 0) or 0),
            sha256 = sibling_sha256(s),
        )
        for s in info.siblings
        if isinstance(s.rfilename, str)
    ]


def _exact_dataset_snapshot_target(repo_id: str, snapshot_path: str, commit_hash):
    from hub.utils import download_manifest
    from hub.utils.state_dir import repo_cache_basename

    normalized_commit = download_manifest.normalized_commit_hash(commit_hash)
    if normalized_commit is None:
        return None
    try:
        snapshot = Path(snapshot_path).expanduser().resolve(strict = True)
        repo_dir = snapshot.parent.parent
        hub_cache = repo_dir.parent.resolve(strict = True)
    except (OSError, RuntimeError, ValueError):
        return None
    if (
        snapshot.name != normalized_commit
        or snapshot.parent.name != "snapshots"
        or repo_dir.name.casefold() != repo_cache_basename("dataset", repo_id).casefold()
    ):
        return None
    return normalized_commit, snapshot, hub_cache


def _write_dataset_completion_from_metadata(
    repo_id: str, snapshot_path: str, commit_hash, expected_files, mode: str
) -> bool:
    from hub.utils import download_manifest

    target = _exact_dataset_snapshot_target(repo_id, snapshot_path, commit_hash)
    files = tuple(expected_files)
    if target is None or not files:
        return False
    normalized_commit, snapshot, hub_cache = target
    verification_manifest = download_manifest.Manifest(
        repo_type = "dataset",
        repo_id = repo_id,
        variant = None,
        started_at = "",
        expected_files = files,
        transport = mode,
        hub_cache = str(hub_cache),
        version = 2,
        commit_hash = normalized_commit,
        metadata_derived = True,
    )
    if not download_manifest.verify_against_disk(
        verification_manifest,
        snapshot,
    ).ok:
        return False
    return download_manifest.write_dataset_completion(
        repo_id,
        normalized_commit,
        files,
        mode,
        hub_cache = hub_cache,
    )


def _recover_manifest_after_download(
    repo_type: RepoType,
    repo_id: str,
    snapshot_path: str,
    mode: str,
    *,
    fetch_info,
    expected_files_from_info,
    label: str = "",
) -> None:
    from hub.utils import download_manifest
    from hub.utils.hf_cache_state import has_active_incomplete_blobs

    existing = download_manifest.read_manifest(repo_type, repo_id, None)
    if existing is not None:
        if repo_type != "dataset":
            return
        if existing.metadata_derived and existing.commit_hash is not None:
            _write_dataset_completion_from_metadata(
                repo_id,
                snapshot_path,
                existing.commit_hash,
                existing.expected_files,
                mode,
            )
            return

    try:
        info = fetch_info()
        expected_files = expected_files_from_info(info)
        manifest_kwargs = {}
        if repo_type == "dataset":
            exact_target = _exact_dataset_snapshot_target(
                repo_id,
                snapshot_path,
                getattr(info, "sha", None),
            )
            if exact_target is not None:
                manifest_kwargs = {
                    "commit_hash": exact_target[0],
                    "metadata_derived": True,
                }
            _write_dataset_completion_from_metadata(
                repo_id,
                snapshot_path,
                getattr(info, "sha", None),
                expected_files,
                mode,
            )
        if download_manifest.write_manifest(
            repo_type,
            repo_id,
            None,
            expected_files,
            mode,
            **manifest_kwargs,
        ):
            return
        reason = "manifest write failed"
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"

    if existing is not None:
        return

    if has_active_incomplete_blobs(repo_type, repo_id):
        print(
            f"{label}could not reach Hugging Face for {repo_id} and the copy on "
            "disk is still incomplete. Access to a private or restricted repo may "
            "have been lost (HF token removed or changed), the connection dropped, "
            "or Hugging Face is temporarily unavailable. Set a valid HF token or "
            "reconnect, then resume the download.",
            file = sys.stderr,
        )
        sys.exit(1)

    fallback_files = download_manifest.expected_files_from_snapshot_dir(Path(snapshot_path))
    if fallback_files and download_manifest.write_manifest(
        repo_type,
        repo_id,
        None,
        fallback_files,
        mode,
    ):
        print(
            f"{label}could not record the metadata manifest for {repo_id}, "
            "recorded one from the downloaded files so completion "
            f"is tracked ({reason})",
            file = sys.stderr,
        )
    else:
        print(
            f"{label}could not record the metadata manifest for {repo_id}, "
            f"{download_manifest.MANIFEST_DEGRADED_MARKER} ({reason})",
            file = sys.stderr,
        )


def _download_snapshot(
    repo_id: str,
    hf_token: str | None,
    mode: str,
    tqdm_class: type | None = None,
) -> None:
    from huggingface_hub import snapshot_download
    from hub.utils.download_registry import prepare_cache_for_transport
    from hub.utils import download_manifest

    try:
        info = _model_info_with_retry(repo_id, hf_token)
    except Exception as e:
        print(
            f"metadata unavailable, downloading full snapshot for {repo_id} "
            f"({type(e).__name__}: {e})",
            file = sys.stderr,
        )
        info = None

    commit = getattr(info, "sha", None)
    download_manifest.clear_cancel_marker("model", repo_id, None)
    if info is not None:
        ignore_patterns, expected_files = _snapshot_download_plan(info)
        download_manifest.write_manifest(
            "model",
            repo_id,
            None,
            expected_files,
            mode,
            **_model_manifest_attestation(getattr(info, "sha", None)),
        )
    else:
        ignore_patterns = list(SNAPSHOT_IGNORE_PATTERNS)
        manifest = download_manifest.read_manifest("model", repo_id, None)
        expected_files = list(manifest.expected_files) if manifest is not None else []
        if manifest is not None and manifest.metadata_derived:
            commit = download_manifest.normalized_commit_hash(manifest.commit_hash)

    # Protects other variants' paused partials, but only when metadata gives this job its own plan.
    own = {f.sha256 for f in expected_files if f.sha256}
    others = _variant_blob_hashes(repo_id) - own if info is not None else frozenset()
    purged = prepare_cache_for_transport(
        "model", repo_id, mode, protected_blob_hashes = _protected_blob_hashes() | others
    )
    if purged:
        print(
            f"Purged {purged} untrusted partial blob(s) for {repo_id} "
            f"before starting {mode} download.",
            file = sys.stderr,
        )
    to_download = _reuse_unchanged_files(
        "model", repo_id, getattr(info, "sha", None), expected_files, hf_token
    )
    _preflight_disk_space("model", repo_id, to_download, commit, hf_token)

    def verify(snapshot_path: str) -> None:
        if info is None:
            _recover_manifest_after_download(
                "model",
                repo_id,
                snapshot_path,
                mode,
                fetch_info = lambda: _model_info_with_retry(repo_id, hf_token),
                expected_files_from_info = lambda recovered: _snapshot_download_plan(recovered)[1],
            )
        _verify_completed_download(
            "model",
            repo_id,
            None,
            snapshot_path,
            metadata_unavailable = info is None,
        )

    _pinned_snapshot_download(
        snapshot_download,
        commit,
        expected_files = expected_files,
        verify = verify,
        # A repo with no root checkpoint fetches its precision folders whole.
        records_folders = True,
        on_publish = _reclaim_replaced_mlx_root(repo_id),
        repo_id = repo_id,
        token = _hf_token_arg(hf_token),
        ignore_patterns = ignore_patterns,
        max_workers = _file_workers(mode),
        tqdm_class = tqdm_class,
    )


def _gguf_variant_target_plan(
    repo_id: str, variant: str, hf_token: str | None
) -> GgufVariantPlan | None:
    try:
        info = _model_info_with_retry(repo_id, hf_token)
    except Exception as e:
        print(
            f"metadata unavailable, cannot resolve GGUF variant '{variant}' "
            f"for {repo_id} ({type(e).__name__}: {e})",
            file = sys.stderr,
        )
        raise RuntimeError(
            f"Metadata unavailable while resolving GGUF variant '{variant}' " f"for {repo_id}"
        ) from e
    # Not .get: under a shared container every key is qualified, so plain pins would miss.
    return resolve_variant_plan(info.siblings, variant, repo_id)


def _variant_reclaimer(repo_id: str, variant: str, plan, hf_token: str | None):
    from hub.utils.mlx_variants import is_precision_folder

    # BF16 or FP8 also names a GGUF quant; only a folder of non-GGUF files is a precision folder.
    mlx_folder = is_precision_folder(variant) and not any(
        name.lower().endswith(".gguf") for name in plan.target_filenames
    )

    def reclaim(state: _MainRefState) -> None:
        try:
            from hub.services.models.deletion import reclaim_replaced_gguf_variant
            from hub.utils.snapshot_reuse import repo_cache_dir

            if mlx_folder:
                # The ledger and snapshots keep the Hub's spelling; the request may be lowercased.
                folder = plan.target_filenames[0].split("/", 1)[0]
                _reclaim_mlx_copies(repo_id, folder, state)
                return
            reclaim_replaced_gguf_variant(
                repo_id,
                variant,
                plan.main_hashes,
                hf_token,
                hub_cache = repo_cache_dir("model", repo_id).parent,
                protected_revisions = frozenset(
                    [state.published_commit, *(sha for _, sha in state.attempts)]
                ),
                published_revision = state.published_commit,
            )
        except Exception as e:
            print(
                f"Verified update for {repo_id} [{variant}], but stale-cache "
                f"reclaim failed ({type(e).__name__}: {e})",
                file = sys.stderr,
            )

    return reclaim


def _variant_blob_hashes(repo_id: str) -> frozenset[str]:
    from hub.utils import download_manifest

    hashes = set()
    for variant, _path in download_manifest.iter_variant_manifests("model", repo_id):
        manifest = download_manifest.read_manifest("model", repo_id, variant)
        hashes.update(f.sha256 for f in (manifest.expected_files if manifest else ()) if f.sha256)
    return frozenset(hashes)


def _reclaim_replaced_mlx_root(repo_id: str):
    from hub.utils.mlx_variants import looks_like_mlx_repo

    if not looks_like_mlx_repo(repo_id):
        return None

    def reclaim(state: _MainRefState) -> None:
        from hub.utils.precision_ledger import read_ledger
        from hub.utils.snapshot_reuse import repo_cache_dir
        try:
            ledger = read_ledger(repo_cache_dir("model", repo_id))
            # The folders this publication verified are superseded elsewhere too.
            for folder in [
                None,
                *(f for f, e in ledger.items() if e["commit"] == state.published_commit),
            ]:
                _reclaim_mlx_copies(repo_id, folder, state)
        except Exception as e:
            print(
                f"Verified update for {repo_id}, but stale-cache reclaim failed "
                f"({type(e).__name__}: {e})",
                file = sys.stderr,
            )

    return reclaim


def _reclaim_mlx_copies(repo_id: str, folder: str | None, state: _MainRefState) -> None:
    from hub.services.models.deletion import reclaim_replaced_mlx_copies
    from hub.utils.snapshot_reuse import repo_cache_dir
    reclaim_replaced_mlx_copies(
        repo_id,
        folder,
        hub_cache = repo_cache_dir("model", repo_id).parent,
        published_revision = state.published_commit,
        protected_revisions = frozenset(sha for _, sha in state.attempts),
    )


def _download_gguf_variant(
    repo_id: str,
    variant: str,
    hf_token: str | None,
    mode: str,
    tqdm_class: type | None = None,
    engram_precision: str | None = None,
) -> None:
    from huggingface_hub import snapshot_download
    from hub.utils.download_registry import prepare_cache_for_transport
    from hub.utils.hf_cache_state import has_active_incomplete_blobs
    from hub.utils import download_manifest
    from hub.utils.snapshot_reuse import repo_cache_dir

    metadata_unavailable = False
    try:
        plan = _gguf_variant_target_plan(repo_id, variant, hf_token)
    except RuntimeError:
        plan = None
        metadata_unavailable = True

    commit = None if metadata_unavailable else _RESOLVED_COMMITS.get(repo_id)
    if not metadata_unavailable:
        if plan is None:
            print(
                f"No GGUF shards matching variant '{variant}' in {repo_id}",
                file = sys.stderr,
            )
            sys.exit(1)
        if engram_precision:
            if plan.engram_table(engram_precision) is None:
                print(
                    f"{repo_id} publishes no {engram_precision} Engram table",
                    file = sys.stderr,
                )
                sys.exit(1)
            # The standalone table in place of the quant's own table shard.
            plan = plan.with_engram(engram_precision)
        targets = list(plan.target_filenames)
        expected_files = list(plan.expected_files)
        main_blob_hashes = plan.main_hashes
        companion_blob_hashes = plan.companion_hashes
        download_manifest.write_manifest(
            "model",
            repo_id,
            variant,
            expected_files,
            mode,
            older_copies = download_manifest.older_copies_for_update(
                repo_id, variant, commit, repo_cache_dir("model", repo_id)
            ),
            **_model_manifest_attestation(commit),
        )
    else:
        # No metadata: resume the manifest's exact shards so surviving .incomplete blobs are reused.
        manifest = download_manifest.read_manifest("model", repo_id, variant)
        if manifest is None or not manifest.expected_files:
            print(
                f"Metadata unavailable and no manifest to resume GGUF "
                f"variant '{variant}' for {repo_id}",
                file = sys.stderr,
            )
            sys.exit(1)
        from core.inference.engram_tables import engram_table_precision

        recorded = {engram_table_precision(f.path) for f in manifest.expected_files} - {None}
        if {p.upper() for p in recorded} != (
            {engram_precision.upper()} if engram_precision else set()
        ):
            print(
                f"Metadata unavailable and the existing manifest for GGUF variant '{variant}' of "
                f"{repo_id} fetches a different Engram table; retry when metadata is available.",
                file = sys.stderr,
            )
            sys.exit(1)
        plan = plan_from_expected_files(variant, manifest.expected_files)
        if manifest.metadata_derived:
            commit = download_manifest.normalized_commit_hash(manifest.commit_hash)
        targets = list(plan.target_filenames)
        expected_files = list(plan.expected_files)
        download_manifest.write_manifest(
            "model",
            repo_id,
            variant,
            expected_files,
            mode,
            older_copies = manifest.older_copies,
            **_model_manifest_attestation(commit),
        )
        main_blob_hashes = plan.main_hashes
        companion_blob_hashes = plan.companion_hashes
        print(
            f"Metadata unavailable; resuming GGUF variant '{variant}' for "
            f"{repo_id} from the existing manifest.",
            file = sys.stderr,
        )

    download_manifest.clear_cancel_marker("model", repo_id, variant)
    purge_blob_hashes = main_blob_hashes
    if not main_blob_hashes:
        if has_active_incomplete_blobs("model", repo_id):
            print(
                f"GGUF variant '{variant}' for {repo_id} has partial cache state "
                "but no resolvable blob hashes; delete the partial download or "
                "retry when metadata is available.",
                file = sys.stderr,
            )
            sys.exit(1)
        purge_blob_hashes = frozenset()
        print(
            f"GGUF variant '{variant}' for {repo_id} has no resolvable blob "
            "hashes; starting without partial cache reuse.",
            file = sys.stderr,
        )
    # The shared mmproj companion is never purged while a concurrent peer is writing it.
    purged = prepare_cache_for_transport(
        "model",
        repo_id,
        mode,
        variant,
        only_blob_hashes = purge_blob_hashes,
        companion_blob_hashes = companion_blob_hashes,
        protected_blob_hashes = _protected_blob_hashes(),
    )
    if purged:
        print(
            f"Purged {purged} untrusted partial blob(s) for {repo_id} "
            f"before starting {mode} download.",
            file = sys.stderr,
        )
    to_download = (
        expected_files
        if metadata_unavailable
        else _reuse_unchanged_files("model", repo_id, commit, expected_files, hf_token)
    )
    _preflight_disk_space("model", repo_id, to_download, commit, hf_token)
    from hub.utils.mlx_variants import is_precision_folder

    snapshot_path = _pinned_snapshot_download(
        snapshot_download,
        commit,
        expected_files = expected_files,
        on_publish = _variant_reclaimer(repo_id, variant, plan, hf_token),
        records_folders = is_precision_folder(variant),
        repo_id = repo_id,
        token = _hf_token_arg(hf_token),
        allow_patterns = targets,
        max_workers = _file_workers(mode),
        tqdm_class = tqdm_class,
    )
    _verify_completed_download(
        "model",
        repo_id,
        variant,
        snapshot_path,
        metadata_unavailable = metadata_unavailable,
    )


_DECODER_CONFIG = "vae/config.json"


def _decoder_config_first(snapshot_download, files: list[str]):
    """Fetch the decoder config first so Studio can build its GPU kernels during the download."""
    if _DECODER_CONFIG not in files:
        return snapshot_download

    def transfer(**kwargs):
        def fetch() -> None:
            from huggingface_hub import hf_hub_download
            try:
                hf_hub_download(
                    kwargs["repo_id"],
                    _DECODER_CONFIG,
                    revision = kwargs["revision"],
                    token = kwargs.get("token"),
                )
            except Exception:  # noqa: BLE001 - the download fetches it again and reports
                pass

        early = threading.Thread(target = fetch, name = "decoder-config-first", daemon = True)
        early.start()
        path = snapshot_download(**kwargs)
        early.join(5)
        return path

    return transfer


def _download_scoped_snapshot(
    repo_id: str,
    scope: str,
    files: list[str],
    hf_token: str | None,
    mode: str,
    tqdm_class: type | None = None,
) -> None:
    """Fetches only `files`, keyed by `scope` so it is never judged against the full repo's manifest."""
    from huggingface_hub import HfApi, snapshot_download
    from hub.utils.download_registry import prepare_cache_for_transport
    from hub.utils import download_manifest
    from hub.utils.download_manifest import ExpectedFile

    wanted = set(files)
    try:
        info = _model_info_with_retry(repo_id, hf_token)
    except Exception as e:
        print(
            f"metadata unavailable for scoped download of {repo_id} " f"({type(e).__name__}: {e})",
            file = sys.stderr,
        )
        info = None

    commit = getattr(info, "sha", None)
    expected_files: list[ExpectedFile] = []
    blob_hashes: frozenset[str] = frozenset()
    if info is not None:
        siblings = [s for s in info.siblings if getattr(s, "rfilename", None) in wanted]
        # snapshot_download succeeds on unmatched patterns, so every requested file must resolve here.
        missing = sorted(set(wanted) - {getattr(s, "rfilename", None) for s in siblings})
        if missing:
            print(
                f"Scoped download of {repo_id} cannot resolve "
                f"{len(missing)} requested file(s): {_format_path_list(missing)}",
                file = sys.stderr,
            )
            sys.exit(1)
        expected_files = [
            ExpectedFile(
                path = s.rfilename,
                size = int(getattr(s, "size", 0) or 0),
                sha256 = sibling_sha256(s),
            )
            for s in siblings
        ]
        from hub.utils.snapshot_filters import blob_hashes_for_siblings

        blob_hashes = blob_hashes_for_siblings(siblings)
        download_manifest.write_manifest(
            "model",
            repo_id,
            scope,
            expected_files,
            mode,
            **_model_manifest_attestation(getattr(info, "sha", None)),
        )
    else:
        manifest = download_manifest.read_manifest("model", repo_id, scope)
        if manifest is not None:
            expected_files = list(manifest.expected_files)
            if manifest.metadata_derived:
                commit = download_manifest.normalized_commit_hash(manifest.commit_hash)

    download_manifest.clear_cancel_marker("model", repo_id, scope)
    purged = prepare_cache_for_transport(
        "model",
        repo_id,
        mode,
        scope,
        only_blob_hashes = blob_hashes or None,
        protected_blob_hashes = _protected_blob_hashes(),
    )
    if purged:
        print(
            f"Purged {purged} untrusted partial blob(s) for {repo_id} [{scope}] "
            f"before starting {mode} download.",
            file = sys.stderr,
        )
    to_download = _reuse_unchanged_files(
        "model", repo_id, getattr(info, "sha", None), expected_files, hf_token
    )
    _preflight_disk_space("model", repo_id, to_download, commit, hf_token)

    def verify(snapshot_path: str) -> None:
        if info is None:
            # A saved manifest may omit files in the current request.
            root = Path(snapshot_path)
            absent = tuple(f for f in files if not (root / f).exists())
            if absent:
                print(
                    f"Could not reach Hugging Face for {repo_id} [{scope}] and the copy on disk "
                    f"is incomplete ({len(absent)} file(s) missing): {_format_path_list(absent)}. "
                    "Reconnect (or set a valid HF token) and resume the download.",
                    file = sys.stderr,
                )
                sys.exit(1)
        _verify_completed_download(
            "model",
            repo_id,
            scope,
            snapshot_path,
            metadata_unavailable = info is None,
        )

    _pinned_snapshot_download(
        _decoder_config_first(snapshot_download, files),
        commit,
        expected_files = expected_files,
        verify = verify,
        repo_id = repo_id,
        token = _hf_token_arg(hf_token),
        allow_patterns = files,
        max_workers = _file_workers(mode),
        tqdm_class = tqdm_class,
    )


def _download_dataset(
    repo_id: str,
    hf_token: str | None,
    mode: str,
    tqdm_class: type | None = None,
) -> None:
    from huggingface_hub import snapshot_download
    from hub.utils.download_registry import prepare_cache_for_transport
    from hub.utils import download_manifest

    try:
        info = _dataset_info_with_retry(repo_id, hf_token)
    except Exception as e:
        print(
            f"dataset metadata unavailable, downloading full dataset for {repo_id} "
            f"({type(e).__name__}: {e})",
            file = sys.stderr,
        )
        info = None
    # Cancel-marker clear and manifest write must run on every transport, including Xet.
    download_manifest.clear_cancel_marker("dataset", repo_id, None)
    if info is not None:
        expected_files = _dataset_expected_files(info)
        commit_hash = getattr(info, "sha", None)
        download_manifest.write_manifest(
            "dataset",
            repo_id,
            None,
            expected_files,
            mode,
            commit_hash = commit_hash,
            metadata_derived = True,
        )
    else:
        expected_files = []
        commit_hash = None
    purged = prepare_cache_for_transport("dataset", repo_id, mode)
    if purged:
        print(
            f"Purged {purged} untrusted partial blob(s) for {repo_id} "
            f"before starting {mode} download.",
            file = sys.stderr,
        )
    to_download = _reuse_unchanged_files("dataset", repo_id, commit_hash, expected_files, hf_token)
    _preflight_disk_space("dataset", repo_id, to_download, commit_hash, hf_token)
    download_kwargs = {
        "repo_id": repo_id,
        "token": _hf_token_arg(hf_token),
        "repo_type": "dataset",
        "max_workers": _file_workers(mode),
        "tqdm_class": tqdm_class,
    }
    if isinstance(commit_hash, str) and commit_hash.strip():
        download_kwargs["revision"] = commit_hash.strip()
    snapshot_path = snapshot_download(
        **download_kwargs,
    )
    if info is None:
        _recover_manifest_after_download(
            "dataset",
            repo_id,
            snapshot_path,
            mode,
            fetch_info = lambda: _dataset_info_with_retry(repo_id, hf_token),
            expected_files_from_info = _dataset_expected_files,
            label = "dataset ",
        )
    _verify_completed_download(
        "dataset",
        repo_id,
        None,
        snapshot_path,
        metadata_unavailable = info is None,
    )
    if info is not None:
        _write_dataset_completion_from_metadata(
            repo_id,
            snapshot_path,
            getattr(info, "sha", None),
            expected_files,
            mode,
        )


def _force_stall_for_tests(repo_id: str, repo_type: str) -> None:
    """Test-only: hangs the Xet attempt with an open partial to exercise the stall watchdog."""
    from huggingface_hub.constants import HF_HUB_CACHE

    blobs = os.path.join(HF_HUB_CACHE, f"{repo_type}s--" + repo_id.replace("/", "--"), "blobs")
    handle = None
    try:
        os.makedirs(blobs, exist_ok = True)
        handle = open(os.path.join(blobs, "xet-force-stall.incomplete"), "wb")
        handle.write(b"\0" * 4096)
        handle.flush()
    except OSError:
        pass
    print("UNSLOTH_HF_XET_FORCE_STALL: hanging the xet attempt", file = sys.stderr, flush = True)
    while True:
        # This frame never returns, so `handle` keeps the partial open.
        time.sleep(3600)


def _progress_class(heartbeat: str | None) -> type | None:
    if not heartbeat:
        return None
    from huggingface_hub.utils import tqdm as hf_tqdm
    from hub.utils.download_heartbeat import HeartbeatWriter

    global _heartbeat
    writer = _heartbeat = HeartbeatWriter(heartbeat)

    class _Heartbeat(hf_tqdm):
        def update(self, n = 1):
            if n and n > 0:
                writer.add(int(n))
            return super().update(n)

        def update_transfer(self, n):
            # Range chunks arrive before they are written; keep the stall watchdog armed.
            if n and n > 0:
                writer.add(int(n))

    return _Heartbeat


def main() -> None:
    parser = argparse.ArgumentParser(description = "HuggingFace Hub download worker")
    parser.add_argument("--repo-id", required = True)
    parser.add_argument("--variant", default = None)
    parser.add_argument("--engram", default = None)
    parser.add_argument("--dataset", action = "store_true")
    parser.add_argument("--transport", choices = ("http", "xet"), default = "http")
    parser.add_argument("--parent-pid", type = int, default = None)
    parser.add_argument(
        "--files-json",
        default = None,
        help = "Temp JSON file holding a scoped job's exact file list (deleted after reading).",
    )
    parser.add_argument("--heartbeat", default = None)
    args = parser.parse_args()

    scoped_files: list[str] = []
    if args.files_json:
        import json
        try:
            with open(args.files_json, encoding = "utf-8") as handle:
                scoped_files = [str(f) for f in json.load(handle)]
        finally:
            try:
                os.unlink(args.files_json)
            except OSError:
                pass

    _install_signal_handlers()
    _install_parent_death_watchdog(args.parent_pid, args.heartbeat)

    hf_token = os.environ.get("HF_TOKEN") or None
    _lift_http_ceiling_on_modelscope()
    _install_speed_limit()
    if args.transport == "http":
        from hub.utils import parallel_http
        parallel_http.install()

    if args.transport == "xet" and os.environ.get("UNSLOTH_HF_XET_FORCE_STALL") == "1":
        _force_stall_for_tests(args.repo_id, "dataset" if args.dataset else "model")

    progress = _progress_class(args.heartbeat)
    try:
        if args.dataset:
            _download_dataset(args.repo_id, hf_token, args.transport, progress)
        elif scoped_files:
            _download_scoped_snapshot(
                args.repo_id, args.variant, scoped_files, hf_token, args.transport, progress
            )
        elif args.variant:
            _download_gguf_variant(
                args.repo_id,
                args.variant,
                hf_token,
                args.transport,
                progress,
                engram_precision = args.engram,
            )
        else:
            _download_snapshot(args.repo_id, hf_token, args.transport, progress)
        _keep_speed()
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        print(f"{type(e).__name__}: {e}", file = sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
