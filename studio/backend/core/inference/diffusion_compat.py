# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Metadata-only compatibility preflight for a diffusion pick: a FLUX.2 GGUF's inner_dim must agree
with its companion diffusers base repo. assert_flux2_gguf_matches_base checks that only after
the ~19 GB base download and the teardown of the resident pipeline; this reads just the GGUF
header by range request, before either. Fail-open: an unreadable header, a base outside the size
table or an offline host yields no opinion, since refusing a pick that works is worse than the
download saved.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from hub.utils.hf_tokens import (
    ANONYMOUS_CACHE_IDENTITY,
    qualify_cache_identity,
    HfTokenArg,
    is_anonymous,
    normalize_token,
)
from core.inference.diffusion_families import (
    _gguf_header_tensors,
    flux2_base_inner_dim,
    flux2_mismatch_reason,
    gguf_flux2_inner_dim,
    gguf_flux2_inner_dim_from_header,
    resolve_local_gguf_child,
)
from utils.paths.path_utils import left_unread_in_a_list
from utils.utils import hf_env_offline

_GGUF_HEADER_BYTES = 256 * 1024
_HEADER_TIMEOUT_SECONDS = 15
_ABANDON_GRACE_SECONDS = 0.5

_INNER_DIM_CACHE: dict[tuple[str, str, str, Optional[tuple]], Optional[int]] = {}
_INNER_DIM_CACHE_MAX = 256
_CACHE_LOCK = threading.Lock()


def _token_fingerprint(token: HfTokenArg) -> str:
    if is_anonymous(token):
        return ANONYMOUS_CACHE_IDENTITY
    if not token:
        return ""
    return qualify_cache_identity(
        token, hashlib.sha256(token.encode("utf-8", "replace")).hexdigest()[:16]
    )


def _file_identity(path: Optional[str]) -> Optional[tuple]:
    if path is None:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return (path, object())
    return (path, stat.st_size, stat.st_mtime_ns)


def _local_gguf_path(repo_id: str, gguf_filename: str) -> Optional[str]:
    try:
        local_root = Path(repo_id).expanduser()
        if local_root.is_file():
            return str(local_root)
        if local_root.exists():
            return str(resolve_local_gguf_child(local_root, gguf_filename))
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        from utils.hf_cache_settings import active_hf_hub_cache

        # Not diffusion.hub_cache_dir: that module imports this one.
        for root in (active_hf_hub_cache(), None):
            hit = try_to_load_from_cache(repo_id, gguf_filename, cache_dir = root)
            if isinstance(hit, str) and Path(hit).is_file():
                return hit
    except Exception:  # noqa: BLE001 — a cache we cannot read is not a verdict
        pass
    return None


def _snapshot_revision(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    parts = Path(path).parts
    try:
        idx = len(parts) - 1 - parts[::-1].index("snapshots")
    except ValueError:
        return None
    return parts[idx + 1] if idx + 1 < len(parts) - 1 else None


def _cached_hub_snapshot_file(
    repo_id: str,
    filename: Optional[str],
    root: Optional[str],
    *,
    allow_older_snapshots: bool = False,
) -> Optional[str]:
    if not repo_id or not filename:
        return None
    from huggingface_hub import constants, try_to_load_from_cache

    hit = try_to_load_from_cache(repo_id, filename, cache_dir = root)
    if isinstance(hit, str):
        return hit if os.path.isfile(hit) else None
    if hit is not None or not allow_older_snapshots:
        return None
    cache_root = root or getattr(constants, "HF_HUB_CACHE", None)
    if not cache_root:
        return None
    repo_dir = Path(cache_root) / f"models--{repo_id.replace('/', '--')}"
    ref_file = repo_dir / "refs" / "main"
    snapshots_dir = repo_dir / "snapshots"
    try:
        main_rev = ref_file.read_text(encoding = "utf-8").strip() if ref_file.is_file() else ""
    except OSError:
        return None
    if not main_rev or not snapshots_dir.is_dir():
        return None
    main_entry = snapshots_dir / main_rev / filename
    if (
        (repo_dir / ".no_exist" / main_rev / filename).exists()
        or main_entry.exists()
        or main_entry.is_symlink()
    ):
        return None
    candidates: list[tuple[int, str, bool]] = []
    no_exist_dir = repo_dir / ".no_exist"
    try:
        # EntryNotFound writes only .no_exist/<rev>, not snapshots/<rev>: scan both.
        revs = {p.name for p in snapshots_dir.iterdir() if p.is_dir()}
        if no_exist_dir.is_dir():
            revs.update(p.name for p in no_exist_dir.iterdir() if p.is_dir())
        revs.discard(main_rev)
        for rev in revs:
            snap = snapshots_dir / rev
            tombstone = no_exist_dir / rev / filename
            entry = snap / filename
            has_tombstone = tombstone.exists()
            has_entry = entry.exists() or entry.is_symlink()
            if not has_tombstone and not has_entry:
                continue
            try:
                stamp = (tombstone if has_tombstone else entry).lstat().st_mtime_ns
                if snap.is_dir():
                    stamp = max(stamp, snap.stat().st_mtime_ns)
            except OSError:
                continue
            candidates.append((stamp, rev, has_tombstone))
    except OSError:
        return None
    if not candidates:
        return None
    candidates.sort(key = lambda item: (item[0], item[1]), reverse = True)
    _stamp, rev, has_tombstone = candidates[0]
    if has_tombstone:
        return None
    older = try_to_load_from_cache(repo_id, filename, cache_dir = root, revision = rev)
    return older if isinstance(older, str) and os.path.isfile(older) else None


def _hub_revision(repo_id: str, gguf_filename: str, hf_token: Optional[str]) -> Optional[str]:
    from core.inference import hub_reachability

    if hub_reachability.hub_unreachable():
        return None
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
        meta = get_hf_file_metadata(
            hf_hub_url(repo_id, gguf_filename),
            token = hf_token,
            timeout = _HEADER_TIMEOUT_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 — a revision we cannot read is not a verdict
        hub_reachability.note_hub_failure(exc)
        return None
    hub_reachability.note_hub_success()
    return getattr(meta, "commit_hash", None) or None


def _read_local_header(path: str) -> bytes:
    try:
        with open(path, "rb") as handle:
            return handle.read(_GGUF_HEADER_BYTES)
    # open() raises ValueError on an embedded NUL.
    except (OSError, ValueError):
        return b""


def _ranged_stream(session: Any, url: str, headers: dict) -> Any:
    if callable(getattr(session, "stream", None)):
        return session.stream(
            "GET",
            url,
            headers = headers,
            timeout = _HEADER_TIMEOUT_SECONDS,
            follow_redirects = True,
        )
    return session.get(
        url,
        headers = headers,
        timeout = _HEADER_TIMEOUT_SECONDS,
        stream = True,
    )


def _iter_body(response: Any, chunk_size: int):
    reader = getattr(response, "iter_bytes", None) or response.iter_content
    return reader(chunk_size)


def _interrupt_read(response: Any) -> None:
    if response is None:
        return
    try:
        response.raw.shutdown()
    except Exception:  # noqa: BLE001 — a deadline that cannot fire must not become a new failure
        try:
            response.close()
        except Exception:  # noqa: BLE001
            pass


def _read_gguf_header(
    repo_id: str,
    gguf_filename: str,
    hf_token: Optional[str],
    *,
    revision: Optional[str] = None,
    max_bytes: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
) -> bytes:
    try:
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers, get_session
    except Exception:  # noqa: BLE001 — an unexpected hub layout leaves today's behaviour
        return b""
    if hf_env_offline():
        return b""
    max_bytes = _GGUF_HEADER_BYTES if max_bytes is None else max_bytes
    timeout_seconds = _HEADER_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    buffer = bytearray()
    holder: list[Any] = [None]

    def _fetch() -> None:
        try:
            headers = dict(build_hf_headers(token = hf_token))
            headers["Range"] = f"bytes=0-{max_bytes - 1}"
            with _ranged_stream(
                get_session(), hf_hub_url(repo_id, gguf_filename, revision = revision), headers
            ) as response:
                holder[0] = response
                # A server ignoring Range sends 200 and the whole multi-GB checkpoint.
                if response.status_code != 206:
                    return
                deadline = time.monotonic() + timeout_seconds
                for chunk in _iter_body(response, 65536):
                    buffer.extend(chunk)
                    if len(buffer) >= max_bytes or time.monotonic() > deadline:
                        break
        except Exception:  # noqa: BLE001 — offline, deadline fired, or the peer went away
            pass

    # iter_content blocks until a chunk is full, so the worker cannot see its deadline.
    watchdog = threading.Timer(timeout_seconds, lambda: _interrupt_read(holder[0]))
    watchdog.daemon = True
    watchdog.start()
    worker = threading.Thread(target = _fetch, name = "gguf-header-read", daemon = True)
    worker.start()
    worker.join(timeout_seconds)
    if worker.is_alive():
        _interrupt_read(holder[0])
        worker.join(_ABANDON_GRACE_SECONDS)
    watchdog.cancel()
    return bytes(buffer[:max_bytes])


_FLUX2_WIDTHS = (3072, 4096, 6144)


def _safetensors_flux2_inner_dim(
    repo_id: str, filename: str, token: Optional[str], local: Optional[str]
) -> Optional[int]:
    """A sixth of the ROWS of ``..double_stream_modulation_img.lin.weight``: packed 4-bit files halve its columns."""
    try:
        if local is not None:
            from .diffusion_content import _read_safetensors_header
            shapes = (_read_safetensors_header(local) or ({}, {}))[0]
        else:
            from huggingface_hub import HfApi
            meta = HfApi().parse_safetensors_file_metadata(repo_id, filename, token = token)
            shapes = {name: info.shape for name, info in meta.tensors.items()}
    except Exception:  # noqa: BLE001 -- offline, gated or odd: the loader's own check still runs
        return None
    for name, shape in shapes.items():
        if name.endswith(
            (
                "double_stream_modulation_img.lin.weight",
                "double_stream_modulation_img.linear.weight",
            )
        ):
            rows = int(shape[0]) if len(shape) == 2 else 0
            return rows // 6 if rows // 6 in _FLUX2_WIDTHS and rows % 6 == 0 else None
    return None


def klein_base_for_pick(
    fam: Any,
    base: str,
    repo_id: str,
    gguf_filename: Optional[str],
    hf_token: Optional[str] = None,
    *,
    allow_network: bool = True,
) -> str:
    """``base``, or the klein base of the file's own width: fine-tunes of the 9B rarely say 9B in their name."""
    if getattr(fam, "name", None) != "flux.2-klein" or not gguf_filename:
        return base
    want = flux2_base_inner_dim(base or fam.base_repo)
    if want is None:
        return base
    got = flux2_inner_dim_for_pick(repo_id, gguf_filename, hf_token, allow_network = allow_network)
    if got not in (None, want) and allow_network:
        got = _revalidated_inner_dim(repo_id, gguf_filename, hf_token, got)
    if got in (None, want):
        return base
    fits = [b for b in (fam.base_repo, *fam.named_variant_bases) if flux2_base_inner_dim(b) == got]
    from .diffusion_file_recipe import named_base

    undistilled = "klein-base" in (base or "").lower() or named_base(gguf_filename)
    return next((b for b in fits if ("klein-base" in b.lower()) == undistilled), base)


def flux2_inner_dim_for_pick(
    repo_id: str,
    gguf_filename: Optional[str],
    hf_token: Optional[str] = None,
    *,
    allow_network: bool = True,
) -> Optional[int]:
    if not repo_id or not str(gguf_filename or "").lower().endswith((".gguf", ".safetensors")):
        return None
    token = normalize_token(hf_token)
    local = _local_gguf_path(repo_id, gguf_filename)
    key = (repo_id, gguf_filename, _token_fingerprint(token), _file_identity(local))
    with _CACHE_LOCK:
        if key in _INNER_DIM_CACHE:
            return _INNER_DIM_CACHE[key]
    if (local is None and not allow_network) or (local and left_unread_in_a_list(local)):
        return None
    if gguf_filename.lower().endswith(".safetensors"):
        inner_dim = _safetensors_flux2_inner_dim(repo_id, gguf_filename, token, local)
    elif local is not None:
        inner_dim = gguf_flux2_inner_dim_from_header(_read_local_header(local))
        if inner_dim is None:
            inner_dim = gguf_flux2_inner_dim(local)
    else:
        inner_dim = gguf_flux2_inner_dim_from_header(
            _shared_gguf_header(repo_id, gguf_filename, token, local)
        )
    with _CACHE_LOCK:
        if len(_INNER_DIM_CACHE) >= _INNER_DIM_CACHE_MAX:
            _INNER_DIM_CACHE.clear()
        _INNER_DIM_CACHE[key] = inner_dim
    return inner_dim


def _revalidated_inner_dim(
    repo_id: str, gguf_filename: str, hf_token: Optional[str], got: int
) -> Optional[int]:
    cached = _snapshot_revision(_local_gguf_path(repo_id, gguf_filename))
    if cached is None:
        return got
    token = normalize_token(hf_token)
    live = _hub_revision(repo_id, gguf_filename, token)
    if live is None or live == cached:
        return got
    if gguf_filename.lower().endswith(".safetensors"):
        return _safetensors_flux2_inner_dim(repo_id, gguf_filename, token, None)
    return gguf_flux2_inner_dim_from_header(_read_gguf_header(repo_id, gguf_filename, token))


def flux2_pick_mismatch(
    fam: Any,
    repo_id: str,
    gguf_filename: Optional[str],
    base_repo: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> Optional[str]:
    if not gguf_filename or not str(getattr(fam, "name", "")).startswith("flux.2"):
        return None
    want = flux2_base_inner_dim(base_repo)
    if want is None:
        return None
    got = flux2_inner_dim_for_pick(repo_id, gguf_filename, hf_token, allow_network = allow_network)
    if got not in (None, want) and allow_network:
        got = _revalidated_inner_dim(repo_id, gguf_filename, hf_token, got)
    return flux2_mismatch_reason(
        Path(str(gguf_filename)).name,
        str(base_repo),
        got,
        want,
    )


from utils.gguf_archs import (  # noqa: E402 -- beside the cache it keys
    SPEECH_GGUF_ARCHS as _SPEECH_GGUF_ARCHS,
    is_speech_gguf_architecture,
)

_SPEECH_ARCH_CACHE: dict[
    tuple[str, str, str, Optional[tuple]], tuple[Optional[str], Optional[float]]
] = {}
_SPEECH_ARCH_CACHE_MAX = 256
_SPEECH_REMOTE_TTL_SECONDS = 60.0

_HEADER_PREFIX_CACHE: dict[tuple[str, str, str, Optional[tuple]], tuple[bytes, float]] = {}
_HEADER_PREFIX_CACHE_MAX = 32


def _shared_gguf_header(
    repo_id: str, gguf_filename: str, token: Optional[str], local: Optional[str]
) -> bytes:
    key = (repo_id, gguf_filename, _token_fingerprint(token), _file_identity(local))
    now = time.monotonic()
    with _CACHE_LOCK:
        memo = _HEADER_PREFIX_CACHE.get(key)
        if memo is not None:
            prefix, expires_at = memo
            if now < expires_at:
                return prefix
            del _HEADER_PREFIX_CACHE[key]
    prefix = _read_gguf_header(repo_id, gguf_filename, token)
    if not prefix:
        return prefix
    with _CACHE_LOCK:
        if len(_HEADER_PREFIX_CACHE) >= _HEADER_PREFIX_CACHE_MAX:
            _HEADER_PREFIX_CACHE.clear()
        _HEADER_PREFIX_CACHE[key] = (prefix, now + _SPEECH_REMOTE_TTL_SECONDS)
    return prefix


def _arch_from_prefix(prefix: bytes, gguf_filename: str) -> Optional[str]:
    if len(prefix) < 24:
        return None
    try:
        import tempfile

        from utils.models.gguf_metadata import read_gguf_architecture
        with tempfile.TemporaryDirectory(prefix = "unsloth-speech-probe-") as probe_dir:
            # Keep the real file name: a GGUF without architecture is judged by it.
            probe_path = os.path.join(probe_dir, os.path.basename(gguf_filename))
            with open(probe_path, "wb") as handle:
                handle.write(prefix)
            return (read_gguf_architecture(probe_path) or "").strip().lower() or None
    except Exception:  # noqa: BLE001 -- a probe that failed is not a verdict
        return None


def _revalidated_speech_arch(
    repo_id: str,
    gguf_filename: str,
    token: Optional[str],
    local: Optional[str],
    arch: Optional[str],
    allow_network: bool = True,
) -> Optional[str]:
    """Re-checks arch on the Hub both ways: a stale allow would admit speech bytes."""
    cached = _snapshot_revision(local)
    if cached is None:
        return arch
    if not allow_network:
        return arch
    live = _hub_revision(repo_id, gguf_filename, token)
    if live is None or live == cached:
        return arch
    refreshed = _arch_from_prefix(_read_gguf_header(repo_id, gguf_filename, token), gguf_filename)
    return refreshed if refreshed is not None else arch


def _speech_probe_architecture(
    repo_id: str,
    gguf_filename: str,
    hf_token: Optional[str],
    allow_network: bool = True,
) -> Optional[str]:
    token = normalize_token(hf_token)
    local = _local_gguf_path(repo_id, gguf_filename)
    key = (repo_id, gguf_filename, _token_fingerprint(token), _file_identity(local))
    with _CACHE_LOCK:
        memo = _SPEECH_ARCH_CACHE.get(key)
        if memo is not None:
            arch, expires_at = memo
            if expires_at is None or time.monotonic() < expires_at:
                return arch
            del _SPEECH_ARCH_CACHE[key]
    if (local is None and not allow_network) or (local and left_unread_in_a_list(local)):
        return None
    prefix = (
        _read_local_header(local)
        if local
        else _shared_gguf_header(repo_id, gguf_filename, token, local)
    )
    arch = _arch_from_prefix(prefix, gguf_filename)
    arch = _revalidated_speech_arch(repo_id, gguf_filename, token, local, arch, allow_network)
    # Skipped revision check is half an answer: don't memoise.
    if not allow_network and _snapshot_revision(local) is not None:
        return arch
    with _CACHE_LOCK:
        if len(_SPEECH_ARCH_CACHE) >= _SPEECH_ARCH_CACHE_MAX:
            _SPEECH_ARCH_CACHE.clear()
        # A Hub snapshot must age out.
        permanent = local is not None and _snapshot_revision(local) is None
        _SPEECH_ARCH_CACHE[key] = (
            arch,
            None if permanent else time.monotonic() + _SPEECH_REMOTE_TTL_SECONDS,
        )
    return arch


def speech_pick_refusal(
    repo_id: str,
    gguf_filename: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> Optional[str]:
    if not repo_id or not gguf_filename or not gguf_filename.lower().endswith(".gguf"):
        return None
    arch = _speech_probe_architecture(repo_id, gguf_filename, hf_token, allow_network)
    if is_speech_gguf_architecture(arch):
        # The Mimi vocoder's general.architecture is a whole sentence.
        named = f"{arch} " if arch in _SPEECH_GGUF_ARCHS else ""
        return (
            f"'{os.path.basename(gguf_filename)}' is a {named}speech checkpoint, which no image "
            "or video backend can decode. Pick one of this folder's media GGUFs instead."
        )
    # A text-encoder GGUF can match a family name, then die in .to() on meta tensors (#9875).
    from core.inference.diffusion_content import _TE_GGUF_ARCHS

    if arch in _TE_GGUF_ARCHS:
        return (
            f"'{os.path.basename(gguf_filename)}' is a text encoder ({arch} GGUF), not a diffusion "
            "model (DiT/UNet), so it cannot be loaded as the image or video model. Pick the "
            "model's diffusion GGUF instead."
        )
    return None


def unsupported_pick_refusal(
    repo_id: str,
    filename: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> Optional[str]:
    from .diffusion_content import (
        CHROMA_RADIANCE,
        FLUX1_FILL,
        WAN_OF_ANOTHER_SIZE,
        classify_tensors,
        inspect_checkpoint,
        unsupported_model_refusal,
    )

    low = str(filename or "").lower()
    if not repo_id or not low.endswith((".safetensors", ".gguf")):
        return None
    local = _local_gguf_path(repo_id, filename)
    if local is not None:
        info = inspect_checkpoint(local)
    elif not allow_network:
        return None
    elif low.endswith(".gguf"):
        header = _shared_gguf_header(repo_id, filename, normalize_token(hf_token), None)
        tensors = _gguf_header_tensors(header) or []
        shapes = {str(t.name): [int(d) for d in reversed(t.shape)] for t in tensors}
        info = classify_tensors(shapes, gguf = True)
    else:
        tensors, metadata = _safetensors_header_for_pick(repo_id, filename, hf_token, True)
        info = classify_tensors({k: list(shape) for k, (_, shape) in tensors.items()}, metadata)
    if info.what == WAN_OF_ANOTHER_SIZE:
        return None  # a size not seen before is no other model: the load decides
    if low.endswith(".gguf") and info.what in (CHROMA_RADIANCE, FLUX1_FILL):
        return None  # stable-diffusion.cpp runs these
    return unsupported_model_refusal(info, os.path.basename(str(filename)))


def assert_pick_is_not_speech(
    repo_id: str,
    gguf_filename: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> None:
    reason = speech_pick_refusal(
        repo_id, gguf_filename, hf_token, allow_network
    ) or unsupported_pick_refusal(repo_id, gguf_filename, hf_token, allow_network)
    if reason is not None:
        raise ValueError(reason)


def assert_flux2_pick_compatible(
    fam: Any,
    repo_id: str,
    gguf_filename: Optional[str],
    base_repo: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> None:
    reason = flux2_pick_mismatch(fam, repo_id, gguf_filename, base_repo, hf_token, allow_network)
    if reason is not None:
        raise ValueError(reason)


_SAFETENSORS_HEADER_CACHE: dict[tuple, tuple[tuple[dict, dict], float]] = {}


def _safetensors_header_key(
    repo_id: str, filename: str, token: Optional[str], local: Optional[str]
) -> tuple:
    return (
        repo_id.strip().lower(),
        str(filename).strip(),
        _token_fingerprint(token),
        _file_identity(local),
    )


def remember_safetensors_header(
    repo_id: str,
    filename: str,
    hf_token: Optional[str],
    tensors: dict[str, tuple[str, tuple]],
    metadata: dict,
) -> None:
    if not repo_id or not filename or not (tensors or metadata):
        return
    token = normalize_token(hf_token)
    key = _safetensors_header_key(repo_id, filename, token, _local_gguf_path(repo_id, filename))
    now = time.monotonic()
    with _CACHE_LOCK:
        if len(_SAFETENSORS_HEADER_CACHE) >= _HEADER_PREFIX_CACHE_MAX:
            _SAFETENSORS_HEADER_CACHE.clear()
        _SAFETENSORS_HEADER_CACHE[key] = ((tensors, metadata), now + _SPEECH_REMOTE_TTL_SECONDS)


def cached_safetensors_header(
    repo_id: str,
    filename: str,
    hf_token: Optional[str] = None,
) -> tuple[dict[str, tuple[str, tuple]], dict]:
    if not repo_id or not filename:
        return {}, {}
    return _safetensors_header_for_pick(repo_id, filename, hf_token, allow_network = False)


def _safetensors_header_for_pick(
    repo_id: str, filename: str, hf_token: Optional[str], allow_network: bool
) -> tuple[dict[str, tuple[str, tuple]], dict]:
    token = normalize_token(hf_token)
    local = _local_gguf_path(repo_id, filename)
    key = _safetensors_header_key(repo_id, filename, token, local)
    now = time.monotonic()
    with _CACHE_LOCK:
        memo = _SAFETENSORS_HEADER_CACHE.get(key)
        if memo is not None and now < memo[1]:
            return memo[0]
    try:
        if local is not None:
            from .diffusion_comfy_quant import _read_header

            header = _read_header(str(local))[0]
            metadata = header.pop("__metadata__", None) or {}
            tensors = {
                name: (str(v.get("dtype")), tuple(v.get("shape") or ()))
                for name, v in header.items()
            }
        elif allow_network:
            from huggingface_hub import HfApi

            meta = HfApi().parse_safetensors_file_metadata(repo_id, filename, token = token)
            metadata = getattr(meta, "metadata", None) or {}
            tensors = {name: (str(v.dtype), tuple(v.shape)) for name, v in meta.tensors.items()}
        else:
            return {}, {}
    except Exception:  # noqa: BLE001 -- fails open; cached so later checks do not wait again
        tensors, metadata = {}, {}
    found = (tensors, metadata)
    with _CACHE_LOCK:
        if len(_SAFETENSORS_HEADER_CACHE) >= _HEADER_PREFIX_CACHE_MAX:
            _SAFETENSORS_HEADER_CACHE.clear()
        _SAFETENSORS_HEADER_CACHE[key] = (found, now + _SPEECH_REMOTE_TTL_SECONDS)
    return found


_FP8_DTYPES = ("F8_E4M3", "F8_E5M2", "F8_E4M3FNUZ", "F8_E5M2FNUZ")


def _plain_fp8_ram_refusal(name: str, header: dict[str, tuple[str, tuple]]) -> Optional[str]:
    from .diffusion_small_host import HOST_RAM_CHECK_ENV, host_ram_check_disabled, host_ram_mib

    if any(k.endswith((".weight_scale", ".scale_weight", ".comfy_quant")) for k in header):
        return None
    prefix = "model.diffusion_model."
    if not any(k.startswith(prefix) for k in header):
        prefix = ""
    widened = sum(
        2 * math.prod(shape)
        for k, (dtype, shape) in header.items()
        if dtype in _FP8_DTYPES and k.startswith(prefix)
    )
    if not widened or host_ram_check_disabled():
        return None
    total_mib = host_ram_mib()[0]
    if total_mib is None or widened <= total_mib * 1024 * 1024:
        return None
    return (
        f"{name} needs {widened / 1024**3:.0f} GB of system RAM, because its FP8 weights are widened to 16 bits "
        f"while it loads, and this computer has {total_mib / 1024:.0f} GB. Pick a GGUF, a scaled FP8 or an INT8 "
        f"file of this model instead, or set {HOST_RAM_CHECK_ENV}=0 to try anyway."
    )


def single_file_pick_refusal(
    repo_id: str,
    filename: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
    *,
    widens_plain_fp8: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """``widens_plain_fp8`` may import diffusers, which takes seconds: asked only for a file that would be refused."""
    if not repo_id or not str(filename or "").lower().endswith(".safetensors"):
        return None
    from .diffusion_comfy_quant import foreign_quant_error

    header, metadata = _safetensors_header_for_pick(repo_id, filename, hf_token, allow_network)
    name = Path(str(filename)).name
    reason = foreign_quant_error(header, name, metadata)
    if reason is None and widens_plain_fp8 is not None:
        reason = _plain_fp8_ram_refusal(name, header)
        if reason is not None and not widens_plain_fp8():
            return None
    return reason


def _flux3_pipeline_index(
    repo_id: str, token: Optional[str], allow_network: bool
) -> Optional[dict]:
    import json

    from .diffusion_flux3 import FLUX3_INDEX

    try:
        root = Path(repo_id).expanduser()
        if root.is_dir():
            return json.loads((root / FLUX3_INDEX).read_text(encoding = "utf-8-sig"))
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        from core.inference.diffusion_families import prefer_ungated_mirror

        source = prefer_ungated_mirror(repo_id, token, files = (FLUX3_INDEX,))
        local = _local_gguf_path(repo_id, FLUX3_INDEX)
        if local is None and source != repo_id:
            local = _local_gguf_path(source, FLUX3_INDEX)
        if local is None and allow_network:
            from huggingface_hub import hf_hub_download
            from utils.hf_cache_settings import active_hf_hub_cache
            local = hf_hub_download(
                source, FLUX3_INDEX, token = token, cache_dir = active_hf_hub_cache()
            )
        if local is None:
            return None
        payload = json.loads(Path(local).read_text(encoding = "utf-8-sig"))
        return payload if isinstance(payload, dict) else None
    except Exception:  # noqa: BLE001 -- offline, gated or odd: the loader's own check still runs
        return None


def _flux3_pick_tensor_names(
    repo_id: str, filename: str, token: Optional[str], allow_network: bool
) -> tuple[Optional[list[str]], bool]:
    from .diffusion_families import (
        _checkpoint_comfy_declared,
        _checkpoint_tensor_names,
        flux3_comfy_declared,
        gguf_tensor_names_from_header,
    )

    local = _local_gguf_path(repo_id, filename)
    if local is not None:
        return _checkpoint_tensor_names(local), _checkpoint_comfy_declared(local)
    if not allow_network:
        return None, False
    try:
        if filename.lower().endswith(".gguf"):
            return gguf_tensor_names_from_header(
                _shared_gguf_header(repo_id, filename, token, None)
            ), False
        from huggingface_hub import HfApi

        meta = HfApi().parse_safetensors_file_metadata(repo_id, filename, token = token)
        names = list(meta.tensors)
        return names, flux3_comfy_declared(names, getattr(meta, "metadata", None))
    except Exception:  # noqa: BLE001 -- offline, gated or odd: the loader's own check still runs
        return None, False


def flux3_pick_mismatch(
    fam: Any,
    repo_id: str,
    gguf_filename: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> Optional[str]:
    name = str(getattr(fam, "name", ""))
    if not name.startswith("flux.3"):
        return None
    if not gguf_filename:
        from .diffusion_flux3 import flux3_family_blocks_mismatch, flux3_index_family
        declared = flux3_index_family(
            _flux3_pipeline_index(repo_id, normalize_token(hf_token), allow_network)
        )
        return flux3_family_blocks_mismatch(name, declared, repo_id)
    from .diffusion_families import flux3_variant_mismatch_reason

    names, comfy_declared = _flux3_pick_tensor_names(
        repo_id, gguf_filename, normalize_token(hf_token), allow_network
    )
    return flux3_variant_mismatch_reason(
        name, Path(str(gguf_filename)).name, names, comfy_declared = comfy_declared
    )


def assert_flux3_pick_compatible(
    fam: Any,
    repo_id: str,
    gguf_filename: Optional[str],
    hf_token: Optional[str] = None,
    allow_network: bool = True,
) -> None:
    """Call before unloading the resident pipeline."""
    reason = flux3_pick_mismatch(fam, repo_id, gguf_filename, hf_token, allow_network)
    if reason is not None:
        raise ValueError(reason)


def _reset_inner_dim_cache() -> None:
    with _CACHE_LOCK:
        _SAFETENSORS_HEADER_CACHE.clear()
        _INNER_DIM_CACHE.clear()
        _SPEECH_ARCH_CACHE.clear()
        _HEADER_PREFIX_CACHE.clear()
