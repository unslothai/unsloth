# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Token counting abort, API keys, TLS and process timing helpers."""

import collections
import contextlib
import functools
import hashlib
import json
import os
import ssl
import sys
import threading
import time

from typing import (
    Iterable,
    Mapping,
    Optional,
)
from pathlib import Path


class CountAborted(Exception):
    """A token count stood down mid-flight because its answer stopped mattering."""

    __slots__ = ()


# Single-threaded render + tokenize ran ~600K chars/s on the #15800 reporter's CPU; a sixth of that still catches a hang.
_COUNT_TIMEOUT_FLOOR_S = 10.0
_COUNT_TIMEOUT_CHARS_PER_S = 100_000

# Identical prompts recounted within a tool round; keyed per llama-server process.
_COUNT_MEMO_INIT_LOCK = threading.Lock()
_COUNT_MEMO_SIZE = 8


def _count_memo_key(backend, *parts) -> Optional[bytes]:
    """Digest of everything the server render sees, scoped to the running llama-server process."""
    process = getattr(backend, "_process", None)
    try:
        payload = json.dumps(
            [
                getattr(backend, "base_url", None),
                getattr(backend, "_model_identifier", None),
                id(process),
                getattr(process, "pid", None),
                # llama.cpp renders date_string / strftime_now from its clock (Llama 3.x templates print the date)
                time.strftime("%Y-%m-%d"),
                *parts,
            ],
            # Unsorted: llama-server renders tool schema keys in the order sent, which moves the count.
            ensure_ascii = False,
        )
    except Exception:  # unserialisable content: count it, never guess a key
        return None
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).digest()


_RENDER_COUNT_MEMO = ("_count_memo_state", _COUNT_MEMO_SIZE)
# Separate from the render memo so native re-costs never evict renders.
_NATIVE_COUNT_MEMO = ("_native_count_memo_state", 2)


def _count_memo(backend, slot = _RENDER_COUNT_MEMO):
    memo = vars(backend).get(slot[0])
    if memo is None:
        with _COUNT_MEMO_INIT_LOCK:
            memo = vars(backend).setdefault(slot[0], (threading.Lock(), collections.OrderedDict()))
    return memo


def _count_memo_get(
    backend,
    key,
    slot = _RENDER_COUNT_MEMO,
) -> Optional[int]:
    if key is None:
        return None
    lock, memo = _count_memo(backend, slot)
    with lock:
        count = memo.get(key)
        if count is not None:
            memo.move_to_end(key)
        return count


def _count_memo_put(
    backend,
    key,
    count,
    slot = _RENDER_COUNT_MEMO,
) -> None:
    if key is None or type(count) is not int or count <= 0:
        return
    lock, memo = _count_memo(backend, slot)
    with lock:
        memo[key] = count
        memo.move_to_end(key)
        while len(memo) > slot[1]:
            memo.popitem(last = False)


def _count_timeout(messages, system_text, tools) -> float:
    try:
        chars = len(json.dumps([system_text, messages, tools], ensure_ascii = False, default = str))
    except Exception:  # noqa: BLE001 -- an unmeasurable prompt keeps the floor
        chars = 0
    return _COUNT_TIMEOUT_FLOOR_S + chars / _COUNT_TIMEOUT_CHARS_PER_S


# Module level so tests can point the orphan sweep at a fixture tree.
_PROC_ROOT = "/proc"


def _metal_capable_host() -> bool:
    """Apple Silicon, not darwin: empty CUDA/HIP probe means GPU offload; Intel Macs go to CPU."""
    try:
        from utils.hardware import is_apple_silicon
        return bool(is_apple_silicon())
    except Exception:  # noqa: BLE001 -- a diagnostic must not break a load
        return sys.platform == "darwin"


# Path.expanduser() raises for a deleted user; this never does.
def _expanded_user_path(value) -> Path:
    try:
        from utils.llama_cpp_path_settings import expanded_user_path
        return expanded_user_path(value)
    except Exception:
        return Path(os.path.expanduser(str(value)))


def _llama_server_api_key_enabled() -> bool:
    """UNSLOTH_LLAMA_SERVER_API_KEY=0 opts out, unless UNSLOTH_DIRECT_STREAM=1 needs the key."""
    return (
        os.getenv("UNSLOTH_DIRECT_STREAM", "0") == "1"
        or os.getenv("UNSLOTH_LLAMA_SERVER_API_KEY", "1") != "0"
    )


def _write_direct_stream_key(key: str, previous: "Optional[Path]" = None) -> "Path":
    """0600 key file, one per backend so concurrent launches never swap keys; ``previous`` is rewritten on relaunch."""
    import secrets as _secrets

    from utils.paths.storage_roots import auth_root

    directory = auth_root()
    directory.mkdir(parents = True, exist_ok = True)
    if previous is None:
        # Left by a killed Studio; llama-server reads its key only at startup.
        stale_before = time.time() - 600
        for stale in directory.glob("llama_api_key_*"):
            with contextlib.suppress(OSError):
                if stale.stat().st_mtime < stale_before:
                    stale.unlink()
    path = (
        previous if previous is not None else directory / f"llama_api_key_{_secrets.token_hex(8)}"
    )
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding = "utf-8") as handle:
        handle.write(key)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def _llama_server_key_via_env() -> bool:
    """Windows with a non-ASCII profile path: llama-server cannot open --api-key-file, so pass it by env."""
    from utils.paths.storage_roots import auth_root
    return sys.platform == "win32" and not str(auth_root()).isascii()


def _llama_server_key_launch(
    key: str, previous: "Optional[Path]" = None
) -> "tuple[list[str], dict[str, str], Optional[Path]]":
    """argv and child env that hand ``key`` to llama-server, plus the key file when one was written."""
    if _llama_server_key_via_env():
        # Like the 0600 file, a process environment is readable only by this user, and it stays off the command line.
        return [], {"LLAMA_API_KEY": key}, None
    path = _write_direct_stream_key(key, previous)
    return ["--api-key-file", str(path)], {}, path


def _extra_args_have_tensor_split(
    extra_args: Optional[Iterable[str]], env: Optional[Mapping[str, str]]
) -> bool:
    """Presence counts even if unparseable; reads the child env, as the variable is scrubbed earlier."""
    for token in extra_args or ():
        if str(token).split("=", 1)[0] in ("--tensor-split", "-ts", "--tensor_split"):
            return True
    return bool(str((env or {}).get("LLAMA_ARG_TENSOR_SPLIT", "")).strip())


@functools.lru_cache(maxsize = 1)
def _local_ssl_context() -> ssl.SSLContext:
    # httpx loads CA certificates even for loopback HTTP. Share that setup, not streaming sockets.
    return ssl.create_default_context()


# Freeing a large model's GPU memory on a busy driver took over 5 s after SIGKILL; this only bounds a stuck process.
_SIGKILL_REAP_TIMEOUT_S = 30
_QUIT_SIGNAL_EXIT_GRACE_S = 2


# llama.cpp's `<arch>.decision.type` values whose only output is decisions
# (server_model_output_modalities); granite-switch also generates text.
_DECISION_ONLY_GGUF_TYPES = frozenset(
    {
        "openjev",
        "lev",
        "kev",
        "nimble",
        "laya",
        "clef",
        "pplx-decider",
        "vllm-decision2",
        "vllm-d3",
        "lfm2-d1",
        "lfm2-d1-omni",
        "h2o-lightning",
        "openbmb-minicpm-ocr-jev",
        "lfm3-d1",
        "lfm3-d1-omni",
    }
)
