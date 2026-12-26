# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

# Mirrors unsloth_zoo.hf_xet_fallback; literals avoid importing zoo.
DEFAULT_GRACE_PERIOD = 10.0
DEFAULT_HEARTBEAT_INTERVAL = 30.0
# Seconds without progress; HTTP gets longer as the last resort.
DEFAULT_STALL_TIMEOUT = 30.0
DEFAULT_CONNECT_TIMEOUT = 90.0
DEFAULT_HTTP_STALL_TIMEOUT = 180.0
DEFAULT_XET_ATTEMPTS = 2
# A kill restarts the in-flight Xet file from zero, so once bytes flow wait out hf_xet's 300s read timeout.
XET_DATA_PATIENCE = 300.0

_shared: Any = None
_shared_available: Optional[bool] = None
_shared_import_error: Optional[BaseException] = None
# RLock also guards GPU-init env restore, so interleaved restores cannot leave it set.
_load_lock = threading.RLock()


def _gpu_present() -> bool:
    """No unsloth_zoo import here; MPS does not count, as zoo's full init rejects it."""
    try:
        import torch
    except Exception:  # noqa: BLE001 -- no torch at all: the light path is the right one
        return False
    for probe in (
        lambda: torch.cuda.is_available(),
        lambda: torch.xpu.is_available(),
    ):
        try:
            if probe():
                return True
        except Exception:  # noqa: BLE001 -- a missing backend is just "not this one"
            continue
    return False


def _gate_torch_stack(reason: str) -> None:
    try:
        from utils.torch_warmup import gate_torch_stack_import
        gate_torch_stack_import(reason)
    except Exception:  # noqa: BLE001, S110 - the gate is a safety net, never a new failure
        pass


def _media_import_window(reason: str):
    try:
        from utils.torch_warmup import hold_media_import_window
    except Exception:  # noqa: BLE001
        return nullcontext()
    return hold_media_import_window(reason)


def _import_light(module_name: str) -> Any:
    """Prefers a loaded unsloth_zoo module, else unsloth_zoo_downloads (unsloth-zoo#1752), else None."""
    import sys as _sys

    module = _sys.modules.get(module_name)
    if module is not None and not getattr(
        getattr(module, "__spec__", None), "_initializing", False
    ):
        return module
    try:
        from unsloth_zoo_downloads import hf_xet_fallback, hf_xet_health, hf_xet_tuning
    except Exception:  # noqa: BLE001 - absent on older zoo releases: take the full-init path
        return None
    return {
        "unsloth_zoo.hf_xet_fallback": hf_xet_fallback,
        "unsloth_zoo.hf_xet_health": hf_xet_health,
        "unsloth_zoo.hf_xet_tuning": hf_xet_tuning,
    }.get(module_name)


def _load_shared() -> bool:
    global _shared, _shared_available, _shared_import_error
    if _shared_available is not None:
        return _shared_available
    light = _import_light("unsloth_zoo.hf_xet_fallback")
    if light is not None:
        with _load_lock:
            if _shared_available is None:
                _shared, _shared_available, _shared_import_error = light, True, None
            return _shared_available
    # Outside _load_lock: a thread waiting on the warm must not block env-var bookkeeping.
    _gate_torch_stack("unsloth_zoo.hf_xet_fallback import")
    with _media_import_window("unsloth_zoo.hf_xet_fallback import"):
        with _load_lock:
            if _shared_available is not None:
                return _shared_available
            try:
                import unsloth_zoo.hf_xet_fallback as shared

                _shared = shared
                _shared_available = True
                _shared_import_error = None
                return True
            except Exception as exc:  # noqa: BLE001 - any import failure must degrade, not crash
                # Zoo's __init__ raises without torch/GPU, so retry with GPU init disabled.
                _shared_import_error = exc
                import os as _os

                # Not on CUDA/XPU: the flag stubs triton and bitsandbytes process-wide.
                if _gpu_present():
                    _shared_available = False
                    import logging as _logging

                    _logging.getLogger(__name__).warning(
                        "unsloth_zoo.hf_xet_fallback unavailable (%s); the Xet stall watchdog is "
                        "disabled. Not retrying under UNSLOTH_ZOO_DISABLE_GPU_INIT because this host "
                        "has an accelerator and that path would stub out triton/bitsandbytes for the "
                        "whole process.",
                        exc,
                    )
                    return False

                global _gpu_init_override_depth
                _prev_gpu_init = _os.environ.get("UNSLOTH_ZOO_DISABLE_GPU_INIT")
                _ours = _prev_gpu_init != "1"
                _gpu_init_override_depth += _ours
                _os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
                try:
                    import unsloth_zoo.hf_xet_fallback as shared

                    _shared = shared
                    _shared_available = True
                    _shared_import_error = None
                    return True
                except Exception as exc2:  # noqa: BLE001 - degrade so Unsloth still boots with plain HF
                    _shared_import_error = exc2
                    _shared_available = False
                    import logging as _logging

                    _logging.getLogger(__name__).warning(
                        "unsloth_zoo.hf_xet_fallback unavailable (%s); the Xet stall watchdog is "
                        "disabled. Install/upgrade unsloth_zoo (and its torch dependency) to "
                        "re-enable automatic Xet -> HTTP download recovery.",
                        _shared_import_error,
                    )
                    return False
                finally:
                    if _prev_gpu_init is None:
                        _os.environ.pop("UNSLOTH_ZOO_DISABLE_GPU_INIT", None)
                    else:
                        _os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = _prev_gpu_init
                    _gpu_init_override_depth -= _ours


# Memoize failure too, so an old zoo does not reopen the GPU-init env window every call.
_UNTRIED = object()
_optional_modules: "dict[str, Any]" = {}


def _reset_optional_module_cache() -> None:
    with _load_lock:
        _optional_modules.clear()


def _load_optional(module_name: str) -> Any:
    import importlib
    import os as _os

    cached = _optional_modules.get(module_name, _UNTRIED)
    if cached is not _UNTRIED:
        return cached

    light = _import_light(module_name)
    if light is not None:
        _optional_modules[module_name] = light
        return light

    _gate_torch_stack(f"{module_name} import")
    with _media_import_window(f"{module_name} import"):
        try:
            module = importlib.import_module(module_name)
            _optional_modules[module_name] = module
            return module
        except Exception as exc:  # noqa: BLE001 - an older/absent unsloth_zoo must degrade, not crash
            first_error = exc

        with _load_lock:
            cached = _optional_modules.get(module_name, _UNTRIED)
            if cached is not _UNTRIED:
                return cached
            if _gpu_present():
                import sys as _sys

                # A late zoo __init__ failure leaves already-run submodules in sys.modules.
                module = _sys.modules.get(module_name)
                # Never memoise a half-built module still executing in another thread.
                if getattr(getattr(module, "__spec__", None), "_initializing", False):
                    module = None
                if module is None:
                    import logging as _logging
                    _logging.getLogger(__name__).warning(
                        "%s unavailable (%s); not retrying under UNSLOTH_ZOO_DISABLE_GPU_INIT because this host has an "
                        "accelerator and that path would stub out triton/bitsandbytes for the whole process.",
                        module_name,
                        first_error,
                    )
                _optional_modules[module_name] = module
                return module
            global _gpu_init_override_depth
            previous = _os.environ.get("UNSLOTH_ZOO_DISABLE_GPU_INIT")
            ours = previous != "1"
            # Claim BEFORE the write, release AFTER the restore.
            _gpu_init_override_depth += ours
            try:
                _os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
                try:
                    module = importlib.import_module(module_name)
                except Exception as exc:  # noqa: BLE001
                    import logging as _logging
                    _logging.getLogger(__name__).debug(
                        "%s unavailable (%s; with GPU init disabled: %s)",
                        module_name,
                        first_error,
                        exc,
                    )
                    module = None
                finally:
                    if previous is None:
                        _os.environ.pop("UNSLOTH_ZOO_DISABLE_GPU_INIT", None)
                    else:
                        _os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = previous
            finally:
                _gpu_init_override_depth -= ours
            _optional_modules[module_name] = module
            return module


@dataclass(frozen = True)
class _EnvXetHealth:
    use_xet: bool
    reason: str
    source: str = "forced"

    def __bool__(self) -> bool:
        return self.use_xet


def _env_xet_health() -> Any:
    """Env checks for when hf_xet_health cannot load, so Auto does not override the operator's HF_HUB_DISABLE_XET."""

    def _on(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")

    if _on("UNSLOTH_DISABLE_XET") or _on("UNSLOTH_STABLE_DOWNLOADS") or _on("HF_HUB_DISABLE_XET"):
        return _EnvXetHealth(False, "Xet disabled by environment")
    if _on("UNSLOTH_FORCE_XET"):
        return _EnvXetHealth(True, "Xet forced by environment")
    return None


def _xet_health_from(module: Any, **kwargs: Any) -> Any:
    if module is None:
        return _env_xet_health()
    try:
        return module.xet_health(**kwargs)
    except Exception as exc:  # noqa: BLE001
        import logging as _logging
        _logging.getLogger(__name__).debug("xet_health failed: %s", exc)
        return None


def cached_xet_health(**kwargs: Any) -> Any:
    """Never loads zoo or takes _load_lock, which a slow import holds."""
    module = _optional_modules.get("unsloth_zoo.hf_xet_health", _UNTRIED)
    return None if module is _UNTRIED else _xet_health_from(module, **kwargs)


def xet_health(**kwargs: Any) -> Any:
    module = _load_optional("unsloth_zoo.hf_xet_health")
    return _xet_health_from(module, **kwargs)


def xet_health_is_forced(health: Any) -> bool:
    return health is not None and str(getattr(health, "source", "")) == "forced"


def record_xet_outcome(ok: bool, reason: str = "") -> None:
    module = _load_optional("unsloth_zoo.hf_xet_health")
    if module is None:
        return
    try:
        module.record_xet_outcome(ok, reason)
    except Exception as exc:  # noqa: BLE001
        import logging as _logging
        _logging.getLogger(__name__).debug("record_xet_outcome failed: %s", exc)


def xet_env_overrides() -> "dict[str, str]":
    module = _load_optional("unsloth_zoo.hf_xet_tuning")
    if module is None:
        return {}
    try:
        return dict(module.xet_env_overrides())
    except Exception as exc:  # noqa: BLE001
        import logging as _logging
        _logging.getLogger(__name__).debug("xet_env_overrides failed: %s", exc)
        return {}


def apply_xet_env(env: dict, cache_dir: "Optional[str]" = None) -> "Optional[dict[str, str]]":
    """Zoo sizes HF_XET_* from total RAM, so clamp_to_available_ram must follow."""
    module = _load_optional("unsloth_zoo.hf_xet_tuning")
    if module is None or not hasattr(module, "apply_xet_env"):
        return None
    try:
        resize = getattr(module, "resize_for_cache_dir", None)
        if resize is not None:
            sized = dict(resize(env, cache_dir))
        else:
            sized = dict(module.apply_xet_env(env, fail_fast = True))
    except Exception as exc:  # noqa: BLE001
        import logging as _logging
        _logging.getLogger(__name__).debug("apply_xet_env failed: %s", exc)
        return None
    return clamp_to_available_ram(env, sized, cache_dir = cache_dir, module = module)


_AVAILABLE_RAM_SHARE = 4
_CLAMP_MAX_PASSES = 3
_BUFFER_LIMIT_KEY = "HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT"


def _as_int(value: str) -> "Optional[int]":
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


# Reservations cover the gap before a child allocates.
_budget_lock = threading.RLock()
# token -> [bytes, pid or None, monotonic stamp]
_budget_reservations: "dict[int, list]" = {}
_budget_token_seq = 0
_UNBOUND_RESERVATION_TTL = 60.0
# Backstop against pid reuse keeping a dead reservation alive.
_BOUND_RESERVATION_TTL = 12 * 60 * 60.0
# Consumed by the spawn that follows the sizing call on the SAME thread.
_pending_reservation = threading.local()


def _pid_alive(pid: int) -> bool:
    """Never os.kill(pid, 0) on Windows: it terminates the process."""
    try:
        from utils.process_lifetime import _pid_alive as _platform_pid_alive
        return bool(_platform_pid_alive(pid))
    except Exception:  # noqa: BLE001 - fall through to the POSIX probe below
        pass
    if os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def _worker_rss(pid: int) -> int:
    """A 0 on failure reserves the whole promise."""
    try:
        import psutil  # noqa: PLC0415 - optional, and only on the ledger path
        return max(0, int(psutil.Process(pid).memory_info().rss))
    except Exception:  # noqa: BLE001 - an unreadable worker is not evidence it allocated nothing
        return 0


def _live_reserved_locked() -> int:
    """Only promised bytes not yet resident, so resident RAM is not charged twice."""
    now = time.monotonic()
    total = 0
    for token, entry in list(_budget_reservations.items()):
        nbytes, pid, stamp = entry
        if pid is None:
            if now - stamp > _UNBOUND_RESERVATION_TTL:
                _budget_reservations.pop(token, None)
            else:
                total += nbytes
            continue
        if now - stamp > _BOUND_RESERVATION_TTL or not _pid_alive(pid):
            _budget_reservations.pop(token, None)
            continue
        total += max(0, nbytes - _worker_rss(pid))
    return total


def _reserve_worker_budget(nbytes: int) -> None:
    global _budget_token_seq
    with _budget_lock:
        stale = getattr(_pending_reservation, "token", None)
        if stale is not None:
            _budget_reservations.pop(stale, None)
        _budget_token_seq += 1
        token = _budget_token_seq
        _budget_reservations[token] = [max(0, int(nbytes)), None, time.monotonic()]
    _pending_reservation.token = token


def bind_worker_budget(pid: "Optional[int]") -> None:
    token = getattr(_pending_reservation, "token", None)
    _pending_reservation.token = None
    if token is None:
        return
    with _budget_lock:
        entry = _budget_reservations.get(token)
        if entry is None:
            return
        if pid is None:
            _budget_reservations.pop(token, None)
        else:
            entry[1], entry[2] = int(pid), time.monotonic()


def clamp_to_available_ram(
    env: dict,
    sized: "dict[str, str]",
    *,
    cache_dir: "Optional[str]" = None,
    module: Any = None,
) -> "dict[str, str]":
    """User-set keys survive (HF_XET_HIGH_PERFORMANCE drops the caps); call bind_worker_budget after spawning."""
    if module is None:
        module = _load_optional("unsloth_zoo.hf_xet_tuning")
    overrides = getattr(module, "xet_env_overrides", None)
    profile_of = getattr(module, "system_profile", None)
    if overrides is None or profile_of is None or _BUFFER_LIMIT_KEY not in sized:
        return sized
    try:
        import dataclasses

        profile = profile_of(cache_dir)
        available = int(getattr(profile, "available_ram_bytes", 0) or 0)
        total = int(getattr(profile, "total_ram_bytes", 0) or 0)
        if available <= 0 or total <= 0:
            return sized
        floor = int(getattr(module, "_MIN_BUFFER_LIMIT", 1_000_000_000))
        limit = int(sized[_BUFFER_LIMIT_KEY])
        with _budget_lock:
            unclaimed = max(0, available - _live_reserved_locked())
            budget = max(floor, unclaimed // _AVAILABLE_RAM_SHARE)
            if limit <= budget:
                # Still reserved: unclamped workers would otherwise each promise a full budget.
                _reserve_worker_budget(limit)
                return sized

            fraction = int(getattr(module, "_RAM_FRACTION", 8)) or 8
            synthetic = max(floor, budget * fraction)
            clamped = sized
            for _ in range(_CLAMP_MAX_PASSES):
                candidate = dict(
                    overrides(
                        dataclasses.replace(
                            profile,
                            total_ram_bytes = min(total, synthetic),
                            available_ram_bytes = available,
                        ),
                        fail_fast = True,
                    )
                )
                clamped = candidate
                new_limit = int(candidate[_BUFFER_LIMIT_KEY])
                if new_limit <= budget:
                    break
                # Monotonic in total RAM, so scaling by the overshoot converges.
                synthetic = max(floor, synthetic * budget // new_limit)

            written = {}
            for key, value in clamped.items():
                if key not in sized:
                    continue
                before, after = _as_int(sized[key]), _as_int(value)
                written[key] = (
                    sized[key]
                    if before is not None and after is not None and after > before
                    else value
                )
            env.update(written)
            effective = _as_int(written.get(_BUFFER_LIMIT_KEY, "")) or budget
            _reserve_worker_budget(effective)
        import logging as _logging

        _logging.getLogger(__name__).info(
            "Xet download buffers clamped to free RAM: %.2fGB -> %.2fGB "
            "(%.1fGB free of %.1fGB total, %.2fGB promised to running downloads and not yet taken)",
            limit / 1e9,
            effective / 1e9,
            available / 1e9,
            total / 1e9,
            (available - unclaimed) / 1e9,
        )
        return written
    except Exception as exc:  # noqa: BLE001 - a clamp must never be what breaks a download
        import logging as _logging
        _logging.getLogger(__name__).debug("clamp_to_available_ram failed: %s", exc)
        return sized


def available_ram_bytes() -> "tuple[Optional[int], int]":
    module = _load_optional("unsloth_zoo.hf_xet_tuning")
    floor = int(getattr(module, "MIN_XET_RAM_BYTES", 4_000_000_000) or 4_000_000_000)
    profile_of = getattr(module, "system_profile", None)
    if profile_of is None:
        return (None, floor)
    try:
        available = int(getattr(profile_of(), "available_ram_bytes", 0) or 0)
    except Exception as exc:  # noqa: BLE001
        import logging as _logging
        _logging.getLogger(__name__).debug("available_ram_bytes failed: %s", exc)
        return (None, floor)
    return (available if available > 0 else None, floor)


def xet_parallel_workers(wanted: int, cache_dir: "Optional[str]" = None) -> int:
    wanted = max(1, int(wanted))
    if wanted == 1:
        return 1
    if (health := _env_xet_health()) is not None and not health.use_xet:
        return wanted
    module = _load_optional("unsloth_zoo.hf_xet_tuning")
    overrides = getattr(module, "xet_env_overrides", None)
    profile_of = getattr(module, "system_profile", None)
    if overrides is None or profile_of is None:
        return 1
    try:
        profile = profile_of(cache_dir)
        available = int(getattr(profile, "available_ram_bytes", 0) or 0)
        limit = _as_int(dict(overrides(profile, fail_fast = True)).get(_BUFFER_LIMIT_KEY, "")) or 0
        limit = max(limit, _as_int(os.environ.get(_BUFFER_LIMIT_KEY, "")) or 0)
        floor = int(getattr(module, "MIN_XET_RAM_BYTES", 4_000_000_000) or 4_000_000_000)
        if available <= 0 or limit <= 0:
            return 1
        with _budget_lock:
            unclaimed = max(0, available - _live_reserved_locked())
        return max(1, min(wanted, (unclaimed - floor) // limit))
    except Exception as exc:  # noqa: BLE001 - a RAM probe must not break a load; serial is the safe answer
        import logging as _logging
        _logging.getLogger(__name__).debug("xet_parallel_workers failed: %s", exc)
        return 1


def free_ram_pressure_reason() -> "Optional[str]":
    """None keeps Xet; the capabilities probe and resolve_auto_use_xet must agree."""
    try:
        available, floor = available_ram_bytes()
        if available is not None:
            with _budget_lock:
                available = max(0, available - _live_reserved_locked())
    except Exception as exc:  # noqa: BLE001 - a probe must not decide the transport by crashing
        import logging as _logging
        _logging.getLogger(__name__).debug("free_ram_pressure_reason failed: %s", exc)
        return None
    if available is None or available >= floor:
        return None
    return (
        f"HTTP: only {available / 1e9:.1f}GB RAM free (Xet wants {floor / 1e9:.0f}GB); "
        "close a loaded model or wait for running downloads to use Xet"
    )


def child_should_disable_xet(config: dict) -> bool:
    """Must not import unsloth_zoo or transformers, so the worker decides early."""
    return bool(config.get("disable_xet"))


def is_data_phase_stall(message: str) -> bool:
    return "did not start" not in (message or "")


def xet_stall_window() -> float:
    try:
        value = float(os.environ.get("UNSLOTH_XET_STALL_TIMEOUT") or DEFAULT_STALL_TIMEOUT)
    except ValueError:
        return DEFAULT_STALL_TIMEOUT
    return value if 0 < value < float("inf") else DEFAULT_STALL_TIMEOUT


def xet_data_patience() -> float:
    return max(xet_stall_window(), XET_DATA_PATIENCE)


def xet_attempts() -> int:
    raw = os.environ.get("UNSLOTH_XET_ATTEMPTS")
    if not raw:
        return DEFAULT_XET_ATTEMPTS
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return DEFAULT_XET_ATTEMPTS
    if value <= 0:
        return DEFAULT_XET_ATTEMPTS
    return min(value, 8)


class _DegradedDownloadStallError(RuntimeError):
    """Stub so callers' except clauses resolve; never raised."""


def _degraded_get_hf_download_state(*args: Any, **kwargs: Any) -> None:
    return None


def _degraded_start_watchdog(
    *,
    on_heartbeat: "Optional[Callable[[str], None]]" = None,
    interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    xet_disabled: bool = False,
    **kwargs: Any,
) -> "threading.Event":
    # Keep heartbeats so the orchestrator's inactivity deadline is not tripped.
    stop = threading.Event()
    if on_heartbeat is None:
        return stop
    transport = "https" if xet_disabled else "xet"

    def _beat() -> None:
        while not stop.wait(interval):
            try:
                on_heartbeat(f"Downloading ({transport} transport)...")
            except Exception:
                pass

    threading.Thread(
        target = _beat,
        daemon = True,
        name = "hf-xet-degraded-heartbeat",
    ).start()
    return stop


def _degraded_cancelled(cancel_event: "Optional[threading.Event]") -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _degraded_hf_hub_download_with_xet_fallback(
    repo_id: str,
    filename: str,
    token: Optional[str],
    *,
    repo_type: str = "model",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
    cancel_event: "Optional[threading.Event]" = None,
    **_ignored: Any,
) -> str:
    if _degraded_cancelled(cancel_event):
        raise RuntimeError("Cancelled")

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id = repo_id,
        filename = filename,
        token = token,
        repo_type = repo_type,
        revision = revision,
        cache_dir = cache_dir,
        force_download = force_download,
    )
    if _degraded_cancelled(cancel_event):
        raise RuntimeError("Cancelled")
    return path


def _degraded_snapshot_download_with_xet_fallback(
    repo_id: str,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    repo_type: str = "model",
    cache_dir: Optional[str] = None,
    allow_patterns: Optional[Any] = None,
    ignore_patterns: Optional[Any] = None,
    force_download: bool = False,
    cancel_event: "Optional[threading.Event]" = None,
    **_ignored: Any,
) -> str:
    if _degraded_cancelled(cancel_event):
        raise RuntimeError("Cancelled")

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id = repo_id,
        repo_type = repo_type,
        revision = revision,
        token = token,
        cache_dir = cache_dir,
        allow_patterns = allow_patterns,
        ignore_patterns = ignore_patterns,
        force_download = force_download,
    )
    if _degraded_cancelled(cancel_event):
        raise RuntimeError("Cancelled")
    return path


_DEGRADED_ATTRS = {
    "DownloadStallError": _DegradedDownloadStallError,
    "get_hf_download_state": _degraded_get_hf_download_state,
}


# utf8_child_env strips the GPU-init flag from children while this is nonzero.
_gpu_init_override_depth = 0


def gpu_init_override_active() -> bool:
    return _gpu_init_override_depth > 0


def env_override_barrier() -> Any:
    """Hold across spawns: children inherit os.environ, maybe mid-override."""
    return _load_lock


def _supported_kwargs(fn: Any, kwargs: "dict[str, Any]") -> "dict[str, Any]":
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def start_watchdog(**kwargs: Any) -> Any:
    """Drop unknown kwargs: a TypeError would stop the watchdog from starting."""
    impl = _shared.start_watchdog if _load_shared() else _degraded_start_watchdog
    kwargs.setdefault("stall_timeout", xet_data_patience())
    return impl(**_supported_kwargs(impl, kwargs))


DownloadStallError: type
get_hf_download_state: Any


def __getattr__(name: str) -> Any:
    if name in _DEGRADED_ATTRS:
        if _load_shared():
            return getattr(_shared, name)
        return _DEGRADED_ATTRS[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _shared_hf_hub_download_with_xet_fallback(*args: Any, **kwargs: Any) -> str:
    impl = (
        _shared.hf_hub_download_with_xet_fallback
        if _load_shared()
        else _degraded_hf_hub_download_with_xet_fallback
    )
    return impl(*args, **kwargs)


def _shared_snapshot_download_with_xet_fallback(*args: Any, **kwargs: Any) -> str:
    impl = (
        _shared.snapshot_download_with_xet_fallback
        if _load_shared()
        else _degraded_snapshot_download_with_xet_fallback
    )
    return impl(*args, **kwargs)


__all__ = [
    "DEFAULT_CONNECT_TIMEOUT",
    "DEFAULT_GRACE_PERIOD",
    "DEFAULT_HEARTBEAT_INTERVAL",
    "DEFAULT_HTTP_STALL_TIMEOUT",
    "DEFAULT_STALL_TIMEOUT",
    "DEFAULT_XET_ATTEMPTS",
    "DownloadStallError",
    "child_should_disable_xet",
    "cached_xet_health",
    "is_data_phase_stall",
    "xet_attempts",
    "xet_data_patience",
    "get_hf_download_state",
    "record_xet_outcome",
    "start_watchdog",
    "xet_env_overrides",
    "apply_xet_env",
    "clamp_to_available_ram",
    "available_ram_bytes",
    "free_ram_pressure_reason",
    "xet_parallel_workers",
    "bind_worker_budget",
    "xet_health",
    "xet_health_is_forced",
    "hf_hub_download_with_xet_fallback",
    "snapshot_download_with_xet_fallback",
]


def _studio_prepare_for_http(
    repo_type: str,
    repo_id: str,
    *,
    cache_dir: Optional[str] = None,
    protect_recent_nonces: bool = False,
) -> None:
    try:
        from hub.utils.download_registry import prepare_cache_for_transport
        prepare_cache_for_transport(
            repo_type,
            repo_id,
            "http",
            protect_recent_nonces = protect_recent_nonces,
            root = Path(cache_dir) if cache_dir else None,
        )
    except Exception as exc:
        try:
            from loggers import get_logger
            get_logger(__name__).debug(
                "Unsloth prepare_cache_for_transport failed for %s: %s", repo_id, exc
            )
        except ModuleNotFoundError as logger_exc:
            if logger_exc.name != "loggers":
                raise


class _DownloadCancellation:
    def __init__(self, event: threading.Event):
        self.event = event
        self.worker = None
        self.files = {}

    def adopted(self, pid: int) -> None:
        import psutil

        self.worker = None
        worker = psutil.Process(pid)
        if worker.ppid() == os.getpid():
            self.worker = worker

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self.event.wait(timeout)

    def is_set(self) -> bool:
        if not self.event.is_set():
            return False
        worker = self.worker
        proc_fds = os.path.isdir("/proc/self/fd")
        if worker is None or not (proc_fds or sys.platform == "darwin"):
            return True
        try:
            from hub.utils.hf_cache_state import partial_is_process_unique
            if worker.is_running():
                for handle in worker.open_files():
                    path = Path(handle.path)
                    if (
                        not partial_is_process_unique(path.name)
                        or getattr(handle, "mode", "w") == "r"
                    ):
                        continue
                    # macOS has no fd path; the nonce name is private to the open writer.
                    info = (
                        os.stat(f"/proc/{worker.pid}/fd/{handle.fd}") if proc_fds else path.stat()
                    )
                    if worker.is_running() and info.st_ino:
                        self.files[path] = (worker, info)
        except Exception:
            pass
        return True

    def cleanup(self, repo_type: str, repo_id: str, cache_dir: Optional[str]) -> None:
        if not self.files:
            return
        try:
            from hub.utils.hf_cache_state import (
                blob_download_lock_held,
                incomplete_blob_hash,
                iter_destructive_repo_cache_dirs,
            )
            root = Path(cache_dir) if cache_dir else None
            for entry in iter_destructive_repo_cache_dirs(repo_type, repo_id, root = root):
                if entry.is_symlink() or (entry / "blobs").is_symlink():
                    continue
                for path, (worker, info) in self.files.items():
                    if worker.is_running() or not path.parent.samefile(entry / "blobs"):
                        continue
                    blob = incomplete_blob_hash(path.name)
                    if not blob or blob_download_lock_held(entry, blob):
                        continue
                    if os.path.samestat(info, path.lstat()):
                        path.unlink()
        except Exception:
            pass


def hf_hub_download_with_xet_fallback(
    repo_id: str,
    filename: str,
    token: Optional[str],
    *,
    cancel_event: Optional[threading.Event] = None,
    repo_type: str = "model",
    revision: Optional[str] = None,
    stall_timeout: Optional[float] = None,
    interval: Optional[float] = None,
    grace_period: float = DEFAULT_GRACE_PERIOD,
    on_status: Optional[Callable[[str], None]] = None,
    force_download: bool = False,
    cache_dir: Optional[str] = None,
    reuse_other_cache_root: bool = False,
    local_files_only: bool = False,
    gguf_header_delta: bool = False,
) -> str:
    """local_files_only skips the fallback: an old zoo could start a download."""
    if cache_dir is None:
        from utils.hf_cache_settings import get_hf_cache_paths
        cache_dir = str(get_hf_cache_paths().hub_cache)
    if reuse_other_cache_root and not force_download and cache_dir is not None:
        try:
            from huggingface_hub import try_to_load_from_cache
            here = try_to_load_from_cache(
                repo_id, filename, repo_type = repo_type, revision = revision, cache_dir = cache_dir
            )
            if not isinstance(here, str):
                elsewhere = try_to_load_from_cache(
                    repo_id, filename, repo_type = repo_type, revision = revision, cache_dir = None
                )
                if isinstance(elsewhere, str) and Path(elsewhere).is_file():
                    cache_dir = None
        except Exception:  # noqa: BLE001 - a cache we cannot read just keeps the live root
            pass
    if local_files_only:
        # force_download is not forwarded; the hub rejects it with local_files_only.
        from huggingface_hub import hf_hub_download

        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Cancelled")
        path = hf_hub_download(
            repo_id = repo_id,
            filename = filename,
            token = token,
            repo_type = repo_type,
            revision = revision,
            cache_dir = cache_dir,
            local_files_only = True,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Cancelled")
        return path
    if gguf_header_delta and str(filename).lower().endswith(".gguf"):
        # A rebuilt file has the Hub's sha256, so it satisfies a forced fetch too.
        try:
            from hub.utils.gguf_header_delta import prepare_media_gguf
            if prepare_media_gguf(
                repo_id,
                filename,
                token,
                repo_type = repo_type,
                revision = revision,
                cache_dir = cache_dir,
                cancel_event = cancel_event,
            ).placed:
                force_download = False
        except Exception:  # noqa: BLE001 - an optimisation only: the normal download follows
            pass
    # Omit, not None: an older unsloth_zoo hands `interval` straight to Event.wait()
    optional: dict[str, Any] = {
        "stall_timeout": xet_data_patience() if stall_timeout is None else stall_timeout
    }
    if interval is not None:
        optional["interval"] = interval
    from hub.utils.hf_tokens import call_with_anonymous_retry
    from utils.process_lifetime import child_adopted

    watch = _DownloadCancellation(cancel_event) if cancel_event is not None else None
    scope = child_adopted.set(watch.adopted if watch else None)
    try:
        return call_with_anonymous_retry(
            lambda token: _shared_hf_hub_download_with_xet_fallback(
                repo_id,
                filename,
                token,
                cancel_event = watch,
                repo_type = repo_type,
                revision = revision,
                **optional,
                grace_period = grace_period,
                on_status = on_status,
                force_download = force_download,
                cache_dir = cache_dir,
                prepare_for_http_fn = partial(
                    _studio_prepare_for_http,
                    cache_dir = cache_dir,
                    protect_recent_nonces = True,
                ),
            ),
            token,
        )
    except Exception:
        if watch:
            watch.cleanup(repo_type, repo_id, cache_dir)
        raise
    finally:
        child_adopted.reset(scope)


def snapshot_download_with_xet_fallback(repo_id: str, **kwargs: Any) -> str:
    if kwargs.get("cache_dir") is None:
        from utils.hf_cache_settings import get_hf_cache_paths
        kwargs["cache_dir"] = str(get_hf_cache_paths().hub_cache)
    kwargs.setdefault("stall_timeout", xet_data_patience())
    kwargs.setdefault(
        "prepare_for_http_fn",
        partial(_studio_prepare_for_http, cache_dir = kwargs["cache_dir"]),
    )
    return _shared_snapshot_download_with_xet_fallback(repo_id, **kwargs)
